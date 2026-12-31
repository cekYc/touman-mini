"""Touman-Mini (151.0M) — Unified Google Colab GPU (`A100`/`L4`) & TPU (`v6e-1`/`v5e-1`) Trainer.

Self-contained single-file pure-JAX trainer designed for Google Colab Pro (and `--allow-cpu` smoke):
  - Auto-downloads `tokenizer/` and requested `Slice XX` `uint16` shards from private HF Storage
    Bucket `your-org/touman-mini-ckpt` (using Colab Secrets `HF_TOKEN` or `os.environ["HF_TOKEN"]`).
  - Auto-resumes from `mini/ckpt/` on the HF Storage Bucket if a prior run saved progress.
  - Auto-probes the fastest exact attention kernel for the attached accelerator:
      * GPU (`A100`/`L4`/`H100`): probes `jax.nn.dot_product_attention(..., implementation="cudnn")`
        with GQA 3:1 + packed boolean mask, auto-falling back to pure-XLA `qchunk=512`.
      * TPU (`v6e-1`/`v5e-1`): probes Pallas `splash_attention`, auto-falling back to `qchunk=512`.
  - Auto-probes OOM-safe remat (`none` -> `dots_saveable` -> `full`) via `memory_analysis()`.
  - Syncs crash-safe atomic `safetensors` checkpoints (`mini/ckpt/`), lossless `Qwen3ForCausalLM`
    BF16 weights (`mini/hf/`, ~302 MB), and live Turkish generation reports (`mini/touman_mini_report.json`)
    to `your-org/touman-mini-ckpt` every `--save-every-sec` and on clean shutdown.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED_TOKENIZER_SHA256 = "83a6ca4c19d993f97b5a2e6aa0f957801114bcf58bda5c5f26039dcc223df604"
MUON_KEYS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
NORM_KEYS = ("ln1", "ln2", "q_norm", "k_norm")


# ---------------------------------------------------------------------------
# Slice Spec Parser, HF Storage Bucket I/O & Safetensors Helpers
# ---------------------------------------------------------------------------

def parse_slice_spec(spec: str) -> list[str]:
    """Parses `'0-2'`, `'99,3'`, or `'0-9'` into ordered unique `['slice_99', 'slice_03']` (preserving input order!)."""
    out: list[int] = []
    for part in spec.split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            a_s, b_s = p.split("-", 1)
            a, b = int(a_s.strip()), int(b_s.strip())
            if b < a:
                raise ValueError(f"Invalid slice range: {p!r}")
            out.extend(range(a, b + 1))
        else:
            out.append(int(p))
    uniq = list(dict.fromkeys(out))
    if not uniq:
        raise ValueError(f"Empty slice spec: {spec!r}")
    return [f"slice_{i:02d}" for i in uniq]


def parse_slice_weights(spec: str, n_slices: int) -> list[float]:
    """Parses comma-separated positive slice weights (e.g. `'0.353,0.647'`) and normalizes to sum=1.0."""
    vals = [float(p.strip()) for p in spec.split(",") if p.strip()]
    if len(vals) != n_slices:
        raise ValueError(f"--slice-weights count ({len(vals)}) must match --slices count ({n_slices})")
    if any((not math.isfinite(v)) or v <= 0.0 for v in vals):
        raise ValueError(f"All --slice-weights must be finite positive floats, got {vals}")
    tot = sum(vals)
    return [v / tot for v in vals]


def get_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        tok = (userdata.get("HF_TOKEN") or "").strip()
        if tok:
            os.environ["HF_TOKEN"] = tok
            return tok
    except Exception:
        pass
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        tok = (UserSecretsClient().get_secret("HF_TOKEN") or "").strip()
        if tok:
            os.environ["HF_TOKEN"] = tok
            return tok
    except Exception:
        pass
    return ""


def _np_to_st_bytes(arr: np.ndarray) -> tuple[str, list[int], bytes]:
    a = np.asarray(arr)
    if str(a.dtype) == "bfloat16":
        return "BF16", list(a.shape), a.view(np.uint16).tobytes()
    if a.dtype == np.float32:
        return "F32", list(a.shape), (np.ascontiguousarray(a) if a.ndim > 0 else a).tobytes()
    if a.dtype == np.int32:
        return "I32", list(a.shape), (np.ascontiguousarray(a) if a.ndim > 0 else a).tobytes()
    if a.dtype == np.int64:
        return "I64", list(a.shape), (np.ascontiguousarray(a) if a.ndim > 0 else a).tobytes()
    a32 = a.astype(np.float32)
    return "F32", list(a32.shape), (np.ascontiguousarray(a32) if a32.ndim > 0 else a32).tobytes()


def write_safetensors_file(path: Path, tensors: dict[str, np.ndarray], metadata: dict[str, str] | None = None) -> str:
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        dtype_s, shape, raw = _np_to_st_bytes(tensors[name])
        end = offset + len(raw)
        header[name] = {"dtype": dtype_s, "shape": shape, "data_offsets": [offset, end]}
        chunks.append(raw)
        offset = end
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hdr_bytes += b" " * ((-len(hdr_bytes)) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    h = hashlib.sha256()
    with tmp.open("wb") as f:
        prefix = struct.pack("<Q", len(hdr_bytes))
        f.write(prefix)
        h.update(prefix)
        f.write(hdr_bytes)
        h.update(hdr_bytes)
        for ch in chunks:
            f.write(ch)
            h.update(ch)
    tmp.replace(path)
    return h.hexdigest()


def read_safetensors_file(path: Path, expected_sha256: str = "") -> dict[str, np.ndarray]:
    import ml_dtypes

    raw_all = path.read_bytes()
    if expected_sha256:
        got = hashlib.sha256(raw_all).hexdigest()
        if got != expected_sha256:
            raise ValueError(f"SHA256 mismatch on {path.name}: {got} != {expected_sha256}")
    hdr_len = struct.unpack("<Q", raw_all[:8])[0]
    hdr = json.loads(raw_all[8 : 8 + hdr_len].decode("utf-8"))
    base = 8 + hdr_len
    dt_map = {"BF16": ml_dtypes.bfloat16, "F32": np.float32, "I32": np.int32, "I64": np.int64}
    out: dict[str, np.ndarray] = {}
    for name, info in hdr.items():
        if name == "__metadata__":
            continue
        s, e = info["data_offsets"]
        dt = dt_map[info["dtype"]]
        shape = tuple(info["shape"])
        if not shape:
            out[name] = np.frombuffer(raw_all[base + s : base + e], dtype=dt).reshape(())
        else:
            out[name] = np.frombuffer(raw_all[base + s : base + e], dtype=dt).reshape(shape).copy()
    return out


def _tree_structure(tree: Any) -> Any:
    return {k: _tree_structure(v) for k, v in tree.items()} if isinstance(tree, dict) else None


def _flatten_pytree(tree: Any, prefix: str = "") -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    if isinstance(tree, dict):
        for k, v in tree.items():
            out.update(_flatten_pytree(v, f"{prefix}.{k}" if prefix else str(k)))
    else:
        out[prefix] = np.asarray(tree)
    return out


def _unflatten_into(template: Any, flat: dict[str, np.ndarray], prefix: str = "") -> Any:
    if isinstance(template, dict):
        return {k: _unflatten_into(v, flat, f"{prefix}.{k}" if prefix else str(k)) for k, v in template.items()}
    return flat[prefix]


def save_ckpt(ckpt_dir: Path, params: Any, opt_state: Any, cursor: dict[str, int], step: int) -> dict[str, Any]:
    import jax

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    flat: dict[str, np.ndarray] = {}
    flat.update(_flatten_pytree(jax.device_get(params), "p"))
    flat.update(_flatten_pytree(jax.device_get(opt_state), "o"))

    fpath = ckpt_dir / "ckpt_00000.safetensors"
    sha = write_safetensors_file(fpath, flat)
    state = {
        "step": int(step),
        "cursor": cursor,
        "shards": [{"file": fpath.name, "sha256": sha, "bytes": int(fpath.stat().st_size)}],
    }
    tmp_s = ckpt_dir / "state.json.tmp"
    tmp_s.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp_s.replace(ckpt_dir / "state.json")
    return state


def load_ckpt(ckpt_dir: Path, p_struct: Any, o_struct: Any) -> tuple[Any, Any, dict[str, int], int]:
    import jax

    state = json.loads((ckpt_dir / "state.json").read_text(encoding="utf-8"))
    flat: dict[str, np.ndarray] = {}
    for sm in state["shards"]:
        flat.update(read_safetensors_file(ckpt_dir / sm["file"], expected_sha256=sm["sha256"]))
    p_dev = jax.tree_util.tree_map(lambda a: jax.device_put(a), _unflatten_into(p_struct, flat, "p"))
    o_dev = jax.tree_util.tree_map(lambda a: jax.device_put(a), _unflatten_into(o_struct, flat, "o"))
    return p_dev, o_dev, dict(state["cursor"]), int(state["step"])


def load_weights_only(ckpt_dir: Path, p_struct: Any) -> tuple[Any, int]:
    """Loads ONLY model FP32 weights (`p/*`) for Stage 2 warm-start annealing (fresh optimizer & step 0)."""
    import jax

    state = json.loads((ckpt_dir / "state.json").read_text(encoding="utf-8"))
    flat: dict[str, np.ndarray] = {}
    for sm in state["shards"]:
        flat.update(read_safetensors_file(ckpt_dir / sm["file"], expected_sha256=sm["sha256"]))
    p_dev = jax.tree_util.tree_map(lambda a: jax.device_put(a), _unflatten_into(p_struct, flat, "p"))
    return p_dev, int(state.get("step", 0))


def export_qwen3_mini_hf(
    params: Any,
    out_dir: Path,
    *,
    vocab_size: int,
    d_model: int,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    d_head: int,
    d_ff: int,
    max_seq_len: int,
    rope_theta: float = 50000.0,
    dtype: str = "bfloat16",
    tokenizer_dir: Path | None = None,
) -> dict[str, Any]:
    import jax
    import ml_dtypes

    out_dir.mkdir(parents=True, exist_ok=True)
    np_dt = np.dtype(ml_dtypes.bfloat16) if dtype == "bfloat16" else np.dtype("float32")
    hp = jax.device_get(params)
    state: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": np.ascontiguousarray(np.asarray(hp["embed_tokens"], dtype=np_dt)),
        "model.norm.weight": np.ascontiguousarray(np.asarray(hp["norm"], dtype=np_dt)),
    }
    ly = hp["layers"]
    for i in range(n_layers):
        p = f"model.layers.{i}"
        state[f"{p}.input_layernorm.weight"] = np.ascontiguousarray(np.asarray(ly["ln1"][i], dtype=np_dt))
        state[f"{p}.post_attention_layernorm.weight"] = np.ascontiguousarray(np.asarray(ly["ln2"][i], dtype=np_dt))
        state[f"{p}.self_attn.q_norm.weight"] = np.ascontiguousarray(np.asarray(ly["q_norm"][i], dtype=np_dt))
        state[f"{p}.self_attn.k_norm.weight"] = np.ascontiguousarray(np.asarray(ly["k_norm"][i], dtype=np_dt))
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            state[f"{p}.self_attn.{proj}.weight"] = np.ascontiguousarray(np.asarray(ly[proj][i], dtype=np_dt).T)
        for proj in ("gate_proj", "up_proj", "down_proj"):
            state[f"{p}.mlp.{proj}.weight"] = np.ascontiguousarray(np.asarray(ly[proj][i], dtype=np_dt).T)

    cfg_dict = {
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 0,
        "dtype": dtype,
        "eos_token_id": [0, 2, 6],
        "head_dim": d_head,
        "hidden_act": "silu",
        "hidden_size": d_model,
        "initializer_range": 0.02,
        "intermediate_size": d_ff,
        "layer_types": ["full_attention"] * n_layers,
        "max_position_embeddings": max_seq_len,
        "max_window_layers": n_layers,
        "model_type": "qwen3",
        "num_attention_heads": n_heads,
        "num_hidden_layers": n_layers,
        "num_key_value_heads": n_kv_heads,
        "pad_token_id": 3,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": rope_theta, "rope_type": "default"},
        "rope_theta": rope_theta,
        "sliding_window": None,
        "tie_word_embeddings": True,
        "torch_dtype": dtype,
        "use_cache": True,
        "use_sliding_window": False,
        "vocab_size": vocab_size,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    gen_cfg = {
        "bos_token_id": 0,
        "eos_token_id": [0, 2, 6],
        "pad_token_id": 3,
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.9,
        "repetition_penalty": 1.05,
        "max_new_tokens": 512,
    }
    (out_dir / "generation_config.json").write_text(json.dumps(gen_cfg, indent=2) + "\n", encoding="utf-8")
    sha = write_safetensors_file(out_dir / "model.safetensors", state, metadata={"format": "pt"})

    copied_tok: list[str] = []
    if tokenizer_dir is not None and tokenizer_dir.is_dir():
        for fname in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "touman_tokenizer_meta.json"):
            src = tokenizer_dir / fname
            if src.is_file():
                shutil.copy2(src, out_dir / fname)
                copied_tok.append(fname)

    return {
        "hf_dir": str(out_dir),
        "dtype": dtype,
        "model_safetensors_mb": round((out_dir / "model.safetensors").stat().st_size / 1e6, 2),
        "model_safetensors_sha256": sha,
        "tokenizer_files": copied_tok,
    }


def download_from_hf_bucket(
    bucket_id: str,
    token: str,
    slice_names: list[str],
    local_root: Path,
    remote_ckpt_prefix: str = "mini/ckpt",
) -> tuple[Path, Path | None, Path | None]:
    """Downloads `tokenizer/`, requested `data/slice_XX/`, and optional resume `mini/ckpt/` from HF Bucket."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    data_root = local_root / "data"
    tok_dir = local_root / "tokenizer"
    ckpt_dir = local_root / "resume_ckpt"
    data_root.mkdir(parents=True, exist_ok=True)
    tok_dir.mkdir(parents=True, exist_ok=True)

    def _sync_prefix(prefix: str, target_base: Path) -> int:
        items = list(api.list_bucket_tree(bucket_id=bucket_id, prefix=prefix, recursive=True))
        pairs: list[tuple[str, Path]] = []
        for it in items:
            rpath = getattr(it, "path", None)
            rsz = getattr(it, "size", None)
            if not rpath or rsz is None:
                continue
            rel = rpath[len(prefix) :].lstrip("/")
            if not rel:
                continue
            lpath = target_base / rel
            lpath.parent.mkdir(parents=True, exist_ok=True)
            if lpath.is_file() and int(lpath.stat().st_size) == int(rsz):
                continue
            pairs.append((rpath, lpath))
        if pairs:
            api.download_bucket_files(bucket_id=bucket_id, files=pairs, raise_on_missing_files=True)
        return len(pairs)

    t0 = time.perf_counter()
    n_tok = _sync_prefix("tokenizer", tok_dir)
    print(f"[hf-dl] tokenizer synced ({n_tok} new files)", flush=True)

    for sn in slice_names:
        st0 = time.perf_counter()
        n_f = _sync_prefix(f"data/{sn}", data_root / sn)
        print(f"[hf-dl] {sn} ready ({n_f} downloaded in {time.perf_counter() - st0:.1f}s)", flush=True)

    resumed_dir: Path | None = None
    try:
        ck_items = list(api.list_bucket_tree(bucket_id=bucket_id, prefix=remote_ckpt_prefix, recursive=True))
        if any(str(getattr(it, "path", "")).endswith("state.json") for it in ck_items):
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            _sync_prefix(remote_ckpt_prefix, ckpt_dir)
            if (ckpt_dir / "state.json").is_file():
                resumed_dir = ckpt_dir
                print(f"[hf-dl] Found remote resume checkpoint at {bucket_id}/{remote_ckpt_prefix}", flush=True)
    except Exception:
        pass

    print(f"[hf-dl] All requested assets ready in {time.perf_counter() - t0:.1f}s", flush=True)
    return data_root, (tok_dir if (tok_dir / "tokenizer.json").is_file() else None), resumed_dir


def upload_dir_to_hf_bucket(bucket_id: str, token: str, local_dir: Path, remote_prefix: str) -> dict[str, Any]:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    t0 = time.perf_counter()
    pairs: list[tuple[str, str]] = []
    tot_b = 0
    for p in sorted(local_dir.rglob("*")):
        if p.is_file():
            rel = p.relative_to(local_dir).as_posix()
            pairs.append((str(p), f"{remote_prefix.rstrip('/')}/{rel}"))
            tot_b += int(p.stat().st_size)
    if pairs:
        api.batch_bucket_files(bucket_id=bucket_id, add=pairs)
    dt = max(1e-3, time.perf_counter() - t0)
    return {"remote_prefix": remote_prefix, "files": len(pairs), "mb": round(tot_b / 1e6, 2), "sec": round(dt, 2)}


# ---------------------------------------------------------------------------
# Multi-Slice Packed uint16 Loader
# ---------------------------------------------------------------------------

def discover_multi_slice_shards(
    data_root: Path,
    allowed_slices: list[str] | set[str] | None = None,
    *,
    interleave_slices: bool = False,
) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {"train": [], "val_tr": [], "val_en_stem": [], "val_code": []}
    if not data_root.exists():
        return out
    allowed_set = set(allowed_slices) if allowed_slices is not None else None
    slice_order = list(allowed_slices) if isinstance(allowed_slices, list) else None
    for split in out:
        hits = []
        for p in data_root.rglob("*.bin"):
            if p.parent.name != split:
                continue
            if allowed_set is not None and p.parent.parent.name not in allowed_set:
                continue
            hits.append(p)
        if interleave_slices and split == "train":
            by_slice: dict[str, list[Path]] = {}
            for p in sorted(hits, key=lambda x: (x.parent.parent.name, x.name)):
                by_slice.setdefault(p.parent.parent.name, []).append(p)
            ordered_keys = [s for s in (slice_order or sorted(by_slice)) if s in by_slice]
            for k in sorted(by_slice):
                if k not in ordered_keys:
                    ordered_keys.append(k)
            interleaved: list[Path] = []
            max_n = max((len(by_slice[k]) for k in ordered_keys), default=0)
            for idx in range(max_n):
                for k in ordered_keys:
                    if idx < len(by_slice[k]):
                        interleaved.append(by_slice[k][idx])
            out[split] = interleaved
        else:
            out[split] = sorted(hits, key=lambda p: (p.parent.parent.name, p.name))
    return out


def pack_tokens_to_batch(raw: np.ndarray, batch_size: int, seq_len: int, doc_sep_id: int = 6, eos_id: int = 0) -> dict[str, np.ndarray]:
    needed = batch_size * (seq_len + 1)
    seqs = np.asarray(raw[:needed], dtype=np.int32).reshape(batch_size, seq_len + 1)
    inp = seqs[:, :-1].copy()
    tgt = seqs[:, 1:].copy()
    is_bnd = (inp == eos_id) | (inp == doc_sep_id)
    mask = (~is_bnd).astype(np.float32)
    doc_ids = np.zeros((batch_size, seq_len), dtype=np.int32)
    pos_ids = np.zeros((batch_size, seq_len), dtype=np.int32)
    for b in range(batch_size):
        d, p = 0, 0
        for t in range(seq_len):
            if t > 0 and is_bnd[b, t - 1]:
                d += 1
                p = 0
            doc_ids[b, t] = d
            pos_ids[b, t] = p
            p += 1
    return {"input_ids": inp, "target_ids": tgt, "position_ids": pos_ids, "doc_ids": doc_ids, "loss_mask": mask}


class MultiShardLoader:
    def __init__(self, paths: list[Path], batch_size: int, seq_len: int, grad_accum: int) -> None:
        if not paths:
            raise FileNotFoundError("No .bin shards provided to MultiShardLoader")
        self.paths = list(paths)
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.grad_accum = int(grad_accum)
        self.shard_idx = 0
        self.token_offset = 0
        self.epoch = 0
        self.batches_emitted = 0
        self._ci = -1
        self._mm: np.ndarray | None = None

    def close(self) -> None:
        if self._mm is not None and getattr(self._mm, "_mmap", None) is not None:
            self._mm._mmap.close()
        self._mm = None
        self._ci = -1

    def get_cursor(self) -> dict[str, int]:
        return {"shard_idx": self.shard_idx, "token_offset": self.token_offset, "epoch": self.epoch, "batches_emitted": self.batches_emitted}

    def set_cursor(self, cur: dict[str, int]) -> None:
        self.shard_idx = int(cur["shard_idx"]) % len(self.paths)
        self.token_offset = int(cur["token_offset"])
        self.epoch = int(cur["epoch"])
        self.batches_emitted = int(cur["batches_emitted"])

    def _get_mm(self, idx: int) -> np.ndarray:
        if idx != self._ci or self._mm is None:
            self.close()
            self._mm = np.memmap(self.paths[idx], dtype=np.uint16, mode="r")
            self._ci = idx
        return self._mm

    def _read(self, count: int) -> np.ndarray:
        buf = np.empty((count,), dtype=np.int32)
        filled = 0
        while filled < count:
            mm = self._get_mm(self.shard_idx)
            avail = int(mm.size) - self.token_offset
            if avail <= 0:
                self.shard_idx += 1
                self.token_offset = 0
                if self.shard_idx >= len(self.paths):
                    self.shard_idx = 0
                    self.epoch += 1
                continue
            take = min(avail, count - filled)
            buf[filled : filled + take] = mm[self.token_offset : self.token_offset + take]
            filled += take
            self.token_offset += take
        return buf

    def next_step_batch(self) -> dict[str, np.ndarray]:
        needed = self.batch_size * (self.seq_len + 1)
        mbs = [pack_tokens_to_batch(self._read(needed), self.batch_size, self.seq_len) for _ in range(self.grad_accum)]
        self.batches_emitted += 1
        keys = ("input_ids", "target_ids", "position_ids", "doc_ids", "loss_mask")
        return {k: np.stack([b[k] for b in mbs], axis=0) for k in keys}


class WeightedMultiSliceLoader:
    """Per-microbatch deficit-tracked (Bresenham) multi-slice loader for exact uniform Stage 2 mixing.

    Each slice maintains its own sequential `MultiShardLoader` cursor. On every microbatch, the
    slice with the highest `(target_weight * (total_mbs + 1) - drawn_mbs[s])` deficit is drawn,
    guaranteeing exact token ratios uniformly from step 1 through the final step with zero
    whole-shard distribution oscillation and exact checkpoint/resume parity.
    """

    def __init__(
        self,
        slice_shards: dict[str, list[Path]],
        slice_order: list[str],
        weights: list[float],
        *,
        batch_size: int,
        seq_len: int,
        grad_accum: int,
    ) -> None:
        if len(slice_order) != len(weights):
            raise ValueError("slice_order and weights length mismatch")
        self.slice_order = list(slice_order)
        tot_w = sum(weights)
        self.weights = [float(w) / tot_w for w in weights]
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.grad_accum = int(grad_accum)
        self.loaders: dict[str, MultiShardLoader] = {}
        for sn in self.slice_order:
            sh = slice_shards.get(sn) or []
            if not sh:
                raise FileNotFoundError(f"No train .bin shards found for weighted slice {sn!r}")
            self.loaders[sn] = MultiShardLoader(sh, batch_size=batch_size, seq_len=seq_len, grad_accum=1)
        self.drawn_mbs: dict[str, int] = {sn: 0 for sn in self.slice_order}
        self.total_mbs = 0
        self.batches_emitted = 0

    def close(self) -> None:
        for ld in self.loaders.values():
            ld.close()

    def get_cursor(self) -> dict[str, Any]:
        return {
            "mode": "weighted",
            "slice_order": list(self.slice_order),
            "weights": list(self.weights),
            "drawn_mbs": dict(self.drawn_mbs),
            "total_mbs": int(self.total_mbs),
            "batches_emitted": int(self.batches_emitted),
            "sub_cursors": {sn: ld.get_cursor() for sn, ld in self.loaders.items()},
        }

    def set_cursor(self, cur: dict[str, Any]) -> None:
        if cur.get("mode") != "weighted":
            return
        self.total_mbs = int(cur.get("total_mbs", 0))
        self.batches_emitted = int(cur.get("batches_emitted", 0))
        dm = cur.get("drawn_mbs") or {}
        for sn in self.slice_order:
            self.drawn_mbs[sn] = int(dm.get(sn, 0))
        subs = cur.get("sub_cursors") or {}
        for sn, ld in self.loaders.items():
            if sn in subs:
                ld.set_cursor(subs[sn])

    def get_mix_stats(self) -> dict[str, Any]:
        toks_per_mb = self.batch_size * self.seq_len
        tot_toks = max(1, self.total_mbs * toks_per_mb)
        return {
            sn: {
                "target_weight": round(w, 4),
                "drawn_mbs": self.drawn_mbs[sn],
                "positions": self.drawn_mbs[sn] * toks_per_mb,
                "actual_fraction": round((self.drawn_mbs[sn] * toks_per_mb) / float(tot_toks), 5),
                "epochs_completed": self.loaders[sn].epoch,
            }
            for sn, w in zip(self.slice_order, self.weights)
        }

    def _pick_next_slice(self) -> str:
        nxt_tot = self.total_mbs + 1
        best_sn = self.slice_order[0]
        best_def = -1e18
        for sn, w in zip(self.slice_order, self.weights):
            deficit = w * nxt_tot - self.drawn_mbs[sn]
            if deficit > best_def:
                best_def = deficit
                best_sn = sn
        return best_sn

    def next_step_batch(self) -> dict[str, np.ndarray]:
        needed = self.batch_size * (self.seq_len + 1)
        mbs: list[dict[str, np.ndarray]] = []
        for _ in range(self.grad_accum):
            sn = self._pick_next_slice()
            raw = self.loaders[sn]._read(needed)
            mbs.append(pack_tokens_to_batch(raw, self.batch_size, self.seq_len))
            self.drawn_mbs[sn] += 1
            self.total_mbs += 1
        self.batches_emitted += 1
        keys = ("input_ids", "target_ids", "position_ids", "doc_ids", "loss_mask")
        return {k: np.stack([b[k] for b in mbs], axis=0) for k in keys}


def _create_synthetic_multi_slice(root: Path, vocab_size: int) -> Path:
    rng = np.random.default_rng(2026)
    for s_idx in range(2):
        s_dir = root / f"slice_{s_idx:02d}"
        for sub, n_toks in (("train", 24_000), ("val_tr", 4_000), ("val_en_stem", 2_000), ("val_code", 2_000)):
            d = s_dir / sub
            d.mkdir(parents=True, exist_ok=True)
            arr = rng.integers(7, vocab_size, size=(n_toks,), dtype=np.uint16)
            arr[48::49] = 6
            (d / f"shard_{s_idx:05d}.bin").write_bytes(arr.tobytes())
    return root


# ---------------------------------------------------------------------------
# Hardware Detection, Attention Probes, Muon & WSD Schedule
# ---------------------------------------------------------------------------

def detect_peak_bf16_tflops(jax: Any) -> tuple[str, float]:
    dev = jax.devices()[0]
    kind = str(getattr(dev, "device_kind", "") or dev.platform).upper()
    n = jax.device_count()
    if "V6E" in kind:
        return kind, 918.0 * n
    if "V5E" in kind:
        return kind, 197.0 * n
    if "H100" in kind:
        return kind, 989.0 * n
    if "PRO 6000" in kind or "RTX PRO" in kind or "BLACKWELL" in kind or "B200" in kind:
        return kind, 500.0 * n
    if "A100" in kind:
        return kind, 312.0 * n
    if "L4" in kind:
        return kind, 121.0 * n
    if "T4" in kind:
        return kind, 65.0 * n
    return kind, 0.0


def _probe_splash(jax: Any, jnp: Any) -> tuple[bool, str]:
    try:
        from jax.experimental.pallas.ops.tpu import splash_attention as sa

        bs = sa.BlockSizes(block_q=128, block_kv=128, block_kv_compute=128)
        mask = sa.MultiHeadMask([sa.CausalMask((128, 128)) for _ in range(2)])
        kern = sa.make_splash_mha_single_device(mask=mask, block_sizes=bs)
        q = jnp.zeros((2, 128, 128), dtype=jnp.bfloat16)
        k = jnp.zeros((1, 128, 128), dtype=jnp.bfloat16)
        v = jnp.zeros((1, 128, 128), dtype=jnp.bfloat16)
        jax.block_until_ready(jax.jit(lambda qq, kk, vv: kern(qq, kk, vv))(q, k, v))
        return True, "ok"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _probe_cudnn_dpa(jax: Any, jnp: Any) -> tuple[bool, str]:
    try:
        q = jnp.zeros((1, 128, 6, 128), dtype=jnp.bfloat16)
        k = jnp.zeros((1, 128, 2, 128), dtype=jnp.bfloat16)
        v = jnp.zeros((1, 128, 2, 128), dtype=jnp.bfloat16)
        m = jnp.tril(jnp.ones((1, 1, 128, 128), dtype=jnp.bool_))

        def _f(qq: Any, kk: Any, vv: Any, mm: Any) -> Any:
            return jnp.sum(jax.nn.dot_product_attention(qq, kk, vv, mask=mm, implementation="cudnn"))

        jax.block_until_ready(jax.jit(jax.grad(_f))(q, k, v, m))
        return True, "ok"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _ns_2d(jnp: Any, g: Any, ns_dtype: Any) -> Any:
    a, b, c = 3.4445, -4.7750, 2.0315
    m, n = g.shape
    tr = m > n
    x = g.astype(jnp.float32)
    if tr:
        x = x.T
    x = (x / (jnp.linalg.norm(x) + 1e-7)).astype(ns_dtype)
    for _ in range(5):
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    if tr:
        x = x.T
    return x.astype(jnp.float32) * (0.2 * math.sqrt(float(max(m, n))))


def wsd_lr(jnp: Any, step: Any, peak_lr: float, warmup: int, stable: int, decay: int) -> Any:
    s = step.astype(jnp.float32) + 1.0
    w = float(max(1, warmup))
    end_stable = float(warmup + stable)
    d = float(max(1, decay))
    lr_warm = peak_lr * jnp.minimum(1.0, s / w)
    prog = jnp.clip((s - end_stable) / d, 0.0, 1.0)
    lr_dec = peak_lr * (1.0 - jnp.sqrt(prog))
    return jnp.where(s <= w, lr_warm, jnp.where(s <= end_stable, jnp.asarray(peak_lr, jnp.float32), lr_dec))


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Touman-Mini (151M) Unified Colab GPU/TPU Trainer")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--bucket-id", type=str, default="your-org/touman-mini-ckpt")
    parser.add_argument("--slices", type=str, default="0-2", help="Slice range/list, e.g. '0-2' (3B) or '0-9' (10B)")
    parser.add_argument("--local-work-dir", type=str, default="/tmp/touman_mini_colab")
    parser.add_argument("--data-root", type=str, default="", help="Optional local data dir (skips HF download when set)")
    parser.add_argument("--tokenizer-dir", type=str, default="")
    parser.add_argument("--resume-ckpt", type=str, default="")
    parser.add_argument("--init-weights-from", type=str, default="", help="Optional Stage 2 warm-start ckpt dir (loads weights only, step=0)")
    parser.add_argument("--interleave-slices", action="store_true", help="Interleave train shards round-robin across --slices order")
    parser.add_argument("--slice-weights", type=str, default="", help="Optional per-microbatch mix weights matching --slices order (e.g. '0.353,0.647')")
    parser.add_argument("--drive-backup-dir", type=str, default="", help="Optional Google Drive mirror dir for final HF bundle")
    parser.add_argument("--remote-prefix", type=str, default="mini", help="Remote HF bucket folder prefix")
    parser.add_argument("--target-tokens", type=int, default=3_000_000_000, help="Total training tokens (default 3B; use 10B for full)")
    parser.add_argument("--steps", type=int, default=0, help="Explicit step count override (0 = auto from target-tokens)")
    parser.add_argument("--warmup-steps", type=int, default=0, help="Explicit warmup steps (0 = auto 5%% capped at 500)")
    parser.add_argument("--decay-steps", type=int, default=0, help="Explicit 1-sqrt decay steps (0 = auto 20%%)")
    parser.add_argument("--peak-lr", type=float, default=2.0e-3)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--ce-chunk", type=int, default=256, help="Sequence chunk size for chunked CE (256-512 fast on A100/G4)")
    parser.add_argument("--microbatch", type=int, default=16, help="Microbatch on single GPU/TPU (16 * 16 accum * 2048 = 524K)")
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--save-every-sec", type=float, default=1800.0)
    parser.add_argument("--max-wall-sec", type=float, default=39600.0, help="Safe 11h wall cap inside Colab 12h limit")
    parser.add_argument("--attn-mode", type=str, default="auto", choices=("auto", "splash", "cudnn_dpa", "qchunk", "xla_dpa", "eager"))
    parser.add_argument("--remat-policy", type=str, default="auto", choices=("auto", "none", "dots_saveable", "full"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    import jax
    import jax.numpy as jnp

    t_global = time.perf_counter()
    backend = jax.default_backend()
    is_accel = backend in ("tpu", "gpu")
    if not args.allow_cpu and not is_accel:
        print(f"ERROR: Expected GPU or TPU backend, got {backend!r}", file=sys.stderr)
        return 1

    dev_kind, peak_tflops = detect_peak_bf16_tflops(jax)
    print(f"[hw] backend={backend}, device_kind={dev_kind}, count={jax.device_count()}, peak_bf16_tflops={peak_tflops}", flush=True)

    probe_info: dict[str, Any] = {"backend": backend}
    attn_mode = args.attn_mode
    if attn_mode == "auto":
        if backend == "tpu":
            ok, msg = _probe_splash(jax, jnp)
            probe_info = {"probe": "splash", "ok": ok, "message": msg}
            attn_mode = "splash" if ok else "qchunk"
        elif backend == "gpu":
            ok, msg = _probe_cudnn_dpa(jax, jnp)
            probe_info = {"probe": "cudnn_dpa", "ok": ok, "message": msg}
            attn_mode = "cudnn_dpa" if ok else "qchunk"
        else:
            attn_mode = "qchunk"
    print(f"[attn] resolved_attn_mode={attn_mode} ({probe_info})", flush=True)

    if is_accel:
        vocab_size, d_model, n_layers, n_heads, n_kv_heads, d_head, d_ff = 65536, 768, 16, 6, 2, 128, 2048
        seq_len, mb, ga, seq_chunk = args.seq_len, args.microbatch, args.grad_accum, max(128, min(args.seq_len, int(args.ce_chunk)))
        compute_dtype = jnp.bfloat16
    else:
        vocab_size, d_model, n_layers, n_heads, n_kv_heads, d_head, d_ff = 256, 64, 4, 4, 2, 16, 128
        seq_len, mb, ga, seq_chunk = 32, 4, 2, 16
        compute_dtype = jnp.float32

    slice_names = parse_slice_spec(args.slices)
    work_root = Path(args.local_work_dir)
    work_root.mkdir(parents=True, exist_ok=True)
    ckpt_dir = work_root / "ckpt"
    hf_out_dir = work_root / "touman_mini_hf"

    hf_token = get_hf_token()
    tmp_ctx = None
    tok_dir: Path | None = Path(args.tokenizer_dir) if args.tokenizer_dir and (Path(args.tokenizer_dir) / "tokenizer.json").is_file() else None
    remote_resumed_dir: Path | None = None

    if args.data_root:
        data_root = Path(args.data_root)
    elif is_accel:
        if not hf_token:
            raise RuntimeError("HF_TOKEN missing (set Colab Secret HF_TOKEN or pass --data-root).")
        data_root, dl_tok, remote_resumed_dir = download_from_hf_bucket(
            args.bucket_id, hf_token, slice_names, work_root, remote_ckpt_prefix=f"{args.remote_prefix}/ckpt"
        )
        if tok_dir is None:
            tok_dir = dl_tok
    else:
        data_root = work_root / "empty_data"

    shards = discover_multi_slice_shards(
        data_root,
        allowed_slices=slice_names if is_accel else None,
        interleave_slices=bool(args.interleave_slices),
    )
    if not shards["train"]:
        if is_accel:
            raise FileNotFoundError(f"No train .bin shards found under {data_root} for {slice_names}")
        tmp_ctx = tempfile.TemporaryDirectory(prefix="touman_colab_mini_syn_")
        data_root = _create_synthetic_multi_slice(Path(tmp_ctx.name), vocab_size=vocab_size)
        shards = discover_multi_slice_shards(data_root)

    tok_sha = hashlib.sha256((tok_dir / "tokenizer.json").read_bytes()).hexdigest() if tok_dir is not None else ""
    if is_accel and tok_dir is not None and tok_sha != EXPECTED_TOKENIZER_SHA256:
        raise RuntimeError(f"Tokenizer SHA256 mismatch: {tok_sha} != {EXPECTED_TOKENIZER_SHA256}")

    pos_per_step = mb * ga * seq_len
    total_steps = args.steps if args.steps > 0 else max(1, int(round(args.target_tokens / float(pos_per_step))))
    warmup_steps = int(args.warmup_steps) if args.warmup_steps > 0 else max(1, min(500, int(0.05 * total_steps)))
    decay_steps = int(args.decay_steps) if args.decay_steps > 0 else max(1, int(0.20 * total_steps))
    if warmup_steps + decay_steps > total_steps:
        decay_steps = max(1, total_steps - warmup_steps)
    stable_steps = max(0, total_steps - warmup_steps - decay_steps)
    print(f"[plan] steps={total_steps} ({total_steps * pos_per_step / 1e9:.2f}B pos) | warmup={warmup_steps} stable={stable_steps} decay={decay_steps}", flush=True)

    q_dim, kv_dim = n_heads * d_head, n_kv_heads * d_head
    n_groups = n_heads // n_kv_heads
    scale = 1.0 / math.sqrt(d_head)
    res_std = 0.02 / math.sqrt(2.0 * n_layers)

    ks = jax.random.split(jax.random.key(args.seed), 8)
    params = {
        "embed_tokens": jax.random.normal(ks[0], (vocab_size, d_model), jnp.float32) * 0.02,
        "norm": jnp.ones((d_model,), jnp.float32),
        "layers": {
            "ln1": jnp.ones((n_layers, d_model), jnp.float32),
            "ln2": jnp.ones((n_layers, d_model), jnp.float32),
            "q_norm": jnp.ones((n_layers, d_head), jnp.float32),
            "k_norm": jnp.ones((n_layers, d_head), jnp.float32),
            "q_proj": jax.random.normal(ks[1], (n_layers, d_model, q_dim), jnp.float32) * 0.02,
            "k_proj": jax.random.normal(ks[2], (n_layers, d_model, kv_dim), jnp.float32) * 0.02,
            "v_proj": jax.random.normal(ks[3], (n_layers, d_model, kv_dim), jnp.float32) * 0.02,
            "o_proj": jax.random.normal(ks[4], (n_layers, q_dim, d_model), jnp.float32) * res_std,
            "gate_proj": jax.random.normal(ks[5], (n_layers, d_model, d_ff), jnp.float32) * 0.02,
            "up_proj": jax.random.normal(ks[6], (n_layers, d_model, d_ff), jnp.float32) * 0.02,
            "down_proj": jax.random.normal(ks[7], (n_layers, d_ff, d_model), jnp.float32) * res_std,
        },
    }
    opt_state = {
        "step": jnp.asarray(0, jnp.int32),
        "muon_m": {mk: jnp.zeros_like(params["layers"][mk], dtype=compute_dtype) for mk in MUON_KEYS},
        "adam_m": {
            "embed_tokens": jnp.zeros_like(params["embed_tokens"], jnp.float32),
            "norm": jnp.zeros_like(params["norm"], jnp.float32),
            **{nk: jnp.zeros_like(params["layers"][nk], jnp.float32) for nk in NORM_KEYS},
        },
        "adam_v": {
            "embed_tokens": jnp.zeros_like(params["embed_tokens"], jnp.float32),
            "norm": jnp.zeros_like(params["norm"], jnp.float32),
            **{nk: jnp.zeros_like(params["layers"][nk], jnp.float32) for nk in NORM_KEYS},
        },
    }
    p_struct, o_struct = _tree_structure(params), _tree_structure(opt_state)

    train_loader: MultiShardLoader | WeightedMultiSliceLoader
    if args.slice_weights:
        by_slice_train: dict[str, list[Path]] = {}
        for p in shards["train"]:
            by_slice_train.setdefault(p.parent.parent.name, []).append(p)
        active_order = [sn for sn in slice_names if sn in by_slice_train] if is_accel else sorted(by_slice_train)
        w_norm = parse_slice_weights(args.slice_weights, len(active_order))
        train_loader = WeightedMultiSliceLoader(
            by_slice_train,
            active_order,
            w_norm,
            batch_size=mb,
            seq_len=seq_len,
            grad_accum=ga,
        )
        print(f"[mix] Per-microbatch weighted loader: {list(zip(active_order, [round(w, 4) for w in w_norm]))}", flush=True)
    else:
        train_loader = MultiShardLoader(shards["train"], batch_size=mb, seq_len=seq_len, grad_accum=ga)
    start_step = 0
    resumed_from = ""
    resume_cand = Path(args.resume_ckpt) if args.resume_ckpt else (remote_resumed_dir or ckpt_dir)
    if (resume_cand / "state.json").is_file():
        params, opt_state, cur_loaded, start_step = load_ckpt(resume_cand, p_struct, o_struct)
        train_loader.set_cursor(cur_loaded)
        resumed_from = str(resume_cand)
        print(f"[resume] Resumed step {start_step} from {resume_cand}", flush=True)
    elif args.init_weights_from and (Path(args.init_weights_from) / "state.json").is_file():
        init_p = Path(args.init_weights_from)
        params, orig_step = load_weights_only(init_p, p_struct)
        resumed_from = f"weights_only:{init_p}@step{orig_step}"
        print(f"[warm-start] Loaded FP32 weights from {init_p} (orig step {orig_step}); starting fresh schedule at step 0", flush=True)

    inv_freq = 1.0 / (50000.0 ** (jnp.arange(0, d_head, 2, dtype=jnp.float32) / float(d_head)))
    causal = jnp.arange(seq_len, dtype=jnp.int32)[:, None] >= jnp.arange(seq_len, dtype=jnp.int32)[None, :]
    eye = jnp.eye(seq_len, dtype=jnp.bool_)[None, :, :]

    splash_kern = None
    if attn_mode == "splash":
        from jax.experimental.pallas.ops.tpu import splash_attention as sa

        bq = 512 if seq_len >= 512 else 128
        bkv_c = 256 if bq >= 256 else 128
        bs = sa.BlockSizes(block_q=bq, block_kv=bq, block_kv_compute=bkv_c, block_q_dkv=bq, block_kv_dkv=bq, block_kv_dkv_compute=bkv_c, block_q_dq=bq, block_kv_dq=bq)
        mask = sa.MultiHeadMask([sa.CausalMask((seq_len, seq_len)) for _ in range(n_heads)])
        splash_kern = sa.make_splash_mha_single_device(mask, block_sizes=bs, interpret=False)

    def rms(x: Any, w: Any) -> Any:
        xf = x.astype(jnp.float32)
        return w.astype(x.dtype) * (xf * jax.lax.rsqrt(jnp.mean(jnp.square(xf), axis=-1, keepdims=True) + 1e-6)).astype(x.dtype)

    def rot_half(x: Any) -> Any:
        h = x.shape[-1] // 2
        return jnp.concatenate((-x[..., h:], x[..., :h]), axis=-1)

    def forward_hidden(p_c: Any, mb_d: dict[str, Any], override_attn: str | None = None, remat_mode: str = "none") -> Any:
        active_attn = override_attn or attn_mode
        bsz = mb_d["input_ids"].shape[0]
        pos = mb_d["position_ids"].astype(jnp.float32)[..., None] * inv_freq
        emb = jnp.concatenate((pos, pos), axis=-1)
        cos = jnp.cos(emb).astype(compute_dtype)[:, :, None, :]
        sin = jnp.sin(emb).astype(compute_dtype)[:, :, None, :]
        doc_ids = mb_d["doc_ids"]

        mask_b, mask_dpa = None, None
        if active_attn in ("eager", "xla_dpa", "cudnn_dpa"):
            same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
            vq = doc_ids[:, :, None] >= 0
            vk = doc_ids[:, None, :] >= 0
            m = (causal[None, :, :] & same_doc & vq & vk) | (eye & (~vq))
            mask_b = m[:, None, None, :, :]
            mask_dpa = m[:, None, :, :]

        k_idx_full = jnp.arange(seq_len, dtype=jnp.int32)
        q_chunk_sz = 512 if (seq_len >= 512 and seq_len % 512 == 0) else seq_len
        n_q_chunks = seq_len // q_chunk_sz
        q_chunk_offs = jnp.arange(n_q_chunks, dtype=jnp.int32) * q_chunk_sz
        doc_q_chunks = jnp.swapaxes(doc_ids.reshape(bsz, n_q_chunks, q_chunk_sz), 0, 1)
        x = p_c["embed_tokens"][mb_d["input_ids"]].astype(compute_dtype)

        def layer_fn(h: Any, lyr: Any) -> tuple[Any, None]:
            res = h
            hn = rms(h, lyr["ln1"])
            q = rms(jnp.einsum("btd,do->bto", hn, lyr["q_proj"]).reshape(bsz, seq_len, n_heads, d_head), lyr["q_norm"])
            kk = rms(jnp.einsum("btd,do->bto", hn, lyr["k_proj"]).reshape(bsz, seq_len, n_kv_heads, d_head), lyr["k_norm"])
            vv = jnp.einsum("btd,do->bto", hn, lyr["v_proj"]).reshape(bsz, seq_len, n_kv_heads, d_head)
            q = q * cos + rot_half(q) * sin
            kk = kk * cos + rot_half(kk) * sin

            if active_attn == "splash" and splash_kern is not None:
                from jax.experimental.pallas.ops.tpu import splash_attention as sa

                ao_ht = jax.vmap(lambda qb, kb, vb, db: splash_kern(qb, kb, vb, segment_ids=sa.SegmentIds(q=db, kv=db)))(
                    (jnp.swapaxes(q, 1, 2) * scale).astype(compute_dtype), jnp.swapaxes(kk, 1, 2), jnp.swapaxes(vv, 1, 2), doc_ids
                )
                ao = jnp.swapaxes(ao_ht, 1, 2).reshape(bsz, seq_len, q_dim)
            elif active_attn == "cudnn_dpa":
                ao = jax.nn.dot_product_attention(q, kk, vv, mask=mask_dpa, scale=scale, implementation="cudnn").reshape(bsz, seq_len, q_dim)
            elif active_attn == "xla_dpa":
                ao = jax.nn.dot_product_attention(q, kk, vv, mask=mask_dpa, scale=scale, implementation="xla").reshape(bsz, seq_len, q_dim)
            elif active_attn == "qchunk":
                q_c_all = jnp.swapaxes(q.reshape(bsz, n_q_chunks, q_chunk_sz, n_kv_heads, n_groups, d_head), 0, 1)

                @jax.checkpoint
                def _qc(_c: None, xs: Any) -> tuple[None, Any]:
                    qc, qoff, qdoc = xs
                    qi = qoff + jnp.arange(q_chunk_sz, dtype=jnp.int32)
                    cm = qi[:, None] >= k_idx_full[None, :]
                    sd = qdoc[:, :, None] == doc_ids[:, None, :]
                    vq = qdoc[:, :, None] >= 0
                    vk = doc_ids[:, None, :] >= 0
                    ey = (qi[:, None] == k_idx_full[None, :])[None, :, :]
                    mc = ((cm[None, :, :] & sd & vq & vk) | (ey & (~vq)))[:, None, None, :, :]
                    sc = jnp.einsum("bqkgd,bskd->bkgqs", qc, kk, preferred_element_type=jnp.float32) * scale
                    sc = jnp.where(mc, sc, -1e30)
                    pr = jax.nn.softmax(sc, axis=-1).astype(compute_dtype)
                    return None, jnp.einsum("bkgqs,bskd->bqkgd", pr, vv)

                _, ao_c = jax.lax.scan(_qc, None, (q_c_all, q_chunk_offs, doc_q_chunks))
                ao = jnp.swapaxes(ao_c, 0, 1).reshape(bsz, seq_len, q_dim)
            else:
                qg = q.reshape(bsz, seq_len, n_kv_heads, n_groups, d_head)
                sc = jnp.einsum("btkgd,bskd->bkgts", qg, kk, preferred_element_type=jnp.float32) * scale
                sc = jnp.where(mask_b, sc, -1e30)
                pr = jax.nn.softmax(sc, axis=-1).astype(compute_dtype)
                ao = jnp.einsum("bkgts,bskd->btkgd", pr, vv).reshape(bsz, seq_len, q_dim)

            h = res + jnp.einsum("btd,do->bto", ao, lyr["o_proj"])
            res = h
            hm = rms(h, lyr["ln2"])
            h = res + jnp.einsum("btf,fd->btd", jax.nn.silu(jnp.einsum("btd,df->btf", hm, lyr["gate_proj"])) * jnp.einsum("btd,df->btf", hm, lyr["up_proj"]), lyr["down_proj"])
            return h, None

        if remat_mode == "dots_saveable":
            layer_fn = jax.checkpoint(layer_fn, policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable)
        elif remat_mode == "full":
            layer_fn = jax.checkpoint(layer_fn)

        x, _ = jax.lax.scan(layer_fn, x, p_c["layers"])
        return rms(x, p_c["norm"])

    def _build_step(remat_mode: str) -> Any:
        def mb_loss_r(p_c: Any, mb_d: dict[str, Any]) -> tuple[Any, tuple[Any, Any]]:
            bsz = mb_d["input_ids"].shape[0]
            x = forward_hidden(p_c, mb_d, remat_mode=remat_mode)
            lm_w = p_c["embed_tokens"]
            n_chunks = seq_len // seq_chunk
            h_c = jnp.swapaxes(x.reshape(bsz, n_chunks, seq_chunk, d_model), 0, 1)
            t_c = jnp.swapaxes(mb_d["target_ids"].reshape(bsz, n_chunks, seq_chunk), 0, 1)
            m_c = jnp.swapaxes(mb_d["loss_mask"].reshape(bsz, n_chunks, seq_chunk), 0, 1)

            @jax.checkpoint
            def ce_chunk(carry: tuple[Any, Any, Any], xs: tuple[Any, Any, Any]) -> tuple[tuple[Any, Any, Any], None]:
                cs, zs, vs = carry
                hc, tc, mc = xs
                logits = jnp.einsum("btd,vd->btv", hc, lm_w, preferred_element_type=jnp.float32)
                lse = jax.scipy.special.logsumexp(logits, axis=-1)
                tgt = jnp.take_along_axis(logits, tc[..., None], axis=-1)[..., 0]
                mf = mc.astype(jnp.float32)
                return (cs + jnp.sum((lse - tgt) * mf), zs + jnp.sum((lse * lse) * mf), vs + jnp.sum(mf)), None

            (ce_s, z_s, val_s), _ = jax.lax.scan(ce_chunk, (jnp.float32(0.0), jnp.float32(0.0), jnp.float32(0.0)), (h_c, t_c, m_c))
            return ce_s + 1e-4 * z_s, (ce_s, val_s)

        def step_fn(p: Any, os_: Any, step_batch: dict[str, Any]) -> tuple[Any, Any, dict[str, Any]]:
            p_c = jax.tree_util.tree_map(lambda a: a.astype(compute_dtype), p)
            g_zero = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), p)
            vg = jax.value_and_grad(mb_loss_r, has_aux=True)

            def acc_body(carry: Any, mb_d: dict[str, Any]) -> tuple[Any, None]:
                ga, tsum, cesum, vsum = carry
                (tot, (ce, val)), g_mb = vg(p_c, mb_d)
                ga = jax.tree_util.tree_map(lambda a, b: a + b.astype(jnp.float32), ga, g_mb)
                return (ga, tsum + tot, cesum + ce, vsum + val), None

            (g_sum, _, ce_sum, val_sum), _ = jax.lax.scan(
                acc_body, (g_zero, jnp.float32(0.0), jnp.float32(0.0), jnp.float32(0.0)), step_batch
            )
            inv_v = 1.0 / jnp.maximum(val_sum, 1.0)
            grads = jax.tree_util.tree_map(lambda g: g * inv_v, g_sum)
            gnorm = jnp.sqrt(sum(jnp.sum(jnp.square(g.astype(jnp.float32))) for g in jax.tree_util.tree_leaves(grads)))
            gclip = jnp.minimum(1.0, 1.0 / (gnorm + 1e-6))
            grads = jax.tree_util.tree_map(lambda g: g * gclip, grads)

            lr = wsd_lr(jnp, os_["step"], args.peak_lr, warmup_steps, stable_steps, decay_steps)
            nxt = os_["step"] + jnp.asarray(1, jnp.int32)
            bc1 = 1.0 - jnp.power(0.9, nxt.astype(jnp.float32))
            bc2 = 1.0 - jnp.power(0.95, nxt.astype(jnp.float32))

            def adam_upd(w: Any, g: Any, m: Any, v: Any, wd: float) -> tuple[Any, Any, Any]:
                nm = 0.9 * m + 0.1 * g
                nv = 0.95 * v + 0.05 * (g * g)
                upd = (nm / bc1) / (jnp.sqrt(nv / bc2) + 1e-8)
                return (w * (1.0 - lr * wd) - lr * upd).astype(jnp.float32), nm.astype(jnp.float32), nv.astype(jnp.float32)

            new_layers: dict[str, Any] = {}
            new_muon_m: dict[str, Any] = {}
            new_am: dict[str, Any] = {}
            new_av: dict[str, Any] = {}
            new_emb, new_am["embed_tokens"], new_av["embed_tokens"] = adam_upd(p["embed_tokens"], grads["embed_tokens"], os_["adam_m"]["embed_tokens"], os_["adam_v"]["embed_tokens"], 0.1)
            new_norm, new_am["norm"], new_av["norm"] = adam_upd(p["norm"], grads["norm"], os_["adam_m"]["norm"], os_["adam_v"]["norm"], 0.0)
            for nk in NORM_KEYS:
                new_layers[nk], new_am[nk], new_av[nk] = adam_upd(p["layers"][nk], grads["layers"][nk], os_["adam_m"][nk], os_["adam_v"][nk], 0.0)
            for mk in MUON_KEYS:
                g_l = grads["layers"][mk].astype(compute_dtype)
                m_new = (0.95 * os_["muon_m"][mk].astype(jnp.float32) + g_l.astype(jnp.float32)).astype(compute_dtype)
                buf = g_l.astype(jnp.float32) + 0.95 * m_new.astype(jnp.float32)
                upd = jax.vmap(lambda x: _ns_2d(jnp, x, compute_dtype))(buf).astype(jnp.float32)
                new_layers[mk] = (p["layers"][mk] * (1.0 - lr * 0.1) - lr * upd).astype(jnp.float32)
                new_muon_m[mk] = m_new

            return (
                {"embed_tokens": new_emb, "norm": new_norm, "layers": new_layers},
                {"step": nxt, "muon_m": new_muon_m, "adam_m": new_am, "adam_v": new_av},
                {"ce_loss": ce_sum * inv_v, "grad_norm": gnorm, "lr": lr, "valid_tokens": val_sum},
            )

        return jax.jit(step_fn, donate_argnums=(0, 1))

    # OOM-safe compile selection (defaults to `none` on A100 40GB / v6e-1 32GB, falls back if tight)
    remat_cands = [args.remat_policy] if args.remat_policy != "auto" else (["none", "dots_saveable", "full"] if is_accel else ["none"])
    resolved_remat = remat_cands[-1]
    jitted_step = None
    dummy_sb = {
        "input_ids": jax.ShapeDtypeStruct((ga, mb, seq_len), jnp.int32),
        "target_ids": jax.ShapeDtypeStruct((ga, mb, seq_len), jnp.int32),
        "position_ids": jax.ShapeDtypeStruct((ga, mb, seq_len), jnp.int32),
        "doc_ids": jax.ShapeDtypeStruct((ga, mb, seq_len), jnp.int32),
        "loss_mask": jax.ShapeDtypeStruct((ga, mb, seq_len), jnp.float32),
    }
    mem_cap_gib = (
        14.5 if ("V5E" in dev_kind or "T4" in dev_kind)
        else (15.0 if "L4" in dev_kind
        else (68.0 if ("PRO 6000" in dev_kind or "RTX PRO" in dev_kind or "80GB" in dev_kind)
        else 33.5))
    )
    effective_hbm_gib: float | None = None
    for cand in remat_cands:
        try:
            fn = _build_step(cand)
            compiled = fn.lower(params, opt_state, dummy_sb).compile()
            ma = compiled.memory_analysis()
            eff_gib = 0.0
            if ma is not None:
                eff_bytes = (
                    int(getattr(ma, "argument_size_in_bytes", 0))
                    + int(getattr(ma, "output_size_in_bytes", 0))
                    - int(getattr(ma, "alias_size_in_bytes", 0))
                    + int(getattr(ma, "temp_size_in_bytes", 0))
                    + int(getattr(ma, "generated_code_size_in_bytes", 0))
                )
                eff_gib = eff_bytes / (1024.0 ** 3)
                print(f"[compile] remat={cand}: effective_peak_mem={eff_gib:.2f} GiB (cap={mem_cap_gib:.1f})", flush=True)
            if (not is_accel) or eff_gib <= mem_cap_gib or cand == remat_cands[-1]:
                resolved_remat = cand
                effective_hbm_gib = round(eff_gib, 3) if ma is not None else None
                jitted_step = compiled
                break
        except Exception as exc:
            print(f"[compile] remat={cand} failed ({type(exc).__name__}: {exc}); trying safer policy...", flush=True)
            if cand == remat_cands[-1]:
                raise
    assert jitted_step is not None

    @jax.jit
    def eval_mb_fn(p: Any, mb_d: dict[str, Any]) -> tuple[Any, Any]:
        p_c = jax.tree_util.tree_map(lambda a: a.astype(compute_dtype), p)
        x = forward_hidden(p_c, mb_d, remat_mode="none")
        lm_w = p_c["embed_tokens"]
        bsz = mb_d["input_ids"].shape[0]
        n_chunks = seq_len // seq_chunk
        h_c = jnp.swapaxes(x.reshape(bsz, n_chunks, seq_chunk, d_model), 0, 1)
        t_c = jnp.swapaxes(mb_d["target_ids"].reshape(bsz, n_chunks, seq_chunk), 0, 1)
        m_c = jnp.swapaxes(mb_d["loss_mask"].reshape(bsz, n_chunks, seq_chunk), 0, 1)

        def ce_chunk(carry: tuple[Any, Any], xs: tuple[Any, Any, Any]) -> tuple[tuple[Any, Any], None]:
            cs, vs = carry
            hc, tc, mc = xs
            logits = jnp.einsum("btd,vd->btv", hc, lm_w, preferred_element_type=jnp.float32)
            lse = jax.scipy.special.logsumexp(logits, axis=-1)
            tgt = jnp.take_along_axis(logits, tc[..., None], axis=-1)[..., 0]
            mf = mc.astype(jnp.float32)
            return (cs + jnp.sum((lse - tgt) * mf), vs + jnp.sum(mf)), None

        (ce_s, val_s), _ = jax.lax.scan(ce_chunk, (jnp.float32(0.0), jnp.float32(0.0)), (h_c, t_c, m_c))
        return ce_s, val_s

    def run_val_eval(p: Any) -> dict[str, Any]:
        res: dict[str, Any] = {}
        for split in ("val_tr", "val_en_stem", "val_code"):
            if not shards[split]:
                continue
            vl = MultiShardLoader(shards[split], batch_size=mb, seq_len=seq_len, grad_accum=1)
            tot_ce, tot_val = 0.0, 0.0
            for _ in range(args.eval_batches):
                sb = vl.next_step_batch()
                ce_s, val_s = eval_mb_fn(p, {k: jnp.asarray(v[0]) for k, v in sb.items()})
                tot_ce += float(jax.device_get(ce_s))
                tot_val += float(jax.device_get(val_s))
            vl.close()
            mc = tot_ce / max(1.0, tot_val)
            res[split] = {"ce_loss": round(mc, 5), "ppl": round(math.exp(min(20.0, mc)), 3), "valid_tokens": int(tot_val)}
        return res

    train_history: list[dict[str, Any]] = []
    eval_history: list[dict[str, Any]] = []
    step_times: list[float] = []
    last_save_t = time.perf_counter()
    p_cur, os_cur = params, opt_state
    final_step = start_step
    stopped_by_wall = False

    def _sync_remote(p_state: Any, o_state: Any, step_num: int, export_hf: bool = False) -> dict[str, Any]:
        ck = save_ckpt(ckpt_dir, p_state, o_state, train_loader.get_cursor(), step_num)
        info: dict[str, Any] = {"ckpt_local": ck, "hf_upload": {"skipped": True}}
        if export_hf:
            info["hf_export"] = export_qwen3_mini_hf(
                p_state,
                hf_out_dir,
                vocab_size=vocab_size,
                d_model=d_model,
                n_layers=n_layers,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                d_head=d_head,
                d_ff=d_ff,
                max_seq_len=seq_len,
                dtype="bfloat16" if is_accel else "float32",
                tokenizer_dir=tok_dir,
            )
            if args.drive_backup_dir:
                dst = Path(args.drive_backup_dir)
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(hf_out_dir, dst)
        if is_accel and hf_token and args.bucket_id:
            try:
                up = {"ckpt": upload_dir_to_hf_bucket(args.bucket_id, hf_token, ckpt_dir, f"{args.remote_prefix}/ckpt")}
                if export_hf:
                    up["hf"] = upload_dir_to_hf_bucket(args.bucket_id, hf_token, hf_out_dir, f"{args.remote_prefix}/hf")
                info["hf_upload"] = {"skipped": False, "bucket": args.bucket_id, **up}
                print(f"[hf-sync] Uploaded step {step_num} to {args.bucket_id}/{args.remote_prefix}/ ({up})", flush=True)
            except Exception as exc:
                info["hf_upload"] = {"skipped": False, "error": f"{type(exc).__name__}: {exc}"}
        return info

    try:
        if start_step == 0:
            eval_history.append({"step": 0, "val": run_val_eval(p_cur)})
            print(f"[colab-mini] step 0 val: {eval_history[-1]['val']}", flush=True)

        for st in range(start_step + 1, total_steps + 1):
            if (time.perf_counter() - t_global) >= args.max_wall_sec:
                stopped_by_wall = True
                print(f"[colab-mini] Reached max_wall_sec={args.max_wall_sec}s at step {final_step}", flush=True)
                break

            sb_np = train_loader.next_step_batch()
            t0 = time.perf_counter()
            p_cur, os_cur, m = jitted_step(p_cur, os_cur, {k: jnp.asarray(v) for k, v in sb_np.items()})
            jax.block_until_ready(m["ce_loss"])
            dt = time.perf_counter() - t0
            final_step = st
            if st > start_step + 1:
                step_times.append(dt)

            if st == start_step + 1 or st % 25 == 0 or st == total_steps:
                lv = float(jax.device_get(m["ce_loss"]))
                gn = float(jax.device_get(m["grad_norm"]))
                lr_v = float(jax.device_get(m["lr"]))
                train_history.append({"step": st, "ce_loss": round(lv, 5), "grad_norm": round(gn, 4), "lr": round(lr_v, 6), "sec": round(dt, 3)})
                print(f"[colab-mini] step {st}/{total_steps} | loss={lv:.4f} | gnorm={gn:.3f} | lr={lr_v:.2e} | {dt:.2f}s", flush=True)

            if st % args.eval_every == 0 or st == total_steps:
                eval_history.append({"step": st, "val": run_val_eval(p_cur)})
                print(f"[colab-mini] step {st} val: {eval_history[-1]['val']}", flush=True)

            if (time.perf_counter() - last_save_t) >= args.save_every_sec:
                _sync_remote(p_cur, os_cur, st, export_hf=False)
                last_save_t = time.perf_counter()

        final_sync = _sync_remote(p_cur, os_cur, final_step, export_hf=True)

        gen_samples: dict[str, str] = {}
        if tok_dir is not None and is_accel:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
            tok_vsize = int(tok.get_vocab_size()) if hasattr(tok, "get_vocab_size") else int(len(tok.get_vocab()))
            if tok_vsize == vocab_size:
                p_c_rep = jax.tree_util.tree_map(lambda a: a.astype(compute_dtype), p_cur)

                @jax.jit
                def next_tok_fn(p_r: Any, ids_1t: Any, pos_1t: Any, doc_1t: Any) -> Any:
                    h = forward_hidden(p_r, {"input_ids": ids_1t, "position_ids": pos_1t, "doc_ids": doc_1t}, override_attn="qchunk")
                    return jnp.einsum("btd,vd->btv", h, p_r["embed_tokens"], preferred_element_type=jnp.float32)

                for prompt in ("Türkiye'nin başkenti", "İstanbul Boğazı,", "Yapay zekâ modelleri", "def fibonacci(n):"):
                    cur = list(tok.encode(prompt, add_special_tokens=False).ids[: seq_len - 48])
                    for _ in range(32):
                        buf = np.full((1, seq_len), 3, dtype=np.int32)
                        buf[0, : len(cur)] = cur
                        pos = np.arange(seq_len, dtype=np.int32)[None, :]
                        doc = np.full((1, seq_len), -1, dtype=np.int32)
                        doc[0, : len(cur)] = 0
                        logits = np.asarray(jax.device_get(next_tok_fn(p_c_rep, jnp.asarray(buf), jnp.asarray(pos), jnp.asarray(doc))))
                        nxt_id = int(np.argmax(logits[0, len(cur) - 1]))
                        cur.append(nxt_id)
                        if nxt_id in (0, 2, 6):
                            break
                    gen_samples[prompt] = tok.decode(cur, skip_special_tokens=False)

        p50_s = float(np.median(step_times)) if step_times else 0.0
        pos_per_s = (pos_per_step / p50_s) if p50_s > 0 else 0.0
        n_matmul = vocab_size * d_model + n_layers * (2 * d_model * q_dim + 2 * d_model * kv_dim + 3 * d_model * d_ff)
        flops_per_pos = 6.0 * float(n_matmul) + 12.0 * float(n_layers * d_model * seq_len)
        mfu_pct = ((pos_per_s * flops_per_pos / 1e12) / peak_tflops) * 100.0 if peak_tflops > 0 else 0.0

        report = {
            "status": "ok",
            "model": "touman-mini-151m",
            "backend": backend,
            "device_kind": dev_kind,
            "peak_bf16_tflops": peak_tflops,
            "resolved_attn_mode": attn_mode,
            "attn_probe": probe_info,
            "resolved_remat_policy": resolved_remat,
            "effective_mem_gib": effective_hbm_gib,
            "slices": slice_names,
            "slice_mix_actual": train_loader.get_mix_stats() if isinstance(train_loader, WeightedMultiSliceLoader) else {},
            "train_shards_found": len(shards["train"]),
            "resumed_from": resumed_from,
            "start_step": start_step,
            "final_step": final_step,
            "target_steps": total_steps,
            "stopped_by_wall_limit": stopped_by_wall,
            "tokens_seen_positions": final_step * pos_per_step,
            "step_p50_sec": round(p50_s, 4),
            "positions_per_sec": round(pos_per_s, 1),
            "mfu_pct": round(mfu_pct, 2),
            "total_wall_sec": round(time.perf_counter() - t_global, 2),
            "final_sync": final_sync,
            "train_history": train_history[-50:],
            "eval_history": eval_history,
            "turkish_greedy_samples": gen_samples,
        }
        rep_path = work_root / "touman_mini_report.json"
        rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if is_accel and hf_token and args.bucket_id:
            try:
                from huggingface_hub import HfApi

                HfApi(token=hf_token).batch_bucket_files(
                    bucket_id=args.bucket_id,
                    add=[(str(rep_path), f"{args.remote_prefix}/touman_mini_report.json")],
                )
            except Exception:
                pass
        print("\n=== COLAB TOUMAN-MINI REPORT JSON ===", flush=True)
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    finally:
        train_loader.close()
        gc.collect()
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
