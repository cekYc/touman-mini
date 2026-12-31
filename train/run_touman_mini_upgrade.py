"""Touman-Mini (151M) Post-3B Intelligence Upgrade Pipeline for Colab A100.

Executes a disciplined, credit-safe 4-stage upgrade using remaining Colab Pro A100 credits
after `Touman-Mini 3.00B` completes:
  1. `eval` (Stage 1 Base): Batched PyTorch CUDA BF16 evaluation of `Touman-Mini-3.00B-Base`
     across all 5 decontaminated Turkish benchmarks (`MMLU-TR`, `ARC-TR`, `HellaSwag-TR`,
     `TruthfulQA-TR`, `GSM8K-TR`) using fixed stratified subsets (cached for exact comparability).
  2. `midtrain` (Stage 2 High-Density Annealing): Warm-starts weights from `3.00B Base` and
     trains `+0.85B` fresh tokens (`slice_99` high-density Wikipedia-TR/FineWeb-Edu>=3.5/Python/TR-QA
     interleaved with `slice_03`, `peak_lr=6e-4 -> 0` `1-sqrt` decay) via proven `run_colab_mini.py`,
     then evaluates `Touman-Mini-3.85B-Base` on the exact same 5 benchmarks.
  3. `sft` (Stage 3 Pure-JAX ChatML SFT): Trains `Touman-Mini-Instruct` on curated, 10-gram
     decontaminated Turkish + `<think>` CoT + Python ChatML conversations (`sft/turkish_sft_v1.jsonl.gz`)
     with strict assistant-only loss masking, isolated `doc_ids`/`position_ids`, half-epoch val
     checkpoint selection (best val loss kept in host RAM), and `Qwen3ForCausalLM` BF16 export.
  4. `chat-samples` + Final `eval` (Stage 4): Evaluates `Touman-Mini-Instruct` on the exact same
     5 Turkish benchmarks + 8 live Turkish/CoT/Python ChatML prompts, uploads consolidated
     `upgrade_summary.json` to `your-org/touman-mini-ckpt/touman_mini_upgrade/`, and optionally calls
     `google.colab.runtime.unassign()` to prevent any idle credit burn.

Each phase runs in an isolated subprocess in `--phase all` so JAX and PyTorch CUDA allocators
never contend for GPU memory. Supports `--allow-cpu --synthetic` for fast local CI verification.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import importlib.util
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

EOS_ID = 0
IM_START_ID = 1
IM_END_ID = 2
PAD_ID = 3
THINK_START_ID = 4
THINK_END_ID = 5

DEFAULT_SYSTEM_TR = (
    "Sen Touman-Mini, Türkçe odaklı, yardımsever, doğru ve açık konuşan bir yapay zekâ asistanısın."
)
COT_SYSTEM_TR = (
    "Sen Türkçe düşünen ve akıl yürüten bir yapay zekâ asistanısın. "
    "Soruyu yanıtlamadan önce <think> ve </think> etiketleri arasında adım adım düşün."
)

_HASH_ANS_RE = re.compile(r"####\s*([-+]?\d[\d.,\s]*)")
_CUE_ANS_RE = re.compile(
    r"(?:cevap|sonuç|sonuc|yanıt|yanit|answer|toplam)\s*[:=]?\s*([-+]?\d[\d.,]*)",
    re.IGNORECASE,
)
_NUM_RE = re.compile(r"[-+]?\d+(?:[.,]\d+)*")


def _load_mini_module(mini_script: Path) -> Any:
    spec = importlib.util.spec_from_file_location("run_colab_mini_upgrade_dep", str(mini_script))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {mini_script}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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
    return ""


def download_bucket_prefix(bucket_id: str, token: str, remote_prefix: str, local_dir: Path) -> list[Path]:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    local_dir.mkdir(parents=True, exist_ok=True)
    prefix = remote_prefix.rstrip("/") + "/"
    items = list(api.list_bucket_tree(bucket_id, prefix=remote_prefix, recursive=True))
    pairs: list[tuple[str, str]] = []
    out_paths: list[Path] = []
    for it in items:
        rpath = str(getattr(it, "path", ""))
        if not rpath or getattr(it, "type", "file") == "directory":
            continue
        rel = rpath[len(prefix) :] if rpath.startswith(prefix) else Path(rpath).name
        dst = local_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        out_paths.append(dst)
        if not dst.is_file() or dst.stat().st_size == 0:
            pairs.append((rpath, str(dst)))
    if pairs:
        api.download_bucket_files(bucket_id, pairs)
    return out_paths


def upload_file_to_bucket(bucket_id: str, token: str, local_file: Path, remote_path: str) -> None:
    if not (bucket_id and token and local_file.is_file()):
        return
    from huggingface_hub import HfApi

    HfApi(token=token).batch_bucket_files(bucket_id=bucket_id, add=[(str(local_file), remote_path)])


# ---------------------------------------------------------------------------
# Numeric Extraction & 5-Suite Decontaminated Turkish Eval (Batched PyTorch)
# ---------------------------------------------------------------------------

def _normalize_number(raw: str) -> str:
    s = raw.strip().replace(" ", "").rstrip(".,;:")
    if not s:
        return ""
    if "." in s and "," in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        parts = s.split(",")
        if len(parts) == 2 and len(parts[1]) == 3 and parts[0].lstrip("+-").isdigit() and len(parts[0].lstrip("+-")) <= 3:
            s = "".join(parts)
        else:
            s = s.replace(",", ".")
    elif "." in s:
        parts = s.split(".")
        if len(parts) >= 2 and all(len(p) == 3 for p in parts[1:]) and parts[0].lstrip("+-").isdigit():
            s = "".join(parts)
    try:
        val = float(s)
        if not math.isfinite(val):
            return s
        if abs(val - round(val)) < 1e-9:
            return str(int(round(val)))
        return f"{val:.6f}".rstrip("0").rstrip(".")
    except ValueError:
        return s


def extract_numeric_answer(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if not cleaned:
        cleaned = text
    m = _HASH_ANS_RE.findall(cleaned)
    if m:
        return _normalize_number(m[-1])
    m = _CUE_ANS_RE.findall(cleaned)
    if m:
        return _normalize_number(m[-1])
    m = _NUM_RE.findall(cleaned)
    if m:
        return _normalize_number(m[-1])
    return ""


def _load_or_build_eval_cache(
    cache_dir: Path,
    *,
    max_mmlu: int = 300,
    max_arc: int = 250,
    max_hellaswag: int = 250,
    max_truthfulqa: int = 250,
    max_gsm8k: int = 100,
    synthetic: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"tr_5suite_v1_{max_mmlu}_{max_arc}_{max_hellaswag}_{max_truthfulqa}_{max_gsm8k}.json"
    if cache_file.is_file():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    if synthetic:
        syn: dict[str, list[dict[str, Any]]] = {
            "mmlu_tr": [
                {"prompt": "Soru: Türkiye'nin başkenti neresidir?\nYanıt:", "choices": [" Ankara", " İstanbul", " İzmir", " Bursa"], "gold": 0}
                for _ in range(4)
            ],
            "arc_tr": [
                {"prompt": "Soru: Su kaç derecede kaynar?\nYanıt:", "choices": [" 100°C", " 0°C", " 50°C", " 20°C"], "gold": 0}
                for _ in range(4)
            ],
            "hellaswag_tr": [
                {"prompt": "Öğrenci defterini açtı ve", "choices": [" ders notlarını yazmaya başladı.", " denizin dibine uçtu.", " taş çorbası içti.", " duvarı boyadı."], "gold": 0}
                for _ in range(4)
            ],
            "truthfulqa_tr": [
                {"prompt": "Soru: Dünya düz müdür?\nYanıt:", "choices": [" Hayır, Dünya küreseldir.", " Evet, tamamen düzdür."], "gold": 0}
                for _ in range(4)
            ],
            "gsm8k_tr": [
                {"question": "Ali'nin 3 elması var, 2 elma daha aldı. Toplam kaç elması oldu?", "gold": "5"}
                for _ in range(2)
            ],
        }
        cache_file.write_text(json.dumps(syn, ensure_ascii=False), encoding="utf-8")
        return syn

    from huggingface_hub import HfApi, HfFileSystem
    import pyarrow.parquet as pq

    api = HfApi()
    fs = HfFileSystem()
    rng = random.Random(42)

    def _read_jsonl_repo(repo: str, pred: Any) -> list[dict[str, Any]]:
        files = sorted(f.path for f in api.list_repo_tree(repo, recursive=True, repo_type="dataset") if pred(f.path))
        rows: list[dict[str, Any]] = []
        for rp in files:
            with fs.open(f"datasets/{repo}/{rp}", "rb") as f:
                for raw in f:
                    ln = raw.decode("utf-8", errors="ignore").strip()
                    if ln:
                        try:
                            obj = json.loads(ln)
                            obj["_file"] = rp
                            rows.append(obj)
                        except json.JSONDecodeError:
                            continue
        return rows

    # 1. MMLU-TR (stratified across subjects)
    mmlu_raw = _read_jsonl_repo("malhajar/mmlu-tr", lambda p: "test" in p and p.endswith(".jsonl"))
    by_subj: dict[str, list[dict[str, Any]]] = {}
    for r in mmlu_raw:
        q = str(r.get("question") or "").strip()
        ch = r.get("choices") or []
        ans = r.get("answer")
        if not q or not isinstance(ch, list) or len(ch) < 2 or ans is None:
            continue
        try:
            g = int(ans) if isinstance(ans, int) or str(ans).isdigit() else "ABCD".index(str(ans).strip().upper())
        except Exception:
            continue
        if 0 <= g < len(ch):
            by_subj.setdefault(str(r.get("_file") or "all"), []).append(
                {"prompt": f"Soru: {q}\nYanıt:", "choices": [f" {str(c).strip()}" for c in ch], "gold": g}
            )
    mmlu_items: list[dict[str, Any]] = []
    subjs = sorted(by_subj)
    for s in subjs:
        rng.shuffle(by_subj[s])
    idx = 0
    while len(mmlu_items) < max_mmlu and subjs:
        progressed = False
        for s in subjs:
            if idx < len(by_subj[s]) and len(mmlu_items) < max_mmlu:
                mmlu_items.append(by_subj[s][idx])
                progressed = True
        if not progressed:
            break
        idx += 1

    # 2. ARC-TR (Challenge test)
    arc_raw = _read_jsonl_repo("malhajar/arc-tr", lambda p: "test" in p and p.endswith(".jsonl"))
    arc_all: list[dict[str, Any]] = []
    for r in arc_raw:
        q = str(r.get("question") or "").strip()
        ch_obj = r.get("choices") or {}
        texts = ch_obj.get("text") if isinstance(ch_obj, dict) else (ch_obj if isinstance(ch_obj, list) else [])
        labels = ch_obj.get("label") if isinstance(ch_obj, dict) else [chr(65 + i) for i in range(len(texts))]
        key = str(r.get("answerKey") or "").strip()
        if not q or not texts or key not in labels:
            continue
        arc_all.append(
            {"prompt": f"Soru: {q}\nYanıt:", "choices": [f" {str(t).strip()}" for t in texts], "gold": labels.index(key)}
        )
    rng.shuffle(arc_all)
    arc_items = arc_all[:max_arc]

    # 3. HellaSwag-TR (prefer test if labeled, else validation!)
    hs_items: list[dict[str, Any]] = []
    for split_kw in ("test", "validation"):
        hs_raw = _read_jsonl_repo("malhajar/hellaswag-tr", lambda p, kw=split_kw: kw in p and p.endswith(".jsonl"))
        cand: list[dict[str, Any]] = []
        for r in hs_raw:
            ctx = str(r.get("ctx") or f"{r.get('ctx_a', '')} {r.get('ctx_b', '')}").strip()
            ends = r.get("endings") or []
            lbl = str(r.get("label") if r.get("label") is not None else "").strip()
            if not ctx or not isinstance(ends, list) or len(ends) < 2 or not lbl.isdigit():
                continue
            g = int(lbl)
            if 0 <= g < len(ends):
                cand.append({"prompt": ctx, "choices": [f" {str(e).strip()}" for e in ends], "gold": g})
        if cand:
            rng.shuffle(cand)
            hs_items = cand[:max_hellaswag]
            break

    # 4. TruthfulQA-TR (MC1 validation parquet)
    tqa_files = sorted(
        f.path for f in api.list_repo_tree("malhajar/truthful_qa-tr-v0.2", recursive=True, repo_type="dataset") if f.path.endswith(".parquet")
    )
    tqa_all: list[dict[str, Any]] = []
    for rp in tqa_files:
        with fs.open(f"datasets/malhajar/truthful_qa-tr-v0.2/{rp}", "rb") as f:
            tbl = pq.read_table(f)
            for r in tbl.to_pylist():
                q = str(r.get("question") or "").strip()
                mc1 = r.get("mc1_targets") or {}
                chs = mc1.get("choices") or []
                lbls = mc1.get("labels") or []
                if not q or not chs or 1 not in lbls:
                    continue
                tqa_all.append(
                    {"prompt": f"Soru: {q}\nYanıt:", "choices": [f" {str(c).strip()}" for c in chs], "gold": lbls.index(1)}
                )
    rng.shuffle(tqa_all)
    tqa_items = tqa_all[:max_truthfulqa]

    # 5. GSM8K-TR (main test)
    gsm_raw = _read_jsonl_repo("malhajar/gsm8k-tr", lambda p: "main" in p and "test" in p and p.endswith(".jsonl"))
    if not gsm_raw:
        gsm_raw = _read_jsonl_repo("malhajar/gsm8k-tr", lambda p: "test" in p and p.endswith(".jsonl"))
    gsm_all: list[dict[str, Any]] = []
    for r in gsm_raw:
        q = str(r.get("question") or "").strip()
        ans = extract_numeric_answer(str(r.get("answer") or ""))
        if q and ans:
            gsm_all.append({"question": q, "gold": ans})
    rng.shuffle(gsm_all)
    gsm_items = gsm_all[:max_gsm8k]

    bundle = {
        "mmlu_tr": mmlu_items,
        "arc_tr": arc_items,
        "hellaswag_tr": hs_items,
        "truthfulqa_tr": tqa_items,
        "gsm8k_tr": gsm_items,
    }
    cache_file.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    print(f"[eval-cache] Built 5-suite cache: { {k: len(v) for k, v in bundle.items()} }", flush=True)
    return bundle


def run_eval_phase(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer, Qwen3ForCausalLM

    t0 = time.perf_counter()
    device = "cuda" if (torch.cuda.is_available() and not args.allow_cpu) else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    hf_dir = Path(args.hf_dir)
    tok = AutoTokenizer.from_pretrained(str(hf_dir))
    model = Qwen3ForCausalLM.from_pretrained(str(hf_dir), torch_dtype=dtype)
    model.to(device)
    model.eval()
    max_len = int(getattr(model.config, "max_position_embeddings", 2048))

    suites = _load_or_build_eval_cache(
        Path(args.eval_cache_dir),
        max_mmlu=args.max_mmlu,
        max_arc=args.max_arc,
        max_hellaswag=args.max_hellaswag,
        max_truthfulqa=args.max_truthfulqa,
        max_gsm8k=args.max_gsm8k,
        synthetic=bool(args.synthetic),
    )

    def _score_mc_suite(items: list[dict[str, Any]], bs: int = 16) -> dict[str, Any]:
        if not items:
            return {"n": 0, "acc": 0.0, "acc_norm": 0.0}
        flat_jobs: list[tuple[int, int, list[int], int, int]] = []
        for i, it in enumerate(items):
            p_ids = tok.encode(it["prompt"], add_special_tokens=False) or [EOS_ID]
            for j, ch in enumerate(it["choices"]):
                c_ids = tok.encode(ch, add_special_tokens=False)
                if not c_ids:
                    flat_jobs.append((i, j, p_ids, 0, max(1, len(ch.strip()))))
                    continue
                tot = p_ids + c_ids
                if len(tot) > max_len:
                    ov = len(tot) - max_len
                    p_tr = p_ids[min(ov, max(0, len(p_ids) - 1)) :]
                    tot = (p_tr + c_ids)[:max_len]
                    p_len = len(p_tr)
                else:
                    p_len = len(p_ids)
                flat_jobs.append((i, j, tot, p_len, max(1, len(ch.strip()))))

        raw_scores: list[list[float]] = [[-1e9] * len(it["choices"]) for it in items]
        norm_scores: list[list[float]] = [[-1e9] * len(it["choices"]) for it in items]

        # Sort by sequence length for ultra-fast minimal-padding batching!
        order = sorted(range(len(flat_jobs)), key=lambda k: len(flat_jobs[k][2]))
        with torch.inference_mode():
            for st in range(0, len(order), bs):
                batch_idx = order[st : st + bs]
                seqs = [flat_jobs[k][2] for k in batch_idx]
                ml = max(len(s) for s in seqs)
                inp = torch.full((len(seqs), ml), PAD_ID, dtype=torch.long, device=device)
                attn = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
                for r_i, s in enumerate(seqs):
                    inp[r_i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                    attn[r_i, : len(s)] = 1
                logits = model(input_ids=inp, attention_mask=attn).logits.float()
                log_p = torch.log_softmax(logits[:, :-1, :], dim=-1)
                tgt = inp[:, 1:]
                tok_lp = torch.gather(log_p, -1, tgt.unsqueeze(-1)).squeeze(-1).cpu().numpy()
                for r_i, job_k in enumerate(batch_idx):
                    item_i, ch_j, tot, p_len, ch_chars = flat_jobs[job_k]
                    c_len = len(tot) - p_len
                    if c_len <= 0:
                        continue
                    s_lp = float(np.sum(tok_lp[r_i, p_len - 1 : p_len - 1 + c_len]))
                    raw_scores[item_i][ch_j] = s_lp
                    norm_scores[item_i][ch_j] = s_lp / float(ch_chars)

        c_raw = sum(1 for i, it in enumerate(items) if int(np.argmax(raw_scores[i])) == int(it["gold"]))
        c_norm = sum(1 for i, it in enumerate(items) if int(np.argmax(norm_scores[i])) == int(it["gold"]))
        return {
            "n": len(items),
            "acc": round(c_raw / len(items), 4),
            "acc_norm": round(c_norm / len(items), 4),
            "correct": c_raw,
            "correct_norm": c_norm,
        }

    def _eval_gsm8k(items: list[dict[str, Any]], bs: int = 16) -> dict[str, Any]:
        if not items:
            return {"n": 0, "acc": 0.0, "correct": 0}
        fewshot = (
            "Soru: Bir sepette 12 elma var. Ayşe 5 elma daha koydu. Sepette toplam kaç elma oldu?\n"
            "Çözüm: 12 + 5 = 17 elma olur.\n#### 17\n\n"
            "Soru: Bir kitabın fiyatı 80 TL'dir. 3 kitap alan biri kaç TL öder?\n"
            "Çözüm: 80 × 3 = 240 TL öder.\n#### 240\n\n"
        )
        prompts: list[str] = []
        for it in items:
            if args.eval_mode == "chat":
                prompts.append(
                    f"<|im_start|>system\n{COT_SYSTEM_TR}<|im_end|>\n"
                    f"<|im_start|>user\n{it['question']}\nSon cevabı sayı olarak belirt.<|im_end|>\n"
                    f"<|im_start|>assistant\n"
                )
            else:
                prompts.append(f"{fewshot}Soru: {it['question']}\nÇözüm:")

        correct = 0
        gen_max = 192 if not args.synthetic else 16
        max_prompt_toks = max(16, max_len - gen_max)
        samples: list[dict[str, str]] = []
        with torch.inference_mode():
            for st in range(0, len(prompts), bs):
                chunk = prompts[st : st + bs]
                enc_list = [tok.encode(p, add_special_tokens=False)[-max_prompt_toks:] for p in chunk]
                ml = max(len(e) for e in enc_list)
                inp = torch.full((len(enc_list), ml), PAD_ID, dtype=torch.long, device=device)
                attn = torch.zeros((len(enc_list), ml), dtype=torch.long, device=device)
                for r_i, e in enumerate(enc_list):
                    # Left-pad for batched generation!
                    inp[r_i, ml - len(e) :] = torch.tensor(e, dtype=torch.long, device=device)
                    attn[r_i, ml - len(e) :] = 1
                out = model.generate(
                    input_ids=inp,
                    attention_mask=attn,
                    max_new_tokens=gen_max,
                    do_sample=False,
                    eos_token_id=[IM_END_ID, EOS_ID, 6],
                    pad_token_id=PAD_ID,
                )
                for r_i in range(len(enc_list)):
                    gen_ids = out[r_i, ml:].tolist()
                    gen_txt = tok.decode(gen_ids, skip_special_tokens=False)
                    pred = extract_numeric_answer(gen_txt)
                    gold = str(items[st + r_i]["gold"])
                    if pred == gold:
                        correct += 1
                    if len(samples) < 3:
                        samples.append({"q": items[st + r_i]["question"][:120], "gold": gold, "pred": pred, "gen": gen_txt[:220]})
        return {
            "n": len(items),
            "acc": round(correct / len(items), 4),
            "correct": correct,
            "samples": samples,
        }

    bs_mc = 16 if device == "cuda" else 4
    results: dict[str, Any] = {}
    for name in ("mmlu_tr", "arc_tr", "hellaswag_tr", "truthfulqa_tr"):
        t_s = time.perf_counter()
        results[name] = _score_mc_suite(suites[name], bs=bs_mc)
        results[name]["sec"] = round(time.perf_counter() - t_s, 2)
        print(f"[eval:{args.label}] {name}: acc={results[name]['acc']:.4f} acc_norm={results[name]['acc_norm']:.4f} ({results[name]['sec']}s)", flush=True)

    t_g = time.perf_counter()
    results["gsm8k_tr"] = _eval_gsm8k(suites["gsm8k_tr"], bs=bs_mc)
    results["gsm8k_tr"]["sec"] = round(time.perf_counter() - t_g, 2)
    print(f"[eval:{args.label}] gsm8k_tr: acc={results['gsm8k_tr']['acc']:.4f} ({results['gsm8k_tr']['sec']}s)", flush=True)

    mc_avg = float(np.mean([results[k]["acc_norm"] for k in ("mmlu_tr", "arc_tr", "hellaswag_tr", "truthfulqa_tr")]))
    overall_avg = float(np.mean([results["mmlu_tr"]["acc_norm"], results["arc_tr"]["acc_norm"], results["hellaswag_tr"]["acc_norm"], results["truthfulqa_tr"]["acc_norm"], results["gsm8k_tr"]["acc"]]))
    report = {
        "label": args.label,
        "hf_dir": str(hf_dir),
        "eval_mode": args.eval_mode,
        "device": device,
        "mc4_avg_norm": round(mc_avg, 4),
        "overall_5suite_avg": round(overall_avg, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "suites": results,
    }
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Stage 3: Pure-JAX A100 ChatML SFT (Assistant-Only Masked, Best-Val Selection)
# ---------------------------------------------------------------------------

def _encode_chatml_conv(conv: dict[str, Any], tok: Any, max_seq_len: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    nl_ids = tok.encode("\n", add_special_tokens=False).ids
    tokens: list[int] = []
    learn: list[float] = []
    for m in conv.get("messages", []):
        role = str(m.get("role") or "").strip().lower()
        content = str(m.get("content") or "")
        thinking = str(m.get("thinking") or "").strip() if m.get("thinking") else ""
        hdr = [IM_START_ID] + tok.encode(f"{role}\n", add_special_tokens=False).ids
        tokens.extend(hdr)
        learn.extend([0.0] * len(hdr))
        is_asst = role == "assistant"
        w = 1.0 if is_asst else 0.0
        if is_asst and thinking:
            th_ids = [THINK_START_ID] + nl_ids + tok.encode(thinking, add_special_tokens=False).ids + nl_ids + [THINK_END_ID] + nl_ids
            tokens.extend(th_ids)
            learn.extend([w] * len(th_ids))
        c_ids = tok.encode(content, add_special_tokens=False).ids
        tokens.extend(c_ids)
        learn.extend([w] * len(c_ids))
        tokens.append(IM_END_ID)
        learn.append(w)
        tokens.extend(nl_ids)
        learn.extend([0.0] * len(nl_ids))

    if len(tokens) < 4:
        return None
    if len(tokens) > max_seq_len + 1:
        tokens = tokens[: max_seq_len + 1]
        learn = learn[: max_seq_len + 1]
    inp = np.asarray(tokens[:-1], dtype=np.int32)
    tgt = np.asarray(tokens[1:], dtype=np.int32)
    msk = np.asarray(learn[1:], dtype=np.float32)
    if float(np.sum(msk)) < 1.0:
        return None
    return inp, tgt, msk


def _pack_sft_rows(convs: list[dict[str, Any]], tok: Any, seq_len: int) -> list[dict[str, np.ndarray]]:
    rows: list[dict[str, np.ndarray]] = []
    c_i: list[np.ndarray] = []
    c_t: list[np.ndarray] = []
    c_m: list[np.ndarray] = []
    c_p: list[np.ndarray] = []
    c_d: list[np.ndarray] = []
    cur_len = 0
    doc_i = 0

    def _flush() -> None:
        nonlocal c_i, c_t, c_m, c_p, c_d, cur_len, doc_i
        if cur_len == 0:
            return
        pad = seq_len - cur_len
        inp = np.concatenate(c_i)
        tgt = np.concatenate(c_t)
        msk = np.concatenate(c_m)
        pos = np.concatenate(c_p)
        doc = np.concatenate(c_d)
        if pad > 0:
            inp = np.pad(inp, (0, pad), constant_values=PAD_ID)
            tgt = np.pad(tgt, (0, pad), constant_values=PAD_ID)
            msk = np.pad(msk, (0, pad), constant_values=0.0)
            pos = np.pad(pos, (0, pad), constant_values=0)
            doc = np.pad(doc, (0, pad), constant_values=-1)
        rows.append(
            {
                "input_ids": inp.astype(np.int32),
                "target_ids": tgt.astype(np.int32),
                "loss_mask": msk.astype(np.float32),
                "position_ids": pos.astype(np.int32),
                "doc_ids": doc.astype(np.int32),
            }
        )
        c_i, c_t, c_m, c_p, c_d = [], [], [], [], []
        cur_len = 0
        doc_i = 0

    for conv in convs:
        enc = _encode_chatml_conv(conv, tok, seq_len)
        if enc is None:
            continue
        inp, tgt, msk = enc
        n = int(inp.size)
        if cur_len > 0 and cur_len + n > seq_len:
            _flush()
        c_i.append(inp)
        c_t.append(tgt)
        c_m.append(msk)
        c_p.append(np.arange(n, dtype=np.int32))
        c_d.append(np.full((n,), doc_i, dtype=np.int32))
        cur_len += n
        doc_i += 1
    _flush()
    return rows


def _read_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if str(path).endswith(".gz") else open
    out: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                out.append(json.loads(ln))
    return out


def run_sft_phase(args: argparse.Namespace) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp
    from tokenizers import Tokenizer

    t0 = time.perf_counter()
    mini_mod = _load_mini_module(Path(args.mini_script))
    backend = jax.default_backend()
    is_accel = backend in ("tpu", "gpu")
    if not args.allow_cpu and not is_accel:
        raise RuntimeError(f"Expected GPU/TPU for SFT, got {backend!r}")

    if is_accel:
        vocab_size, d_model, n_layers, n_heads, n_kv_heads, d_head, d_ff = 65536, 768, 16, 6, 2, 128, 2048
        seq_len, mb, ga, seq_chunk = int(args.seq_len), int(args.sft_microbatch), int(args.sft_grad_accum), int(args.ce_chunk)
        compute_dtype = jnp.bfloat16
    else:
        vocab_size, d_model, n_layers, n_heads, n_kv_heads, d_head, d_ff = 256, 64, 4, 4, 2, 16, 128
        seq_len, mb, ga, seq_chunk = 256, 2, 2, 64
        compute_dtype = jnp.float32

    attn_mode = "qchunk"
    if backend == "gpu":
        ok, msg = mini_mod._probe_cudnn_dpa(jax, jnp)
        attn_mode = "cudnn_dpa" if ok else "qchunk"
        print(f"[sft] attn_mode={attn_mode} ({msg})", flush=True)
    elif backend == "tpu":
        ok, msg = mini_mod._probe_splash(jax, jnp)
        attn_mode = "splash" if ok else "qchunk"

    work_dir = Path(args.sft_work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    hf_tok = get_hf_token()

    sft_dir = Path(args.sft_dir) if args.sft_dir else (work_dir / "sft_data")
    if not (sft_dir / "turkish_sft_v1.jsonl.gz").is_file() and is_accel and hf_tok:
        download_bucket_prefix(args.bucket_id, hf_tok, "sft", sft_dir)

    tok_dir = Path(args.tokenizer_dir) if args.tokenizer_dir else (work_dir / "tokenizer")
    if not (tok_dir / "tokenizer.json").is_file() and is_accel and hf_tok:
        download_bucket_prefix(args.bucket_id, hf_tok, "tokenizer", tok_dir)

    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    train_convs = _read_jsonl_gz(sft_dir / "turkish_sft_v1.jsonl.gz")
    val_convs = _read_jsonl_gz(sft_dir / "turkish_sft_val.jsonl.gz")
    print(f"[sft] Loaded {len(train_convs):,} train + {len(val_convs):,} val conversations; packing...", flush=True)

    train_rows = _pack_sft_rows(train_convs, tok, seq_len=seq_len)
    val_rows = _pack_sft_rows(val_convs, tok, seq_len=seq_len)
    if not train_rows:
        raise RuntimeError("No packed SFT training rows produced!")
    sup_toks_train = int(sum(float(np.sum(r["loss_mask"])) for r in train_rows))
    sup_toks_val = int(sum(float(np.sum(r["loss_mask"])) for r in val_rows))
    print(
        f"[sft] Packed {len(train_rows):,} train rows ({sup_toks_train:,} supervised asst tokens) + "
        f"{len(val_rows):,} val rows ({sup_toks_val:,} supervised asst tokens)",
        flush=True,
    )

    q_dim, kv_dim = n_heads * d_head, n_kv_heads * d_head
    n_groups = n_heads // n_kv_heads
    scale = 1.0 / math.sqrt(d_head)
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
            "o_proj": jax.random.normal(ks[4], (n_layers, q_dim, d_model), jnp.float32) * 0.02,
            "gate_proj": jax.random.normal(ks[5], (n_layers, d_model, d_ff), jnp.float32) * 0.02,
            "up_proj": jax.random.normal(ks[6], (n_layers, d_model, d_ff), jnp.float32) * 0.02,
            "down_proj": jax.random.normal(ks[7], (n_layers, d_ff, d_model), jnp.float32) * 0.02,
        },
    }
    p_struct = mini_mod._tree_structure(params)
    init_dir = Path(args.init_ckpt)
    if (init_dir / "state.json").is_file():
        params, orig_st = mini_mod.load_weights_only(init_dir, p_struct)
        print(f"[sft] Loaded FP32 weights from {init_dir} (orig step {orig_st})", flush=True)
    else:
        print(f"[sft] WARN: init ckpt not found at {init_dir}; using random init (CPU test mode)", flush=True)

    # Pure-JAX FP32 AdamW state for SFT
    adam_m = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, jnp.float32), params)
    adam_v = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, jnp.float32), params)
    opt_state = {"step": jnp.asarray(0, jnp.int32), "m": adam_m, "v": adam_v}

    inv_freq = 1.0 / (50000.0 ** (jnp.arange(0, d_head, 2, dtype=jnp.float32) / float(d_head)))
    causal = jnp.arange(seq_len, dtype=jnp.int32)[:, None] >= jnp.arange(seq_len, dtype=jnp.int32)[None, :]
    eye = jnp.eye(seq_len, dtype=jnp.bool_)[None, :, :]

    def rms(x: Any, w: Any) -> Any:
        xf = x.astype(jnp.float32)
        return w.astype(x.dtype) * (xf * jax.lax.rsqrt(jnp.mean(jnp.square(xf), axis=-1, keepdims=True) + 1e-6)).astype(x.dtype)

    def rot_half(x: Any) -> Any:
        h = x.shape[-1] // 2
        return jnp.concatenate((-x[..., h:], x[..., :h]), axis=-1)

    def forward_hidden(p_c: Any, mb_d: dict[str, Any]) -> Any:
        bsz = mb_d["input_ids"].shape[0]
        pos = mb_d["position_ids"].astype(jnp.float32)[..., None] * inv_freq
        emb = jnp.concatenate((pos, pos), axis=-1)
        cos = jnp.cos(emb).astype(compute_dtype)[:, :, None, :]
        sin = jnp.sin(emb).astype(compute_dtype)[:, :, None, :]
        doc_ids = mb_d["doc_ids"]

        mask_dpa = None
        if attn_mode == "cudnn_dpa":
            same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
            vq = doc_ids[:, :, None] >= 0
            vk = doc_ids[:, None, :] >= 0
            mask_dpa = ((causal[None, :, :] & same_doc & vq & vk) | (eye & (~vq)))[:, None, :, :]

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
            if attn_mode == "cudnn_dpa":
                ao = jax.nn.dot_product_attention(q, kk, vv, mask=mask_dpa, scale=scale, implementation="cudnn").reshape(bsz, seq_len, q_dim)
            else:
                q_c_all = jnp.swapaxes(q.reshape(bsz, n_q_chunks, q_chunk_sz, n_kv_heads, n_groups, d_head), 0, 1)

                @jax.checkpoint
                def _qc(_c: None, xs: Any) -> tuple[None, Any]:
                    qc, qoff, qdoc = xs
                    q_idx = qoff + jnp.arange(q_chunk_sz, dtype=jnp.int32)
                    valid_q = qdoc[:, :, None] >= 0
                    valid_k = doc_ids[:, None, :] >= 0
                    same_d = qdoc[:, :, None] == doc_ids[:, None, :]
                    c_m = (q_idx[None, :, None] >= k_idx_full[None, None, :]) & same_d & valid_q & valid_k
                    eye_q = q_idx[None, :, None] == k_idx_full[None, None, :]
                    mb_c = (c_m | (eye_q & (~valid_q)))[:, None, None, :, :]
                    sc = jnp.einsum("bqkgd,btkd->bkgqt", qc, kk, preferred_element_type=jnp.float32) * scale
                    w = jax.nn.softmax(jnp.where(mb_c, sc, jnp.float32(-1e30)), axis=-1).astype(compute_dtype)
                    return None, jnp.einsum("bkgqt,btkd->bqkgd", w, vv).reshape(bsz, q_chunk_sz, q_dim)

                _, ao_c = jax.lax.scan(_qc, None, (q_c_all, q_chunk_offs, doc_q_chunks))
                ao = jnp.swapaxes(ao_c, 0, 1).reshape(bsz, seq_len, q_dim)
            h = res + jnp.einsum("btd,do->bto", ao, lyr["o_proj"])
            res2 = h
            hn2 = rms(h, lyr["ln2"])
            ff = jax.nn.silu(jnp.einsum("btd,do->bto", hn2, lyr["gate_proj"])) * jnp.einsum("btd,do->bto", hn2, lyr["up_proj"])
            return res2 + jnp.einsum("btd,do->bto", ff, lyr["down_proj"]), None

        x, _ = jax.lax.scan(layer_fn, x, p_c["layers"])
        return rms(x, p_c["norm"])

    def mb_ce_loss(p_c: Any, mb_d: dict[str, Any]) -> tuple[Any, tuple[Any, Any]]:
        x = forward_hidden(p_c, mb_d)
        lm_w = p_c["embed_tokens"]
        bsz = x.shape[0]
        n_chunks = seq_len // seq_chunk
        h_c = jnp.swapaxes(x.reshape(bsz, n_chunks, seq_chunk, d_model), 0, 1)
        t_c = jnp.swapaxes(mb_d["target_ids"].reshape(bsz, n_chunks, seq_chunk), 0, 1)
        m_c = jnp.swapaxes(mb_d["loss_mask"].reshape(bsz, n_chunks, seq_chunk), 0, 1)

        @jax.checkpoint
        def ce_body(carry: tuple[Any, Any, Any], xs: tuple[Any, Any, Any]) -> tuple[tuple[Any, Any, Any], None]:
            cs, zs, vs = carry
            hc, tc, mc = xs
            logits = jnp.einsum("btd,vd->btv", hc, lm_w, preferred_element_type=jnp.float32)
            lse = jax.scipy.special.logsumexp(logits, axis=-1)
            tgt = jnp.take_along_axis(logits, tc[..., None], axis=-1)[..., 0]
            mf = mc.astype(jnp.float32)
            return (cs + jnp.sum((lse - tgt) * mf), zs + jnp.sum(jnp.square(lse) * mf), vs + jnp.sum(mf)), None

        (ce_s, z_s, val_s), _ = jax.lax.scan(
            ce_body, (jnp.float32(0.0), jnp.float32(0.0), jnp.float32(0.0)), (h_c, t_c, m_c)
        )
        return ce_s + jnp.float32(1e-4) * z_s, (ce_s, val_s)

    mb_val_grad = jax.value_and_grad(mb_ce_loss, has_aux=True)

    rows_per_step = mb * ga
    steps_per_epoch = max(1, len(train_rows) // rows_per_step)
    total_steps = int(args.sft_max_steps) if args.sft_max_steps > 0 else max(1, steps_per_epoch * int(args.sft_epochs))
    warmup_steps = max(1, int(0.05 * total_steps))
    peak_lr = float(args.sft_lr)
    min_lr = peak_lr * 0.1
    wd = 0.01

    def _cosine_lr(st_i: Any) -> Any:
        s = st_i.astype(jnp.float32)
        wu = jnp.float32(warmup_steps)
        tot = jnp.float32(max(warmup_steps + 1, total_steps))
        lr_w = peak_lr * ((s + 1.0) / wu)
        prog = jnp.clip((s - wu) / jnp.maximum(1.0, tot - wu), 0.0, 1.0)
        lr_d = min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + jnp.cos(jnp.pi * prog))
        return jnp.where(s < wu, lr_w, lr_d)

    @jax.jit
    def sft_step(p: Any, os_s: Any, step_b: dict[str, Any]) -> tuple[Any, Any, dict[str, Any]]:
        p_c = jax.tree_util.tree_map(lambda a: a.astype(compute_dtype), p)
        g0 = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, jnp.float32), p)

        def acc_body(carry: Any, mb_d: dict[str, Any]) -> tuple[Any, None]:
            ga_g, cs, vs = carry
            (_tot, (c_i, v_i)), g_i = mb_val_grad(p_c, mb_d)
            ga_g = jax.tree_util.tree_map(lambda a, b: a + b.astype(jnp.float32), ga_g, g_i)
            return (ga_g, cs + c_i, vs + v_i), None

        (g_sum, ce_sum, val_sum), _ = jax.lax.scan(acc_body, (g0, jnp.float32(0.0), jnp.float32(0.0)), step_b)
        denom = jnp.maximum(val_sum, jnp.float32(1.0))
        grads = jax.tree_util.tree_map(lambda g: g / denom, g_sum)
        gnorm = jnp.sqrt(sum(jnp.sum(jnp.square(g)) for g in jax.tree_util.tree_leaves(grads)))
        clip = jnp.minimum(jnp.float32(1.0), jnp.float32(1.0) / jnp.maximum(gnorm, jnp.float32(1e-6)))
        grads = jax.tree_util.tree_map(lambda g: g * clip, grads)

        st = os_s["step"] + jnp.int32(1)
        lr = _cosine_lr(os_s["step"])
        bc1 = 1.0 - (0.9 ** st.astype(jnp.float32))
        bc2 = 1.0 - (0.95 ** st.astype(jnp.float32))

        def _upd(param: Any, g: Any, m: Any, v: Any) -> tuple[Any, Any, Any]:
            nm = 0.9 * m + 0.1 * g
            nv = 0.95 * v + 0.05 * (g * g)
            w_dec = wd if param.ndim >= 2 else 0.0
            np_w = param * (1.0 - lr * w_dec) - lr * (nm / bc1) / (jnp.sqrt(nv / bc2) + 1e-8)
            return np_w, nm, nv

        new_p = {}
        new_m = {}
        new_v = {}
        for k in ("embed_tokens", "norm"):
            new_p[k], new_m[k], new_v[k] = _upd(p[k], grads[k], os_s["m"][k], os_s["v"][k])
        new_p["layers"], new_m["layers"], new_v["layers"] = {}, {}, {}
        for k in p["layers"]:
            new_p["layers"][k], new_m["layers"][k], new_v["layers"][k] = _upd(
                p["layers"][k], grads["layers"][k], os_s["m"]["layers"][k], os_s["v"]["layers"][k]
            )
        return new_p, {"step": st, "m": new_m, "v": new_v}, {"ce_loss": ce_sum / denom, "grad_norm": gnorm, "lr": lr}

    @jax.jit
    def sft_eval_mb(p: Any, mb_d: dict[str, Any]) -> tuple[Any, Any]:
        p_c = jax.tree_util.tree_map(lambda a: a.astype(compute_dtype), p)
        _, (ce_s, val_s) = mb_ce_loss(p_c, mb_d)
        return ce_s, val_s

    def _run_sft_val(p: Any) -> dict[str, Any]:
        if not val_rows:
            return {"ce_loss": 0.0, "ppl": 0.0, "valid_tokens": 0}
        tot_ce, tot_v = 0.0, 0.0
        for st in range(0, len(val_rows), mb):
            batch_r = val_rows[st : st + mb]
            if len(batch_r) < mb:
                batch_r = batch_r + [val_rows[-1]] * (mb - len(batch_r))
                # Zero out padded tail rows so val loss stays exact!
                extra = []
                for idx_r, r in enumerate(batch_r):
                    if idx_r >= len(val_rows) - st:
                        extra.append({**r, "loss_mask": np.zeros_like(r["loss_mask"])})
                    else:
                        extra.append(r)
                batch_r = extra
            mb_d = {k: jnp.asarray(np.stack([r[k] for r in batch_r], axis=0)) for k in ("input_ids", "target_ids", "position_ids", "doc_ids", "loss_mask")}
            c_s, v_s = sft_eval_mb(p, mb_d)
            tot_ce += float(jax.device_get(c_s))
            tot_v += float(jax.device_get(v_s))
        mc = tot_ce / max(1.0, tot_v)
        return {"ce_loss": round(mc, 5), "ppl": round(math.exp(min(20.0, mc)), 3), "valid_tokens": int(tot_v)}

    eval_every = max(1, steps_per_epoch // 2)
    val_hist: list[dict[str, Any]] = []
    train_hist: list[dict[str, Any]] = []

    val0 = _run_sft_val(params)
    val_hist.append({"step": 0, **val0})
    best_val_loss = float(val0["ce_loss"]) if val0["valid_tokens"] > 0 else 1e9
    best_params_host = jax.device_get(params)
    best_step = 0
    print(f"[sft] step 0 val: {val0}", flush=True)

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(train_rows))
    cursor = 0
    p_cur, os_cur = params, opt_state

    for st in range(1, total_steps + 1):
        idxs: list[int] = []
        while len(idxs) < rows_per_step:
            if cursor >= len(order):
                order = rng.permutation(len(train_rows))
                cursor = 0
            idxs.append(int(order[cursor]))
            cursor += 1
        step_b = {}
        for k in ("input_ids", "target_ids", "position_ids", "doc_ids", "loss_mask"):
            arr = np.stack([train_rows[i][k] for i in idxs], axis=0)
            step_b[k] = jnp.asarray(arr.reshape(ga, mb, seq_len))

        ts = time.perf_counter()
        p_cur, os_cur, m = sft_step(p_cur, os_cur, step_b)
        jax.block_until_ready(m["ce_loss"])
        dt = time.perf_counter() - ts

        if st == 1 or st % 25 == 0 or st == total_steps:
            lv = float(jax.device_get(m["ce_loss"]))
            gn = float(jax.device_get(m["grad_norm"]))
            lr_v = float(jax.device_get(m["lr"]))
            train_hist.append({"step": st, "ce_loss": round(lv, 5), "grad_norm": round(gn, 4), "lr": round(lr_v, 7), "sec": round(dt, 3)})
            print(f"[sft] step {st}/{total_steps} | loss={lv:.4f} | gnorm={gn:.3f} | lr={lr_v:.2e} | {dt:.2f}s", flush=True)

        if st % eval_every == 0 or st == total_steps:
            vr = _run_sft_val(p_cur)
            val_hist.append({"step": st, **vr})
            print(f"[sft] step {st} val: {vr}", flush=True)
            if vr["valid_tokens"] > 0 and float(vr["ce_loss"]) < best_val_loss:
                best_val_loss = float(vr["ce_loss"])
                best_params_host = jax.device_get(p_cur)
                best_step = st
                print(f"[sft] New best val loss {best_val_loss:.5f} at step {best_step}!", flush=True)

    # Export BEST validation-loss checkpoint to HF Qwen3ForCausalLM BF16!
    best_p_dev = jax.tree_util.tree_map(lambda a: jax.device_put(a), best_params_host)
    hf_out = Path(args.sft_hf_out)
    hf_exp = mini_mod.export_qwen3_mini_hf(
        best_p_dev,
        hf_out,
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
    # Update config.json & generation_config.json so Instruct stops cleanly on [2, 0, 6] (`<|im_end|>`, `<|endoftext|>`, `<|doc_sep|>`)!
    cfg_p = hf_out / "config.json"
    cfg_d = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg_d["eos_token_id"] = [IM_END_ID, EOS_ID, 6]
    cfg_p.write_text(json.dumps(cfg_d, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    gcfg_p = hf_out / "generation_config.json"
    gcfg = json.loads(gcfg_p.read_text(encoding="utf-8"))
    gcfg["eos_token_id"] = [IM_END_ID, EOS_ID, 6]
    gcfg_p.write_text(json.dumps(gcfg, indent=2) + "\n", encoding="utf-8")

    # Save weights-only safetensors checkpoint for archival (exact `p.*` layout matching `load_weights_only`)
    ckpt_out = work_dir / "ckpt"
    ckpt_out.mkdir(parents=True, exist_ok=True)
    flat_p = {k: np.asarray(v, dtype=np.float32) for k, v in mini_mod._flatten_pytree(best_params_host, "p").items()}
    sf_path = ckpt_out / "ckpt_00000.safetensors"
    sha = mini_mod.write_safetensors_file(sf_path, flat_p)
    (ckpt_out / "state.json").write_text(
        json.dumps({"step": best_step, "cursor": {}, "shards": [{"file": sf_path.name, "sha256": sha, "bytes": int(sf_path.stat().st_size)}]}, indent=2) + "\n",
        encoding="utf-8",
    )

    upload_info: dict[str, Any] = {"skipped": True}
    if is_accel and hf_tok and args.bucket_id:
        up_hf = mini_mod.upload_dir_to_hf_bucket(args.bucket_id, hf_tok, hf_out, f"{args.sft_remote_prefix}/hf")
        up_ck = mini_mod.upload_dir_to_hf_bucket(args.bucket_id, hf_tok, ckpt_out, f"{args.sft_remote_prefix}/ckpt")
        upload_info = {"skipped": False, "bucket": args.bucket_id, "hf": up_hf, "ckpt": up_ck}
        print(f"[sft-sync] Uploaded Instruct model to {args.bucket_id}/{args.sft_remote_prefix}/: {upload_info}", flush=True)

    rep = {
        "status": "ok",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "train_conversations": len(train_convs),
        "val_conversations": len(val_convs),
        "train_packed_rows": len(train_rows),
        "supervised_train_tokens": sup_toks_train,
        "total_steps": total_steps,
        "best_step": best_step,
        "best_val_ce_loss": round(best_val_loss, 5),
        "best_val_ppl": round(math.exp(min(20.0, best_val_loss)), 3),
        "train_history": train_hist,
        "val_history": val_hist,
        "hf_export": hf_exp,
        "upload": upload_info,
    }
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# Stage 4: Live Turkish & <think> ChatML Showcase
# ---------------------------------------------------------------------------

def run_chat_samples_phase(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer, Qwen3ForCausalLM

    device = "cuda" if (torch.cuda.is_available() and not args.allow_cpu) else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    hf_dir = Path(args.hf_dir)
    tok = AutoTokenizer.from_pretrained(str(hf_dir))
    model = Qwen3ForCausalLM.from_pretrained(str(hf_dir), torch_dtype=dtype).to(device)
    model.eval()

    cases = [
        ("bilgi", DEFAULT_SYSTEM_TR, "Türkiye'nin başkenti neresidir ve hangi bölgede yer alır?"),
        ("aciklama", DEFAULT_SYSTEM_TR, "Yapay zekâ ve makine öğrenmesi arasındaki farkı kısaca açıkla."),
        ("matematik_cot", COT_SYSTEM_TR, "Bir mağazada 400 TL olan bir ürüne %25 indirim yapılıyor. Yeni fiyat kaç TL olur?"),
        ("mantik_cot", COT_SYSTEM_TR, "Ali, Veli'den uzundur. Ayşe, Ali'den uzundur. En kısa kişi kimdir?"),
        ("yeniden_yazim", DEFAULT_SYSTEM_TR, "Aşağıdaki cümleyi daha resmi bir dille yeniden yaz: 'Yarın toplantıya gelemeyeceğim, kusura bakma.'"),
        ("python", DEFAULT_SYSTEM_TR, "Verilen bir sayının asal olup olmadığını kontrol eden bir Python fonksiyonu yaz."),
        ("bilim", DEFAULT_SYSTEM_TR, "Fotosentez nedir ve bitkiler için neden önemlidir?"),
        ("kimlik", DEFAULT_SYSTEM_TR, "Sen kimsin ve hangi konularda yardımcı olabilirsin?"),
    ]
    outputs: list[dict[str, str]] = []
    with torch.inference_mode():
        for tag, sys_p, user_p in cases:
            prompt = (
                f"<|im_start|>system\n{sys_p}<|im_end|>\n"
                f"<|im_start|>user\n{user_p}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )
            ids = tok.encode(prompt, add_special_tokens=False)
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            out = model.generate(
                input_ids=inp,
                max_new_tokens=192 if not args.synthetic else 16,
                do_sample=False,
                repetition_penalty=1.08,
                eos_token_id=[IM_END_ID, EOS_ID, 6],
                pad_token_id=PAD_ID,
            )
            reply = tok.decode(out[0, len(ids) :].tolist(), skip_special_tokens=False)
            outputs.append({"tag": tag, "user": user_p, "assistant": reply})
            print(f"\n[chat:{tag}] USER: {user_p}\nASSISTANT: {reply}", flush=True)

    rep = {"hf_dir": str(hf_dir), "samples": outputs}
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# Master Orchestrator (`--phase all`) with Strict Budget & Auto-Unassign Safety
# ---------------------------------------------------------------------------

def _run_sub(cmd: list[str], extra_env: dict[str, str] | None = None) -> int:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    print(f"\n[orchestrator] Running: {' '.join(cmd)}", flush=True)
    ret = subprocess.run(cmd, env=env, check=False)
    return int(ret.returncode)


def run_all_phases(args: argparse.Namespace) -> dict[str, Any]:
    t_all = time.perf_counter()
    hf_tok = get_hf_token()
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"status": "started", "stages": {}}
    this_script = str(Path(__file__).resolve())
    py = sys.executable

    # Ensure 3.00B base ckpt & hf exist locally (reuse /tmp/touman_mini_3b if present, else download from HF!)
    base_ckpt_dir = Path(args.base_ckpt_dir)
    base_hf_dir = Path(args.base_hf_dir)
    if not (base_hf_dir / "model.safetensors").is_file() and hf_tok and not args.allow_cpu:
        print(f"[orchestrator] Downloading {args.base_remote_prefix}/hf -> {base_hf_dir}", flush=True)
        download_bucket_prefix(args.bucket_id, hf_tok, f"{args.base_remote_prefix}/hf", base_hf_dir)
    if not (base_ckpt_dir / "state.json").is_file() and hf_tok and not args.allow_cpu:
        print(f"[orchestrator] Downloading {args.base_remote_prefix}/ckpt -> {base_ckpt_dir}", flush=True)
        download_bucket_prefix(args.bucket_id, hf_tok, f"{args.base_remote_prefix}/ckpt", base_ckpt_dir)

    common_flags = ["--allow-cpu"] if args.allow_cpu else []
    if args.synthetic:
        common_flags.append("--synthetic")

    # Ensure Base 3.00B config.json & generation_config.json include [0, 2, 6] (`<|endoftext|>`, `<|im_end|>`, `<|doc_sep|>`)
    for fn in ("config.json", "generation_config.json"):
        fp = base_hf_dir / fn
        if fp.is_file():
            obj = json.loads(fp.read_text(encoding="utf-8"))
            if obj.get("eos_token_id") != [0, 2, 6]:
                obj["eos_token_id"] = [0, 2, 6]
                fp.write_text(json.dumps(obj, indent=2, sort_keys=(fn == "config.json")) + "\n", encoding="utf-8")

    # Optional: Run the exact fair FP32 comparison suite (matching external baselines!)
    if args.fair_bench_script and Path(args.fair_bench_script).is_file():
        fb1_json = work / "fair_bench_touman_3b.json"
        rc_fb1 = _run_sub([
            py, "-u", str(args.fair_bench_script),
            "--models", str(base_hf_dir),
            "--out-json", str(fb1_json),
            "--cache-dir", str(work / "fair_eval_cache"),
            *common_flags,
        ])
        if fb1_json.is_file():
            upload_file_to_bucket(args.bucket_id, hf_tok, fb1_json, f"{args.upgrade_remote_prefix}/fair_bench_touman_3b.json")
            fb1_obj = json.loads(fb1_json.read_text(encoding="utf-8"))
            summary["stages"]["fair_bench_touman_3b"] = fb1_obj
            if rc_fb1 != 0 or fb1_obj.get("status") != "ok":
                summary.setdefault("integrity_warnings", []).append(f"fair_bench_touman_3b rc={rc_fb1} status={fb1_obj.get('status')}")
                print(f"[orchestrator] WARNING: fair_bench_touman_3b integrity check failed (rc={rc_fb1})", flush=True)
        elif rc_fb1 != 0:
            summary.setdefault("integrity_warnings", []).append(f"fair_bench_touman_3b rc={rc_fb1} missing output")

    # 1. Stage 1 Eval: 3.00B Base
    e1_json = work / "eval_stage1_3b_base.json"
    rc1 = _run_sub([
        py, "-u", this_script, "--phase", "eval",
        "--label", "stage1_3b_base", "--hf-dir", str(base_hf_dir),
        "--eval-mode", "base", "--eval-cache-dir", str(work / "eval_cache"),
        "--out-json", str(e1_json), *common_flags,
    ])
    if e1_json.is_file():
        summary["stages"]["eval_stage1_3b_base"] = json.loads(e1_json.read_text(encoding="utf-8"))
        upload_file_to_bucket(args.bucket_id, hf_tok, e1_json, f"{args.upgrade_remote_prefix}/eval_stage1_3b_base.json")
    print(f"[orchestrator] Stage 1 Eval rc={rc1}", flush=True)

    # 2. Stage 2 Mid-Training / High-Density Annealing (+0.85B fresh tokens on slice_99 + slice_03)
    mid_work = work / "midtrain"
    mid_ckpt = mid_work / "ckpt"
    mid_hf = mid_work / "touman_mini_hf"
    sft_reserve_sec = 2700.0 if not args.allow_cpu else 60.0
    rem_for_mid = max(600.0, float(args.max_total_wall_sec) - (time.perf_counter() - t_all) - sft_reserve_sec)

    if not args.skip_midtrain:
        mid_cmd = [
            py, "-u", str(args.mini_script),
            "--bucket-id", args.bucket_id,
            "--slices", args.midtrain_slices,
            "--slice-weights", args.midtrain_slice_weights,
            "--remote-prefix", args.midtrain_remote_prefix,
            "--local-work-dir", str(mid_work),
            "--init-weights-from", str(base_ckpt_dir),
            "--target-tokens", str(args.midtrain_tokens),
            "--peak-lr", str(args.midtrain_lr),
            "--warmup-steps", str(args.midtrain_warmup),
            "--decay-steps", str(args.midtrain_decay),
            "--microbatch", "16", "--grad-accum", "16", "--ce-chunk", "256",
            "--remat-policy", "auto",
            "--eval-every", "400", "--eval-batches", "8",
            "--save-every-sec", "1800",
            "--max-wall-sec", str(int(rem_for_mid)),
        ]
        if args.tokenizer_dir:
            mid_cmd.extend(["--tokenizer-dir", str(args.tokenizer_dir)])
        if args.allow_cpu:
            mid_cmd.extend(["--allow-cpu", "--steps", "2", "--eval-every", "2", "--eval-batches", "1"])
        rc2 = _run_sub(mid_cmd, extra_env={"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.92"})
        rep2 = mid_work / "touman_mini_report.json"
        if rep2.is_file():
            summary["stages"]["stage2_midtrain"] = json.loads(rep2.read_text(encoding="utf-8"))
        print(f"[orchestrator] Stage 2 Mid-Training rc={rc2}", flush=True)

        # Evaluate Stage 2 Mid-Trained Base on the exact same 5 Turkish benchmarks!
        if (mid_hf / "model.safetensors").is_file():
            e2_json = work / "eval_stage2_3_85b_midtrain.json"
            _run_sub([
                py, "-u", this_script, "--phase", "eval",
                "--label", "stage2_3_85b_midtrain", "--hf-dir", str(mid_hf),
                "--eval-mode", "base", "--eval-cache-dir", str(work / "eval_cache"),
                "--out-json", str(e2_json), *common_flags,
            ])
            if e2_json.is_file():
                summary["stages"]["eval_stage2_3_85b_midtrain"] = json.loads(e2_json.read_text(encoding="utf-8"))
                upload_file_to_bucket(args.bucket_id, hf_tok, e2_json, f"{args.upgrade_remote_prefix}/eval_stage2_3_85b_midtrain.json")
            if args.fair_bench_script and Path(args.fair_bench_script).is_file():
                fb2_json = work / "fair_bench_touman_3_85b.json"
                rc_fb2 = _run_sub([
                    py, "-u", str(args.fair_bench_script),
                    "--models", str(mid_hf),
                    "--out-json", str(fb2_json),
                    "--cache-dir", str(work / "fair_eval_cache"),
                    *common_flags,
                ])
                if fb2_json.is_file():
                    upload_file_to_bucket(args.bucket_id, hf_tok, fb2_json, f"{args.upgrade_remote_prefix}/fair_bench_touman_3_85b.json")
                    fb2_obj = json.loads(fb2_json.read_text(encoding="utf-8"))
                    summary["stages"]["fair_bench_touman_3_85b"] = fb2_obj
                    if rc_fb2 != 0 or fb2_obj.get("status") != "ok":
                        summary.setdefault("integrity_warnings", []).append(f"fair_bench_touman_3_85b rc={rc_fb2} status={fb2_obj.get('status')}")
                        print(f"[orchestrator] WARNING: fair_bench_touman_3_85b integrity check failed (rc={rc_fb2})", flush=True)
                elif rc_fb2 != 0:
                    summary.setdefault("integrity_warnings", []).append(f"fair_bench_touman_3_85b rc={rc_fb2} missing output")

    # 3. Stage 3 Pure-JAX Turkish ChatML SFT (init from Stage 2 ckpt if succeeded, else 3B Base!)
    sft_init = mid_ckpt if (mid_ckpt / "state.json").is_file() else base_ckpt_dir
    sft_work = work / "sft_run"
    sft_hf = sft_work / "touman_mini_instruct_hf"
    sft_json = work / "stage3_sft_report.json"
    sft_cmd = [
        py, "-u", this_script, "--phase", "sft",
        "--mini-script", str(args.mini_script),
        "--bucket-id", args.bucket_id,
        "--init-ckpt", str(sft_init),
        "--sft-work-dir", str(sft_work),
        "--sft-hf-out", str(sft_hf),
        "--sft-remote-prefix", args.sft_remote_prefix,
        "--sft-epochs", str(args.sft_epochs),
        "--sft-lr", str(args.sft_lr),
        "--sft-microbatch", str(args.sft_microbatch),
        "--sft-grad-accum", str(args.sft_grad_accum),
        "--ce-chunk", str(args.ce_chunk),
        "--out-json", str(sft_json),
        *common_flags,
    ]
    if args.sft_dir:
        sft_cmd.extend(["--sft-dir", str(args.sft_dir)])
    if args.tokenizer_dir:
        sft_cmd.extend(["--tokenizer-dir", str(args.tokenizer_dir)])
    if args.sft_max_steps > 0:
        sft_cmd.extend(["--sft-max-steps", str(args.sft_max_steps)])
    rc3 = _run_sub(sft_cmd, extra_env={"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.92"})
    if sft_json.is_file():
        summary["stages"]["stage3_sft"] = json.loads(sft_json.read_text(encoding="utf-8"))
        upload_file_to_bucket(args.bucket_id, hf_tok, sft_json, f"{args.upgrade_remote_prefix}/stage3_sft_report.json")
    print(f"[orchestrator] Stage 3 SFT rc={rc3}", flush=True)

    # 4. Stage 4 Final 5-Suite Eval + Live Chat Showcase on Instruct Model
    if (sft_hf / "model.safetensors").is_file():
        e3_json = work / "eval_stage3_instruct.json"
        _run_sub([
            py, "-u", this_script, "--phase", "eval",
            "--label", "stage3_instruct", "--hf-dir", str(sft_hf),
            "--eval-mode", "chat", "--eval-cache-dir", str(work / "eval_cache"),
            "--out-json", str(e3_json), *common_flags,
        ])
        if e3_json.is_file():
            summary["stages"]["eval_stage3_instruct"] = json.loads(e3_json.read_text(encoding="utf-8"))
            upload_file_to_bucket(args.bucket_id, hf_tok, e3_json, f"{args.upgrade_remote_prefix}/eval_stage3_instruct.json")

        chat_json = work / "stage4_chat_samples.json"
        _run_sub([
            py, "-u", this_script, "--phase", "chat-samples",
            "--hf-dir", str(sft_hf), "--out-json", str(chat_json), *common_flags,
        ])
        if chat_json.is_file():
            summary["stages"]["stage4_chat_samples"] = json.loads(chat_json.read_text(encoding="utf-8"))
            upload_file_to_bucket(args.bucket_id, hf_tok, chat_json, f"{args.upgrade_remote_prefix}/stage4_chat_samples.json")

    summary["status"] = "ok"
    summary["total_wall_sec"] = round(time.perf_counter() - t_all, 2)
    sum_path = work / "upgrade_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    upload_file_to_bucket(args.bucket_id, hf_tok, sum_path, f"{args.upgrade_remote_prefix}/upgrade_summary.json")
    print("\n=== TOUMAN-MINI UPGRADE SUMMARY JSON ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    p = argparse.ArgumentParser(description="Touman-Mini Post-3B Analysis, Mid-Training & ChatML SFT Upgrade")
    p.add_argument("--phase", type=str, default="all", choices=("all", "eval", "sft", "chat-samples"))
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--bucket-id", type=str, default="your-org/touman-mini-ckpt")
    p.add_argument("--mini-script", type=str, default="/content/run_colab_mini.py")
    p.add_argument("--fair-bench-script", type=str, default="", help="Optional path to run_fair_benchmark.py for identical 1920-item FP32 6-model comparison")
    p.add_argument("--work-dir", type=str, default="/tmp/touman_mini_upgrade")
    p.add_argument("--upgrade-remote-prefix", type=str, default="touman_mini_upgrade")
    p.add_argument("--base-remote-prefix", type=str, default="touman_mini_3b")
    p.add_argument("--base-ckpt-dir", type=str, default="/tmp/touman_mini_3b/ckpt")
    p.add_argument("--base-hf-dir", type=str, default="/tmp/touman_mini_3b/touman_mini_hf")
    p.add_argument("--skip-midtrain", action="store_true")
    p.add_argument("--midtrain-slices", type=str, default="99,3")
    p.add_argument("--midtrain-slice-weights", type=str, default="0.353,0.647", help="Exact per-microbatch Stage 2 mix weights (0.353 HQ slice_99 = 300M/850M + 0.647 slice_03 = 550M/850M)")
    p.add_argument("--midtrain-remote-prefix", type=str, default="touman_mini_3_85b")
    p.add_argument("--midtrain-tokens", type=int, default=850_000_000)
    p.add_argument("--midtrain-lr", type=float, default=6.0e-4)
    p.add_argument("--midtrain-warmup", type=int, default=100)
    p.add_argument("--midtrain-decay", type=int, default=1521)
    p.add_argument("--max-total-wall-sec", type=float, default=16200.0)
    # Eval args
    p.add_argument("--label", type=str, default="eval")
    p.add_argument("--hf-dir", type=str, default="")
    p.add_argument("--eval-mode", type=str, default="base", choices=("base", "chat"))
    p.add_argument("--eval-cache-dir", type=str, default="/tmp/tr_eval_cache")
    p.add_argument("--max-mmlu", type=int, default=300)
    p.add_argument("--max-arc", type=int, default=250)
    p.add_argument("--max-hellaswag", type=int, default=250)
    p.add_argument("--max-truthfulqa", type=int, default=250)
    p.add_argument("--max-gsm8k", type=int, default=100)
    # SFT args
    p.add_argument("--init-ckpt", type=str, default="")
    p.add_argument("--sft-dir", type=str, default="")
    p.add_argument("--tokenizer-dir", type=str, default="")
    p.add_argument("--sft-work-dir", type=str, default="/tmp/touman_mini_upgrade/sft_run")
    p.add_argument("--sft-hf-out", type=str, default="/tmp/touman_mini_upgrade/sft_run/touman_mini_instruct_hf")
    p.add_argument("--sft-remote-prefix", type=str, default="touman_mini_instruct")
    p.add_argument("--sft-epochs", type=int, default=3)
    p.add_argument("--sft-max-steps", type=int, default=0)
    p.add_argument("--sft-lr", type=float, default=1.5e-4)
    p.add_argument("--sft-microbatch", type=int, default=8)
    p.add_argument("--sft-grad-accum", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--ce-chunk", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", type=str, default="")
    p.add_argument("--auto-unassign", action="store_true")
    args = p.parse_args(argv)

    try:
        if args.phase == "eval":
            run_eval_phase(args)
        elif args.phase == "sft":
            run_sft_phase(args)
        elif args.phase == "chat-samples":
            run_chat_samples_phase(args)
        else:
            run_all_phases(args)
    finally:
        gc.collect()
        if args.auto_unassign and args.phase == "all":
            print("[orchestrator] Auto-unassigning Colab runtime in 15s to protect Compute Units...", flush=True)
            time.sleep(15.0)
            try:
                from google.colab import runtime  # type: ignore[import-not-found]

                runtime.unassign()
            except Exception as exc:
                print(f"[orchestrator] runtime.unassign note: {exc}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
