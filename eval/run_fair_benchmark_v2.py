"""Audit-Grade Fair & Reproducible Turkish SLM Evaluation Harness v2 (9 Suites + Tokenizer-Invariant BPB).

Preserves full backwards compatibility with v1 results while adding:
  1. Strict separation of `ARC-Easy-TR` (2,375) and `ARC-Challenge-TR` (1,171) from `malhajar/arc-tr`.
  2. `TurBLiMP` (16,000 Turkish linguistic minimal pairs across all 16 grammatical phenomena;
     standard full-sentence autoregressive log-likelihood + per-phenomenon breakdown).
  3. `XCOPA-TR` (500 full test items; standard EleutherAI `lm-eval` Turkish causal connectors
     `çünkü` / `bu yüzden` with Turkish-case-safe initial lowercasing).
  4. `Belebele-TR` (900 full test items; BOTH official `lm-eval` A/B/C/D letter-choice AND
     Base-model Cloze full-option byte-normalized scoring).
  5. `Turkish-BPB` (Tokenizer-invariant Bits-Per-Byte & Bits-Per-Character on all 488 unique
     human-translated FLORES-200 Turkish passages from Belebele — mathematically invariant
     across 16K..65K vocabularies!).
  6. Scientific rigor: exact `torch.float32`, exact per-suite random baselines (`mean(1/k)`),
     95% Wilson confidence intervals, MC probability calibration (ECE), compressed per-item
     correctness bitstrings for paired McNemar significance testing, and strict non-silent
     integrity validation (`exit code 2` on any model error, NaN, or item shortfall).
"""

from __future__ import annotations

import argparse
import base64
import gc
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np

ALL_V2_SUITES: tuple[str, ...] = (
    "mmlu_tr",
    "arc_easy_tr",
    "arc_challenge_tr",
    "hellaswag_tr",
    "truthfulqa_tr",
    "gsm8k_tr",
    "turblimp",
    "xcopa_tr",
    "belebele_tr",
    "turkish_bpb",
)

# Minimum verified full test-set sizes (guards against silent truncated dataset downloads)
FULL_SUITE_MIN_FLOORS: dict[str, int] = {
    "mmlu_tr": 13000,
    "arc_easy_tr": 2200,
    "arc_challenge_tr": 1100,
    "hellaswag_tr": 9500,
    "truthfulqa_tr": 800,
    "gsm8k_tr": 1300,
    "turblimp": 15900,
    "xcopa_tr": 500,
    "belebele_tr": 900,
    "turkish_bpb": 480,
}

TR_EFFICIENCY_TEXTS: list[str] = [
    "Türkiye Cumhuriyeti, 29 Ekim 1923 tarihinde Mustafa Kemal Atatürk önderliğinde ilan edilmiştir.",
    "İstanbul Boğazı, Asya ve Avrupa kıtalarını birbirinden ayıran stratejik bir su yoludur.",
    "Türkçe sondan eklemeli yapısı, ünlü uyumu ve zengin yapım ekleriyle benzersiz bir dildir.",
    "Fotosentez, bitkilerin güneş ışığını kullanarak karbondioksit ve sudan glikoz üretmesidir.",
    "Yapay zekâ modelleri eğitilirken veri kalitesi, dekontaminasyon ve tokenizer verimliliği kritiktir.",
    "Evlerimizdeki bilgisayarlarımızdan yönetebileceğimiz yerel açık ağırlıklı modeller giderek gelişiyor.",
    "Merkez bankaları enflasyonla mücadele ederken politika faizi ve likidite araçlarını kullanır.",
    "Kuantum mekaniğinde belirsizlik ilkesi, konum ve momentumun aynı anda kesin ölçülemeyeceğini söyler.",
    "Anadolu medeniyetleri binlerce yıl boyunca bilim, sanat ve ticaretin kavşak noktası olmuştur.",
    "Bilimsel araştırmalarda tekrarlanabilirlik, adil kıyaslama ve şeffaf raporlama temel ilkelerdir.",
    "Çiçekçilik, bağcılık ve zeytincilik Ege ve Akdeniz bölgelerimizin önemli tarım kollarıdır.",
    "Öğrencilerimizin eleştirel düşünme, problem çözme ve algoritmik tasarım becerileri desteklenmelidir.",
    "Gökyüzündeki yıldızların ışığı dünyamıza ulaşana kadar milyonlarca ışık yılı yol kat edebilir.",
    "Sürdürülebilir enerji yatırımları güneş, rüzgâr ve jeotermal kaynakların payını hızla artırıyor.",
    "Türk edebiyatında roman, öykü ve şiir geleneği toplumsal dönüşümleri derinlemesine yansıtmıştır.",
    "Bir algoritma tasarlarken zaman karmaşıklığı ile bellek kullanımı arasında dengeli bir tercih yapılır.",
]

TR_LOWER_MAP = {"I": "ı", "İ": "i", "Ç": "ç", "Ğ": "ğ", "Ö": "ö", "Ş": "ş", "Ü": "ü"}


def tr_lower_first(s: str) -> str:
    s = s.strip()
    if not s:
        return s
    ch0 = TR_LOWER_MAP.get(s[0], s[0].lower())
    return ch0 + s[1:]


def wilson_ci_95(k: int, n: int) -> tuple[float, float, float]:
    """95% Wilson score confidence interval (low, high, half_width) for accuracy k/n."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4), round(half, 4)


def pack_bits(flags: list[bool]) -> str:
    """Losslessly compress per-item binary correctness flags for paired McNemar testing."""
    raw = bytes(1 if f else 0 for f in flags)
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


def unpack_bits(b64s: str) -> list[bool]:
    raw = zlib.decompress(base64.b64decode(b64s))
    return [bool(b) for b in raw]


def mcnemar_exact_or_chi2(bits_a: list[bool], bits_b: list[bool]) -> dict[str, Any]:
    """Paired McNemar test comparing two models evaluated on identical items."""
    assert len(bits_a) == len(bits_b), f"Length mismatch: {len(bits_a)} vs {len(bits_b)}"
    b_only_a = sum(1 for a, b in zip(bits_a, bits_b) if a and not b)
    c_only_b = sum(1 for a, b in zip(bits_a, bits_b) if (not a) and b)
    discordant = b_only_a + c_only_b
    if discordant == 0:
        p_val = 1.0
    elif discordant <= 50:
        # Exact two-sided binomial p-value
        k = min(b_only_a, c_only_b)
        prob = sum(math.comb(discordant, i) for i in range(k + 1)) / (2.0**discordant)
        p_val = min(1.0, 2.0 * prob)
    else:
        # Continuity-corrected McNemar chi-square (df=1) -> erfc(sqrt(chi2/2))
        chi2 = ((abs(b_only_a - c_only_b) - 1.0) ** 2) / discordant
        p_val = math.erfc(math.sqrt(chi2 / 2.0))
    return {
        "n": len(bits_a),
        "a_only": b_only_a,
        "b_only": c_only_b,
        "net_gain_items": c_only_b - b_only_a,
        "p_value": round(float(p_val), 6),
        "significant_p05": bool(p_val < 0.05),
    }


def compute_mc_ece(confs: list[float], corrects: list[bool], n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over normalized choice softmax confidences."""
    if not confs:
        return 0.0
    n = len(confs)
    ece = 0.0
    for bi in range(n_bins):
        lo = bi / n_bins
        hi = (bi + 1) / n_bins
        idxs = [i for i, c in enumerate(confs) if (lo <= c <= hi if bi == n_bins - 1 else lo <= c < hi)]
        if not idxs:
            continue
        avg_conf = sum(confs[i] for i in idxs) / len(idxs)
        avg_acc = sum(1.0 if corrects[i] else 0.0 for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_acc - avg_conf)
    return round(float(ece), 4)


def ensure_packages() -> dict[str, str]:
    needed = [("huggingface_hub", "huggingface_hub>=0.25"), ("pyarrow", "pyarrow"), ("transformers", "transformers>=4.51")]
    for mod, spec in needed:
        try:
            __import__(mod)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", spec], check=True)
    import huggingface_hub
    import torch
    import transformers

    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "huggingface_hub": huggingface_hub.__version__,
    }


def extract_numeric_answer(text: str) -> str:
    m = re.search(r"####\s*([-+]?[0-9][0-9.,]*)", text)
    if m:
        s = m.group(1).strip().rstrip(".")
    else:
        m2 = re.search(r"(?:cevap|yanıt|sonuç|toplam)\s*[:=]?\s*([-+]?[0-9][0-9.,]*)", text, re.IGNORECASE)
        if m2:
            s = m2.group(1).strip().rstrip(".")
        else:
            nums = re.findall(r"[-+]?[0-9]+(?:[.,][0-9]+)?", text)
            if not nums:
                return ""
            s = nums[-1].strip().rstrip(".")
    if re.fullmatch(r"[-+]?\d{1,3}(?:\.\d{3})+", s):
        s = s.replace(".", "")
    elif re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})+", s):
        s = s.replace(",", "")
    else:
        s = s.replace(",", ".")
    try:
        v = float(s)
        if abs(v - round(v)) < 1e-6:
            return str(int(round(v)))
        return f"{v:.4f}".rstrip("0").rstrip(".")
    except Exception:
        return s


def load_or_build_v2_cache(
    cache_dir: Path,
    selected_suites: list[str],
    *,
    max_per_suite: int = 0,
    synthetic: bool = False,
) -> dict[str, Any]:
    """Download and deterministically cache selected v2 suites (0 = 100% FULL test sets)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = f"v2_{'full' if max_per_suite <= 0 else f'cap{max_per_suite}'}_{'syn' if synthetic else 'real'}"
    cache_data: dict[str, Any] = {}

    if synthetic:
        for sname in selected_suites:
            if sname in ("mmlu_tr", "arc_easy_tr", "arc_challenge_tr", "hellaswag_tr", "truthfulqa_tr"):
                cache_data[sname] = [
                    {
                        "prompt": f"Soru {i}: Türkiye'nin başkenti neresidir?\nYanıt:",
                        "choices": [" Ankara", " İstanbul", " İzmir", " Bursa"],
                        "gold": 0,
                    }
                    for i in range(6)
                ]
            elif sname == "gsm8k_tr":
                cache_data[sname] = [{"question": f"{i + 2} + 3 kaç eder?", "gold": str(i + 5)} for i in range(4)]
            elif sname == "turblimp":
                cache_data[sname] = [
                    {
                        "good": "Ben bu kitabı dün akşam okudum.",
                        "bad": "Ben bu kitabı dün akşam okudun.",
                        "phenomenon": "subject_agreement" if i < 3 else "anaphor_agreement",
                    }
                    for i in range(6)
                ]
            elif sname == "xcopa_tr":
                cache_data[sname] = [
                    {
                        "premise": "Hava çok soğuktu.",
                        "choice1": "Mont giydi.",
                        "choice2": "Denize girdi.",
                        "question": "effect" if i % 2 == 0 else "cause",
                        "gold": 0,
                    }
                    for i in range(6)
                ]
            elif sname == "belebele_tr":
                cache_data[sname] = [
                    {
                        "passage": "Ankara, Türkiye'nin başkenti ve en kalabalık ikinci şehridir.",
                        "question": "Türkiye'nin başkenti hangisidir?",
                        "choices": ["Ankara", "İzmir", "Antalya", "Bursa"],
                        "gold": 0,
                    }
                    for i in range(6)
                ]
            elif sname == "turkish_bpb":
                cache_data[sname] = list(TR_EFFICIENCY_TEXTS[:4])
        return cache_data

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem

    api = HfApi()
    fs = HfFileSystem()
    rng = random.Random(42)

    def _read_jsonl_files(repo: str, files: list[str]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for rp in sorted(files):
            with fs.open(f"datasets/{repo}/{rp}", "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        obj = json.loads(line)
                        obj["_file"] = rp
                        rows.append(obj)
        return rows

    def _maybe_cap(items: list[Any]) -> list[Any]:
        if max_per_suite > 0 and len(items) > max_per_suite:
            local_rng = random.Random(42)
            idx = list(range(len(items)))
            local_rng.shuffle(idx)
            return [items[i] for i in sorted(idx[:max_per_suite])]
        return items

    for sname in selected_suites:
        cp = cache_dir / f"{tag}_{sname}.json"
        if cp.is_file():
            cache_data[sname] = json.loads(cp.read_text(encoding="utf-8"))
            print(f"[v2-cache] loaded {sname}: {len(cache_data[sname])} items", flush=True)
            continue

        t0 = time.perf_counter()
        if sname == "mmlu_tr":
            files = [f.path for f in api.list_repo_tree("malhajar/mmlu-tr", recursive=True, repo_type="dataset") if "test" in f.path and f.path.endswith(".jsonl")]
            raw = _read_jsonl_files("malhajar/mmlu-tr", files)
            items = []
            for r in raw:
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
                    items.append({"prompt": f"Soru: {q}\nYanıt:", "choices": [f" {str(c).strip()}" for c in ch], "gold": g})
            items = _maybe_cap(items)

        elif sname in ("arc_easy_tr", "arc_challenge_tr"):
            sub_path = "ARC-Easy/test-arc.jsonl" if sname == "arc_easy_tr" else "ARC-Challenge/test-arc.jsonl"
            raw = _read_jsonl_files("malhajar/arc-tr", [sub_path])
            items = []
            for r in raw:
                q = str(r.get("question") or "").strip()
                ch_obj = r.get("choices") or {}
                texts = ch_obj.get("text") if isinstance(ch_obj, dict) else (ch_obj if isinstance(ch_obj, list) else [])
                labels = ch_obj.get("label") if isinstance(ch_obj, dict) else [chr(65 + i) for i in range(len(texts))]
                key = str(r.get("answerKey") or "").strip()
                if not q or not texts or key not in labels:
                    continue
                items.append({"prompt": f"Soru: {q}\nYanıt:", "choices": [f" {str(t).strip()}" for t in texts], "gold": labels.index(key)})
            items = _maybe_cap(items)

        elif sname == "hellaswag_tr":
            items = []
            all_f = [f.path for f in api.list_repo_tree("malhajar/hellaswag-tr", recursive=True, repo_type="dataset") if f.path.endswith(".jsonl")]
            for kw in ("test", "validation"):
                raw = _read_jsonl_files("malhajar/hellaswag-tr", [p for p in all_f if kw in p])
                cand = []
                for r in raw:
                    ctx = str(r.get("ctx") or f"{r.get('ctx_a', '')} {r.get('ctx_b', '')}").strip()
                    ends = r.get("endings") or []
                    lbl = str(r.get("label") if r.get("label") is not None else "").strip()
                    if not ctx or not isinstance(ends, list) or len(ends) < 2 or not lbl.isdigit():
                        continue
                    g = int(lbl)
                    if 0 <= g < len(ends):
                        cand.append({"prompt": ctx, "choices": [f" {str(e).strip()}" for e in ends], "gold": g})
                if cand:
                    items = _maybe_cap(cand)
                    break

        elif sname == "truthfulqa_tr":
            files = sorted(f.path for f in api.list_repo_tree("malhajar/truthful_qa-tr-v0.2", recursive=True, repo_type="dataset") if f.path.endswith(".parquet"))
            items = []
            for rp in files:
                with fs.open(f"datasets/malhajar/truthful_qa-tr-v0.2/{rp}", "rb") as f:
                    for r in pq.read_table(f).to_pylist():
                        q = str(r.get("question") or "").strip()
                        mc1 = r.get("mc1_targets") or {}
                        chs = mc1.get("choices") or []
                        lbls = mc1.get("labels") or []
                        if not q or not chs or 1 not in lbls:
                            continue
                        items.append({"prompt": f"Soru: {q}\nYanıt:", "choices": [f" {str(c).strip()}" for c in chs], "gold": lbls.index(1)})
            items = _maybe_cap(items)

        elif sname == "gsm8k_tr":
            all_g = [f.path for f in api.list_repo_tree("malhajar/gsm8k-tr", recursive=True, repo_type="dataset") if "test" in f.path and f.path.endswith(".jsonl")]
            files = [p for p in all_g if "main" in p.lower()] or all_g
            raw = _read_jsonl_files("malhajar/gsm8k-tr", files)
            items = []
            for r in raw:
                q = str(r.get("question") or "").strip()
                g = extract_numeric_answer(str(r.get("answer") or ""))
                if q and g:
                    items.append({"question": q, "gold": g})
            items = _maybe_cap(items)

        elif sname == "turblimp":
            files = sorted(f.path for f in api.list_repo_tree("juletxara/turblimp", recursive=True, repo_type="dataset") if f.path.endswith(".parquet"))
            items = []
            for rp in files:
                phen_default = Path(rp).stem.split("-00000")[0]
                with fs.open(f"datasets/juletxara/turblimp/{rp}", "rb") as f:
                    rows = pq.read_table(f).to_pylist()
                phen_items = []
                for r in rows:
                    sg = str(r.get("sentence_good") or "").strip()
                    sb = str(r.get("sentence_bad") or "").strip()
                    ph = str(r.get("linguistic_phenomenon") or phen_default).strip()
                    if sg and sb:
                        phen_items.append({"good": sg, "bad": sb, "phenomenon": ph})
                if max_per_suite > 0:
                    cap_p = max(1, max_per_suite // max(1, len(files)))
                    phen_items = phen_items[:cap_p]
                items.extend(phen_items)

        elif sname == "xcopa_tr":
            pq_files = sorted(
                f.path
                for f in api.list_repo_tree("cambridgeltl/xcopa", revision="refs/convert/parquet", recursive=True, repo_type="dataset")
                if ("/tr/" in f.path or f.path.startswith("tr/")) and "test" in f.path and f.path.endswith(".parquet")
            )
            items = []
            for rp in pq_files:
                with fs.open(f"datasets/cambridgeltl/xcopa@refs/convert/parquet/{rp}", "rb") as f:
                    for r in pq.read_table(f).to_pylist():
                        prem = str(r.get("premise") or "").strip()
                        c1 = str(r.get("choice1") or "").strip()
                        c2 = str(r.get("choice2") or "").strip()
                        qtype = str(r.get("question") or "").strip().lower()
                        lbl = int(r.get("label", -1))
                        if prem and c1 and c2 and qtype in ("cause", "effect") and lbl in (0, 1):
                            items.append({"premise": prem, "choice1": c1, "choice2": c2, "question": qtype, "gold": lbl})
            items = _maybe_cap(items)

        elif sname in ("belebele_tr", "turkish_bpb"):
            with fs.open("datasets/facebook/belebele/data/tur_Latn.jsonl", "r", encoding="utf-8") as f:
                raw_b = [json.loads(line) for line in f if line.strip()]
            if sname == "belebele_tr":
                items = []
                for r in raw_b:
                    pas = str(r.get("flores_passage") or "").strip()
                    q = str(r.get("question") or "").strip()
                    chs = [str(r.get(f"mc_answer{i}") or "").strip() for i in (1, 2, 3, 4)]
                    ans = str(r.get("correct_answer_num") or "").strip()
                    if pas and q and all(chs) and ans in ("1", "2", "3", "4"):
                        items.append({"passage": pas, "question": q, "choices": chs, "gold": int(ans) - 1})
                items = _maybe_cap(items)
            else:
                seen_p: set[str] = set()
                items = []
                for r in raw_b:
                    pas = str(r.get("flores_passage") or "").strip()
                    if pas and pas not in seen_p:
                        seen_p.add(pas)
                        items.append(pas)
                items = _maybe_cap(items)
        else:
            raise ValueError(f"Unknown suite: {sname}")

        cp.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
        cache_data[sname] = items
        print(f"[v2-cache] built {sname}: {len(items)} items in {time.perf_counter() - t0:.1f}s", flush=True)

    _ = rng
    return cache_data


def _resolve_model_limits(model: Any, tok: Any) -> tuple[int, int, int, list[int]]:
    cfg = model.config
    max_len = None
    for attr in ("max_position_embeddings", "n_positions", "seq_length", "n_ctx"):
        val = getattr(cfg, attr, None)
        if isinstance(val, int) and val > 0:
            max_len = val
            break
    if max_len is None:
        max_len = 2048
    max_len = min(int(max_len), 4096)

    eos_ids: list[int] = []
    for src in (getattr(model, "generation_config", None), cfg, tok):
        if src is None:
            continue
        raw_eos = getattr(src, "eos_token_id", None)
        if isinstance(raw_eos, int):
            eos_ids = [raw_eos]
            break
        if isinstance(raw_eos, (list, tuple)) and raw_eos:
            eos_ids = [int(x) for x in raw_eos if isinstance(x, int)]
            if eos_ids:
                break
    if not eos_ids:
        eos_ids = [0]

    pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(cfg, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_ids[0]

    bos_id = getattr(tok, "bos_token_id", None)
    if bos_id is None:
        bos_id = getattr(cfg, "bos_token_id", None)
    if bos_id is None:
        bos_id = eos_ids[0]

    return max_len, int(pad_id), int(bos_id), eos_ids


def evaluate_single_model_v2(
    model_id_or_path: str,
    suites: dict[str, Any],
    *,
    device: str,
    batch_size: int = 24,
    synthetic: bool = False,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    print(f"\n[v2-bench] Loading {model_id_or_path} in strict torch.float32 on {device}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id_or_path)
    model = AutoModelForCausalLM.from_pretrained(model_id_or_path, torch_dtype=torch.float32)
    model.to(device)
    model.eval()

    max_len, pad_id, bos_id, eos_ids = _resolve_model_limits(model, tok)
    if tok.pad_token_id is None:
        tok.pad_token_id = pad_id

    unique_params = int(sum(p.numel() for p in model.parameters()))
    seen_ptrs: set[int] = set()
    non_tied = 0
    for p in model.parameters():
        if p.data_ptr() not in seen_ptrs:
            seen_ptrs.add(p.data_ptr())
            non_tied += p.numel()

    tot_chars = sum(len(t) for t in TR_EFFICIENCY_TEXTS)
    tot_bytes = sum(len(t.encode("utf-8")) for t in TR_EFFICIENCY_TEXTS)
    tot_toks = sum(len(tok.encode(t, add_special_tokens=False)) for t in TR_EFFICIENCY_TEXTS)
    tok_eff = {
        "vocab_size": int(getattr(model.config, "vocab_size", len(tok))),
        "chars_per_token": round(tot_chars / max(1, tot_toks), 3),
        "bytes_per_token": round(tot_bytes / max(1, tot_toks), 3),
        "tokens_per_1k_chars": round(1000.0 * tot_toks / max(1, tot_chars), 1),
    }

    def _score_pairs_loglik(pairs: list[tuple[list[int], list[int]]]) -> list[float]:
        """Exact length-sorted micro-batched continuation log-likelihood sum in torch.float32."""
        if not pairs:
            return []
        order = sorted(range(len(pairs)), key=lambda idx: len(pairs[idx][0]) + len(pairs[idx][1]))
        out_scores = [0.0] * len(pairs)
        with torch.inference_mode():
            pos = 0
            n_tot = len(order)
            while pos < n_tot:
                # Dynamic OOM-proof token-budget micro-batching (handles 50K-65K FP32 vocab cleanly on T4)
                first_len = max(2, len(pairs[order[pos]][0]) + len(pairs[order[pos]][1]))
                eff_bs = max(1, min(batch_size, int(3500 // first_len)))
                # Re-check longest sequence in candidate chunk
                end = min(n_tot, pos + eff_bs)
                ml = max(len(pairs[order[j]][0]) + len(pairs[order[j]][1]) for j in range(pos, end))
                eff_bs = max(1, min(eff_bs, int(3500 // max(1, ml))))
                chunk_idx = order[pos : pos + eff_bs]
                pos += len(chunk_idx)

                seqs = [pairs[j][0] + pairs[j][1] for j in chunk_idx]
                ml = max(len(s) for s in seqs)
                inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=device)
                attn = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
                for r_i, s in enumerate(seqs):
                    inp[r_i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                    attn[r_i, : len(s)] = 1
                logits = model(input_ids=inp, attention_mask=attn).logits.float()
                log_p = F.log_softmax(logits[:, :-1, :], dim=-1)
                for r_i, orig_j in enumerate(chunk_idx):
                    p_ids, c_ids = pairs[orig_j]
                    p_len, c_len = len(p_ids), len(c_ids)
                    st = max(0, p_len - 1)
                    en = p_len + c_len - 1
                    tgt = inp[r_i, st + 1 : en + 1]
                    ll = log_p[r_i, st:en, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum().item()
                    out_scores[orig_j] = float(ll)
                del logits, log_p, inp, attn
        return out_scores

    def _eval_mc_items(items: list[dict[str, Any]]) -> dict[str, Any]:
        pairs: list[tuple[list[int], list[int]]] = []
        byte_lens: list[int] = []
        spans: list[tuple[int, int]] = []
        for it in items:
            p_ids = tok.encode(it["prompt"], add_special_tokens=False)
            st = len(pairs)
            for ch in it["choices"]:
                c_ids = tok.encode(ch, add_special_tokens=False)
                if not c_ids:
                    c_ids = [eos_ids[0]]
                budget = max(1, max_len - len(c_ids))
                p_trim = p_ids[-budget:] if len(p_ids) > budget else p_ids
                if not p_trim:
                    p_trim = [bos_id]
                pairs.append((p_trim, c_ids))
                byte_lens.append(max(1, len(ch.strip().encode("utf-8"))))
            spans.append((st, len(pairs)))

        lls = _score_pairs_loglik(pairs)
        raw_flags: list[bool] = []
        norm_flags: list[bool] = []
        confs_norm: list[float] = []
        rand_sum = 0.0
        for it, (st, en) in zip(items, spans):
            k = en - st
            rand_sum += 1.0 / max(1, k)
            raw_s = lls[st:en]
            norm_s = [lls[j] / byte_lens[j] for j in range(st, en)]
            gold = int(it["gold"])
            raw_flags.append(int(np.argmax(raw_s)) == gold)
            pred_n = int(np.argmax(norm_s))
            norm_flags.append(pred_n == gold)
            mx = max(norm_s)
            exps = [math.exp(x - mx) for x in norm_s]
            confs_norm.append(exps[pred_n] / sum(exps))

        n = len(items)
        c_raw = sum(raw_flags)
        c_norm = sum(norm_flags)
        lo_n, hi_n, hw_n = wilson_ci_95(c_norm, n)
        return {
            "n": n,
            "acc": round(c_raw / n, 4),
            "acc_norm": round(c_norm / n, 4),
            "correct_raw": c_raw,
            "correct_norm": c_norm,
            "random_baseline": round(rand_sum / n, 4),
            "ci95_norm": [lo_n, hi_n],
            "ci95_half_width": hw_n,
            "ece_norm": compute_mc_ece(confs_norm, norm_flags),
            "bits_norm_b64": pack_bits(norm_flags),
        }

    def _eval_turblimp(items: list[dict[str, Any]]) -> dict[str, Any]:
        """Official TurBLiMP full-sentence autoregressive log-likelihood minimal-pair scoring."""
        pairs: list[tuple[list[int], list[int]]] = []
        bytes_g: list[int] = []
        bytes_b: list[int] = []
        identical_flags: list[bool] = []
        for it in items:
            g_str, b_str = it["good"], it["bad"]
            identical_flags.append(g_str == b_str)
            g_ids = tok.encode(g_str, add_special_tokens=False)[: max_len - 1] or [eos_ids[0]]
            b_ids = tok.encode(b_str, add_special_tokens=False)[: max_len - 1] or [eos_ids[0]]
            # Standard lm-eval loglikelihood_rolling: prepend [bos/eos] so token 0 is scored!
            pairs.append(([bos_id], g_ids))
            pairs.append(([bos_id], b_ids))
            bytes_g.append(max(1, len(g_str.encode("utf-8"))))
            bytes_b.append(max(1, len(b_str.encode("utf-8"))))

        lls = _score_pairs_loglik(pairs)
        raw_flags: list[bool] = []
        norm_flags: list[bool] = []
        by_phen: dict[str, dict[str, int]] = {}
        for idx, it in enumerate(items):
            ll_g = lls[2 * idx]
            ll_b = lls[2 * idx + 1]
            ok_raw = ll_g > ll_b
            ok_norm = (ll_g / bytes_g[idx]) > (ll_b / bytes_b[idx])
            raw_flags.append(ok_raw)
            norm_flags.append(ok_norm)
            ph = it["phenomenon"]
            st = by_phen.setdefault(ph, {"n": 0, "correct_raw": 0, "correct_norm": 0, "identical": 0})
            st["n"] += 1
            if ok_raw:
                st["correct_raw"] += 1
            if ok_norm:
                st["correct_norm"] += 1
            if identical_flags[idx]:
                st["identical"] += 1

        n = len(items)
        c_raw = sum(raw_flags)
        c_norm = sum(norm_flags)
        n_ident = sum(identical_flags)
        n_non_ident = max(1, n - n_ident)
        c_raw_non_ident = sum(1 for ok, idn in zip(raw_flags, identical_flags) if ok and not idn)
        lo_r, hi_r, hw_r = wilson_ci_95(c_raw, n)

        phen_summary = {}
        for ph in sorted(by_phen):
            st = by_phen[ph]
            phen_summary[ph] = {
                "n": st["n"],
                "acc": round(st["correct_raw"] / st["n"], 4),
                "acc_norm": round(st["correct_norm"] / st["n"], 4),
                "identical_pairs": st["identical"],
            }
        macro_acc = float(np.mean([v["acc"] for v in phen_summary.values()])) if phen_summary else 0.0
        macro_norm = float(np.mean([v["acc_norm"] for v in phen_summary.values()])) if phen_summary else 0.0

        return {
            "n": n,
            "acc": round(c_raw / n, 4),
            "acc_norm": round(c_norm / n, 4),
            "macro_acc": round(macro_acc, 4),
            "macro_acc_norm": round(macro_norm, 4),
            "non_identical_acc": round(c_raw_non_ident / n_non_ident, 4),
            "identical_pairs_upstream": n_ident,
            "correct_raw": c_raw,
            "correct_norm": c_norm,
            "random_baseline": 0.5000,
            "ci95_raw": [lo_r, hi_r],
            "ci95_half_width": hw_r,
            "phenomena": phen_summary,
            "bits_raw_b64": pack_bits(raw_flags),
        }

    def _eval_xcopa_tr(items: list[dict[str, Any]]) -> dict[str, Any]:
        """Official EleutherAI lm-eval xcopa_tr connector scoring (`çünkü` / `bu yüzden`)."""
        mc_items = []
        for it in items:
            prem = it["premise"].strip()
            if prem.endswith("."):
                prem = prem[:-1]
            conn = "çünkü" if it["question"] == "cause" else "bu yüzden"
            mc_items.append(
                {
                    "prompt": f"{prem} {conn}",
                    "choices": [f" {tr_lower_first(it['choice1'])}", f" {tr_lower_first(it['choice2'])}"],
                    "gold": int(it["gold"]),
                }
            )
        res = _eval_mc_items(mc_items)
        # Also record cause vs effect sub-accuracy
        flags = unpack_bits(res["bits_norm_b64"])
        for qtype in ("cause", "effect"):
            sub = [f for f, it in zip(flags, items) if it["question"] == qtype]
            if sub:
                res[f"{qtype}_n"] = len(sub)
                res[f"{qtype}_acc_norm"] = round(sum(sub) / len(sub), 4)
        return res

    def _eval_belebele_tr(items: list[dict[str, Any]]) -> dict[str, Any]:
        """Evaluates BOTH official lm-eval A/B/C/D letter-choice AND Base-friendly Cloze full-option."""
        # 1. Official EleutherAI letter-choice format
        letter_mc = []
        for it in items:
            c1, c2, c3, c4 = it["choices"]
            prompt = f"P: {it['passage']}\nQ: {it['question']}\nA: {c1}\nB: {c2}\nC: {c3}\nD: {c4}\nAnswer:"
            letter_mc.append({"prompt": prompt, "choices": [" A", " B", " C", " D"], "gold": int(it["gold"])})
        res_letter = _eval_mc_items(letter_mc)

        # 2. Cloze full-option format (avoids MCQ letter-format bias in small pretrained Base models)
        cloze_mc = [
            {
                "prompt": f"Metin: {it['passage']}\nSoru: {it['question']}\nYanıt:",
                "choices": [f" {c}" for c in it["choices"]],
                "gold": int(it["gold"]),
            }
            for it in items
        ]
        res_cloze = _eval_mc_items(cloze_mc)
        return {
            "n": res_cloze["n"],
            "acc": res_cloze["acc"],
            "acc_norm": res_cloze["acc_norm"],
            "correct_raw": res_cloze["correct_raw"],
            "correct_norm": res_cloze["correct_norm"],
            "random_baseline": 0.2500,
            "ci95_norm": res_cloze["ci95_norm"],
            "ci95_half_width": res_cloze["ci95_half_width"],
            "ece_norm": res_cloze["ece_norm"],
            "bits_norm_b64": res_cloze["bits_norm_b64"],
            "letter_acc": res_letter["acc"],
            "letter_correct": res_letter["correct_raw"],
            "letter_ci95": wilson_ci_95(res_letter["correct_raw"], res_letter["n"])[:2],
            "letter_bits_b64": res_letter["bits_norm_b64"],
        }

    def _eval_turkish_bpb(passages: list[str]) -> dict[str, Any]:
        """Tokenizer-invariant Bits-Per-Byte (BPB) & Bits-Per-Char (BPC) on held-out FLORES-200 Turkish."""
        tot_nats = 0.0
        tot_bytes = 0
        tot_chars = 0
        tot_tokens = 0
        with torch.inference_mode():
            for p_str in passages:
                ids = tok.encode(p_str, add_special_tokens=False)
                if not ids:
                    continue
                tot_bytes += len(p_str.encode("utf-8"))
                tot_chars += len(p_str)
                tot_tokens += len(ids)
                # Non-overlapping exact context chunks with [bos_id] prefix for chunk 0
                full_seq = [bos_id] + ids
                for st in range(0, len(full_seq) - 1, max_len - 1):
                    seg = full_seq[st : st + max_len]
                    if len(seg) < 2:
                        continue
                    inp = torch.tensor([seg], dtype=torch.long, device=device)
                    logits = model(input_ids=inp).logits.float()
                    loss_sum = F.cross_entropy(logits[0, :-1, :], inp[0, 1:], reduction="sum").item()
                    tot_nats += float(loss_sum)
                    del logits, inp

        bpb = tot_nats / (max(1, tot_bytes) * math.log(2.0))
        bpc = tot_nats / (max(1, tot_chars) * math.log(2.0))
        tok_ppl = math.exp(min(30.0, tot_nats / max(1, tot_tokens)))
        return {
            "n": len(passages),
            "bpb": round(bpb, 4),
            "bpc": round(bpc, 4),
            "byte_ppl": round(2.0**bpb, 4),
            "token_ppl_non_comparable": round(tok_ppl, 2),
            "total_utf8_bytes": tot_bytes,
            "total_chars": tot_chars,
            "total_tokens": tot_tokens,
            "bytes_per_token": round(tot_bytes / max(1, tot_tokens), 3),
            "chars_per_token": round(tot_chars / max(1, tot_tokens), 3),
        }

    def _eval_gsm8k(items: list[dict[str, Any]]) -> dict[str, Any]:
        fewshot = (
            "Soru: Ali'nin 15 elması var. 7 elmasını arkadaşına verdi. Ali'nin kaç elması kaldı?\n"
            "Çözüm: 15 - 7 = 8 elması kaldı.\n#### 8\n\n"
            "Soru: Bir kitabın fiyatı 80 TL'dir. 3 kitap alan biri kaç TL öder?\n"
            "Çözüm: 80 × 3 = 240 TL öder.\n#### 240\n\n"
        )
        gen_max = 160 if not synthetic else 16
        max_prompt_toks = max(32, max_len - gen_max)
        prompts = [f"{fewshot}Soru: {it['question']}\nÇözüm:" for it in items]
        flags: list[bool] = []
        bs_g = min(batch_size, 16)
        with torch.inference_mode():
            for st in range(0, len(prompts), bs_g):
                chunk = prompts[st : st + bs_g]
                enc = [tok.encode(p, add_special_tokens=False)[-max_prompt_toks:] for p in chunk]
                ml = max(len(e) for e in enc)
                inp = torch.full((len(enc), ml), pad_id, dtype=torch.long, device=device)
                attn = torch.zeros((len(enc), ml), dtype=torch.long, device=device)
                for r_i, e in enumerate(enc):
                    inp[r_i, ml - len(e) :] = torch.tensor(e, dtype=torch.long, device=device)
                    attn[r_i, ml - len(e) :] = 1
                out = model.generate(
                    input_ids=inp,
                    attention_mask=attn,
                    max_new_tokens=gen_max,
                    do_sample=False,
                    eos_token_id=eos_ids,
                    pad_token_id=pad_id,
                )
                for r_i in range(len(enc)):
                    gen_txt = tok.decode(out[r_i, ml:].tolist(), skip_special_tokens=True)
                    pred = extract_numeric_answer(gen_txt.split("\nSoru:")[0])
                    gold = str(items[st + r_i]["gold"])
                    flags.append(pred == gold)
        n = len(items)
        c = sum(flags)
        lo, hi, hw = wilson_ci_95(c, n)
        return {
            "n": n,
            "acc": round(c / n, 4),
            "correct": c,
            "random_baseline": 0.0,
            "ci95": [lo, hi],
            "ci95_half_width": hw,
            "bits_b64": pack_bits(flags),
        }

    suite_res: dict[str, Any] = {}
    for sname, data in suites.items():
        ts = time.perf_counter()
        if sname in ("mmlu_tr", "arc_easy_tr", "arc_challenge_tr", "hellaswag_tr", "truthfulqa_tr"):
            suite_res[sname] = _eval_mc_items(data)
            summary_s = f"acc_norm={suite_res[sname]['acc_norm']*100:.2f}% (raw={suite_res[sname]['acc']*100:.2f}%)"
        elif sname == "gsm8k_tr":
            suite_res[sname] = _eval_gsm8k(data)
            summary_s = f"EM={suite_res[sname]['acc']*100:.2f}%"
        elif sname == "turblimp":
            suite_res[sname] = _eval_turblimp(data)
            summary_s = f"acc={suite_res[sname]['acc']*100:.2f}% (norm={suite_res[sname]['acc_norm']*100:.2f}%, non_id={suite_res[sname]['non_identical_acc']*100:.2f}%)"
        elif sname == "xcopa_tr":
            suite_res[sname] = _eval_xcopa_tr(data)
            summary_s = f"acc_norm={suite_res[sname]['acc_norm']*100:.2f}% (raw={suite_res[sname]['acc']*100:.2f}%)"
        elif sname == "belebele_tr":
            suite_res[sname] = _eval_belebele_tr(data)
            summary_s = f"cloze_norm={suite_res[sname]['acc_norm']*100:.2f}% | letter_acc={suite_res[sname]['letter_acc']*100:.2f}%"
        elif sname == "turkish_bpb":
            suite_res[sname] = _eval_turkish_bpb(data)
            summary_s = f"BPB={suite_res[sname]['bpb']:.4f} | BPC={suite_res[sname]['bpc']:.4f} | ch/tok={suite_res[sname]['chars_per_token']:.3f}"
        else:
            raise ValueError(f"Unsupported suite: {sname}")
        suite_res[sname]["sec"] = round(time.perf_counter() - ts, 2)
        print(f"[{model_id_or_path}] {sname:17s} (n={suite_res[sname]['n']:5d}): {summary_s} ({suite_res[sname]['sec']}s)", flush=True)

    res = {
        "model": model_id_or_path,
        "architecture": (getattr(model.config, "architectures", None) or [type(model).__name__])[0],
        "model_type": str(getattr(model.config, "model_type", "unknown")),
        "unique_params": non_tied,
        "total_params": unique_params,
        "max_context_len": max_len,
        "eval_dtype": "float32",
        "device": device,
        "tokenizer_efficiency": tok_eff,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "suites": suite_res,
    }
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return res


def validate_v2_integrity(
    results: list[dict[str, Any]],
    expected_counts: dict[str, int],
    *,
    expected_models: list[str] | None = None,
    full_mode: bool = False,
    synthetic: bool = False,
) -> dict[str, Any]:
    """Strict non-silent integrity gate for v2 benchmark reports."""
    errors: list[str] = []
    req_suites = list(expected_counts.keys())
    if not req_suites:
        errors.append("no suites evaluated")

    for sname, cnt in expected_counts.items():
        if int(cnt) <= 0:
            errors.append(f"suite '{sname}' has 0 expected items")
        elif full_mode and not synthetic and sname in FULL_SUITE_MIN_FLOORS and int(cnt) < FULL_SUITE_MIN_FLOORS[sname]:
            errors.append(f"suite '{sname}' loaded {cnt} items (< full floor {FULL_SUITE_MIN_FLOORS[sname]})")

    if expected_models is not None and len(results) != len(expected_models):
        errors.append(f"expected {len(expected_models)} model results, got {len(results)}")

    succeeded = 0
    failed = 0
    for r in results:
        mid = str(r.get("model", "<unknown>"))
        if r.get("status") == "error" or r.get("error"):
            failed += 1
            errors.append(f"model '{mid}' failed: {r.get('error', 'unknown')}")
            continue
        smap = r.get("suites")
        if not isinstance(smap, dict):
            failed += 1
            errors.append(f"model '{mid}' missing suites")
            continue
        ok = True
        for sname in req_suites:
            se = smap.get(sname)
            if not isinstance(se, dict):
                errors.append(f"model '{mid}' missing suite '{sname}'")
                ok = False
                continue
            got_n = int(se.get("n", -1))
            exp_n = int(expected_counts[sname])
            if got_n != exp_n or got_n <= 0:
                errors.append(f"model '{mid}' suite '{sname}' evaluated n={got_n}, expected n={exp_n}")
                ok = False
            primary_key = "bpb" if sname == "turkish_bpb" else ("acc" if sname in ("gsm8k_tr", "turblimp") else "acc_norm")
            pv = se.get(primary_key)
            if not isinstance(pv, (int, float)) or not math.isfinite(float(pv)):
                errors.append(f"model '{mid}' suite '{sname}' non-finite {primary_key}={pv!r}")
                ok = False
        if ok:
            succeeded += 1
        else:
            failed += 1

    return {
        "passed": len(errors) == 0,
        "expected_counts": {k: int(v) for k, v in expected_counts.items()},
        "models_expected": len(expected_models) if expected_models is not None else len(results),
        "models_succeeded": succeeded,
        "models_failed": failed,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    p = argparse.ArgumentParser(description="Fair & Reproducible Turkish SLM Benchmark Harness v2 (9 Suites + BPB)")
    p.add_argument(
        "--models",
        nargs="+",
        default=[
            "ufakai/ufakzeka-1-base",
            "Nacmirek/Kardelen-v0.1-135M-base",
            "eozer1/turkish-llm-125m",
            "HuggingFaceTB/SmolLM2-135M",
        ],
    )
    p.add_argument("--suites", nargs="+", default=list(ALL_V2_SUITES), choices=list(ALL_V2_SUITES))
    p.add_argument("--out-json", type=str, default="/kaggle/working/fair_benchmark_v2_report.json")
    p.add_argument("--cache-dir", type=str, default="/tmp/fair_tr_eval_v2_cache")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-per-suite", type=int, default=0, help="0 = complete full test sets (recommended)")
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--synthetic", action="store_true")
    args = p.parse_args(argv)

    t_all = time.perf_counter()
    pkg_vers = ensure_packages() if not args.synthetic else {}

    import torch

    device = "cuda" if (torch.cuda.is_available() and not args.allow_cpu) else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"[v2-bench] device={device} ({gpu_name}) | dtype=float32 | suites={args.suites} | models={args.models}", flush=True)

    suites = load_or_build_v2_cache(
        Path(args.cache_dir),
        list(args.suites),
        max_per_suite=args.max_per_suite,
        synthetic=bool(args.synthetic),
    )
    expected_counts = {k: len(suites[k]) for k in args.suites}

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for mid in args.models:
        try:
            r = evaluate_single_model_v2(
                mid,
                suites,
                device=device,
                batch_size=args.batch_size if device == "cuda" else 4,
                synthetic=bool(args.synthetic),
            )
            results.append(r)
        except Exception as exc:
            print(f"[v2-bench] ERROR on {mid}: {type(exc).__name__}: {exc}", flush=True)
            results.append({"model": mid, "status": "error", "error": f"{type(exc).__name__}: {exc}"})
        partial = {
            "status": "running",
            "harness_version": "fair_tr_v2_9suite_bpb_fp32_strict",
            "device": device,
            "gpu_name": gpu_name,
            "packages": pkg_vers,
            "suite_counts": expected_counts,
            "results": results,
        }
        out_path.write_text(json.dumps(partial, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    integrity = validate_v2_integrity(
        results,
        expected_counts,
        expected_models=list(args.models),
        full_mode=(args.max_per_suite <= 0),
        synthetic=bool(args.synthetic),
    )
    final = {
        "status": "ok" if integrity["passed"] else "failed_integrity",
        "harness_version": "fair_tr_v2_9suite_bpb_fp32_strict",
        "seed": 42,
        "eval_dtype": "float32",
        "normalization": "utf8_bytes",
        "device": device,
        "gpu_name": gpu_name,
        "packages": pkg_vers,
        "suite_counts": expected_counts,
        "integrity": integrity,
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
        "results": results,
    }
    out_path.write_text(json.dumps(final, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if not integrity["passed"]:
        msg = "\n[v2-bench] INTEGRITY CHECK FAILED:\n" + "\n".join(f"  - {e}" for e in integrity["errors"])
        print(msg, file=sys.stderr, flush=True)
        print(msg, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
