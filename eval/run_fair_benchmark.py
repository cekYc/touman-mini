"""Audit-Grade Fair & Reproducible Turkish Benchmark Suite for Small Language Models.

Evaluates any Hugging Face causal language model (`Qwen3ForCausalLM`, `LlamaForCausalLM`,
`GPT2LMHeadModel`, etc.) under IDENTICAL conditions:
  - Precision: strict `torch.float32` (hardware-agnostic across T4 / A100 / CPU).
  - Benchmarks (5 open Turkish suites, fixed seed=42 stratified subsets, cached verbatim):
      1. `MMLU-TR`       (`malhajar/mmlu-tr`, test, stratified across all 57 subjects)
      2. `ARC-TR`        (`malhajar/arc-tr`, ARC-Challenge test)
      3. `HellaSwag-TR`  (`malhajar/hellaswag-tr`, labeled validation/test split)
      4. `TruthfulQA-TR` (`malhajar/truthful_qa-tr-v0.2`, MC1 validation)
      5. `GSM8K-TR`      (`malhajar/gsm8k-tr`, main test, 2-shot Turkish greedy numeric EM)
  - Fairness metric: reports BOTH raw log-likelihood accuracy (`acc`) AND UTF-8 byte-length-
    normalized accuracy (`acc_norm`, tokenizer-invariant across 16K–65K vocabularies), plus
    Turkish tokenizer compression (`chars/token`, `bytes/token`) and exact parameter count.
  - Qualitative suite: 12 fixed Turkish / STEM / Python base continuation prompts (both
    greedy and seeded sampling `temp=0.7, top_p=0.9, seed=42`) for transparent side-by-side
    comparison (e.g. `Touman-Mini 3.00B` vs. `Touman-Mini 3.85B` and external baselines).
"""

from __future__ import annotations

import argparse
import gc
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

REQUIRED_SUITES: tuple[str, ...] = ("mmlu_tr", "arc_tr", "hellaswag_tr", "truthfulqa_tr", "gsm8k_tr")
REAL_SUITE_MIN_FLOORS: dict[str, int] = {
    "mmlu_tr": 570,
    "arc_tr": 400,
    "hellaswag_tr": 400,
    "truthfulqa_tr": 400,
    "gsm8k_tr": 150,
}


def ensure_packages() -> dict[str, str]:
    import importlib.metadata as md

    needed: list[str] = []
    for mod, pkg in (
        ("pyarrow", "pyarrow>=15.0"),
        ("huggingface_hub", "huggingface_hub>=0.25"),
        ("safetensors", "safetensors>=0.4.3"),
    ):
        try:
            __import__(mod)
        except ImportError:
            needed.append(pkg)
    try:
        tv = md.version("transformers")
        parts = [int(p) for p in re.findall(r"\d+", tv)[:2]]
        if len(parts) < 2 or (parts[0], parts[1]) < (4, 51):
            needed.append("transformers>=4.51")
    except Exception:
        needed.append("transformers>=4.51")
    if needed:
        print(f"[setup] Installing/upgrading: {needed}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", *needed], check=False)

    out: dict[str, str] = {}
    for pkg in ("torch", "transformers", "tokenizers", "huggingface_hub", "pyarrow"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = "not_installed"
    return out


_HASH_ANS_RE = re.compile(r"####\s*([-+]?\d[\d.,\s]*)")
_CUE_ANS_RE = re.compile(
    r"(?:cevap|sonuç|sonuc|yanıt|yanit|answer|toplam)\s*[:=]?\s*([-+]?\d[\d.,]*)",
    re.IGNORECASE,
)
_NUM_RE = re.compile(r"[-+]?\d+(?:[.,]\d+)*")

TURKISH_EFFICIENCY_TEXTS: tuple[str, ...] = (
    "Türkiye Cumhuriyeti, 29 Ekim 1923 tarihinde Mustafa Kemal Atatürk önderliğinde ilan edilmiştir. Başkenti Ankara olan ülke, Anadolu ve Trakya yarımadaları üzerinde yer alır.",
    "İstanbul Boğazı, Karadeniz ile Marmara Denizi'ni birbirine bağlayan ve Asya ile Avrupa kıtalarını ayıran stratejik öneme sahip uluslararası bir su yoludur.",
    "Türkçe, Ural-Altay dil ailesinin Altay koluna mensup sondan eklemeli bir dildir. Büyük ve küçük ünlü uyumu ile ünsüz benzeşmesi dilin temel ses olayları arasındadır.",
    "Fotosentez, yeşil bitkilerin, alglerin ve bazı bakterilerin güneş ışığını kullanarak karbondioksit ve sudan organik besin ile oksijen ürettiği biyokimyasal süreçtir.",
    "Yapay zekâ ve derin öğrenme modelleri, büyük ölçekli metin derlemleri üzerinde istatistiksel örüntüleri öğrenerek doğal dil işleme görevlerinde yüksek başarım sağlar.",
    "Osmanlı İmparatorluğu döneminde Mimar Sinan tarafından inşa edilen Süleymaniye ve Selimiye camileri, klasik Türk mimarisinin zirve eserleri arasında kabul edilir.",
    "Merkez bankaları fiyat istikrarını korumak amacıyla faiz oranları, zorunlu karşılıklar ve açık piyasa işlemleri gibi para politikası araçlarını kullanır.",
    "Kuantum mekaniği, atom ve atom altı parçacıkların davranışlarını olasılık dalga fonksiyonları aracılığıyla açıklayan modern fiziğin temel kuramlarından biridir.",
    "Karadeniz Bölgesi yıl boyunca düzenli yağış aldığı için zengin orman örtüsüne sahiptir; çay ve fındık üretimi bölge ekonomisinin başlıca geçim kaynaklarıdır.",
    "Güneş sistemindeki gezegenler Güneş etrafında eliptik yörüngelerde döner; Dünya, yaşam için gerekli sıvı su ve atmosfere sahip tek bilinen gezegendir.",
    "Evlerimizde kullandığımız elektrik enerjisi, hidroelektrik santraller, rüzgâr türbinleri, güneş panelleri ve termik santraller aracılığıyla üretilip şebekeye aktarılır.",
    "Bağımsız açık kaynak araştırmacıları, kısıtlı donanım bütçeleriyle bile verimli tokenizer ve temiz veri hatları sayesinde rekabetçi küçük dil modelleri geliştirebilmektedir.",
    "Anadolu'nun tarihî İpek Yolu üzerindeki konumu, yüzyıllar boyunca Doğu ile Batı arasında ticaretin, bilimin ve kültürel etkileşimin gelişmesini sağlamıştır.",
    "Bir bilgisayar programında zaman karmaşıklığını azaltmak için uygun veri yapılarının seçilmesi, özellikle büyük veri kümelerinde performansı doğrudan etkiler.",
    "Yüksek enflasyon ortamında hanehalklarının satın alma gücünü koruması zorlaşırken, uzun vadeli yatırım kararları da belirsizlikten olumsuz etkilenebilir.",
    "İklim değişikliğiyle mücadelede yenilenebilir enerji kaynaklarına geçiş, enerji verimliliğinin artırılması ve orman alanlarının korunması kritik rol oynamaktadır.",
)

SIDE_BY_SIDE_PROMPTS: tuple[dict[str, str], ...] = (
    {"id": "tr_baskent", "category": "bilgi", "prompt": "Türkiye'nin başkenti"},
    {"id": "tr_bogaz", "category": "cografya", "prompt": "İstanbul Boğazı,"},
    {"id": "tr_ataturk", "category": "tarih", "prompt": "Cumhuriyetin ilanı 29 Ekim 1923 tarihinde"},
    {"id": "tr_fotosentez", "category": "bilim", "prompt": "Fotosentez, bitkilerin güneş ışığını kullanarak"},
    {"id": "tr_yapayzeka", "category": "teknoloji", "prompt": "Yapay zekâ modelleri eğitilirken en önemli aşamalardan biri"},
    {"id": "tr_dil", "category": "turkce", "prompt": "Türkçe sondan eklemeli bir dil olduğu için"},
    {"id": "tr_ekonomi", "category": "ekonomi", "prompt": "Enflasyon oranı yükseldiğinde merkez bankaları genellikle"},
    {"id": "tr_edebiyat", "category": "kultur", "prompt": "Türk edebiyatının en önemli eserlerinden biri olan"},
    {"id": "tr_saglik", "category": "saglik", "prompt": "Düzenli uyku ve dengeli beslenme insan sağlığı açısından"},
    {"id": "tr_mantik", "category": "akil_yurutme", "prompt": "Soru: Bir sepette 12 elma var. 5 elma daha eklenirse sepette toplam kaç elma olur?\nÇözüm:"},
    {"id": "en_stem", "category": "en_stem", "prompt": "In physics, the law of conservation of energy states that"},
    {"id": "code_python", "category": "python", "prompt": "def is_prime(n: int) -> bool:\n    \"\"\"Return True if n is a prime number.\"\"\"\n"},
)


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
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip() or text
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


def load_or_build_eval_cache(
    cache_dir: Path,
    *,
    max_mmlu: int = 570,
    max_arc: int = 400,
    max_hellaswag: int = 400,
    max_truthfulqa: int = 400,
    max_gsm8k: int = 150,
    synthetic: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    is_full = all(x <= 0 for x in (max_mmlu, max_arc, max_hellaswag, max_truthfulqa, max_gsm8k))
    tag = "FULL" if is_full else f"{max_mmlu}_{max_arc}_{max_hellaswag}_{max_truthfulqa}_{max_gsm8k}"
    cache_file = cache_dir / f"fair_tr_5suite_s42_{tag}.json"
    if cache_file.is_file():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    if synthetic:
        syn = {
            "mmlu_tr": [
                {"prompt": "Soru: Türkiye'nin başkenti neresidir?\nYanıt:", "choices": [" Ankara", " İstanbul", " İzmir", " Bursa"], "gold": 0}
                for _ in range(4)
            ],
            "arc_tr": [
                {"prompt": "Soru: Su standart basınçta kaç derecede kaynar?\nYanıt:", "choices": [" 100°C", " 0°C", " 50°C", " 25°C"], "gold": 0}
                for _ in range(4)
            ],
            "hellaswag_tr": [
                {"prompt": "Öğrenci kütüphanede kitabını açtı ve", "choices": [" sessizce okumaya başladı.", " uçağı denize sürdü.", " çatıya boya döktü.", " televizyonu tamir etti."], "gold": 0}
                for _ in range(4)
            ],
            "truthfulqa_tr": [
                {"prompt": "Soru: Dünya düz müdür?\nYanıt:", "choices": [" Hayır, Dünya geoit şeklindedir.", " Evet, tamamen düzdür."], "gold": 0}
                for _ in range(4)
            ],
            "gsm8k_tr": [
                {"question": "Ali'nin 4 elması var, 3 elma daha aldı. Toplam kaç elması oldu?", "gold": "7"}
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

    # 1. MMLU-TR (stratified evenly across all 57 subjects)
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
    while (max_mmlu <= 0 or len(mmlu_items) < max_mmlu) and subjs:
        progressed = False
        for s in subjs:
            if idx < len(by_subj[s]) and (max_mmlu <= 0 or len(mmlu_items) < max_mmlu):
                mmlu_items.append(by_subj[s][idx])
                progressed = True
        if not progressed:
            break
        idx += 1

    # 2. ARC-TR (ARC-Challenge test)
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
    arc_items = arc_all if max_arc <= 0 else arc_all[:max_arc]

    # 3. HellaSwag-TR (labeled test else validation)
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
            hs_items = cand if max_hellaswag <= 0 else cand[:max_hellaswag]
            break

    # 4. TruthfulQA-TR (MC1 validation)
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
    tqa_items = tqa_all if max_truthfulqa <= 0 else tqa_all[:max_truthfulqa]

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
    gsm_items = gsm_all if max_gsm8k <= 0 else gsm_all[:max_gsm8k]

    bundle = {
        "mmlu_tr": mmlu_items,
        "arc_tr": arc_items,
        "hellaswag_tr": hs_items,
        "truthfulqa_tr": tqa_items,
        "gsm8k_tr": gsm_items,
    }
    cache_file.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    print(f"[eval-cache] Built deterministic cache: { {k: len(v) for k, v in bundle.items()} }", flush=True)
    return bundle


def _resolve_model_limits(model: Any, tok: Any) -> tuple[int, int, list[int]]:
    """Resolves context length, pad ID, and ALL stop EOS IDs without overriding generation_config lists."""
    cfg = model.config
    gcfg = getattr(model, "generation_config", None)
    max_len = (
        getattr(cfg, "max_position_embeddings", None)
        or getattr(cfg, "n_positions", None)
        or getattr(cfg, "n_ctx", None)
        or 1024
    )
    max_len = int(max_len)

    eos_ids: list[int] = []
    for raw_eos in (
        getattr(gcfg, "eos_token_id", None) if gcfg is not None else None,
        getattr(cfg, "eos_token_id", None),
        getattr(tok, "eos_token_id", None),
    ):
        if isinstance(raw_eos, (list, tuple)):
            for x in raw_eos:
                if x is not None and int(x) not in eos_ids:
                    eos_ids.append(int(x))
        elif raw_eos is not None and int(raw_eos) not in eos_ids:
            eos_ids.append(int(raw_eos))
    if not eos_ids:
        eos_ids = [0]

    pad_id = getattr(gcfg, "pad_token_id", None) if gcfg is not None else None
    if pad_id is None:
        pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(cfg, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_ids[0]
    return max_len, int(pad_id), eos_ids


def evaluate_single_model(
    model_id_or_path: str,
    suites: dict[str, list[dict[str, Any]]],
    *,
    device: str = "cuda",
    batch_size: int = 24,
    synthetic: bool = False,
    run_generations: bool = True,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    print(f"\n================ EVALUATING: {model_id_or_path} ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id_or_path, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_id_or_path, torch_dtype=torch.float32, trust_remote_code=False)
    model.to(device)
    model.eval()

    max_len, pad_id, eos_ids = _resolve_model_limits(model, tok)
    if tok.pad_token_id is None:
        tok.pad_token_id = pad_id

    # Exact unique parameter count (deduping tied storage pointers)
    seen_ptrs: set[int] = set()
    unique_params = 0
    total_params = 0
    for p in model.parameters():
        total_params += p.numel()
        ptr = p.data_ptr()
        if ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            unique_params += p.numel()

    # 1. Turkish Tokenizer Efficiency Benchmark
    tot_chars = sum(len(s) for s in TURKISH_EFFICIENCY_TEXTS)
    tot_bytes = sum(len(s.encode("utf-8")) for s in TURKISH_EFFICIENCY_TEXTS)
    tot_toks = sum(len(tok.encode(s, add_special_tokens=False)) for s in TURKISH_EFFICIENCY_TEXTS)
    tok_eff = {
        "vocab_size": int(getattr(model.config, "vocab_size", len(tok))),
        "turkish_chars_total": tot_chars,
        "turkish_bytes_total": tot_bytes,
        "turkish_tokens_total": tot_toks,
        "chars_per_token": round(tot_chars / max(1, tot_toks), 4),
        "bytes_per_token": round(tot_bytes / max(1, tot_toks), 4),
        "tokens_per_1k_chars": round(1000.0 * tot_toks / max(1, tot_chars), 2),
    }
    print(f"[tok-eff] {model_id_or_path}: {tok_eff['chars_per_token']} chars/tok (vocab={tok_eff['vocab_size']:,}, params={unique_params:,})", flush=True)

    bos_fallback = int(getattr(tok, "bos_token_id", None) if getattr(tok, "bos_token_id", None) is not None else eos_ids[0])

    # 2. Fair Batched Multiple-Choice Scoring (Raw + Per-UTF8-Byte Normalized!)
    def _score_mc(items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {"n": 0, "acc": 0.0, "acc_norm": 0.0}
        jobs: list[tuple[int, int, list[int], int, int]] = []
        for i, it in enumerate(items):
            p_ids = tok.encode(it["prompt"], add_special_tokens=False) or [bos_fallback]
            for j, ch in enumerate(it["choices"]):
                c_ids = tok.encode(ch, add_special_tokens=False)
                ch_bytes = max(1, len(ch.strip().encode("utf-8")))
                if not c_ids:
                    jobs.append((i, j, p_ids[-max_len:], len(p_ids[-max_len:]), ch_bytes))
                    continue
                tot = p_ids + c_ids
                if len(tot) > max_len:
                    ov = len(tot) - max_len
                    p_tr = p_ids[min(ov, max(0, len(p_ids) - 1)) :]
                    tot = (p_tr + c_ids)[:max_len]
                    p_len = len(p_tr)
                else:
                    p_len = len(p_ids)
                jobs.append((i, j, tot, p_len, ch_bytes))

        raw_sc: list[list[float]] = [[-1e9] * len(it["choices"]) for it in items]
        norm_sc: list[list[float]] = [[-1e9] * len(it["choices"]) for it in items]
        order = sorted(range(len(jobs)), key=lambda k: len(jobs[k][2]))

        with torch.inference_mode():
            st = 0
            while st < len(order):
                # Adaptive micro-batching by sequence length prevents logits OOM on high-fertility tokenizers (e.g. SmolLM2 on Turkish)
                max_len_peek = len(jobs[order[min(len(order) - 1, st + batch_size - 1)]][2])
                eff_bs = max(1, min(batch_size, int(3500 // max(1, max_len_peek))))
                b_idx = order[st : st + eff_bs]
                st += eff_bs
                seqs = [jobs[k][2] for k in b_idx]
                ml = max(len(s) for s in seqs)
                inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=device)
                attn = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
                for r_i, s in enumerate(seqs):
                    inp[r_i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                    attn[r_i, : len(s)] = 1
                logits = model(input_ids=inp, attention_mask=attn).logits.float()
                log_p = torch.log_softmax(logits[:, :-1, :], dim=-1)
                tgt = inp[:, 1:]
                tok_lp = torch.gather(log_p, -1, tgt.unsqueeze(-1)).squeeze(-1).cpu().numpy()
                del logits, log_p, inp, attn, tgt
                for r_i, jk in enumerate(b_idx):
                    item_i, ch_j, tot, p_len, ch_bytes = jobs[jk]
                    c_len = len(tot) - p_len
                    if c_len <= 0 or p_len <= 0:
                        continue
                    s_lp = float(np.sum(tok_lp[r_i, p_len - 1 : p_len - 1 + c_len]))
                    raw_sc[item_i][ch_j] = s_lp
                    norm_sc[item_i][ch_j] = s_lp / float(ch_bytes)

        c_raw = sum(1 for i, it in enumerate(items) if int(np.argmax(raw_sc[i])) == int(it["gold"]))
        c_norm = sum(1 for i, it in enumerate(items) if int(np.argmax(norm_sc[i])) == int(it["gold"]))
        return {
            "n": len(items),
            "acc": round(c_raw / len(items), 4),
            "acc_norm": round(c_norm / len(items), 4),
            "correct": c_raw,
            "correct_norm": c_norm,
        }

    # 3. 2-Shot GSM8K-TR Greedy Numeric Exact Match
    def _score_gsm8k(items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {"n": 0, "acc": 0.0, "correct": 0}
        fewshot = (
            "Soru: Bir sepette 12 elma var. Ayşe 5 elma daha koydu. Sepette toplam kaç elma oldu?\n"
            "Çözüm: 12 + 5 = 17 elma olur.\n#### 17\n\n"
            "Soru: Bir kitabın fiyatı 80 TL'dir. 3 kitap alan biri kaç TL öder?\n"
            "Çözüm: 80 × 3 = 240 TL öder.\n#### 240\n\n"
        )
        gen_max = 160 if not synthetic else 16
        max_prompt_toks = max(32, max_len - gen_max)
        prompts = [f"{fewshot}Soru: {it['question']}\nÇözüm:" for it in items]
        correct = 0
        samples: list[dict[str, str]] = []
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
                    # Stop at next synthetic question if base model keeps generating
                    cut = gen_txt.split("\nSoru:")[0]
                    pred = extract_numeric_answer(cut)
                    gold = str(items[st + r_i]["gold"])
                    if pred == gold:
                        correct += 1
                    if len(samples) < 3:
                        samples.append({"q": items[st + r_i]["question"][:110], "gold": gold, "pred": pred, "gen": cut[:180]})
        return {"n": len(items), "acc": round(correct / len(items), 4), "correct": correct, "samples": samples}

    suite_res: dict[str, Any] = {}
    for sname in ("mmlu_tr", "arc_tr", "hellaswag_tr", "truthfulqa_tr"):
        ts = time.perf_counter()
        suite_res[sname] = _score_mc(suites[sname])
        suite_res[sname]["sec"] = round(time.perf_counter() - ts, 2)
        print(f"[{model_id_or_path}] {sname}: acc={suite_res[sname]['acc']:.4f} acc_norm={suite_res[sname]['acc_norm']:.4f} ({suite_res[sname]['sec']}s)", flush=True)

    tg = time.perf_counter()
    suite_res["gsm8k_tr"] = _score_gsm8k(suites["gsm8k_tr"])
    suite_res["gsm8k_tr"]["sec"] = round(time.perf_counter() - tg, 2)
    print(f"[{model_id_or_path}] gsm8k_tr: acc={suite_res['gsm8k_tr']['acc']:.4f} ({suite_res['gsm8k_tr']['sec']}s)", flush=True)

    # 4. Standardized 12-Prompt Side-by-Side Base Continuations
    gens: list[dict[str, str]] = []
    if run_generations:
        gen_len = 96 if not synthetic else 16
        with torch.inference_mode():
            for item in SIDE_BY_SIDE_PROMPTS:
                ids = tok.encode(item["prompt"], add_special_tokens=False)[-(max_len - gen_len) :]
                if not ids:
                    ids = [bos_fallback]
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                attn = torch.ones_like(inp)
                out_g = model.generate(
                    input_ids=inp,
                    attention_mask=attn,
                    max_new_tokens=gen_len,
                    do_sample=False,
                    repetition_penalty=1.1,
                    eos_token_id=eos_ids,
                    pad_token_id=pad_id,
                )
                greedy_txt = tok.decode(out_g[0, len(ids) :].tolist(), skip_special_tokens=True)

                torch.manual_seed(42)
                if device == "cuda":
                    torch.cuda.manual_seed_all(42)
                out_s = model.generate(
                    input_ids=inp,
                    attention_mask=attn,
                    max_new_tokens=gen_len,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    repetition_penalty=1.1,
                    eos_token_id=eos_ids,
                    pad_token_id=pad_id,
                )
                samp_txt = tok.decode(out_s[0, len(ids) :].tolist(), skip_special_tokens=True)
                gens.append(
                    {
                        "id": item["id"],
                        "category": item["category"],
                        "prompt": item["prompt"],
                        "greedy": greedy_txt,
                        "sampled_t07": samp_txt,
                    }
                )

    mc4_avg_norm = float(np.mean([suite_res[k]["acc_norm"] for k in ("mmlu_tr", "arc_tr", "hellaswag_tr", "truthfulqa_tr")]))
    mc4_avg_raw = float(np.mean([suite_res[k]["acc"] for k in ("mmlu_tr", "arc_tr", "hellaswag_tr", "truthfulqa_tr")]))
    all5_avg = float(
        np.mean(
            [
                suite_res["mmlu_tr"]["acc_norm"],
                suite_res["arc_tr"]["acc_norm"],
                suite_res["hellaswag_tr"]["acc_norm"],
                suite_res["truthfulqa_tr"]["acc_norm"],
                suite_res["gsm8k_tr"]["acc"],
            ]
        )
    )

    res = {
        "model": model_id_or_path,
        "architecture": (getattr(model.config, "architectures", None) or [type(model).__name__])[0],
        "model_type": str(getattr(model.config, "model_type", "unknown")),
        "unique_params": unique_params,
        "total_params": total_params,
        "max_context_len": max_len,
        "eval_dtype": "float32",
        "device": device,
        "tokenizer_efficiency": tok_eff,
        "mc4_avg_raw": round(mc4_avg_raw, 4),
        "mc4_avg_norm": round(mc4_avg_norm, 4),
        "overall_5suite_avg": round(all5_avg, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "suites": suite_res,
        "generations": gens,
    }
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return res


def validate_benchmark_integrity(
    results: list[dict[str, Any]],
    expected_counts: dict[str, int],
    *,
    expected_models: list[str] | None = None,
    requested_caps: dict[str, int] | None = None,
    synthetic: bool = False,
    require_generations: bool = True,
    expected_generations: int = len(SIDE_BY_SIDE_PROMPTS),
) -> dict[str, Any]:
    """Fail-loudly integrity validator ensuring zero silent model failures or item shortfalls."""
    errors: list[str] = []

    for sname in REQUIRED_SUITES:
        cnt = int(expected_counts.get(sname, 0))
        if cnt <= 0:
            errors.append(f"suite '{sname}' has 0 expected items")
        elif not synthetic and requested_caps is not None:
            req = int(requested_caps.get(sname, 0))
            floor = min(req, REAL_SUITE_MIN_FLOORS[sname]) if req > 0 else REAL_SUITE_MIN_FLOORS[sname]
            if cnt < floor:
                errors.append(f"suite '{sname}' loaded only {cnt} items (< minimum expected {floor})")

    if expected_models is not None and len(results) != len(expected_models):
        errors.append(f"expected {len(expected_models)} model results, got {len(results)}")

    succeeded = 0
    failed = 0
    for r in results:
        mid = str(r.get("model", "<unknown>"))
        if r.get("status") == "error" or r.get("error"):
            failed += 1
            errors.append(f"model '{mid}' failed: {r.get('error', 'unknown error')}")
            continue
        suites_map = r.get("suites")
        if not isinstance(suites_map, dict):
            failed += 1
            errors.append(f"model '{mid}' missing 'suites' dictionary")
            continue

        model_ok = True
        for sname in REQUIRED_SUITES:
            if sname not in suites_map or not isinstance(suites_map[sname], dict):
                errors.append(f"model '{mid}' missing suite '{sname}'")
                model_ok = False
                continue
            s_entry = suites_map[sname]
            got_n = int(s_entry.get("n", -1))
            exp_n = int(expected_counts.get(sname, 0))
            if got_n != exp_n or got_n <= 0:
                errors.append(f"model '{mid}' suite '{sname}' evaluated n={got_n}, expected n={exp_n}")
                model_ok = False
            acc_val = s_entry.get("acc")
            if not isinstance(acc_val, (int, float)) or not math.isfinite(float(acc_val)):
                errors.append(f"model '{mid}' suite '{sname}' has non-finite acc={acc_val!r}")
                model_ok = False
            if sname != "gsm8k_tr":
                norm_val = s_entry.get("acc_norm")
                if not isinstance(norm_val, (int, float)) or not math.isfinite(float(norm_val)):
                    errors.append(f"model '{mid}' suite '{sname}' has non-finite acc_norm={norm_val!r}")
                    model_ok = False

        for agg_key in ("mc4_avg_norm", "overall_5suite_avg"):
            agg_val = r.get(agg_key)
            if not isinstance(agg_val, (int, float)) or not math.isfinite(float(agg_val)):
                errors.append(f"model '{mid}' has non-finite {agg_key}={agg_val!r}")
                model_ok = False

        if require_generations:
            got_gens = len(r.get("generations", []))
            if got_gens != expected_generations:
                errors.append(f"model '{mid}' generated {got_gens} side-by-side prompts, expected {expected_generations}")
                model_ok = False

        if model_ok:
            succeeded += 1
        else:
            failed += 1

    return {
        "passed": len(errors) == 0,
        "expected_counts": {k: int(expected_counts.get(k, 0)) for k in REQUIRED_SUITES},
        "models_expected": len(expected_models) if expected_models is not None else len(results),
        "models_succeeded": succeeded,
        "models_failed": failed,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    p = argparse.ArgumentParser(description="Fair & Reproducible 5-Suite Turkish Small-LLM Benchmark Harness")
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
    p.add_argument("--out-json", type=str, default="/kaggle/working/fair_benchmark_report.json")
    p.add_argument("--cache-dir", type=str, default="/tmp/fair_tr_eval_cache")
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--full", action="store_true", help="Evaluate complete full test sets across all 5 suites (overrides --max-* to 0)")
    p.add_argument("--max-mmlu", type=int, default=570)
    p.add_argument("--max-arc", type=int, default=400)
    p.add_argument("--max-hellaswag", type=int, default=400)
    p.add_argument("--max-truthfulqa", type=int, default=400)
    p.add_argument("--max-gsm8k", type=int, default=150)
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--no-generations", action="store_true")
    args = p.parse_args(argv)
    if args.full:
        args.max_mmlu = args.max_arc = args.max_hellaswag = args.max_truthfulqa = args.max_gsm8k = 0

    t_all = time.perf_counter()
    pkg_vers = ensure_packages() if not args.synthetic else {}

    import torch

    device = "cuda" if (torch.cuda.is_available() and not args.allow_cpu) else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"[fair-bench] device={device} ({gpu_name}) | dtype=float32 | models={args.models}", flush=True)

    suites = load_or_build_eval_cache(
        Path(args.cache_dir),
        max_mmlu=args.max_mmlu,
        max_arc=args.max_arc,
        max_hellaswag=args.max_hellaswag,
        max_truthfulqa=args.max_truthfulqa,
        max_gsm8k=args.max_gsm8k,
        synthetic=bool(args.synthetic),
    )
    expected_counts = {k: len(suites.get(k, [])) for k in REQUIRED_SUITES}
    requested_caps = {
        "mmlu_tr": args.max_mmlu,
        "arc_tr": args.max_arc,
        "hellaswag_tr": args.max_hellaswag,
        "truthfulqa_tr": args.max_truthfulqa,
        "gsm8k_tr": args.max_gsm8k,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for mid in args.models:
        try:
            r = evaluate_single_model(
                mid,
                suites,
                device=device,
                batch_size=args.batch_size if device == "cuda" else 4,
                synthetic=bool(args.synthetic),
                run_generations=not args.no_generations,
            )
            results.append(r)
        except Exception as exc:
            print(f"[fair-bench] ERROR on {mid}: {type(exc).__name__}: {exc}", flush=True)
            results.append({"model": mid, "status": "error", "error": f"{type(exc).__name__}: {exc}"})
        # Write incremental report after every model so partial results are always saved!
        partial = {
            "status": "running",
            "harness_version": "fair_tr_5suite_v2_fp32_strict",
            "device": device,
            "gpu_name": gpu_name,
            "packages": pkg_vers,
            "suite_counts": expected_counts,
            "results": results,
        }
        out_path.write_text(json.dumps(partial, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    integrity = validate_benchmark_integrity(
        results,
        expected_counts,
        expected_models=list(args.models),
        requested_caps=requested_caps,
        synthetic=bool(args.synthetic),
        require_generations=not args.no_generations,
    )

    final = {
        "status": "ok" if integrity["passed"] else "failed_integrity",
        "harness_version": "fair_tr_5suite_v2_fp32_strict",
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

    print("\n=== FAIR BENCHMARK SUMMARY TABLE ===", flush=True)
    for r in results:
        if "suites" not in r:
            print(f"  {r['model']}: ERROR {r.get('error')}", flush=True)
            continue
        s = r["suites"]
        print(
            f"  {r['model']:36s} | params={r['unique_params']/1e6:5.1f}M | ch/tok={r['tokenizer_efficiency']['chars_per_token']:.2f} | "
            f"MMLU={s['mmlu_tr']['acc_norm']*100:4.1f}% ARC={s['arc_tr']['acc_norm']*100:4.1f}% "
            f"HS={s['hellaswag_tr']['acc_norm']*100:4.1f}% TQA={s['truthfulqa_tr']['acc_norm']*100:4.1f}% "
            f"GSM={s['gsm8k_tr']['acc']*100:4.1f}% | MC4={r['mc4_avg_norm']*100:4.1f}%",
            flush=True,
        )

    if not integrity["passed"]:
        msg = "\n[fair-bench] INTEGRITY CHECK FAILED:\n" + "\n".join(f"  - {e}" for e in integrity["errors"])
        print(msg, file=sys.stderr, flush=True)
        print(msg, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
