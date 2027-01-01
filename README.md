# Touman-Mini-151M

> **A 151M-parameter Turkish language model trained from scratch on 3.85 billion tokens by a 21-year-old computer programming graduate working shifts at a factory in Türkiye.**

[Touman Mini · Resmî proje sayfası / Official project page](https://cekylabs.eraycicek.dev/projeler/touman-mini/)

<p align="center">
  <a href="https://huggingface.co/cekylabs/touman-mini-151m-base"><img src="https://img.shields.io/badge/Hugging_Face-cekylabs%2Ftouman--mini--151m--base-ffd21e.svg" alt="Hugging Face Model" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0" /></a>
  <img src="https://img.shields.io/badge/Parameters-151.0M_Unique-orange.svg" alt="Parameters: 151M" />
  <img src="https://img.shields.io/badge/Architecture-Qwen3ForCausalLM-6f42c1.svg" alt="Qwen3ForCausalLM" />
  <img src="https://img.shields.io/badge/Tokens-3.85B_(3.00B_+_850M_HQ)-00a896.svg" alt="3.85B Tokens" />
  <img src="https://img.shields.io/badge/Tokenizer-64K_Turkish_BPE-2ea043.svg" alt="64K Turkish BPE" />
</p>

<p align="center">
  <strong>English</strong> &nbsp;·&nbsp; <a href="README.tr.md">Türkçe</a> &nbsp;·&nbsp; <a href="TECHNICAL_REPORT.md">Technical Report &amp; +850M Ablation</a> &nbsp;·&nbsp; <a href="REPRODUCIBILITY.md">Reproducibility</a> &nbsp;·&nbsp; <a href="https://huggingface.co/cekylabs/touman-mini-151m-base">Hugging Face</a>
</p>

---

## Why I Built Touman

I'm Eray Çiçek. I'm 21 years old and I live in Türkiye.
I graduated with an associate degree in Computer Programming in 2026. Today, I work shifts on a factory packaging line.

Between shifts, I spend my free time building software and exploring how computers work — from operating systems and programming languages to neural networks. Touman started with a question I couldn't stop thinking about:

**How far could I get building a Turkish language model entirely from scratch, with the resources available to me?**

I trained my own 64K Turkish tokenizer, built the pretraining and mid-training pipeline in pure JAX, prepared billions of tokens of cleaned and decontaminated data, and initialized the model from random weights. **Touman-Mini-151M** is the first published result of that experiment — released under **Ceky Labs** on January 1, 2027 (00:01 TRT) with both checkpoints, the training scripts, the evaluation harness, and the honest technical numbers completely open.

---

## What Changed After Another 850 Million Tokens?

After three billion tokens (`Stage 1`), I asked Touman to complete a sentence beginning with `"İstanbul Boğazı,"`.
It kept repeating the same two words:

> *"İstanbul Boğazı, İstanbul Boğazı, İstanbul Boğazı, İstanbul Boğazı..."*

Another 850 million high-density tokens later (`Stage 2`, bringing the total to `3.85B`), I asked the exact same prompt with greedy decoding (`temperature = 0`). It wrote:

> *"İstanbul Boğazı’nın en dar noktası olan Rumeli Hisarı’nın 150 metre kadar uzağında yer alır. İstanbul Boğazı’nın en dar noktası olan Rumeli Hisarı, İstanbul’un fethinden sonra 1453 yılında inşa edilmiştir..."*

The sentence became far more fluent and grounded in Turkish geography — even though it still got the construction history wrong (Rumeli Fortress was built in 1452, just *before* the conquest). On independent `FLORES-200` Turkish passages, Bits-Per-Byte dropped from **`1.0543` → `1.0333`**.

I kept and published **both checkpoints** inside [`cekylabs/touman-mini-151m-base`](https://huggingface.co/cekylabs/touman-mini-151m-base) (`revision="stage1-3.00b"` and `revision="main"`) so you can load both and inspect the difference yourself.

---

## Quickstart

### 1. Run with Hugging Face `transformers`

Weights map 1-to-1 to native Hugging Face **`Qwen3ForCausalLM`** (`trust_remote_code=False`).

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "cekylabs/touman-mini-151m-base"  # Default (main) = 3.85B; pass revision="stage1-3.00b" for 3.00B
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

inputs = tokenizer("Türkiye'nin başkenti", return_tensors="pt").to(model.device)
# Omit eos_token_id so generation_config.json ([0, 2, 6]) handles document & turn boundaries cleanly.
out = model.generate(**inputs, max_new_tokens=96, do_sample=True, temperature=0.7, top_p=0.9, repetition_penalty=1.1)
print(tokenizer.decode(out[0], skip_special_tokens=True))
```

### 2. Try With Zero Setup (Colab, Kaggle & Local GGUF)

- **Google Colab:** [`notebooks/Touman_Mini_Quickstart_Colab.ipynb`](notebooks/Touman_Mini_Quickstart_Colab.ipynb)
- **Kaggle:** [`notebooks/Touman_Mini_Quickstart_Kaggle.ipynb`](notebooks/Touman_Mini_Quickstart_Kaggle.ipynb)
- **GGUF / Ollama Guide:** [`examples/inference_ollama_gguf.md`](examples/inference_ollama_gguf.md)

---

## Technical Overview & Architecture (`151,024,384` Unique Parameters)

Instead of fine-tuning an English-centric checkpoint or wrapping an opaque training framework, every component was built transparently from scratch in pure JAX / XLA:
- **Custom 64K Turkish-First Byte-Level BPE Tokenizer:** `65,536` vocab (`uint16` exact range), **`5.154 chars/tok`** on independent `FLORES-200` Turkish (`#1` among all compared models) and `5.04 chars/tok` on held-out Turkish web text (`41.1%` fewer tokens than `Qwen3-0.6B`), with 6/6 exact token-ID parity against compiled `llama.cpp` (`qwen2` pre-tokenizer).
- **Auditable Two-Stage Corpus (`3.85B` Tokens):**
  - **Stage 1 (`3.00B` tokens, Chinchilla `20×`):** Clean Turkish web (`FineWeb-2`, `HPLT v2.0`), `Wikipedia-TR`, `FineWeb-Edu` (STEM), and AST-validated `Python` (`Slice 00–02`; web, STEM, and Python shards are strictly disjoint `1.0×` single-pass).
  - **Stage 2 (`+850M` tokens, High-Density Mid-Training Annealing → `3.85B`):** Per-microbatch Bresenham deficit scheduler (`35.298% / 64.702%` actual) uniformly mixing `299,991,040` training positions (`300,137,520` raw stream reads with `seq_len+1` lookahead over `300,046,686` `slice_99` tokens = `100%` coverage + `90,834`-token [`0.030%`] wrap-around) with `549,879,808` positions of disjoint `Slice 03`. Filtered `Wikipedia-TR` (`~200M` corpus) is intentionally upsampled to `~1.9×` cumulative passes across Stages 1+2.
  - **10-Gram Lexical Decontamination:** `Slice 01–03` and `slice_99` (`~74%` of tokens) were filtered against **6/6 open benchmarks (`1,060,954` unique 10-grams; `217` docs dropped)**; `Slice 00` (`~26%`) was filtered against **4/6 suites (`1,047,655` 10-grams; `28` docs dropped)** prior to replacing a `401` TruthfulQA endpoint (full disclosure in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)).

| Component | Specification | Notes |
| --- | --- | --- |
| **Unique Parameters** | **`151,024,384`** | `100.66M` 2D Muon weights · `50.36M` AdamW (tied embedding + 1D norms) |
| **Architecture** | `Qwen3ForCausalLM` | Zero custom code; `bias = False`, `tie_word_embeddings = True` |
| **Vocabulary** | `65,536` (`512 × 128`) | Exact `uint16` shard range; `0..15` ChatML & `<think>` special tokens |
| **Hidden Size (`d_model`)** | `768` (`6 × 128`) | MXU-128 tile-aligned |
| **Layers (`n_layers`)** | `16` | Stacked `jax.lax.scan` body |
| **Attention (GQA 3:1)** | `6` Q heads / `2` KV heads (`d_head = 128`) | Per-head `QK-Norm` (`RMSNorm(128)`) before split-half RoPE (`theta = 50,000`) |
| **MLP (SwiGLU)** | `d_ff = 2,048` (`16 × 128`) | 7 separate 2D projections per layer (`112` Muon matrices total) |
| **Context Length** | `2,048` | Document-boundary `position_ids` reset & `loss_mask = 0` |
| **Stop / EOS Token IDs** | `[0, 2, 6]` | `<\|endoftext\|>`, `<\|im_end\|>`, `<\|doc_sep\|>` |
| **Optimizer & Schedule** | Moonlight Muon (5-step quintic NS) + FP32 AdamW | WSD (`1-sqrt` decay); Stage 1 `peak_lr = 2e-3`, Stage 2 `peak_lr = 6e-4` |

---

## Fair 6-Model Turkish Evaluation — Extended `v2` Full Test Sets (`47,497` Items, `torch.float32`)

All 6 base models are evaluated on **100% full test sets** in strict **`torch.float32`** (`eval/run_fair_benchmark_v2.py`), reporting **UTF-8 byte-normalized accuracy (`acc_norm`)**, exact random baselines, **`TurBLiMP`** (16 Turkish grammatical phenomena), and **tokenizer-invariant `Turkish-BPB`** on 488 independent human-translated `FLORES-200` Turkish passages.

| Model | `MMLU-TR` (`13,985`) | `ARC-Easy` (`2,277`) | `ARC-Chal.` (`1,171`) | `HellaSwag` (`10,041`) | `TruthfulQA` (`817`) | `GSM8K` (`1,318`) | **`TurBLiMP`** (`16,000`) | `XCOPA-TR` (`500`) | `Belebele` Cloze (`900`) | **9-Suite Avg** | **`TR-BPB` ↓** (`488` FLORES) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Random Baseline* | *25.00%* | *25.00%* | *25.00%* | *25.00%* | *~22.6%* | *0.00%* | *50.00%* | *50.00%* | *25.00%* | — | *(lower = better)* |
| **Touman-Mini-151M (3.85B)** | 26.44% | 37.46% | 25.11% | 30.72% | 29.01% | 1.75% | **88.93%** | 53.80% | 30.11% | **35.93%** | **1.0333** |
| **Touman-Mini-151M (3.00B)** | 26.43% | 37.94% | 23.83% | 30.39% | 29.38% | 1.29% | **88.93%** | 53.00% | 30.56% | **35.75%** | **1.0543** |
| Ufakzeka-1 Base (182.5M) | 27.65% | 41.50% | 26.64% | 35.24% | 28.40% | 1.59% | 69.44% | 58.80% | 31.56% | 35.65% | 1.2269 |
| Kardelen-v0.1 Base (135.3M) | 26.46% | 30.39% | 26.47% | 29.65% | 32.68% | 1.14% | 91.96% | 48.40% | 25.89% | 34.78% | 1.0481 |
| Turkish-LLM-125M (124.5M) | 25.93% | 33.95% | 23.40% | 29.23% | 29.74% | 1.75% | 89.36% | 54.40% | 30.56% | 35.37% | 1.1131 |
| SmolLM2-135M Base (134.5M) | 26.01% | 26.66% | 22.89% | 27.99% | 27.17% | 1.29% | 53.12% | 48.80% | 27.56% | 29.05% | 2.2556 |

![Touman-Mini-151M 9-Suite Full Turkish Benchmark Comparison](assets/benchmark_9suite_v2.png)

![Independent FLORES-200 Turkish BPB & Compression Efficiency](assets/turkish_bpb_efficiency.png)

### Continuity Reference — `v1` Stratified Benchmark (`1,920` Items, `seed=42`)

All 6 base models are evaluated with the exact same open script ([`eval/run_fair_benchmark.py`](eval/run_fair_benchmark.py)) in **`torch.float32`**, on the exact same **`1,920` deterministic test items (`seed=42`)**, reporting **UTF-8 byte-normalized accuracy (`acc_norm`)** for fair comparison across vocabulary sizes (`16K`–`65K`).

<!-- BENCHMARK_TABLE_START -->
| Model | Unique Params | Vocab | TR `chars/tok` | `MMLU-TR` (`acc_norm`) | `ARC-TR` (`acc_norm`) | `HellaSwag-TR` (`acc_norm`) | `TruthfulQA-TR` (`acc_norm`) | `GSM8K-TR` (`EM`) | **4-Suite MC Avg** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Touman-Mini-151M Base (3.85B)** | 151.0M | 65,536 | 6.12 | 25.79% | 33.75% | 30.00% | 29.25% | 2.00% | **29.70%** |
| **Touman-Mini-151M Base (3.00B)** | 151.0M | 65,536 | 6.12 | 25.26% | 32.50% | 29.50% | 31.50% | 0.67% | **29.69%** |
| Ufakzeka-1 Base | 182.5M | 40,960 | 6.15 | 25.61% | 35.75% | 34.75% | 27.50% | 1.33% | 30.90% |
| Kardelen-v0.1 135M Base | 135.3M | 16,384 | 5.66 | 24.39% | 27.00% | 29.25% | 34.00% | 2.00% | 28.66% |
| Turkish-LLM-125M | 124.5M | 50,304 | 6.06 | 26.32% | 30.00% | 26.50% | 31.50% | 2.00% | 28.58% |
| SmolLM2-135M Base | 134.5M | 49,152 | 2.00 | 24.56% | 25.00% | 23.75% | 28.25% | 2.00% | 25.39% |
<!-- BENCHMARK_TABLE_END -->

See [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) for the full **`3.00B` vs. `3.85B` ablation study**, paired McNemar `p`-values, `TurBLiMP` 16-phenomenon breakdown, loss/PPL curves, and all 12 side-by-side real Turkish outputs.

---

## What Went Wrong Along the Way

Building a model from scratch rarely goes in a straight line. Rather than hiding the rough edges, here are the real issues I ran into and fixed before release:

- **Compute & Queue Reality:** TPU queues meant waiting days without guarantees, so I shifted training onto Colab Pro `A100-SXM4-40GB` (~`167 CU` across Stage 1 `13.49h` and Stage 2 `3.92h`), while running all data prep (`10.3B` tokens) and full `47,497`-item `FP32` benchmarks on free Kaggle CPU / `T4` GPUs.
- **Stage 2 Data-Mixing Bug Caught Before Launch:** An audit before Stage 2 revealed `sorted(set(...))` in `parse_slice_spec` would have dropped the high-density slice ratio from `35.3%` down to `23.5%`. Replacing shard alternation with a per-microbatch Bresenham deficit scheduler fixed the ratio to `35.298%` — and checkpoint logs still caught a tiny **`90,834`-token (`0.030%`)** wrap-around on `slice_99` due to `seq_len+1` next-token lookahead, which is documented transparently rather than hand-waved away.
- **Missing `<|doc_sep|>` Stop Token & Stale Metadata:** Pretraining packed documents with `<|doc_sep|>` (ID `6`), yet early exports only set `eos_token_id = [0, 2]`. Base stop IDs were unified to `[0, 2, 6]` across `config.json`, `generation_config.json`, `touman_tokenizer_meta.json`, GGUF metadata, and all examples.
- **Benchmark Traps (`ARC` Merge, `GSM8K` Socratic Duplicate, `TurBLiMP` Upstream Pairs):** My first `v1` benchmark accidentally merged `ARC-Easy` and `ARC-Challenge` (`"test" in path`). In `v2`, I split them strictly, restricted `GSM8K-TR` to `main/test-1318.jsonl`, added hard non-silent integrity gates (`exit code 2` on any error or single-question shortfall), and transparently disclosed `20` identical `good == bad` pairs present in upstream `TurBLiMP`.
- **Honest Scale Limits at `151M`:** Multi-step arithmetic (`GSM8K-TR 1.75%`), rare historical dates, and discrete single-suite MC gains over `+850M` tokens (`p > 0.05` on paired McNemar) remain bounded at `151M` parameters. That is exactly why both FP32 checkpoints and `6.00B` untouched tokens (`Slice 04..09`) are preserved for `10B+` continued pretraining.

---

## Repository Structure

```text
touman-mini/
├── assets/                     # High-DPI PNG charts (PPL, 9-suite, TurBLiMP 16, Turkish-BPB)
├── configs/                    # Stage 1 (3B), Stage 2 (3.85B), and future 10B YAML configs
├── eval/                       # Reproducible FP32 v1 & v2 benchmark harnesses, JSONs & chart builder
├── examples/                   # Hugging Face transformers & llama.cpp/Ollama guides
├── notebooks/                  # Zero-install Google Colab & Kaggle quickstart notebooks
├── tokenizer/                  # Frozen 64K Turkish BPE tokenizer & GGUF parity metadata
├── train/                      # Standalone pure-JAX pretraining, mid-training & ChatML SFT runners
├── TECHNICAL_REPORT.md         # Full training metrics, cost log, McNemar stats & +850M ablation
├── REPRODUCIBILITY.md          # Exact reproduction steps & SHA-256 verification
└── LICENSE                     # Apache License 2.0
```

---

## Staged Release Roadmap

- [x] **v0.1 — `Touman-Mini-151M-Base` (`3.85B` + `stage1-3.00b`):** Initial Jan 1, 2027 open-weight release.
- [ ] **`Touman-Mini-151M-Instruct`:** Turkish + `<think>` CoT + Python ChatML SFT release.
- [ ] **`Touman-Mini-151M-GGUF` & `Instruct-GGUF`:** Pre-quantized `F16`, `Q8_0`, `Q4_K_M` + Ollama `Modelfile`.
- [ ] **`Touman-Mini-151M` (`10B+` tokens):** Continued pretraining from preserved FP32 Base checkpoints on untouched `Slice 04..09` (`6.00B+` fresh tokens).

---

## License & Citation

Released under the **[Apache License 2.0](LICENSE)** by **Eray Çiçek / Ceky Labs**.

```bibtex
@misc{cicek2027toumanmini,
  title  = {Touman-Mini-151M: A Turkish-First Small Language Model Built From Scratch in Pure JAX},
  author = {Eray Çiçek and Ceky Labs},
  year   = {2027},
  url    = {https://huggingface.co/cekylabs/touman-mini-151m-base}
}
```

---

> **Built from scratch, between factory shifts.**
> Eray Çiçek, 21 — Ceky Labs
