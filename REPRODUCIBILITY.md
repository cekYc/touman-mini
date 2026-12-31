# Reproducibility Guide — Touman-Mini-151M (`Ceky Labs`)

Every benchmark number, tokenizer efficiency measurement, and training configuration in the Touman-Mini release is designed to be independently verifiable and reproducible.

## 1. Frozen 64K Turkish BPE Tokenizer Integrity

- **File:** `tokenizer/tokenizer.json`
- **SHA-256:** `83a6ca4c19d993f97b5a2e6aa0f957801114bcf58bda5c5f26039dcc223df604`
- **Vocabulary:** `65,536` (`0..65535`, exact `uint16` range; `0..15` reserved special tokens including ChatML `<|im_start|>`/`<|im_end|>` and `<think>`/`</think>`)
- **`llama.cpp` Pre-Tokenizer Parity:** Verified 6/6 exact token ID parity against compiled C++ `llama-tokenize` (`qwen2` pre-tokenizer family, `chkhsh = 800bd6ca...`).

## 2. Exact 6-Model Fair Benchmark Reproduction

All models (`Touman-Mini 3.00B`, `Touman-Mini 3.85B`, `ufakai/ufakzeka-1-base`, `Nacmirek/Kardelen-v0.1-135M-base`, `eozer1/turkish-llm-125m`, `HuggingFaceTB/SmolLM2-135M`) are evaluated under **identical conditions**:
- **Precision:** Strict `torch.float32` (eliminates BF16 vs. FP16 hardware variance across T4/A100/CPU).
- **Normalization:** Both raw log-likelihood (`acc`) and **UTF-8 byte-normalized log-likelihood (`acc_norm`)** are reported so models with vocabulary sizes ranging from `16,384` to `65,536` are compared fairly without tokenizer-fertility bias.
- **Suites & Deterministic Subset Selection (`seed=42`, `1,920` items total):**
  1. `MMLU-TR` (`malhajar/mmlu-tr`, test split — `570` items stratified evenly across all 57 subjects)
  2. `ARC-TR` (`malhajar/arc-tr`, ARC-Challenge test — `400` items)
  3. `HellaSwag-TR` (`malhajar/hellaswag-tr`, labeled validation split — `400` items)
  4. `TruthfulQA-TR` (`malhajar/truthful_qa-tr-v0.2`, MC1 validation — `400` items)
  5. `GSM8K-TR` (`malhajar/gsm8k-tr`, main test — `150` items, 2-shot Turkish prompt, greedy numeric EM)

Reproduce the full comparison with one command:

```bash
pip install -e ".[eval]"
python eval/run_fair_benchmark.py \
  --models \
    cekylabs/touman-mini-151m-base \
    ufakai/ufakzeka-1-base \
    Nacmirek/Kardelen-v0.1-135M-base \
    eozer1/turkish-llm-125m \
    HuggingFaceTB/SmolLM2-135M \
  --out-json fair_benchmark_repro.json
```

### 2.1 Extended `v2` Full Test-Set Benchmark (`47,497` Items — 9 Suites + `Turkish-BPB`)

To eliminate subsampling variance, strictly separate `ARC-Easy-TR` and `ARC-Challenge-TR`, and measure native Turkish grammar, causal reasoning, reading comprehension, and tokenizer-invariant language modeling, run `eval/run_fair_benchmark_v2.py`:

- **`MMLU-TR`** (`malhajar/mmlu-tr`, test: `13,985`, random `25.0%`)
- **`ARC-Easy-TR`** (`malhajar/arc-tr`, `ARC-Easy/test-arc.jsonl`: `2,277` valid items, random `25.0%`)
- **`ARC-Challenge-TR`** (`malhajar/arc-tr`, `ARC-Challenge/test-arc.jsonl`: `1,171`, random `25.0%`)
- **`HellaSwag-TR`** (`malhajar/hellaswag-tr`, validation: `10,041`, random `25.0%`)
- **`TruthfulQA-TR`** (`malhajar/truthful_qa-tr-v0.2`, MC1: `817`, exact random `22.6%`)
- **`GSM8K-TR`** (`malhajar/gsm8k-tr`, `main/test-1318.jsonl`: `1,318`, random `0.0%`)
- **`TurBLiMP`** (`juletxara/turblimp`, 1:1 mirror of `ezgibasar/TurBLiMP`: `16,000` minimal pairs across all 16 grammatical phenomena; `20` identical upstream pairs disclosed transparently; random `50.0%`)
- **`XCOPA-TR`** (`cambridgeltl/xcopa`, `tr/test`: `500`, EleutherAI Turkish connectors `çünkü` / `bu yüzden` with Turkish-safe lowercasing `I→ı, İ→i`; random `50.0%`)
- **`Belebele-TR`** (`facebook/belebele`, `tur_Latn`: `900`; reports both official `A/B/C/D` letter-choice and Base-friendly Cloze `acc_norm`; random `25.0%`)
- **`Turkish-BPB`** (`488` unique human-translated `FLORES-200` Turkish passages from `Belebele-TR`; mathematically tokenizer-invariant Bits-Per-Byte)

```bash
python eval/run_fair_benchmark_v2.py \
  --models cekylabs/touman-mini-151m-base \
  --out-json fair_benchmark_v2_repro.json
```

All pre-computed verified JSON artifacts (`baselines_4models_fp32.json`, `baselines_4models_full_fp32.json`, `baselines_4models_v2_new6_fp32.json`, `touman_3b_v2_full_fp32.json`, `touman_3_85b_v2_full_fp32.json`) and chart/McNemar builder (`eval/build_v2_release_artifacts.py`) are included in this repository.

## 3. Auditable Data Disjointness & Decontamination Protocol

Rather than making blanket unverified claims, we publish the exact manifest accounting across all training slices (`Slice 00..03` + `slice_99`):

- **Disjoint Shards vs. Deliberate Wikipedia Upsampling:**
  - `FineWeb-2 (tur_Latn)`, `HPLT v2.0 (tur_Latn)`, `FineWeb-Edu`, and `AST-validated Python` use strictly disjoint source parquet shard offsets across `Slice 00..03` and `slice_99` (**`1.0×` single-pass**).
  - Filtered `Wikipedia-TR` (`~200M` corpus) accounts for `225.05M` tokens in `Slice 00–02`, `111.79M` in `slice_99`, and `~41.3M` in the consumed portion of `Slice 03` (`~378M` total ≈ **`~1.9×` cumulative encyclopedic upsampling**, within standard `<=3×` limits).
  - Within Stage 2 (`+850M` tokens, `1,621` steps), the per-microbatch Bresenham deficit scheduler (`--slice-weights 0.353,0.647`; actual `35.298% / 64.702%`) consumed `299,991,040` training positions (`300,137,520` raw stream reads including `+1` next-token lookahead per sequence across `9,155` microbatches) over `300,046,686` available `slice_99` tokens — **`100%` coverage with a `90,834`-token (`0.030%`, ~2.8 microbatches) wrap-around** (`1.0003×`, `epochs_completed = 1`) — and `549,879,808` positions from disjoint `Slice 03` (`epochs_completed = 0`).
- **Turkish-Case-Aware (`İ→i`, `I→ı`) 10-Gram Lexical Decontamination:**
  - `Slice 01`, `Slice 02`, `Slice 03`, and `slice_99` (`~74%` of the `3.85B` training budget) were filtered against **6/6 open benchmark suites (`1,060,954` unique 10-grams:** `MMLU-TR`, `ARC-TR`, `GSM8K-TR`, `HellaSwag-TR`, `TruthfulQA-TR`, `TruthfulQA-EN`), dropping **`61 + 46 + 86 + 24 = 217`** contaminated documents before tokenization.
  - `Slice 00` (`~26%` of total tokens) was filtered against **4/6 suites (`1,047,655` unique 10-grams:** `MMLU-TR`, `ARC-TR`, `GSM8K-TR`, `HellaSwag-TR`; **`28`** documents dropped) prior to replacing a `401`-gated TruthfulQA URL with open `malhajar/truthful_qa-tr-v0.2` and `truthfulqa/truthful_qa` for `Slice 01..09`, `slice_99`, and `SFT`.
  - **Scope Caveat:** 10-gram lexical filtering removes verbatim 10-word overlaps prior to tokenization; it does not claim to remove short paraphrases or semantic equivalents. Active pretraining decontamination covered the 6 core suites listed above; `TurBLiMP`, `XCOPA-TR`, and `Belebele-TR` were introduced post-training as zero-tuning external linguistic, causal, and reading evaluations.
- **Strict Benchmark Integrity Enforcement:** `eval/run_fair_benchmark.py` verifies every model completed without error, every suite evaluated the exact expected item count (`n == expected_counts[suite] > 0`), and all scores are finite; any failure exits with non-zero status code `2` and marks `status: "failed_integrity"`.

## 4. Training & Continued Pretraining (`3.00B → 3.85B → 10B+`)

- **Stage 1 (`3.00B` tokens):** `train/run_touman_mini_train.py` with `--slices 0-2 --target-tokens 3000000000 --peak-lr 2e-3 --microbatch 16 --grad-accum 16 --ce-chunk 256` (`5,722` steps, WSD `warmup=286, stable=4292, decay=1144`).
- **Stage 2 (`+850M` high-density mid-training → `3.85B`):** `--init-weights-from <3B_fp32_ckpt> --slices 99,3 --slice-weights 0.353,0.647 --target-tokens 850000000 --peak-lr 6e-4 --warmup-steps 100 --decay-steps 1521` (`1,621` steps, per-microbatch Bresenham deficit scheduler at `35.298%` HQ across all `1,621` steps: `100%` of `slice_99` + `90,834`-token [`0.030%`] wrap-around due to `seq_len+1` lookahead).
- **Published Checkpoint Revisions:** Both `3.85B` (`revision="main"`) and `3.00B` (`revision="stage1-3.00b"`) BF16 weights with `[0, 2, 6]` Base EOS are published in `cekylabs/touman-mini-151m-base` so the entire `3.00B → 3.85B` ablation is independently reproducible.
- **Full Test-Set Evaluation:** Pass `--full` to `eval/run_fair_benchmark.py` to evaluate 100% of all 5 test suites (**`29,609` items total:** `MMLU-TR 13,985`, `ARC-TR 3,448`, `HellaSwag-TR 10,041`, `TruthfulQA-TR 817`, `GSM8K-TR 1,318`) without subsampling. Pre-computed verified FP32 external baseline files are included in `eval/baselines_4models_fp32.json` (`1,920` stratified) and `eval/baselines_4models_full_fp32.json` (`29,609` full test sets).
- **Future `10B+` Continuation:** Both `3.00B` and `3.85B` Base FP32 master checkpoints (`safetensors` + cursor metadata) are preserved separately so future runs can warm-start cleanly on untouched `Slice 04..09` (`6.00B` fresh tokens) and beyond.
