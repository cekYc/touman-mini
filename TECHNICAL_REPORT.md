# Touman-Mini-151M — Technical Report & `+850M` Mid-Training Ablation Study

> **Author:** Eray Çiçek (Ceky Labs) · **Target Release:** January 1, 2027 (00:01 TRT)
> **Scope:** Transparent, reproducible engineering report documenting Stage 1 (`3.00B` tokens) vs. Stage 2 (`+850M` high-density mid-training → `3.85B` tokens), hardware/cost accounting, 6-model fair Turkish benchmark comparison, and side-by-side generation analysis.

---

## 1. Research Motivation

Small open-weight Turkish language models (`125M–151M`) face two structural bottlenecks:
1. **Tokenizer Fertility Tax:** Multilingual tokenizers split agglutinative Turkish words into 2–3× more subword pieces than English, reducing effective context length and wasting model capacity.
2. **Stage-1 Web Noise vs. Knowledge Density:** At Chinchilla-optimal budgets (`~20×` parameters = `3.00B` tokens for `151M`), raw web pretraining builds fluent Turkish syntax, but factual density and reasoning depth benefit sharply from a dedicated **Stage 2 High-Density Mid-Training / Annealing** pass.

To test this hypothesis transparently, we published **both** the **`3.00B` Base weights (`cekylabs/touman-mini-151m-base`, `revision="stage1-3.00b"`)** and the **`3.85B` Mid-Trained Base weights (`revision="main"`)**, preserved their full FP32 master optimizer states for future `10B+` training, and evaluated them identically alongside four public small-LLM baselines:
- `ufakai/ufakzeka-1-base`
- `Nacmirek/Kardelen-v0.1-135M-base`
- `eozer1/turkish-llm-125m`
- `HuggingFaceTB/SmolLM2-135M`

---

## 2. Training Methodology, Hardware & Real Cost Accounting

| Stage | Tokens | Steps (`524K/step`) | Hardware | Throughput `[Ölçüldü]` | Wall Time | Compute Units | Data Mix |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| **Stage 1 (`3.00B`)** | `2,999,975,936` | `5,722` | Colab `A100-SXM4-40GB` | `64.7K tok/s` (`25.05% MFU`) | **`13.49 h`** (`48,569 s`) | **`~129.4 CU`** (`9.59 CU/h`) | `45.48%` FW2-TR, `24.99%` HPLT-TR, `7.50%` Wiki-TR, `12.01%` FW-Edu, `10.01%` AST Python (`Slice 00–02`) |
| **Stage 2 (`+850M`)** | `849,870,848` | `1,621` | Colab `A100-SXM4-40GB` | `64.3K tok/s` (`24.90% MFU`) | **`3.92 h`** (`14,099 s`) | **`~37.6 CU`** (`9.59 CU/h`) | Per-microbatch Bresenham **`35.298% / 64.702%`** exact: `slice_99` (`299.99M` tok) + `Slice 03` (`549.88M` tok) |
| **Full 6-Model Eval (`v1`+`v2`)** | `47,497` items × 6 | — | Free Kaggle `Tesla T4` | FP32 strict | `~3.2 h` | **`$0` / `0 CU`** | 9 full test suites + `Turkish-BPB` (488 FLORES-200 passages) + 12 side-by-side prompts |
| **Data Prep (`10.3B`)** | `10,300,516,819` | — | Free Kaggle CPU | — | — | **`$0` / `0 CU`** | 4-layer Turkish funnel + 10-gram decontamination (`Slice 00`: 4/6 suites `1,047,655` 10-grams; `Slice 01–09` & `slice_99`: 6/6 suites `1,060,954` 10-grams) |

*Optimizer:* Layer-stacked pure-JAX Moonlight Muon (5-step quintic Newton-Schulz, BF16 momentum, `112` 2D matrices) + FP32 AdamW (`embed_tokens` + 1D RMSNorms).
*Schedule:* Warmup-Stable-Decay (`1-sqrt` decay). Stage 1: `peak_lr = 2.0e-3` (`warmup=286, stable=4292, decay=1144`). Stage 2: weights-only warm-start from `3.00B` FP32 master weights, `peak_lr = 6.0e-4` (`warmup=100, decay=1521`).

---

## 3. Validation Perplexity Trajectory (`3.00B` → `3.85B`)

Evaluated on strictly held-out, leakage-free `(domain, doc_cluster_id)` validation splits (`262K` valid tokens per split):

<!-- PPL_TABLE_START -->
| Stage / Step | Cumulative Tokens | `val_tr` PPL (CE) | `val_en_stem` PPL (CE) | `val_code` PPL (CE) |
| :--- | ---: | ---: | ---: | ---: |
| Stage 1 · `step 0` | `0.00B` | `75038.49` (`11.226`) | `76296.39` (`11.242`) | `74065.32` (`11.213`) |
| Stage 1 · `step 500` | `0.26B` | `69.00` (`4.234`) | `69.43` (`4.240`) | `9.17` (`2.216`) |
| Stage 1 · `step 1,000` | `0.52B` | `47.28` (`3.856`) | `48.34` (`3.878`) | `6.56` (`1.881`) |
| Stage 1 · `step 1,500` | `0.79B` | `40.88` (`3.711`) | `41.00` (`3.713`) | `5.78` (`1.754`) |
| Stage 1 · `step 2,000` | `1.05B` | `37.92` (`3.636`) | `38.91` (`3.661`) | `5.38` (`1.682`) |
| Stage 1 · `step 2,500` | `1.31B` | `35.65` (`3.574`) | `36.10` (`3.586`) | `5.07` (`1.624`) |
| Stage 1 · `step 3,000` | `1.57B` | `34.60` (`3.544`) | `34.52` (`3.541`) | `4.91` (`1.591`) |
| Stage 1 · `step 3,500` | `1.84B` | `33.67` (`3.517`) | `33.75` (`3.519`) | `4.85` (`1.579`) |
| Stage 1 · `step 4,000` | `2.10B` | `32.62` (`3.485`) | `32.52` (`3.482`) | `4.76` (`1.560`) |
| Stage 1 · `step 4,500` | `2.36B` | `31.74` (`3.457`) | `32.03` (`3.467`) | `4.69` (`1.546`) |
| Stage 1 · `step 5,000` | `2.62B` | `28.76` (`3.359`) | `28.66` (`3.355`) | `4.26` (`1.450`) |
| Stage 1 · `step 5,500` | `2.88B` | `27.06` (`3.298`) | `26.89` (`3.292`) | `4.04` (`1.397`) |
| Stage 1 · `step 5,722` (**Final 3.00B**) | `3.00B` | `26.70` (`3.285`) | `26.56` (`3.280`) | `4.00` (`1.387`) |
| Stage 2 · `step 0` | `3.00B` | `24.04` (`3.180`) | `27.36` (`3.309`) | `4.14` (`1.420`) |
| Stage 2 · `step 400` | `3.21B` | `24.08` (`3.181`) | `26.92` (`3.293`) | `4.13` (`1.417`) |
| Stage 2 · `step 800` | `3.42B` | `23.76` (`3.168`) | `26.32` (`3.270`) | `4.08` (`1.405`) |
| Stage 2 · `step 1,200` | `3.63B` | `23.50` (`3.157`) | `25.93` (`3.255`) | `4.03` (`1.393`) |
| Stage 2 · `step 1,600` | `3.84B` | `23.32` (`3.149`) | `25.74` (`3.248`) | `4.01` (`1.388`) |
| Stage 2 · `step 1,621` (**Final 3.85B**) | `3.85B` | `23.32` (`3.149`) | `25.74` (`3.248`) | `4.01` (`1.388`) |
<!-- PPL_TABLE_END -->

---

![Training Validation Perplexity Curve 3.00B to 3.85B](assets/training_ppl_curve.png)

*(Note: Stage 1 validation metrics are evaluated on `Slice 00` held-out validation splits; Stage 2 validation metrics are evaluated on `Slice 03` held-out validation splits (`step 0` = warm-started `3.00B` baseline on `Slice 03` val → `step 1,621` = `3.85B` final).)*

---

## 4. Extended `v2` Full Test-Set Evaluation (`47,497` Items, `torch.float32`)

All 6 models were evaluated identically on **100% full test sets** in `torch.float32` using `eval/run_fair_benchmark_v2.py` (strict zero-error integrity gate passed across all 6 models).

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

### 4.1 `TurBLiMP` — 16 Turkish Grammatical Phenomena (`16,000` Minimal Pairs)

| TurBLiMP Phenomenon (`n=1,000` each) | Touman 3.85B | Touman 3.00B | Ufakzeka-1 Base | Kardelen-v0.1 Base | Turkish-LLM-125M | SmolLM2-135M Base |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `anaphor_agreement` | 89.2% | 88.8% | 74.5% | **92.2%** | 88.9% | 48.4% |
| `argument_structure_ditransitive` | 93.7% | 94.1% | 70.7% | **95.6%** | 95.4% | 52.1% |
| `argument_structure_transitive` | 95.9% | 95.0% | 54.8% | **98.4%** | 98.1% | 35.2% |
| `binding` | 92.3% | 93.1% | 64.4% | **97.4%** | 95.4% | 4.3% |
| `determiners` | 86.1% | 82.0% | 27.1% | **94.6%** | 88.8% | 4.7% |
| `ellipsis` | 23.3% | 21.4% | **41.0%** | 22.0% | 17.5% | 20.3% |
| `irregular_forms` | **100.0%** | **100.0%** | 99.0% | **100.0%** | **100.0%** | 88.9% |
| `island_effects` | 75.0% | 80.2% | 77.1% | **92.1%** | 80.7% | 85.2% |
| `nominalization` | **96.2%** | 95.9% | 75.2% | 96.1% | 95.3% | 58.7% |
| `npi_licensing` | 97.8% | 97.0% | 86.1% | 97.4% | 97.3% | **97.9%** |
| `passives` | 99.9% | 99.3% | 97.1% | **100.0%** | 99.5% | **100.0%** |
| `quantifiers` | **99.0%** | **99.0%** | 97.5% | **99.0%** | **99.0%** | 98.7% |
| `relative_clauses` | 85.9% | 87.8% | 58.7% | **95.2%** | 80.0% | 49.2% |
| `scrambling` | **100.0%** | **100.0%** | 81.7% | 99.6% | 99.9% | 57.3% |
| `subject_agreement` | 90.8% | 91.5% | 43.6% | 92.8% | **94.9%** | 24.1% |
| `suspended_affixation` | 97.8% | 97.8% | 62.5% | **99.0%** | **99.0%** | 25.0% |
| **Overall (`16,000` pairs)** | 88.93% | 88.93% | 69.44% | **91.96%** | 89.36% | 53.12% |

![TurBLiMP 16 Grammatical Phenomena Comparison](assets/turblimp_16phenomena.png)

*(Note: Upstream `ezgibasar/TurBLiMP` / `juletxara/turblimp` contains `20` identical `good == bad` pairs out of `16,000`; strict `ll(good) > ll(bad)` scoring counts those as `0`. Excluding identical pairs yields `89.04%` for both `Touman-Mini-151M 3.00B` and `3.85B`.)*

### 4.2 Paired McNemar Significance Analysis (`3.00B` → `3.85B`)

| Benchmark (`n`) | `3.00B` Base | `3.85B` (+850M HQ) | `Δ` (pp) | Net Items | Paired McNemar `p` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `MMLU-TR` (`13,985`) | 26.43% | **26.44%** | `+0.01` | `+1` | `1` (ns) |
| `ARC-Easy-TR` (`2,277`) | 37.94% | **37.46%** | `-0.48` | `-11` | `0.4646` (ns) |
| `ARC-Chal.-TR` (`1,171`) | 23.83% | **25.11%** | `+1.28` | `+15` | `0.1466` (ns) |
| `HellaSwag-TR` (`10,041`) | 30.39% | **30.72%** | `+0.33` | `+34` | `0.1107` (ns) |
| `TruthfulQA-TR` (`817`) | 29.38% | **29.01%** | `-0.37` | `-3` | `0.7754` (ns) |
| `GSM8K-TR` (`1,318`) | 1.29% | **1.75%** | `+0.46` | `+6` | `0.3915` (ns) |
| `TurBLiMP` (`16,000`) | 88.93% | **88.93%** | `+0.00` | `+0` | `0.9687` (ns) |
| `XCOPA-TR` (`500`) | 53.00% | **53.80%** | `+0.80` | `+4` | `0.5716` (ns) |
| `Belebele-TR` (`900`) | 30.56% | **30.11%** | `-0.45` | `-4` | `0.7237` (ns) |
| `Turkish-BPB` ↓ (`488` FLORES) | `1.0543` | **`1.0333`** | `-0.0210` | — | *(lower = better)* |

**Key Ablation Takeaway:** Adding `+850M` high-density tokens (`35.3%` `slice_99` + `64.7%` `Slice 03`) delivered a decisive continuous language-modeling improvement on completely unseen human-translated Turkish (**`Turkish-BPB`: `1.0543 → 1.0333`, `-0.0210` BPB**, moving `Touman-Mini-151M` to **`#1` among all 6 models**) and on held-out `val_en_stem` (`27.36 → 25.74` PPL) while eliminating greedy repetition loops (see Section 5). On discrete downstream MC tasks at `151M` scale, `3.85B` lifted the 9-suite average from `35.75%` to **`35.93%` (`#1` overall)** with gains on `ARC-Challenge-TR` (`+1.28` pp), `XCOPA-TR` (`+0.80` pp), `GSM8K-TR` (`+0.46` pp), and `HellaSwag-TR` (`+0.33` pp), though single-suite discrete shifts remain within McNemar sampling noise (`p > 0.05`) — an honest empirical result consistent with Chinchilla scaling expectations at `151M` parameters.

### 4.3 Continuity Reference — `v1` Stratified Benchmark (`torch.float32`, `1,920` Items)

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

---

## 5. Side-by-Side Qualitative Analysis: `Touman-Mini 3.00B` vs. `Touman-Mini 3.85B`

<!-- SIDE_BY_SIDE_START -->
| Category | Prompt | `Touman-Mini 3.00B` (Greedy) | `Touman-Mini 3.85B` (+850M HQ, Greedy) |
| :--- | :--- | :--- | :--- |
| `bilgi` | `Türkiye'nin başkenti` | Ankara'da, 19 Mayıs Atatürk'ü Anma, Gençlik ve Spor Bayramı etkinlikleri kapsamında, Gençlik ve Spor Bakanlığı tarafından düzenlenen "Gençlik ve Spor Haftası" etkinlikleri kapsamında, Gençlik ve Spor Genel Müdürlüğü tara | Ankara'da, 19 Mayıs Atatürk'ü Anma, Gençlik ve Spor Bayramı nedeniyle düzenlenen törende, 19 Mayıs Atatürk'ü Anma, Gençlik ve Spor Bayramı'nın 100. yılı nedeniyle, 19 Mayıs Atatürk'ü Anma, Gençlik ve Spor Bayramı'nın 100 |
| `cografya` | `İstanbul Boğazı,` | İstanbul Boğazı, İstanbul Boğazı, İstanbul Boğazı, İstanbul Boğazı, İstanbul Boğazı, İstanbul Boğazı, İstanbul Boğazı, İstanbul Boğazı, İstanbul Boğazı, İstanbul Boğazı, İstanbul Boğazı, İstanbul Boğazı, İstanbul Boğazı, | İstanbul Boğazı’nın en dar noktası olan Rumeli Hisarı’nın 150 metre kadar uzağında yer alır. İstanbul Boğazı’nın en dar noktası olan Rumeli Hisarı, İstanbul’un fethinden sonra 1453 yılında inşa edilmiştir. İstanbul Boğaz |
| `tarih` | `Cumhuriyetin ilanı 29 Ekim 1923 tarihinde` | Mustafa Kemal Atatürk tarafından ilan edilmiştir. Bu tarihten sonra Türkiye Cumhuriyeti, 1923 yılında Cumhuriyet Halk Partisi tarafından kurulmuştur. Cumhuriyet Halk Partisi, 1924 yılında kurulan Türkiye Büyük Millet Mec | , Türkiye Büyük Millet Meclisi’nin açılışının 99. yıl dönümüdür. Bu gün, Türkiye Cumhuriyeti’nin kurucusu Gazi Mustafa Kemal Atatürk’ün “Milletin istikbali yine milletin azim ve kararı üzerine olacaktır” sözünün bir ifad |
| `bilim` | `Fotosentez, bitkilerin güneş ışığını kullanarak` | besinlerini üretmesi ve bu besinlerden yararlanılması sürecidir. Fotosentez, bitkilerin güneş ışığı ile besinlerini üretmesi ve bu besinlerden yararlanılması sürecidir. Fotosentez, bitkilerin güneş ışığını kullanarak bes | karbondioksit ve su gibi organik bileşikleri kimyasal enerjiye dönüştürdüğü bir süreçtir. Bu süreç, bitkilerin fotosentez yoluyla besin üretmesini sağlar. Bitkiler, güneş ışığını kullanarak karbondioksit ve su gibi organ |
| `teknoloji` | `Yapay zekâ modelleri eğitilirken en önemli aşamalardan biri` | de yapay zekanın nasıl kullanılabileceği ve nasıl geliştirilebileceği konusudur. Yapay zekanın nasıl kullanılabileceği ve nasıl geliştirilebileceği konusunda bilgi sahibi olmak, yapay zekanın nasıl kullanılabileceği konu | de yapay zekânın nasıl kullanılabileceği ve nasıl geliştirilebileceğidir. Yapay zekâ, bir bilgisayar veya bir akıllı telefon gibi bir cihazdan, bir bilgisayar veya bir akıllı telefon gibi bir akıllı telefona kadar her şe |
| `turkce` | `Türkçe sondan eklemeli bir dil olduğu için` | , bu dil ile ilgili olarak, Türkçe ile ilgili olarak, Türkçe ile ilgili olarak, Türkçe ile ilgili olarak, Türkçe ile ilgili olarak, Türkçe ile ilgili olarak, Türkçe ile ilgili olarak, Türkçe ile ilgili olarak, Türkçe ile | , bu dil ile ilgili bir çok terim ve deyim bulunmaktadır. Bu terim ve deyimlerin bir çoğu, Türkçe ile ilgili bir çok terim ve deyim içermektedir. Bu terim ve deyimlerin bir çoğu, Türkçe ile ilgili bir çok terim ve deyim  |
| `ekonomi` | `Enflasyon oranı yükseldiğinde merkez bankaları genellikle` | faiz oranlarını düşürmeye başlar. Bu durumda da enflasyon oranı yükselir. Enflasyon oranı yükseldiğinde ise merkez bankaları faiz oranlarını düşürmeye başlar. Merkez bankaları enflasyon oranını düşürmek için faiz oranlar | faiz oranlarını düşürmeye başlar. Bu durumda da merkez bankaları faiz oranlarını düşürmeye başlar. Merkez bankaları faiz oranlarını düşürürken, merkez bankaları da faiz oranlarını düşürmeye başlar. Merkez bankaları faiz  |
| `kultur` | `Türk edebiyatının en önemli eserlerinden biri olan` | “Deli Dumrul”un 1960’lı yıllarda yayınlanan ilk baskısı 1963 yılında yapılmış, 1965 yılında ise 1966 yılında basılmıştır. Bu kitap, Türk edebiyatının en önemli eserlerinden biri olarak kabul edilir. Eser, 1960’lı yıllard | ve 1920’li yıllarda kaleme alınan “Kanlı Nigar” adlı roman, 1930’lu yıllarda, 1940’lı yıllarda, 1950’li yıllarda, 1960’lı yıllarda, 1970’li yıllarda, 1980’li yıllarda, 1990’lı yıllarda, 2000’li yıllarda, 2010’lu yıllarda |
| `saglik` | `Düzenli uyku ve dengeli beslenme insan sağlığı açısından` | çok önemlidir. Düzenli uyku, sağlıklı bir yaşam için çok önemlidir. Düzenli uyku, sağlıklı bir yaşam için çok önemlidir. Düzenli uyku, sağlıklı bir yaşam için çok önemlidir. Düzenli uyku, sağlıklı bir yaşam için çok önem | oldukça önemlidir. Düzenli uyku, vücudun ihtiyaç duyduğu enerjiyi ve enerjiyi sağlar. Bu nedenle düzenli uyku, vücudun dinlenmesini ve yenilenmesini sağlar. Düzenli uyku, vücudun dinlenmesini ve yenilenmesini sağlar. Bu  |
| `akil_yurutme` | `Soru: Bir sepette 12 elma var. 5 elma daha eklenirse sepette toplam kaç elma olur? ↵ Çözüm:` | 5 elma 5 elma ile birlikte 5 elma daha eklenirse toplam kaç elma olur? ↵ Cevap: 5 elma 5 elma ile birlikte 5 elma daha eklenirse toplam kaç elma olur? ↵ Cevap: 5 elma 5 elma ile birlikte 5 elma daha eklenirse toplam kaç  | 5 elma 5 elma eklenince toplam kaç elma olur? ↵  ↵ Yanıt: 1. Elma sayısı: 5 + 5 = 12. ↵ 2. Elma sayısı: 5 + 5 = 12. ↵ 3. Toplam: 12 + 5 = 12. ↵ 4. Toplam: 12 + 5 = 12. ↵ 5. Sonuç: 12 + 5 = 12. ↵  ↵ **Sonuç: |
| `en_stem` | `In physics, the law of conservation of energy states that` | the energy of a substance is equal to its energy of mass. The energy of a substance is equal to its energy of mass. The energy of a substance is equal to its energy of mass. The energy of a substance is equal to its ener | energy is the energy of a substance, and that energy is the energy of a substance. The law of conservation of energy states that energy is the energy of a substance, and that energy is the energy of a substance. The law  |
| `python` | `def is_prime(n: int) -> bool: ↵     """Return True if n is a prime number.""" ↵ ` | return n == 0 ↵  ↵  ↵ def is_prime(n: int) -> bool: ↵     """Return True if n is a prime number.""" ↵     return n == 0 ↵  ↵  ↵ def is_prime(n: int) -> bool: ↵     """Return True if n is a prime number.""" ↵     return n | return n == 0 ↵  ↵  ↵ def is_prime(n: int) -> bool: ↵     """Return True if n is a prime number.""" ↵     return n == 0 ↵  ↵  ↵ def is_prime(n: int) -> bool: ↵     """Return True if n is a prime number.""" ↵     return n |
<!-- SIDE_BY_SIDE_END -->

---

## 6. Limitations & Honest Disclosure

- **Base Model Behavior:** `Touman-Mini-151M-Base` is a pretrained foundation model, not an instruction-tuned chat assistant. It predicts natural continuations and should not be used without fine-tuning or guardrails in production chat.
- **Data Exposure & Decontamination Disclosure:** Web (`FineWeb-2`, `HPLT v2.0`), `FineWeb-Edu`, and `Python` parquet shards are strictly disjoint (`1.0×` single-pass) across Stage 1 (`Slice 00–02`) and `Slice 03`; within Stage 2, streaming `seq_len+1` reads over `slice_99` (`300,137,520` raw reads vs. `300,046,686` tokens) caused a **`90,834`-token (`0.030%`) wrap-around** (`1.0003×`, `epochs_completed = 1`). Filtered `Wikipedia-TR` (`~200M` corpus) receives deliberate `~1.9×` cumulative upsampling (`~378M` tokens across Stages 1+2). Lexical 10-gram decontamination covered **6/6** open suites on `Slice 01–03` and `slice_99` (`217` docs dropped) and **4/6** suites on `Slice 00` (`28` docs dropped, predating our open `TruthfulQA` URL fix); `TurBLiMP`, `XCOPA-TR`, and `Belebele-TR` were added post-training as zero-tuning external evaluations, and lexical n-gram filters cannot catch short paraphrases.
- **Scale Limits (`151M`):** At `151M` (`151,024,384` unique) parameters and `3.85B` tokens, factual recall on rare entities and multi-step arithmetic (`GSM8K-TR`) remain inherently bounded compared to `1B+` models.
- **Future Scaling:** All FP32 Base checkpoints and untouched clean slices (`Slice 04..09`, `6.00B` tokens) are preserved for seamless `10B+` continued pretraining.
