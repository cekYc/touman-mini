# Touman-Mini-151M

> **Türkiye'de bir fabrikada vardiyalı çalışan, 21 yaşında bir Bilgisayar Programcılığı mezunu tarafından 3,85 milyar token üzerinde sıfırdan eğitilmiş, 151 milyon parametreli Türkçe dil modeli.**

<p align="center">
  <a href="https://huggingface.co/cekylabs/touman-mini-151m-base"><img src="https://img.shields.io/badge/Hugging_Face-cekylabs%2Ftouman--mini--151m--base-ffd21e.svg" alt="Hugging Face Model" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Lisans-Apache_2.0-blue.svg" alt="Lisans: Apache 2.0" /></a>
  <img src="https://img.shields.io/badge/Parametre-151.0M_Benzersiz-orange.svg" alt="Parametre: 151M" />
  <img src="https://img.shields.io/badge/Mimari-Qwen3ForCausalLM-6f42c1.svg" alt="Qwen3ForCausalLM" />
  <img src="https://img.shields.io/badge/Veri-3.85B_(3.00B_+_850M_HQ)-00a896.svg" alt="3.85B Token" />
  <img src="https://img.shields.io/badge/Tokenizer-64K_Türkçe_BPE-2ea043.svg" alt="64K Türkçe BPE" />
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;·&nbsp; <strong>Türkçe</strong> &nbsp;·&nbsp; <a href="TECHNICAL_REPORT.md">Teknik Rapor &amp; +850M Analizi</a> &nbsp;·&nbsp; <a href="REPRODUCIBILITY.md">Tekrarlanabilirlik</a> &nbsp;·&nbsp; <a href="https://huggingface.co/cekylabs/touman-mini-151m-base">Hugging Face</a>
</p>

---

## Touman'ı Neden Geliştirdim?

Ben Eray Çiçek. 21 yaşındayım ve Türkiye'de yaşıyorum.
2026 yılında Bilgisayar Programcılığı bölümünden mezun oldum. Şu anda bir fabrikanın paketleme hattında vardiyalı olarak çalışıyorum.

Vardiyalardan arta kalan zamanımı yazılım geliştirmeye ve bilgisayarların nasıl çalıştığını anlamaya ayırıyorum — işletim sistemlerinden programlama dillerine, programlama dillerinden yapay sinir ağlarına kadar. Touman, bir süredir aklımdan çıkmayan bir soruyla başladı:

**Elimdeki imkânlarla, tamamen sıfırdan Türkçe bir dil modeli geliştirsem ne kadar ileri gidebilirdim?**

Kendi 64K Türkçe tokenizer'ımı eğittim, saf JAX ile eğitim altyapısını geliştirdim, milyarlarca tokenlik temiz ve dekontamine veri hazırladım ve modeli rastgele ağırlıklarla başlattım. **Touman-Mini-151M**, bu deneyin **Ceky Labs** çatısı altında 1 Ocak 2027 (00:01 TRT) itibarıyla yayımladığım ilk sonucu.

---

## 850 Milyon Token Sonra Ne Değişti?

Üç milyar token sonunda (`Aşama 1`), Touman'dan `"İstanbul Boğazı,"` ifadesini tamamlamasını istedim.
Aynı iki kelimeyi tekrarlayıp durdu:

> *"İstanbul Boğazı, İstanbul Boğazı, İstanbul Boğazı, İstanbul Boğazı..."*

850 milyon yüksek yoğunluklu token daha okuduktan sonra (`Aşama 2`, toplam `3.85B`) aynı cümleyi sıcaklıksız (`greedy`) tamamlamasını istedim:

> *"İstanbul Boğazı’nın en dar noktası olan Rumeli Hisarı’nın 150 metre kadar uzağında yer alır. İstanbul Boğazı’nın en dar noktası olan Rumeli Hisarı, İstanbul’un fethinden sonra 1453 yılında inşa edilmiştir..."*

Cümle çok daha akıcı ve coğrafi bağlamı yakalayan bir yapıya kavuştu — tarihsel ayrıntıda hâlâ yanılabiliyor olsa da (Rumeli Hisarı fetihten hemen önce, 1452'de inşa edildi). Bağımsız `FLORES-200` Türkçe pasajlarında tokenizer-bağımsız `Turkish-BPB` değeri **`1.0543` → `1.0333`** seviyesine indi.

Farkı kendiniz inceleyebilin diye **her iki checkpoint'i de** [`cekylabs/touman-mini-151m-base`](https://huggingface.co/cekylabs/touman-mini-151m-base) deposunda (`revision="stage1-3.00b"` ve `revision="main"`) açık olarak paylaştım.

---

## Hızlı Başlangıç

Ağırlıklar Hugging Face **`Qwen3ForCausalLM`** mimarisiyle bire bir uyumludur (`trust_remote_code=False`).

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "cekylabs/touman-mini-151m-base"  # Varsayılan (main): 3.85B · 3.00B Aşama 1 için revision="stage1-3.00b"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

inputs = tokenizer("Türkiye'nin başkenti", return_tensors="pt").to(model.device)
# generation_config.json ([0, 2, 6]) durdurma tokenlarının uygulanması için eos_token_id geçmeyin.
out = model.generate(**inputs, max_new_tokens=96, do_sample=True, temperature=0.7, top_p=0.9, repetition_penalty=1.1)
print(tokenizer.decode(out[0], skip_special_tokens=True))
```

### Kurulumsuz Deneme Notebook'ları
- **Google Colab:** [`notebooks/Touman_Mini_Quickstart_Colab.ipynb`](notebooks/Touman_Mini_Quickstart_Colab.ipynb)
- **Kaggle:** [`notebooks/Touman_Mini_Quickstart_Kaggle.ipynb`](notebooks/Touman_Mini_Quickstart_Kaggle.ipynb)
- **GGUF / Ollama Rehberi:** [`examples/inference_ollama_gguf.md`](examples/inference_ollama_gguf.md)

---

## Teknik Özet ve Mimari (`151,024,384` Benzersiz Parametre)

Hazır İngilizce ağırlıklı bir modeli uyarlamak yerine tüm yığın **saf JAX / XLA** üzerinde sıfırdan kuruldu:
- **Özel 64K Türkçe Odaklı Byte-Level BPE Tokenizer:** `65,536` sözlük boyutu, bağımsız `FLORES-200` pasajlarında **`5.154 karakter/token`** (`#1`), ayrılmış Türkçe web metinlerinde `5.04 karakter/token` (`Qwen3-0.6B`'ye kıyasla `%41.1` daha az token) ve C++ `llama.cpp` GGUF ile 6/6 bire bir ID eşitliği.
- **Doğrulanabilir İki Aşamalı `3.85B` Token Eğitimi ve 10-Gram Dekontaminasyon:**
  - **Aşama 1 (`3.00B` token, Chinchilla `20×`):** Temiz Türkçe web (`FineWeb-2`, `HPLT v2.0`), `Wikipedia-TR`, `FineWeb-Edu` (STEM) ve AST-doğrulanmış `Python` (`Slice 00–02`; web, STEM ve Python kaynakları dilimler arası çakışmasız `1.0×` tek geçişlidir).
  - **Aşama 2 (`+850M` token, Yüksek Yoğunluklu Mid-Training Annealing → `3.85B`):** Mikro-batch düzeyinde Bresenham eksik-takip karıştırıcısıyla (`%35.298 / %64.702` gerçek oran) `slice_99`'dan `299,991,040` eğitim pozisyonu (`seq_len+1` öngörü penceresiyle toplam `300,137,520` akış okuması — `300,046,686` tokenlik `slice_99`'un %100'ü + **`90,834` tokenlik [`%0.030`] başa sarma**) ile çakışmasız `Slice 03`'ten `549,879,808` pozisyon dengeli olarak eğitilmiştir. `Wikipedia-TR` (`~200M` filtrelenmiş derlem) iki aşama toplamında kasıtlı olarak `~1.9×` üst-örneklenmiştir (`<=3×` ansiklopedi sınırı içinde).
  - **10-Gram Dekontaminasyon Kapsamı:** `Slice 01–03` ve `slice_99` (`3.85B` verinin `%74`'ü) **6/6 açık değerlendirme setiyle (`1,060,954` benzersiz 10-gram; `217` belge elendi)**; `Slice 00` (`%26`) ise TruthfulQA uç noktası düzeltmesi öncesinde **4/6 setle (`1,047,655` 10-gram; `28` belge elendi)** filtrelenmiştir (tam şeffaf döküm: [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)).

| Bileşen | Değer | Not |
| --- | --- | --- |
| **Benzersiz Parametre** | **`151,024,384`** | `100.66M` 2D Muon ağırlığı · `50.36M` AdamW (bağlı embedding + 1D normlar) |
| **Mimari** | `Qwen3ForCausalLM` | Özel kod yok; `bias = False`, `tie_word_embeddings = True` |
| **Sözlük (`vocab_size`)** | `65,536` (`512 × 128`) | `uint16` aralığına tam sığar; `0..15` ChatML ve `<think>` özel tokenları |
| **Gizli Boyut (`d_model`)** | `768` (`6 × 128`) | 128-MXU hizalı |
| **Katman Sayısı (`n_layers`)** | `16` | Yığınlı `jax.lax.scan` gövdesi |
| **Dikkat (GQA 3:1)** | `6` Q kafası / `2` KV kafası (`d_head = 128`) | Split-half RoPE (`theta = 50,000`) öncesi kafa başı `QK-Norm` (`RMSNorm(128)`) |
| **MLP (SwiGLU)** | `d_ff = 2,048` (`16 × 128`) | Katman başı 7 ayrı 2D matris (toplam `112` Muon matrisi) |
| **Bağlam Uzunluğu** | `2,048` | Belge sınırında `position_ids` sıfırlama ve `loss_mask = 0` |
| **Durdurma / EOS ID'leri** | `[0, 2, 6]` | `<\|endoftext\|>`, `<\|im_end\|>`, `<\|doc_sep\|>` |
| **Optimizer & Takvim** | Moonlight Muon (5-adımlı quintic NS) + FP32 AdamW | WSD (`1-sqrt` decay); Aşama 1 `2e-3`, Aşama 2 `6e-4` |

---

## Genişletilmiş `v2` Tam-Set Karşılaştırması (`47,497` Öğe, `torch.float32`)

Tüm 6 temel model, açık kaynak doğrulama kapılı betikle ([`eval/run_fair_benchmark_v2.py`](eval/run_fair_benchmark_v2.py)), **`torch.float32`** hassasiyetinde ve **%100 tam test setlerinde** değerlendirilmiştir. Tabloda **UTF-8 bayt-normalize doğruluk (`acc_norm`)**, kesin rastgele tabanlar, 16 dilbilgisel olgulu **`TurBLiMP`** ve `16K–65K` sözlük boyutundan **%100 bağımsız `Turkish-BPB`** (`488` bağımsız `FLORES-200` Türkçe pasajı) yer alır.

| Model | `MMLU-TR` (`13,985`) | `ARC-Easy` (`2,277`) | `ARC-Chal.` (`1,171`) | `HellaSwag` (`10,041`) | `TruthfulQA` (`817`) | `GSM8K` (`1,318`) | **`TurBLiMP`** (`16,000`) | `XCOPA-TR` (`500`) | `Belebele` Cloze (`900`) | **9-Set Ort.** | **`TR-BPB` ↓** (`488` FLORES) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Rastgele Taban* | *25.00%* | *25.00%* | *25.00%* | *25.00%* | *~22.6%* | *0.00%* | *50.00%* | *50.00%* | *25.00%* | — | *(düşük = iyi)* |
| **Touman-Mini-151M (3.85B)** | 26.44% | 37.46% | 25.11% | 30.72% | 29.01% | 1.75% | **88.93%** | 53.80% | 30.11% | **35.93%** | **1.0333** |
| **Touman-Mini-151M (3.00B)** | 26.43% | 37.94% | 23.83% | 30.39% | 29.38% | 1.29% | **88.93%** | 53.00% | 30.56% | **35.75%** | **1.0543** |
| Ufakzeka-1 Base (182.5M) | 27.65% | 41.50% | 26.64% | 35.24% | 28.40% | 1.59% | 69.44% | 58.80% | 31.56% | 35.65% | 1.2269 |
| Kardelen-v0.1 Base (135.3M) | 26.46% | 30.39% | 26.47% | 29.65% | 32.68% | 1.14% | 91.96% | 48.40% | 25.89% | 34.78% | 1.0481 |
| Turkish-LLM-125M (124.5M) | 25.93% | 33.95% | 23.40% | 29.23% | 29.74% | 1.75% | 89.36% | 54.40% | 30.56% | 35.37% | 1.1131 |
| SmolLM2-135M Base (134.5M) | 26.01% | 26.66% | 22.89% | 27.99% | 27.17% | 1.29% | 53.12% | 48.80% | 27.56% | 29.05% | 2.2556 |

![Touman-Mini-151M 9 Benchmark Karşılaştırması](assets/benchmark_9suite_v2.png)

![Bağımsız FLORES-200 Turkish-BPB ve Tokenizer Verimliliği](assets/turkish_bpb_efficiency.png)

### Referans — `v1` Katmanlı Alt-Küme Karşılaştırması (`1,920` Soru, `seed=42`)

Tüm 6 temel model aynı açık betikle ([`eval/run_fair_benchmark.py`](eval/run_fair_benchmark.py)), **`torch.float32`** hassasiyetinde, aynı **`1,920` deterministik test sorusunda (`seed=42`)** değerlendirilmiş; `16K`–`65K` arası farklı sözlük boyutlarında adil kıyas için **UTF-8 bayt-normalize doğruluk (`acc_norm`)** raporlanmıştır.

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

Ayrıntılı **`3.00B` → `3.85B` ablasyon analizi**, eşleştirilmiş McNemar `p`-değerleri, 16 olgulu `TurBLiMP` tablosu ve yan yana gerçek Türkçe örnek çıktılar için [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) dosyasına bakın.

---

## Yol Boyunca Yaşananlar ve Hatalardan Öğrendiklerim

Sıfırdan dil modeli geliştirirken her şey düz bir çizgide ilerlemiyor. Yayından önce karşılaşıp çözdüğüm gerçek sorunları gizlemek yerine açıkça paylaşıyorum:

- **Donanım ve Kuyruk Gerçekliği:** TPU sıraları günlerce belirsiz beklediği için asıl eğitimi Colab Pro `A100-SXM4-40GB` üzerinde yürüttüm (Aşama 1 `13.49 sa` + Aşama 2 `3.92 sa` ≈ **`~167 CU`**); `10.3B` tokenlik veri hazırlığı ve `47,497` öğelik tam `FP32` değerlendirmeleri ise ücretsiz Kaggle CPU ve `T4` GPU'larda çalıştırdım.
- **Aşama 2 Başlamadan Yakalanan Karışım Hatası:** Aşama 2 öncesinde yapılan incelemede `parse_slice_spec` içindeki `sorted(set(...))` satırının yüksek kaliteli veri oranını `%35.3`'ten `%23.5`'e düşüreceği ortaya çıktı. Mikro-batch düzeyinde Bresenham karıştırıcısına geçerek oranı `%35.298`'de sabitledim — gerçek checkpoint kayıtları ayrıca `seq_len+1` kaydırması nedeniyle `slice_99`'da **`90,834` tokenlik (`%0.030`)** bir başa sarma olduğunu doğruladı; bunu saklamak yerine doğrudan raporladım.
- **Eksik `<|doc_sep|>` Durdurma Tokenı ve Yardımcı Metadata:** Eğitimde belge ayırıcı olarak kullanılan `<|doc_sep|>` (ID `6`) ilk dışa aktarımlarda durdurma listesinde yoktu; `config.json`, `generation_config.json`, `touman_tokenizer_meta.json`, GGUF ve tüm örnekler `[0, 2, 6]` standardına çekildi.
- **Benchmark Tuzakları:** İlk `v1` değerlendirmemde `ARC-Easy` ve `ARC-Challenge` dosyalarının birlikte okunduğunu fark edip `v2`'de kesin olarak ayırdım; `GSM8K-TR`'yi yalnızca `main/test-1318.jsonl` ile sınırlandırdım; hata veya 1 soruluk eksikte bile sıfır dışı çıkış veren doğrulama kapısı ekledim ve kaynak `TurBLiMP` içindeki `20` özdeş çifti şeffafça belirttim.
- **`151M` Ölçeğinin Gerçek Sınırları:** Çok adımlı matematik (`GSM8K-TR %1.75`), nadir tarihsel bilgiler ve `+850M` token sonrası tekil çoktan seçmeli setlerdeki küçük artışlar (`p > 0.05`) `151M` ölçeğin doğal sınırları içinde kalıyor. Hem `3.00B` hem `3.85B` FP32 eğitim durumları ve el değmemiş `6.00B` taze token (`Slice 04..09`) bu yüzden `10B+` devam eğitimi için saklandı.

---

## Aşamalı Yayın Yol Haritası

- [x] **v0.1 — `Touman-Mini-151M-Base` (`3.85B` + `stage1-3.00b`):** 1 Ocak 2027 ilk açık ağırlık sürümü.
- [ ] **`Touman-Mini-151M-Instruct`:** Türkçe + `<think>` CoT + Python ChatML SFT sürümü.
- [ ] **`Touman-Mini-151M-GGUF` & `Instruct-GGUF`:** Hazır `F16`, `Q8_0`, `Q4_K_M` + Ollama `Modelfile`.
- [ ] **`Touman-Mini-151M` (`10B+` token):** Saklanan FP32 Base checkpoint'lerden el değmemiş `Slice 04..09` (`6.00B+` taze token) ile devam ön-eğitimi.

---

## Lisans ve Atıf

**Eray Çiçek / Ceky Labs** tarafından **[Apache License 2.0](LICENSE)** ile yayımlanmıştır.

---

> **Fabrika vardiyaları arasında, sıfırdan geliştirildi.**
> Eray Çiçek, 21 — Ceky Labs
