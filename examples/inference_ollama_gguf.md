# Running Touman-Mini with `llama.cpp` GGUF and Ollama

Because **Touman-Mini-151M** is mathematically isomorphic to Hugging Face `Qwen3ForCausalLM` and uses a `qwen2`-compatible 64K Turkish Byte-Level BPE tokenizer (`chkhsh: 800bd6ca...`), weights convert cleanly to GGUF and run on any CPU or laptop with zero custom modeling code.

## 1. Convert BF16 Hugging Face Weights to GGUF (`F16`, `Q8_0`, `Q4_K_M`)

```bash
# Clone llama.cpp
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp

# Convert Hugging Face directory to F16 GGUF (~302 MB)
python convert_hf_to_gguf.py /path/to/touman-mini-151m-base \
  --outfile touman-mini-151m-base-f16.gguf \
  --outtype f16

# Quantize to Q8_0 (~160 MB) and Q4_K_M (~100 MB)
./build/bin/llama-quantize touman-mini-151m-base-f16.gguf touman-mini-151m-base-q8_0.gguf Q8_0
./build/bin/llama-quantize touman-mini-151m-base-f16.gguf touman-mini-151m-base-q4_k_m.gguf Q4_K_M
```

## 2. Run Locally with `llama-cli`

> **Stop / EOG Tokens:** Touman-Mini Base uses `[0, 2, 6]` (`<|endoftext|>`, `<|im_end|>`, `<|doc_sep|>`) as document/turn boundaries. Our GGUF release maps `eos=0`, `eot=2`, `eom=6` natively in GGUF metadata, and passing `-r "<|doc_sep|>"` guarantees identical stopping on older `llama.cpp` builds.

```bash
./build/bin/llama-cli \
  -m touman-mini-151m-base-q8_0.gguf \
  -p "Türkiye'nin başkenti" \
  -n 96 --temp 0.7 --top-p 0.9 --repeat-penalty 1.1 \
  -r "<|doc_sep|>" -r "<|im_end|>" -r "<|endoftext|>"
```

## 3. Run Locally with Ollama

Create a `Modelfile`:

```dockerfile
FROM ./touman-mini-151m-base-q8_0.gguf
PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER repeat_penalty 1.1
PARAMETER stop "<|endoftext|>"
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|doc_sep|>"
```

Then register and run:

```bash
ollama create touman-mini-base -f Modelfile
ollama run touman-mini-base "İstanbul Boğazı,"
```

> Official pre-quantized GGUF distributions (`Touman-Mini-151M-Base-GGUF` and `Touman-Mini-151M-Instruct-GGUF`) will be released in our staged post-launch drops by **Ceky Labs**.
