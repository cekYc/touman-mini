"""Touman-Mini-151M-Base — Minimal Hugging Face Transformers Quickstart."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "cekylabs/touman-mini-151m-base"


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device)
    model.eval()

    prompts = [
        "Türkiye'nin başkenti",
        "Fotosentez, bitkilerin güneş ışığını kullanarak",
        "Yapay zekâ modelleri eğitilirken",
        "def is_prime(n: int) -> bool:\n",
    ]

    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.inference_mode():
            # Omit eos_token_id so model.generation_config.eos_token_id ([0, 2, 6]) is respected cleanly.
            output_ids = model.generate(
                **inputs,
                max_new_tokens=96,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.1,
            )
        text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        print("=" * 60)
        print(text)


if __name__ == "__main__":
    main()
