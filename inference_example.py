"""Minimal example: load Qwen3-1.7B + the Zer0Day LoRA adapter and ask a question."""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--adapter", required=True, help="Hugging Face repo id or local folder of the LoRA adapter")
p.add_argument("--question", default="What is an IDOR vulnerability and how do bug hunters find it?")
args = p.parse_args()

BASE = "Qwen/Qwen3-1.7B"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

tok = AutoTokenizer.from_pretrained(BASE)
base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=dtype).to(device)
model = PeftModel.from_pretrained(base, args.adapter).eval()

prompt = f"Question: {args.question}\nAnswer:"  # the format used when testing
ids = tok(prompt, return_tensors="pt").to(device)
with torch.no_grad():
    out = model.generate(**ids, max_new_tokens=220, do_sample=True, temperature=0.7, top_p=0.9,
                         repetition_penalty=1.1, pad_token_id=tok.eos_token_id)
text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
print(text.split("\nQuestion:")[0].strip())
