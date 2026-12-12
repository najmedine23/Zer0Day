"""Small Gradio chat page: Zer0Day (trained) vs Baby Zer0Day (adapter switched off)."""
import argparse
import contextlib

import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--adapter", required=True, help="Hugging Face repo id or local folder of the LoRA adapter")
p.add_argument("--share", action="store_true", help="create a public gradio.live link")
args = p.parse_args()

BASE = "Qwen/Qwen3-1.7B"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32
tok = AutoTokenizer.from_pretrained(BASE)
base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=dtype).to(device)
model = PeftModel.from_pretrained(base, args.adapter).eval()


@torch.no_grad()
def ask(question, brain="Zer0Day (trained)", creativity=0.7, length=220):
    ids = tok(f"Question: {question}\nAnswer:", return_tensors="pt").to(device)
    ctx = model.disable_adapter() if brain.startswith("Baby") else contextlib.nullcontext()
    with ctx:
        out = model.generate(**ids, max_new_tokens=int(length), do_sample=creativity > 0,
                             temperature=max(creativity, 0.01), top_p=0.9, repetition_penalty=1.1,
                             pad_token_id=tok.eos_token_id)
    text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    return text.split("\nQuestion:")[0].strip()


with gr.Blocks(title="Zer0Day") as demo:
    gr.Markdown("# Zer0Day\n*A small cybersecurity model, fine-tuned for $0. It can be wrong: double-check everything.*")
    brain = gr.Radio(["Zer0Day (trained)", "Baby Zer0Day (before)"], value="Zer0Day (trained)", label="Brain")
    q = gr.Textbox(label="Your question", placeholder="Who are you?", lines=2)
    with gr.Row():
        c = gr.Slider(0, 1.2, 0.7, step=0.1, label="Creativity")
        n = gr.Slider(50, 500, 220, step=10, label="Answer length")
    b = gr.Button("Ask", variant="primary")
    a = gr.Textbox(label="Answer", lines=12)
    b.click(ask, [q, brain, c, n], a)
    q.submit(ask, [q, brain, c, n], a)

demo.launch(share=args.share)
