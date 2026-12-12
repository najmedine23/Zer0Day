# Zer0Day: a small cybersecurity LLM trained for $0

Zer0Day is a **LoRA fine-tune of [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)** on roughly one million public cybersecurity documents (about 240 million tokens). It was trained entirely on **free Kaggle GPUs (2x T4)** in about 19.6 hours, using [Unsloth](https://github.com/unslothai/unsloth) to make the free hours go further.

> This is a learning project, not a production security tool. It is small, it makes mistakes, and it sometimes makes things up. See [Limitations](#limitations).

## What this is (and is not)

- **Is:** a fine-tuned model. The base brain (Qwen3-1.7B) was pre-trained by Alibaba/Qwen. I taught it cybersecurity text on top.
- **Is not:** a model built from scratch.
- **Is not:** an autonomous hacking agent. It reads text and code and answers questions. It cannot browse or attack anything by itself.

## Results (honest version)

| Test | Baseline (before training) | Zer0Day |
|---|---|---|
| Valid-vs-invalid triage on 446 held-out vulnerability reports (50% valid / 50% invalid, never seen in training) | 52.5% | **58.3%** |
| "Real or fake" game, 6 cards (pick the 3 most real) | 4 / 6 | **6 / 6** |

Random guessing on the triage test is **50%**, so 58.3% is clearly better than guessing but far from perfect. The 6-card game is tiny and anecdotal. Treat both numbers as a sanity check, not a benchmark.

Training loss went from **2.72 to 2.26**.

![loss](loss_chart.png)
![exam](exam_chart.png)

## Training summary

| | |
|---|---|
| Base model | Qwen/Qwen3-1.7B |
| Method | LoRA (r=16, alpha=32) on all attention + MLP projections |
| Tooling | Unsloth + Hugging Face Transformers, 2 GPUs via `torchrun` |
| Data | ~1.01M public cybersecurity documents, packed into 2,048-token blocks (~240M tokens). Sources are not listed individually. |
| Hardware | Kaggle free tier, 2x T4 |
| Time | ~19.6 GPU-session hours (two shifts because of the 12-hour session cap) |
| Cost | $0 |
| Speed | ~11M tokens/hour with Unsloth vs ~3.6M tokens/hour with the plain method in my test (about 3x) |

A short identity fine-tune (about 160 examples) was added at the end so the model introduces itself correctly.

## Quick start

```bash
pip install -r requirements.txt
python inference_example.py --adapter najem23/Zer0Day-1.7B-LoRA
```

Or launch the chat page:

```bash
python chat_demo.py --adapter najem23/Zer0Day-1.7B-LoRA
```

The model was tested with this prompt format:

```
Question: What is an IDOR vulnerability?
Answer:
```

## Repo contents

| File | What it does |
|---|---|
| `train_zer0day.py` | Cleaned training script (LoRA + Unsloth, multi-GPU with `torchrun`) |
| `inference_example.py` | Minimal example: load base + adapter and ask a question |
| `chat_demo.py` | Small Gradio chat page with a "trained vs baby" switch |
| `model_card/README.md` | The model card for the Hugging Face page |
| `results/` | Loss curve and exam chart |

The **dataset is not included**. You need your own pre-tokenized 2,048-token blocks (see the header of `train_zer0day.py` for the expected format).

> Note: `train_zer0day.py` is adapted from the notebook script I actually ran on Kaggle (paths generalized, Kaggle-specific resume steps removed). I have not re-run the cleaned copy end to end, so expect to fix small things.

## Limitations

- It is a 1.7B model: it can be wrong, vague, or invent details (for example made-up numbers or dates).
- The valid/invalid triage test is small and only 58.3%.
- On at least one code-reading example the untrained base model answered more clearly than the fine-tune.
- English only.

## Responsible use

Use it for learning, defensive research and **legal practice labs** (for example OWASP Juice Shop). Only test systems you own or have written permission to test.

## License

Code in this repo: MIT. The model adapter follows the base model's license (Qwen3-1.7B is released under Apache-2.0).

## Credits

Qwen team (base model), Unsloth, Hugging Face (Transformers, PEFT), Kaggle (free GPUs).
