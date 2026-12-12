"""
Zer0Day training script: LoRA fine-tune of Qwen3-1.7B with Unsloth.

Adapted from the script I ran on Kaggle (2x T4). Paths are generalized.
It has not been re-run end to end after cleaning, so expect small fixes.

Expected data
-------------
DATA_DIR contains one or more parquet files named packed_*.parquet.
Each row has an "input_ids" column: a list of exactly 2048 token ids
(already tokenized with the Qwen3 tokenizer and packed into blocks).

Run (2 GPUs):
    DATA_DIR=./data OUT_DIR=./out torchrun --nproc_per_node=2 train_zer0day.py \
        --max-hours 11 --base Qwen/Qwen3-1.7B

Resume a stopped run:
    ... train_zer0day.py --resume ./out/ckpt/checkpoint-1200
"""
import argparse
import glob
import os
import time

import torch
from unsloth import FastLanguageModel  # import unsloth before transformers
from datasets import Dataset, concatenate_datasets
from transformers import (Trainer, TrainerCallback, TrainingArguments,
                          default_data_collator)

p = argparse.ArgumentParser()
p.add_argument("--base", default="Qwen/Qwen3-1.7B")
p.add_argument("--max-hours", type=float, default=11.0, help="stop after this many hours (session cap)")
p.add_argument("--resume", default=None, help="path to a checkpoint folder to resume from")
args_cli = p.parse_args()

DATA_DIR = os.environ.get("DATA_DIR", "./data")
OUT = os.environ.get("OUT_DIR", "./out")
SEQ = 2048
rank = int(os.environ.get("LOCAL_RANK", 0))
world = int(os.environ.get("WORLD_SIZE", 1))
os.makedirs(OUT, exist_ok=True)

# ---- data -------------------------------------------------------------
files = sorted(glob.glob(f"{DATA_DIR}/**/packed_*.parquet", recursive=True))
assert files, f"No packed_*.parquet files found in {DATA_DIR}"
ds = concatenate_datasets([Dataset.from_parquet(f) for f in files])
ds = ds.map(lambda b: {"labels": b["input_ids"]}, batched=True)

# ---- model: base brain + small LoRA add-on ---------------------------
model, tok = FastLanguageModel.from_pretrained(
    args_cli.base, max_seq_length=SEQ, load_in_4bit=False, dtype=None,
    device_map={"": rank} if world > 1 else None)
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=32, lora_dropout=0, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=0)

PER, ACC = 4, 4  # per-GPU batch, gradient accumulation
total_steps = len(ds) // (PER * ACC * world)
milestones = {int(total_steps * f): f"{int(f * 100)}%" for f in (0.1, 0.25, 0.5, 0.75)}


class Callback(TrainerCallback):
    """Saves snapshots at 10/25/50/75%, logs loss, stops at the time limit."""

    def __init__(self):
        self.t0 = time.time()

    def on_step_end(self, a, state, control, model=None, **kw):
        if rank == 0 and state.global_step in milestones:
            model.save_pretrained(f"{OUT}/zero_{milestones[state.global_step]}")
        if (time.time() - self.t0) / 3600 > args_cli.max_hours:
            control.should_save = True
            control.should_training_stop = True

    def on_log(self, a, state, control, logs=None, **kw):
        if rank == 0 and logs and "loss" in logs:
            with open(f"{OUT}/loss_log.csv", "a") as f:
                f.write(f"{state.global_step},{logs['loss']}\n")


train_args = TrainingArguments(
    output_dir=f"{OUT}/ckpt", per_device_train_batch_size=PER, gradient_accumulation_steps=ACC,
    max_steps=total_steps, learning_rate=2e-4, lr_scheduler_type="cosine", warmup_steps=50,
    fp16=not torch.cuda.is_bf16_supported(), bf16=torch.cuda.is_bf16_supported(),
    logging_steps=10, save_strategy="steps", save_steps=150, save_total_limit=1,
    report_to="none", seed=0, optim="adamw_8bit", ddp_find_unused_parameters=False,
    dataloader_num_workers=1)

trainer = Trainer(model=model, args=train_args, train_dataset=ds,
                  data_collator=default_data_collator, callbacks=[Callback()])
trainer.train(resume_from_checkpoint=args_cli.resume)

if rank == 0:
    done = trainer.state.global_step
    model.save_pretrained(f"{OUT}/zero_latest")
    tok.save_pretrained(f"{OUT}/zero_latest")
    if done >= total_steps:
        model.save_pretrained(f"{OUT}/zero_100%")
    print(f"DONE: step {done}/{total_steps} ({100 * done / total_steps:.1f}%)")
