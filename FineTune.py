#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Supervised fine-tuning (SFT) for LinkedIn-style post generation
on Qwen2.5-7B-Instruct using QLoRA + sequence packing.

- Loads all your JSONL chunks (50k examples)
- Applies a robust prompt template that generalizes to new keywords/tech
- Uses 4-bit quantization + LoRA for efficient training
- Packs sequences for throughput, and uses gradient checkpointing
- Saves both LoRA adapter and merged full model (optional)
"""

import os
import glob
import json
from dataclasses import dataclass
from typing import Dict, List

import torch
from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig, TaskType, AutoPeftModelForCausalLM

# -----------------------------
# CONFIG
# -----------------------------
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
DATA_DIR = os.path.dirname(__file__)  # your 10 chunks
OUTPUT_DIR = "./qwen25_linkedin_sft"
MAX_SEQ_LEN = 2048  # plenty for 120-200 words + metadata
PACKING = True      # sequence packing for speed
SEED = 42

# QLoRA / 4-bit quantization
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,  # bfloat16 is stable on recent GPUs
)

# LoRA config
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

# Training arguments
training_config = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=2,              # start with 2; adjust based on overfit/underfit
    per_device_train_batch_size=2,   # tune per GPU memory
    gradient_accumulation_steps=8,   # effective batch size 16
    gradient_checkpointing=True,
    optim="paged_adamw_8bit",
    learning_rate=2e-4,              # QLoRA typical range: 1e-4 to 3e-4
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    logging_steps=25,
    save_steps=1000,
    save_total_limit=3,
    bf16=True,                       # or fp16=True on Ampere if bfloat16 not supported
    tf32=True,                       # enable on A100/RTX40xx for speed
    max_seq_length=MAX_SEQ_LEN,
    packing=PACKING,
    dataset_num_proc=4,
    seed=SEED,
)

# -----------------------------
# PROMPT TEMPLATE
# -----------------------------
# Teach the model a clear structure that also supports keyword inclusion.
# Your dataset already has prompt/completion; we wrap prompt into a consistent template.
SYSTEM_INST = (
    "You are a professional LinkedIn copywriter. "
    "Write authentic, first-person posts with a clear narrative, gratitude, concrete outcomes, "
    "a subtle call-to-action, and relevant hashtags. Include any MANDATORY_KEYWORDS if provided."
)

USER_TEMPLATE = (
    "TASK: {prompt}\n\n"
    "MANDATORY_KEYWORDS: {keywords}\n"
    "LENGTH: 120-200 words\n"
    "STYLE: authentic, practical, lightly motivational, light emojis, relevant hashtags, end with a CTA."
)

ASSISTANT_TEMPLATE = "{completion}"

def apply_template(example: Dict) -> Dict:
    # We keep keywords empty during training because your dataset doesn't have them.
    # The presence of the field conditions the model to handle it at inference time.
    keywords = ""
    user = USER_TEMPLATE.format(prompt=example["prompt"], keywords=keywords)
    example["text"] = f"<|system|>\n{SYSTEM_INST}\n<|user|>\n{user}\n<|assistant|>\n{ASSISTANT_TEMPLATE.format(completion=example['completion'])}"
    return example

# -----------------------------
# DATA LOADING
# -----------------------------
def load_all_jsonl(directory: str) -> Dataset:
    files = sorted(glob.glob(os.path.join(directory, "linkedin_finetune_50k_chunk_*.jsonl")))
    if not files:
        raise FileNotFoundError(f"No JSONL files found in {directory}")

    # Load with datasets' streaming if RAM is a concern; here we build a single Dataset.
    # (Fast enough for 50k).
    records: List[Dict] = []
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "prompt" in obj and "completion" in obj:
                    records.append(obj)

    ds = Dataset.from_list(records)
    return ds

# -----------------------------
# MAIN
# -----------------------------
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading tokenizer/model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    # Ensure special tokens exist (Qwen already includes chat tokens)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    print("Loading dataset...")
    ds = load_all_jsonl(DATA_DIR)
    ds = ds.map(apply_template, num_proc=4, desc="Applying template")

    # TRL expects a column with the full training text
    ds = ds.remove_columns([c for c in ds.column_names if c not in {"text"}])

    print("Starting training...")
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds,
        peft_config=peft_config,
        args=training_config,
        dataset_text_field="text",
    )

    trainer.train()
    print("Training complete.")

    # Save LoRA adapter
    print("Saving LoRA adapter...")
    trainer.model.save_pretrained(os.path.join(OUTPUT_DIR, "lora_adapter"))
    tokenizer.save_pretrained(OUTPUT_DIR)

    # Optionally: merge LoRA into base weights for single-file deployment
    # (Costs extra RAM; skip if you just want adapter + base.)
    try:
        print("Merging LoRA into base model (optional)...")
        merged = AutoPeftModelForCausalLM.from_pretrained(
            os.path.join(OUTPUT_DIR, "lora_adapter"),
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        merged = merged.merge_and_unload()
        merged.save_pretrained(os.path.join(OUTPUT_DIR, "merged_full_model"))
        print("Merged model saved to merged_full_model/")
    except Exception as e:
        print(f"Merge step skipped or failed: {e}")

    print("All done.")

if __name__ == "__main__":
    main()
