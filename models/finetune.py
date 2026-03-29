"""
models/finetune.py
QLoRA fine-tuning for Gemma 2B and Phi-3 Mini on glaive-function-calling-v2.
Identical configuration for both models to isolate the effect of baseline capability.
"""

import os
import json
import time
import argparse
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    TrainerCallback,
    TrainerState,
    TrainerControl,
    EarlyStoppingCallback,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
)
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

MODEL_IDS = {
    "gemma": "google/gemma-2b-it",
    "phi3":  "microsoft/Phi-3-mini-4k-instruct",
}

# Target modules differ by architecture
LORA_TARGET_MODULES = {
    "gemma": ["q_proj", "v_proj"],
    "phi3":  ["q_proj", "v_proj"],
}


@dataclass
class QLoRAConfig:
    """Unified QLoRA configuration for both models (Section 5.1)."""
    # Quantisation
    load_in_4bit: bool = True
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True

    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    bias: str = "none"

    # Training
    learning_rate: float = 2e-4
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4          # effective batch = 16
    num_train_epochs: int = 3
    max_seq_length: int = 1024
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    fp16: bool = True
    bf16: bool = False
    logging_steps: int = 50
    eval_steps: int = 200
    save_steps: int = 200
    save_total_limit: int = 2
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False


# ─────────────────────────────────────────────────────────────────────────────
# Metric logging callback
# ─────────────────────────────────────────────────────────────────────────────

class MetricsLogger(TrainerCallback):
    """Logs training/eval metrics to a JSON file at each logging step."""

    def __init__(self, log_path: str):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.records = []

    def on_log(self, args, state: TrainerState, control: TrainerControl, logs=None, **kwargs):
        if logs is None:
            return
        record = {"step": state.global_step, "epoch": state.epoch, **logs}
        self.records.append(record)
        with open(self.log_path, "w") as f:
            json.dump(self.records, f, indent=2)


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────

def load_base_model_and_tokenizer(model_name: str, cfg: QLoRAConfig):
    """Load base model with 4-bit quantisation and apply LoRA adapters."""
    model_id = MODEL_IDS[model_name]

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=cfg.load_in_4bit,
        bnb_4bit_compute_dtype=getattr(torch, cfg.bnb_4bit_compute_dtype),
        bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
    )

    print(f"Loading base model: {model_id}")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=getattr(torch, cfg.bnb_4bit_compute_dtype),
    )
    model.config.use_cache = False
    model.config.pretraining_tp = 1

    print("Loading tokenizer …")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"  # required for flash attention compat

    return model, tokenizer


def apply_lora(model, model_name: str, cfg: QLoRAConfig):
    """Prepare for k-bit training and apply LoRA adapters."""
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        target_modules=LORA_TARGET_MODULES[model_name],
        lora_dropout=cfg.lora_dropout,
        bias=cfg.bias,
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Dataset loading
# ─────────────────────────────────────────────────────────────────────────────

def load_processed_dataset(data_dir: str, model_name: str):
    """Load preprocessed train/eval splits from JSONL files."""
    base = Path(data_dir) / model_name
    train_path = str(base / "train.jsonl")
    eval_path  = str(base / "eval.jsonl")

    if not Path(train_path).exists():
        raise FileNotFoundError(
            f"Processed data not found at {train_path}. "
            "Run data/preprocess.py first."
        )

    train_ds = load_dataset("json", data_files=train_path, split="train")
    eval_ds  = load_dataset("json", data_files=eval_path,  split="train")

    print(f"Train: {len(train_ds)} examples | Eval: {len(eval_ds)} examples")
    return train_ds, eval_ds


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train(
    model_name: str,
    data_dir: str,
    output_dir: str,
    cfg: Optional[QLoRAConfig] = None,
    resume_from_checkpoint: Optional[str] = None,
):
    """Full training pipeline for one model."""
    if cfg is None:
        cfg = QLoRAConfig()

    out_path = Path(output_dir) / model_name
    out_path.mkdir(parents=True, exist_ok=True)

    # Save config
    with open(out_path / "qlora_config.json", "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    # Load model
    model, tokenizer = load_base_model_and_tokenizer(model_name, cfg)
    model = apply_lora(model, model_name, cfg)

    # Load data
    train_ds, eval_ds = load_processed_dataset(data_dir, model_name)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(out_path / "checkpoints"),
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type=cfg.lr_scheduler_type,
        fp16=cfg.fp16,
        bf16=cfg.bf16,
        logging_steps=cfg.logging_steps,
        evaluation_strategy="steps",
        eval_steps=cfg.eval_steps,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        load_best_model_at_end=cfg.load_best_model_at_end,
        metric_for_best_model=cfg.metric_for_best_model,
        greater_is_better=cfg.greater_is_better,
        report_to="none",                           # no wandb dependency
        dataloader_num_workers=2,
        group_by_length=True,                       # efficiency: batch similar lengths
        optim="paged_adamw_32bit",                  # QLoRA standard
    )

    callbacks = [
        MetricsLogger(str(out_path / "training_log.json")),
        EarlyStoppingCallback(early_stopping_patience=3),
    ]

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        dataset_text_field="text",
        max_seq_length=cfg.max_seq_length,
        packing=False,
        callbacks=callbacks,
    )

    # Train
    print(f"\nStarting fine-tuning for {model_name} …")
    t0 = time.time()
    train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    elapsed = time.time() - t0

    # Save adapter weights
    adapter_path = out_path / "adapter"
    trainer.save_model(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))

    # Save training summary
    summary = {
        "model_name": model_name,
        "model_id": MODEL_IDS[model_name],
        "training_time_seconds": elapsed,
        "train_samples": len(train_ds),
        "eval_samples": len(eval_ds),
        **train_result.metrics,
    }
    with open(out_path / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nTraining complete in {elapsed/60:.1f} min.")
    print(f"Adapter saved to: {adapter_path}")
    return str(adapter_path)


# ─────────────────────────────────────────────────────────────────────────────
# Adapter merge
# ─────────────────────────────────────────────────────────────────────────────

def merge_adapter(model_name: str, adapter_path: str, merged_output_dir: str):
    """Merge LoRA adapter into base model weights for efficient inference.

    IMPORTANT: This creates a separate merged checkpoint.
    The original base model weights are not modified.
    """
    from peft import PeftModel

    model_id = MODEL_IDS[model_name]
    merged_path = Path(merged_output_dir) / model_name / "merged"
    merged_path.mkdir(parents=True, exist_ok=True)

    print(f"Loading base model for merge: {model_id}")
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    print(f"Loading adapter from: {adapter_path}")
    model = PeftModel.from_pretrained(base_model, adapter_path)

    print("Merging adapter into base model …")
    model = model.merge_and_unload()

    print(f"Saving merged model to: {merged_path}")
    model.save_pretrained(str(merged_path))

    tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
    tokenizer.save_pretrained(str(merged_path))

    print("Merge complete.")
    return str(merged_path)


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint registry
# ─────────────────────────────────────────────────────────────────────────────

def write_checkpoint_manifest(
    checkpoints: dict,
    output_path: str = "models/checkpoint_manifest.json",
):
    """Write a manifest mapping checkpoint names to paths for the runner."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(checkpoints, f, indent=2)
    print(f"Checkpoint manifest written to {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning")
    subparsers = parser.add_subparsers(dest="command")

    # train sub-command
    train_p = subparsers.add_parser("train", help="Fine-tune a model with QLoRA")
    train_p.add_argument("--model", choices=["gemma", "phi3"], required=True)
    train_p.add_argument("--data_dir", default="data/processed")
    train_p.add_argument("--output_dir", default="models/finetuned")
    train_p.add_argument("--epochs", type=int, default=3)
    train_p.add_argument("--resume", type=str, default=None)

    # merge sub-command
    merge_p = subparsers.add_parser("merge", help="Merge LoRA adapter into base model")
    merge_p.add_argument("--model", choices=["gemma", "phi3"], required=True)
    merge_p.add_argument("--adapter_path", required=True)
    merge_p.add_argument("--output_dir", default="models/merged")

    args = parser.parse_args()

    if args.command == "train":
        cfg = QLoRAConfig(num_train_epochs=args.epochs)
        adapter_path = train(
            model_name=args.model,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            cfg=cfg,
            resume_from_checkpoint=args.resume,
        )
        print(f"\nAdapter path: {adapter_path}")

    elif args.command == "merge":
        merged_path = merge_adapter(
            model_name=args.model,
            adapter_path=args.adapter_path,
            merged_output_dir=args.output_dir,
        )
        print(f"\nMerged model path: {merged_path}")

    else:
        parser.print_help()
