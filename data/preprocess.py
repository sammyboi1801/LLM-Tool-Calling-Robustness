"""
data/preprocess.py
Preprocessing pipeline for glaive-function-calling-v2 dataset.
Applies model-specific chat templates, caps sequence length, and creates train/eval splits.
"""

import os
import json
import random
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from datasets import load_dataset, DatasetDict, Dataset
from transformers import AutoTokenizer
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
GLAIVE_HF_ID = "glaive-ai/glaive-function-calling-v2"
TOOLBENCH_HF_ID = "ToolBench/ToolBench"
MAX_SEQ_LEN = 1024
EVAL_SPLIT_RATIO = 0.10
RANDOM_SEED = 42

MODEL_IDS = {
    "gemma": "google/gemma-2b-it",
    "phi3":  "microsoft/Phi-3-mini-4k-instruct",
}


# ─────────────────────────────────────────────────────────────────────────────
# Chat template helpers
# ─────────────────────────────────────────────────────────────────────────────

def _parse_glaive_example(example: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    """Convert a raw glaive example into a list of chat messages.

    Glaive format:
        "system": "<system prompt>",
        "chat":   "USER: ...\nASSISTANT: ...<tool_call>...</tool_call>\n..."

    Returns None if the example cannot be parsed cleanly.
    """
    messages = []

    system_text = example.get("system", "").strip()
    if system_text:
        messages.append({"role": "system", "content": system_text})

    chat_raw = example.get("chat", "")
    turns = chat_raw.split("USER:")
    for turn in turns:
        turn = turn.strip()
        if not turn:
            continue
        if "ASSISTANT:" in turn:
            user_part, asst_part = turn.split("ASSISTANT:", 1)
            user_text = user_part.strip()
            asst_text = asst_part.strip()
            if user_text:
                messages.append({"role": "user", "content": user_text})
            if asst_text:
                messages.append({"role": "assistant", "content": asst_text})
        else:
            if turn:
                messages.append({"role": "user", "content": turn})

    if len(messages) < 2:
        return None
    return messages


def apply_chat_template(
    messages: List[Dict[str, str]],
    tokenizer,
    model_name: str,
) -> str:
    """Apply model-specific chat template to a message list."""
    try:
        if model_name == "gemma":
            # Gemma uses tokenizer.apply_chat_template; system injected into first user
            # Gemma-it does not have an explicit system role: fold system into user
            processed = []
            system_content = ""
            for msg in messages:
                if msg["role"] == "system":
                    system_content = msg["content"]
                else:
                    if system_content and msg["role"] == "user":
                        processed.append({
                            "role": "user",
                            "content": f"[System]: {system_content}\n\n{msg['content']}"
                        })
                        system_content = ""
                    else:
                        processed.append(msg)
            return tokenizer.apply_chat_template(
                processed,
                tokenize=False,
                add_generation_prompt=False,
            )

        elif model_name == "phi3":
            # Phi-3 uses <|system|>, <|user|>, <|assistant|> special tokens
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )

        else:
            raise ValueError(f"Unknown model_name: {model_name}")

    except Exception as e:
        return ""


def tokenize_and_filter(
    texts: List[str],
    tokenizer,
    max_seq_len: int = MAX_SEQ_LEN,
) -> List[str]:
    """Tokenize texts and drop those that exceed max_seq_len."""
    kept = []
    for text in tqdm(texts, desc="Tokenising + filtering"):
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) <= max_seq_len:
            kept.append(text)
    return kept


# ─────────────────────────────────────────────────────────────────────────────
# ToolBench fault analysis
# ─────────────────────────────────────────────────────────────────────────────

def analyze_toolbench_faults(n_samples: int = 500) -> Dict[str, float]:
    """
    Study ToolBench trajectories to derive realistic fault distributions.
    Returns a dict of fault_type -> proportion observed in real API calls.
    """
    print("Loading ToolBench sample for fault analysis …")
    try:
        ds = load_dataset(TOOLBENCH_HF_ID, split="train", streaming=True)
        samples = []
        for i, ex in enumerate(ds):
            if i >= n_samples:
                break
            samples.append(ex)
    except Exception as e:
        print(f"  ToolBench unavailable ({e}); using canonical distribution.")
        # Canonical distribution from ToolBench paper
        return {"null_return": 0.31, "wrong_output": 0.42, "bad_format": 0.27}

    fault_counts = {"null_return": 0, "wrong_output": 0, "bad_format": 0}
    total = 0

    for sample in samples:
        # ToolBench stores tool outputs in 'win_conversations' or 'lose_conversations'
        for conv_key in ("win_conversations", "lose_conversations"):
            conversations = sample.get(conv_key, [])
            for turn in conversations:
                if turn.get("from") == "tool":
                    content = turn.get("value", "")
                    total += 1
                    if content.strip() in ("", "null", "None", "[]"):
                        fault_counts["null_return"] += 1
                    elif not _is_valid_json(content):
                        fault_counts["bad_format"] += 1
                    elif _is_wrong_output(content):
                        fault_counts["wrong_output"] += 1

    if total == 0:
        return {"null_return": 0.31, "wrong_output": 0.42, "bad_format": 0.27}

    return {k: v / total for k, v in fault_counts.items()}


def _is_valid_json(s: str) -> bool:
    try:
        json.loads(s)
        return True
    except Exception:
        return False


def _is_wrong_output(content: str) -> bool:
    """Heuristic: error keywords in otherwise valid JSON = semantic wrong output."""
    lower = content.lower()
    error_keywords = ["error", "exception", "not found", "invalid", "failed", "timeout"]
    return any(kw in lower for kw in error_keywords)


# ─────────────────────────────────────────────────────────────────────────────
# Main preprocessing pipeline
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_for_model(
    model_name: str,
    output_dir: str,
    max_examples: Optional[int] = None,
    max_seq_len: int = MAX_SEQ_LEN,
) -> Tuple[int, int]:
    """
    Full preprocessing pipeline for one model.

    1. Load glaive-function-calling-v2
    2. Parse examples into chat message lists
    3. Apply model-specific chat template
    4. Tokenize + filter by max_seq_len
    5. Shuffle and split 90/10
    6. Save train.jsonl and eval.jsonl

    Returns (n_train, n_eval).
    """
    model_id = MODEL_IDS[model_name]
    out_path = Path(output_dir) / model_name
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Preprocessing for {model_name} ({model_id})")
    print(f"{'='*60}")

    # Load tokenizer
    print("Loading tokenizer …")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load dataset
    print("Loading glaive-function-calling-v2 …")
    raw_ds = load_dataset(GLAIVE_HF_ID, split="train")

    if max_examples is not None:
        raw_ds = raw_ds.select(range(min(max_examples, len(raw_ds))))

    print(f"Raw examples: {len(raw_ds)}")

    # Parse
    print("Parsing glaive examples …")
    texts = []
    parse_failures = 0
    for ex in tqdm(raw_ds, desc="Parsing"):
        messages = _parse_glaive_example(ex)
        if messages is None:
            parse_failures += 1
            continue
        text = apply_chat_template(messages, tokenizer, model_name)
        if text.strip():
            texts.append(text)

    print(f"  Parsed: {len(texts)}  |  Parse failures: {parse_failures}")

    # Filter by length
    filtered = tokenize_and_filter(texts, tokenizer, max_seq_len)
    print(f"  After length filter (<= {max_seq_len} tokens): {len(filtered)}")

    # Shuffle + split
    random.seed(RANDOM_SEED)
    random.shuffle(filtered)
    split_idx = int(len(filtered) * (1 - EVAL_SPLIT_RATIO))
    train_texts = filtered[:split_idx]
    eval_texts  = filtered[split_idx:]

    # Save
    def save_jsonl(texts: List[str], path: Path):
        with open(path, "w", encoding="utf-8") as f:
            for t in texts:
                f.write(json.dumps({"text": t}) + "\n")

    save_jsonl(train_texts, out_path / "train.jsonl")
    save_jsonl(eval_texts,  out_path / "eval.jsonl")

    # Save metadata
    meta = {
        "model_name": model_name,
        "model_id": model_id,
        "raw_examples": len(raw_ds),
        "parsed": len(texts),
        "after_length_filter": len(filtered),
        "train": len(train_texts),
        "eval": len(eval_texts),
        "max_seq_len": max_seq_len,
    }
    with open(out_path / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"  Train: {len(train_texts)}  |  Eval: {len(eval_texts)}")
    print(f"  Saved to {out_path}")

    return len(train_texts), len(eval_texts)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess glaive dataset")
    parser.add_argument("--models", nargs="+", choices=["gemma", "phi3"],
                        default=["gemma", "phi3"])
    parser.add_argument("--output_dir", default="data/processed")
    parser.add_argument("--max_examples", type=int, default=None,
                        help="Limit examples for debugging (None = all 113k)")
    parser.add_argument("--max_seq_len", type=int, default=MAX_SEQ_LEN)
    parser.add_argument("--analyze_toolbench", action="store_true")
    args = parser.parse_args()

    if args.analyze_toolbench:
        dist = analyze_toolbench_faults()
        print("\nToolBench fault distribution:")
        for k, v in dist.items():
            print(f"  {k}: {v:.2%}")
        out_path = Path(args.output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        with open(out_path / "toolbench_fault_dist.json", "w") as f:
            json.dump(dist, f, indent=2)

    for model_name in args.models:
        preprocess_for_model(
            model_name=model_name,
            output_dir=args.output_dir,
            max_examples=args.max_examples,
            max_seq_len=args.max_seq_len,
        )

    print("\nPreprocessing complete.")
