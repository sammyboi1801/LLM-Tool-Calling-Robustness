"""
eval/forgetting_benchmark.py
Catastrophic forgetting benchmarks: MMLU, ARC-Challenge, GSM8K.
Run on both base and fine-tuned checkpoints.
"""

import json
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from datasets import load_dataset
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

BENCHMARK_CONFIGS = {
    "mmlu": {
        "hf_id": "cais/mmlu",
        "split": "test",
        "subset": "all",
        "n_samples": 500,
        "n_shot": 5,
        "description": "General knowledge and reasoning (5-shot)",
    },
    "arc_challenge": {
        "hf_id": "allenai/ai2_arc",
        "split": "test",
        "subset": "ARC-Challenge",
        "n_samples": 300,
        "n_shot": 0,
        "description": "Science reasoning (0-shot)",
    },
    "gsm8k": {
        "hf_id": "gsm8k",
        "split": "test",
        "subset": "main",
        "n_samples": 200,
        "n_shot": 0,
        "description": "Math word problems (0-shot)",
    },
}

ANSWER_CHOICES = ["A", "B", "C", "D"]


# ─────────────────────────────────────────────────────────────────────────────
# Dataset formatters
# ─────────────────────────────────────────────────────────────────────────────

def format_mmlu_example(example: Dict, include_answer: bool = True) -> Tuple[str, str]:
    """Format MMLU example into a prompt/answer pair."""
    choices = example["choices"]
    q = example["question"].strip()
    choices_str = "\n".join(
        f"{ANSWER_CHOICES[i]}. {c}" for i, c in enumerate(choices)
    )
    prompt = f"Question: {q}\n{choices_str}\nAnswer:"
    answer_idx = example["answer"]
    answer = ANSWER_CHOICES[answer_idx] if isinstance(answer_idx, int) else str(answer_idx)
    return prompt, answer


def format_arc_example(example: Dict) -> Tuple[str, str]:
    """Format ARC-Challenge example into a prompt/answer pair."""
    choices = example["choices"]
    labels = choices["label"]
    texts = choices["text"]
    q = example["question"].strip()
    choices_str = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
    prompt = f"Question: {q}\n{choices_str}\nAnswer:"
    answer = example["answerKey"]
    return prompt, answer


def format_gsm8k_example(example: Dict) -> Tuple[str, str]:
    """Format GSM8K example into a prompt/answer pair."""
    q = example["question"].strip()
    prompt = f"Question: {q}\nAnswer:"
    # Extract numeric answer from GSM8K format: "#### <number>"
    answer_text = example["answer"]
    match = re.search(r"####\s*([0-9,.\-]+)", answer_text)
    if match:
        answer = match.group(1).replace(",", "")
    else:
        answer = answer_text.strip()
    return prompt, answer


# ─────────────────────────────────────────────────────────────────────────────
# Answer extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_mc_answer(text: str) -> Optional[str]:
    """Extract a multiple-choice answer (A/B/C/D) from model output."""
    text = text.strip().upper()
    # Look for standalone letter at start
    match = re.match(r"^([ABCD])[\s\.\:\)]", text)
    if match:
        return match.group(1)
    # Look for "The answer is X"
    match = re.search(r"(?:ANSWER|THE ANSWER)[\s:IS]+([ABCD])\b", text)
    if match:
        return match.group(1)
    # Last resort: first occurrence of ABCD
    match = re.search(r"\b([ABCD])\b", text)
    if match:
        return match.group(1)
    return None


def extract_numeric_answer(text: str) -> Optional[str]:
    """Extract a numeric answer from GSM8K model output."""
    # Look for #### pattern (chain-of-thought format)
    match = re.search(r"####\s*([0-9,.\-]+)", text)
    if match:
        return match.group(1).replace(",", "")
    # Look for last number in text
    numbers = re.findall(r"-?[0-9]+(?:\.[0-9]+)?", text.replace(",", ""))
    if numbers:
        return numbers[-1]
    return None


def answers_match_benchmark(
    predicted: Optional[str],
    gold: str,
    benchmark: str,
) -> bool:
    """Compare predicted vs. gold answer for a given benchmark."""
    if predicted is None:
        return False
    if benchmark in ("mmlu", "arc_challenge"):
        return predicted.strip().upper() == gold.strip().upper()
    elif benchmark == "gsm8k":
        try:
            return abs(float(predicted) - float(gold)) < 0.01
        except ValueError:
            return predicted.strip() == gold.strip()
    return predicted.strip() == gold.strip()


# ─────────────────────────────────────────────────────────────────────────────
# Few-shot prompt builder
# ─────────────────────────────────────────────────────────────────────────────

def build_fewshot_prompt(
    examples: List[Tuple[str, str]],
    test_prompt: str,
    n_shot: int,
) -> str:
    """Build a few-shot prompt from examples."""
    if n_shot == 0 or not examples:
        return test_prompt
    shots = examples[:n_shot]
    parts = []
    for p, a in shots:
        parts.append(f"{p} {a}")
    parts.append(test_prompt)
    return "\n\n".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# Benchmark runner
# ─────────────────────────────────────────────────────────────────────────────

class ForgettingBenchmarkRunner:
    """
    Runs MMLU, ARC-Challenge, and GSM8K on a ModelWrapper.
    Designed to be called before and after fine-tuning.
    """

    def __init__(self, model_wrapper, seed: int = 42):
        self.model = model_wrapper
        self.seed = seed
        self._rng = random.Random(seed)

    def run_all(self, output_dir: str = "results/forgetting") -> Dict[str, Any]:
        """Run all three benchmarks and return combined results."""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        all_results = {}

        for bname in ["mmlu", "arc_challenge", "gsm8k"]:
            print(f"\n{'='*50}")
            print(f"Running {bname.upper()} for {self.model.checkpoint_name}")
            print(f"{'='*50}")
            result = self.run_benchmark(bname, output_dir)
            all_results[bname] = result

        # Save combined summary
        summary = {
            "checkpoint": self.model.checkpoint_name,
            "mmlu_accuracy": all_results["mmlu"]["accuracy"],
            "arc_accuracy": all_results["arc_challenge"]["accuracy"],
            "gsm8k_accuracy": all_results["gsm8k"]["accuracy"],
        }
        summary_path = Path(output_dir) / f"{self.model.checkpoint_name}_forgetting_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        print(f"\nForgetting benchmark results for {self.model.checkpoint_name}:")
        for k, v in summary.items():
            if k != "checkpoint":
                print(f"  {k}: {v:.3f}")

        return summary

    def run_benchmark(self, benchmark_name: str, output_dir: str) -> Dict[str, Any]:
        """Run a single benchmark."""
        cfg = BENCHMARK_CONFIGS[benchmark_name]

        print(f"Loading {cfg['hf_id']} ({cfg.get('subset', '')}) …")
        try:
            if cfg.get("subset"):
                ds = load_dataset(cfg["hf_id"], cfg["subset"], split=cfg["split"])
            else:
                ds = load_dataset(cfg["hf_id"], split=cfg["split"])
        except Exception as e:
            print(f"  WARNING: Could not load {benchmark_name}: {e}")
            return {"accuracy": None, "n": 0, "error": str(e)}

        # Sample examples
        indices = list(range(len(ds)))
        self._rng.shuffle(indices)
        sample_indices = indices[:cfg["n_samples"]]

        # Get few-shot examples (from train split, not test)
        fewshot_examples = []
        if cfg["n_shot"] > 0:
            try:
                if cfg.get("subset"):
                    train_ds = load_dataset(cfg["hf_id"], cfg["subset"], split="train")
                else:
                    train_ds = load_dataset(cfg["hf_id"], split="train")
                for i in range(min(cfg["n_shot"] + 5, len(train_ds))):
                    p, a = self._format_example(train_ds[i], benchmark_name)
                    fewshot_examples.append((p, a))
            except Exception:
                pass

        # Evaluate
        correct = 0
        total = 0
        records = []

        for idx in tqdm(sample_indices, desc=benchmark_name):
            example = ds[idx]
            try:
                test_prompt, gold = self._format_example(example, benchmark_name)
            except Exception:
                continue

            prompt = build_fewshot_prompt(fewshot_examples, test_prompt, cfg["n_shot"])

            t0 = time.perf_counter()
            gen = self.model.generate(prompt)
            latency_ms = (time.perf_counter() - t0) * 1000

            generated_text = gen["text"]

            if benchmark_name in ("mmlu", "arc_challenge"):
                predicted = extract_mc_answer(generated_text)
            else:
                predicted = extract_numeric_answer(generated_text)

            is_correct = answers_match_benchmark(predicted, gold, benchmark_name)
            correct += int(is_correct)
            total += 1

            records.append({
                "idx": idx,
                "gold": gold,
                "predicted": predicted,
                "correct": is_correct,
                "generated_text": generated_text[:200],
                "latency_ms": latency_ms,
            })

        accuracy = correct / total if total > 0 else 0.0

        # Save raw records
        raw_path = Path(output_dir) / f"{self.model.checkpoint_name}_{benchmark_name}_raw.jsonl"
        with open(raw_path, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

        result = {
            "benchmark": benchmark_name,
            "checkpoint": self.model.checkpoint_name,
            "n": total,
            "correct": correct,
            "accuracy": accuracy,
            "description": cfg["description"],
        }
        print(f"  Accuracy: {accuracy:.3f} ({correct}/{total})")
        return result

    def _format_example(self, example: Dict, benchmark: str) -> Tuple[str, str]:
        if benchmark == "mmlu":
            return format_mmlu_example(example)
        elif benchmark == "arc_challenge":
            return format_arc_example(example)
        elif benchmark == "gsm8k":
            return format_gsm8k_example(example)
        else:
            raise ValueError(f"Unknown benchmark: {benchmark}")


# ─────────────────────────────────────────────────────────────────────────────
# Forgetting delta computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_forgetting_deltas(
    base_results: Dict[str, float],
    finetuned_results: Dict[str, float],
) -> Dict[str, float]:
    """
    Compute accuracy deltas (fine-tuned minus base) for each benchmark.
    A negative delta = forgetting. A delta > 0.03 drop flags as significant.
    """
    deltas = {}
    for k in ("mmlu_accuracy", "arc_accuracy", "gsm8k_accuracy"):
        base = base_results.get(k)
        ft = finetuned_results.get(k)
        if base is not None and ft is not None:
            deltas[k] = ft - base
        else:
            deltas[k] = None

    deltas["significant_forgetting"] = any(
        d is not None and d < -0.03 for d in deltas.values()
        if isinstance(d, (int, float))
    )
    return deltas
