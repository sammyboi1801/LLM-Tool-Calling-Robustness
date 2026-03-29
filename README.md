# CS6180: Does Fine-Tuning Actually Make Small LLMs More Robust?
## Testing Tool-Calling and Fault Recovery in Gemma 2B and Phi-3 Mini

---

## Research Question

When you fine-tune a small language model on a tool-calling dataset, does it get better at
recovering from faulty tool outputs — or just better at calling tools in the first place?
And does it matter whether the model already had some tool-calling ability before fine-tuning?

---

## Project Structure

```
cs6180_project/
├── data/
│   └── preprocess.py          # Glaive dataset preprocessing + ToolBench fault analysis
├── models/
│   ├── finetune.py            # QLoRA fine-tuning (train + merge sub-commands)
│   └── model_loader.py        # Inference wrapper for all 4 checkpoints
├── agent/
│   ├── tools.py               # 4 simulated tools (calculator, weather, database, converter)
│   └── pipeline.py            # LangGraph agent with fault injection hooks
├── faults/
│   └── fault_injector.py      # 3 fault types: null_return, wrong_output, bad_format
├── recovery/                  # Recovery strategies are implemented in agent/pipeline.py
├── eval/
│   ├── metrics.py             # All evaluation metrics + logger
│   └── forgetting_benchmark.py # MMLU, ARC-Challenge, GSM8K
├── experiments/
│   ├── task_generator.py      # Generates 200 evaluation tasks (50 per tool)
│   └── run_experiment.py      # Main experiment runner (full/mvp/sanity/single modes)
├── analysis/
│   └── plots.py               # All 6 paper figures + statistical tests
├── smoke_test.py              # End-to-end test (no GPU required)
├── requirements.txt
└── README.md
```

---

## Hardware Requirements

| Task | Minimum VRAM | Free Option |
|---|---|---|
| Gemma 2B fine-tuning (QLoRA 4-bit) | 8 GB | Kaggle (2× T4, 30 hr/week) |
| Phi-3 Mini fine-tuning (QLoRA 4-bit) | 12 GB | Kaggle or Colab Pro |
| Inference & evaluation | 8 GB | Colab free T4 |
| Data preprocessing | CPU only | Any machine |

---

## Quickstart (No GPU)

Install dependencies and run the smoke test to verify all components:

```bash
pip install -r requirements.txt
python smoke_test.py
```

Expected output: all 15 tests pass. This validates the entire pipeline (tools, fault injector,
agent, metrics, task generator) without requiring a GPU or real model weights.

---

## Full Reproduction (With GPU)

### Step 1: Preprocess Data

```bash
# Full dataset (113k examples, both models) — ~30 min CPU
python -m data.preprocess --models gemma phi3 --output_dir data/processed

# Debug run (5k examples)
python -m data.preprocess --models gemma phi3 --output_dir data/processed --max_examples 5000

# Also analyze ToolBench for fault distribution
python -m data.preprocess --analyze_toolbench --output_dir data/processed
```

### Step 2: Fine-Tune Models (on Kaggle/Colab)

```bash
# Fine-tune Gemma 2B (run on Kaggle T4 x2, ~4-6 hours)
python -m models.finetune train --model gemma \
    --data_dir data/processed --output_dir models/finetuned

# Fine-tune Phi-3 Mini (run on Kaggle T4 x2 or Colab Pro, ~6-8 hours)
python -m models.finetune train --model phi3 \
    --data_dir data/processed --output_dir models/finetuned

# Merge LoRA adapters into base weights for faster inference
python -m models.finetune merge --model gemma \
    --adapter_path models/finetuned/gemma/adapter \
    --output_dir models/merged

python -m models.finetune merge --model phi3 \
    --adapter_path models/finetuned/phi3/adapter \
    --output_dir models/merged
```

### Step 3: Register Checkpoints

Create `models/checkpoint_manifest.json` pointing to all 4 checkpoints:

```json
{
  "gemma_base":      "google/gemma-2b-it",
  "gemma_finetuned": "models/merged/gemma/merged",
  "phi3_base":       "microsoft/Phi-3-mini-4k-instruct",
  "phi3_finetuned":  "models/merged/phi3/merged"
}
```

### Step 4: Run Experiments

```bash
# Sanity check: clean baseline for all 4 checkpoints (~1 hour)
python -m experiments.run_experiment --mode sanity --output_dir results

# MVP run: 24 cells, 1,200 tasks (~4-6 hours)
python -m experiments.run_experiment --mode mvp --output_dir results

# Full run: 144 cells, 7,200 tasks (~24-48 hours)
python -m experiments.run_experiment --mode full --output_dir results

# Single cell (for debugging)
python -m experiments.run_experiment --mode single \
    --checkpoint gemma_base --fault null_return --rate 0.3 --strategy none \
    --n_tasks 50

# Resume interrupted run
python -m experiments.run_experiment --mode full --skip_existing
```

### Step 5: Forgetting Benchmarks

```bash
# Run MMLU, ARC-Challenge, GSM8K on all checkpoints
python -c "
from models.model_loader import load_checkpoint
from eval.forgetting_benchmark import ForgettingBenchmarkRunner

for ckpt in ['gemma_base', 'gemma_finetuned', 'phi3_base', 'phi3_finetuned']:
    model = load_checkpoint(ckpt)
    runner = ForgettingBenchmarkRunner(model)
    runner.run_all(output_dir='results/forgetting')
    del model
"
```

### Step 6: Generate Figures

```bash
python -m analysis.plots --results_dir results --output_dir analysis/figures
```

Outputs:
- `fig1_recovery_rate_table.{pdf,png}` — Heatmap: recovery rate by checkpoint × fault type
- `fig2_fault_severity_curves.{pdf,png}` — Accuracy vs. injection rate
- `fig3_strategy_comparison.{pdf,png}` — Recovery strategy grouped bar
- `fig4_finetuning_delta.{pdf,png}` — Fine-tuning effect on recovery rate
- `fig5_forgetting_table.{pdf,png}` — Catastrophic forgetting table
- `fig6_failure_modes.{pdf,png}` — Failure mode distribution stacked bar
- `statistical_tests.txt` — Mann-Whitney U and Kruskal-Wallis tests

---

## Experiment Matrix

| Dimension | Values | Count |
|---|---|---|
| Model checkpoints | gemma_base, gemma_finetuned, phi3_base, phi3_finetuned | 4 |
| Fault types | clean, null_return, wrong_output, bad_format | 4 |
| Injection rates | 0%, 30%, 70% | 3 |
| Recovery strategies | none, self_correction, majority_voting | 3 |

Full matrix: 4 × 4 × 3 × 3 = 144 cells · 50 tasks each = **7,200 evaluations**

MVP subset (recommended starting point): 4 × 2 × 1 × 3 = **24 cells, 1,200 tasks**

---

## QLoRA Configuration (Section 5.1)

| Hyperparameter | Value | Rationale |
|---|---|---|
| Quantisation bits | 4 | Fits both models on single T4 (16 GB) |
| LoRA rank (r) | 16 | Balances capacity vs. VRAM |
| LoRA alpha | 32 | Standard 2× rank scaling |
| Target modules | q_proj, v_proj | Most impactful for task adaptation |
| Dropout | 0.05 | Light regularisation |
| Learning rate | 2e-4 | Standard for QLoRA SFT |
| Effective batch size | 16 | 4 per device × 4 gradient accumulation steps |
| Epochs | 3 | Sufficient for convergence on glaive |
| Max sequence length | 1024 | Covers majority of glaive examples |

---

## Fault Types

| Fault | Description | Example |
|---|---|---|
| `null_return` | Tool returns empty/null | `""`, `null`, `{}`, `[]` |
| `wrong_output` | Plausible but incorrect value | Result perturbed by ±25% |
| `bad_format` | Unparseable output | Truncated JSON, XML, plain text |
| `clean` | No fault (control) | Normal tool output |

---

## Recovery Strategies

| Strategy | Mechanism | Max Retries | Compute |
|---|---|---|---|
| `none` | Accept first output | 0 | 1× inference |
| `self_correction` | Model verifies and optionally retries | 3 | ~2-3× |
| `majority_voting` | Call tool 3× and take median/mode | N/A | 3× (parallel) |

---

## Evaluation Metrics

| Metric | Definition |
|---|---|
| Accuracy | Correct final answer (exact match or ±0.01 for floats) |
| Recovery rate | Accuracy on faulted calls only |
| Avg retries | Mean tool re-calls per task |
| Latency (ms) | Wall-clock time, task start to final answer |
| Fault detection rate | Fraction of injected faults the model flagged (self-correction) |
| False alarm rate | Fraction of clean outputs incorrectly flagged |
| Failure mode distribution | silent_wrong / explicit_error / hallucinated_fix / correct_refusal |

---

## Datasets

| Dataset | Size | HuggingFace ID | Use |
|---|---|---|---|
| glaive-function-calling-v2 | 113k | `glaive-ai/glaive-function-calling-v2` | Fine-tuning only |
| ToolBench | 16k trajectories | `ToolBench/ToolBench` | Fault scenario design only |

---

## Important Notes

- **Keep base model weights untouched.** The `finetune.py merge` command creates a separate merged checkpoint. Original weights are never modified.
- **Pin package versions.** QLoRA is sensitive to library version mismatches. Use `requirements.txt` exactly.
- **GPU quota.** Start fine-tuning at the beginning of Week 2. If Phi-3 Mini takes longer, run Gemma 2B first and begin experiments while Phi-3 trains.
- **Majority voting and wrong_output.** If the wrong answer is deterministic (not stochastic), majority voting cannot help and will vote consistently wrong. This is a documented limitation.

---

## Expected Results (Hypothesised)

1. Fine-tuning improves tool selection accuracy for both models — replicates prior work.
2. Fine-tuning improves recovery from structural faults (bad format, null return) — models learn output schemas.
3. Fine-tuning does NOT reliably improve recovery from semantic faults (wrong output) — novel finding.
4. Phi-3 Mini recovers better before fine-tuning; Gemma 2B benefits more from fine-tuning.
5. Self-correction is better for wrong output; majority voting is better for null return.

A finding that contradicts these hypotheses is equally valid — report what the data shows.
