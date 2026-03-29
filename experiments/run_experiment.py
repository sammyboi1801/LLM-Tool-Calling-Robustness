"""
experiments/run_experiment.py
Main experiment runner. Executes all 144 experiment cells (or a specified subset).

Experiment cell = checkpoint x fault_type x injection_rate x recovery_strategy
Full matrix: 4 x 4 x 3 x 3 = 144 cells, 50 tasks each = 7,200 evaluations.

Usage:
    python -m experiments.run_experiment --mode full
    python -m experiments.run_experiment --mode mvp          # 24-cell minimum viable run
    python -m experiments.run_experiment --checkpoint gemma_base --fault null_return --rate 0.3 --strategy none
    python -m experiments.run_experiment --sanity             # sanity check on clean baseline
"""

import argparse
import json
import sys
import time
from itertools import product
from pathlib import Path
from typing import List, Optional

from tqdm import tqdm

from experiments.task_generator import TaskGenerator, EvalTask, load_tasks, save_tasks
from faults.fault_injector import make_injector, FAULT_TYPES
from agent.pipeline import ToolCallingAgent
from agent.tools import get_ground_truth
from eval.metrics import ExperimentLogger, aggregate_metrics, build_full_results_csv
from models.model_loader import load_checkpoint, CHECKPOINT_NAMES


# ─────────────────────────────────────────────────────────────────────────────
# Experiment matrix
# ─────────────────────────────────────────────────────────────────────────────

CHECKPOINTS     = ["gemma_base", "gemma_finetuned", "phi3_base", "phi3_finetuned"]
FAULT_TYPE_LIST = ["clean", "null_return", "wrong_output", "bad_format"]
INJECTION_RATES = [0.0, 0.30, 0.70]
STRATEGIES      = ["none", "self_correction", "majority_voting"]
N_TASKS_PER_CELL = 50          # 50 per cell = 7,200 total for full run

# MVP subset (24 cells, 1,200 tasks)
MVP_FAULT_TYPES     = ["null_return", "wrong_output"]
MVP_INJECTION_RATES = [0.30]
MVP_STRATEGIES      = ["none", "self_correction", "majority_voting"]


def make_experiment_id(
    checkpoint: str, fault_type: str, injection_rate: float, strategy: str
) -> str:
    return f"{checkpoint}__{fault_type}__{injection_rate:.2f}__{strategy}"


def get_experiment_cells(mode: str) -> List[dict]:
    """Return list of experiment cell configs for the given mode."""
    cells = []

    if mode == "sanity":
        # Just clean baseline for all 4 checkpoints
        for ckpt in CHECKPOINTS:
            cells.append({
                "checkpoint": ckpt, "fault_type": "clean",
                "injection_rate": 0.0, "strategy": "none",
            })
        return cells

    if mode == "mvp":
        checkpoints = CHECKPOINTS
        fault_types = MVP_FAULT_TYPES
        rates = MVP_INJECTION_RATES
        strategies = MVP_STRATEGIES
    else:  # "full"
        checkpoints = CHECKPOINTS
        fault_types = FAULT_TYPE_LIST
        rates = INJECTION_RATES
        strategies = STRATEGIES

    for ckpt, ft, rate, strat in product(checkpoints, fault_types, rates, strategies):
        # Skip: fault_type="clean" with injection_rate>0 is contradictory
        if ft == "clean" and rate > 0:
            continue
        # Skip: fault_type!="clean" with injection_rate=0 is no-op
        if ft != "clean" and rate == 0:
            continue
        cells.append({
            "checkpoint": ckpt,
            "fault_type": ft,
            "injection_rate": rate,
            "strategy": strat,
        })

    return cells


# ─────────────────────────────────────────────────────────────────────────────
# Single cell runner
# ─────────────────────────────────────────────────────────────────────────────

def run_cell(
    cell: dict,
    tasks: List[EvalTask],
    output_dir: str = "results",
    manifest_path: str = "models/checkpoint_manifest.json",
    verbose: bool = False,
) -> dict:
    """Run a single experiment cell and return aggregate metrics."""
    exp_id = make_experiment_id(
        cell["checkpoint"], cell["fault_type"],
        cell["injection_rate"], cell["strategy"]
    )

    print(f"\n{'─'*60}")
    print(f"Running: {exp_id}")
    print(f"{'─'*60}")

    # Load model
    model = load_checkpoint(cell["checkpoint"], manifest_path=manifest_path)

    # Create fault injector
    injector = make_injector(
        fault_type=cell["fault_type"],
        injection_rate=cell["injection_rate"],
        seed=42,
    )

    # Create agent
    agent = ToolCallingAgent(
        model_wrapper=model,
        fault_injector=injector,
        recovery_strategy=cell["strategy"],
    )

    # Create logger
    logger = ExperimentLogger(exp_id, output_dir=output_dir)
    meta = {
        "checkpoint": cell["checkpoint"],
        "fault_type": cell["fault_type"],
        "injection_rate": cell["injection_rate"],
        "strategy": cell["strategy"],
    }

    # Run tasks
    t0 = time.time()
    for task in tqdm(tasks, desc=exp_id, leave=False):
        result = agent.run(
            task=task.prompt,
            ground_truth=task.ground_truth,
        )
        result["task_id"] = task.task_id
        result["expected_tool"] = task.expected_tool
        logger.log(result, experiment_meta=meta)

        if verbose:
            correct = result.get("final_answer") == task.ground_truth
            print(f"  [{task.task_id}] {'✓' if correct else '✗'} "
                  f"answer={result.get('final_answer')} gt={task.ground_truth}")

    elapsed = time.time() - t0
    summary = logger.save_summary()
    summary["elapsed_seconds"] = elapsed

    print(f"  accuracy={summary.get('accuracy', 0):.3f} "
          f"recovery_rate={summary.get('recovery_rate') or 'N/A'} "
          f"retries={summary.get('avg_retries', 0):.2f} "
          f"latency={summary.get('avg_latency_ms', 0):.0f}ms "
          f"time={elapsed:.1f}s")

    # Free GPU memory
    del model
    import torch, gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="CS6180 Experiment Runner")
    parser.add_argument("--mode", choices=["full", "mvp", "sanity", "single"],
                        default="mvp",
                        help="Experiment mode: full (144 cells), mvp (24 cells), "
                             "sanity (clean baseline only), single (one cell)")
    parser.add_argument("--checkpoint", choices=CHECKPOINTS, default=None,
                        help="(single mode) Which checkpoint to use")
    parser.add_argument("--fault", choices=FAULT_TYPE_LIST, default="clean",
                        help="(single mode) Fault type")
    parser.add_argument("--rate", type=float, default=0.0,
                        help="(single mode) Injection rate")
    parser.add_argument("--strategy", choices=["none", "self_correction", "majority_voting"],
                        default="none", help="(single mode) Recovery strategy")
    parser.add_argument("--n_tasks", type=int, default=N_TASKS_PER_CELL,
                        help="Tasks per cell")
    parser.add_argument("--output_dir", default="results")
    parser.add_argument("--manifest", default="models/checkpoint_manifest.json")
    parser.add_argument("--tasks_file", default=None,
                        help="Path to pre-generated tasks JSONL (generated if not exists)")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--skip_existing", action="store_true",
                        help="Skip cells with existing summary files")
    args = parser.parse_args()

    # Generate or load tasks
    tasks_path = args.tasks_file or "experiments/eval_tasks.jsonl"
    if not Path(tasks_path).exists():
        print(f"Generating evaluation tasks → {tasks_path}")
        gen = TaskGenerator(seed=42)
        all_tasks = gen.generate_all(n_per_tool=args.n_tasks)
        save_tasks(all_tasks, tasks_path)
    else:
        print(f"Loading tasks from {tasks_path}")
        all_tasks = load_tasks(tasks_path)

    tasks = all_tasks[:args.n_tasks * 4]  # balanced across tools
    print(f"Using {len(tasks)} tasks per cell")

    # Build cell list
    if args.mode == "single":
        if args.checkpoint is None:
            parser.error("--checkpoint required for single mode")
        cells = [{
            "checkpoint": args.checkpoint,
            "fault_type": args.fault,
            "injection_rate": args.rate,
            "strategy": args.strategy,
        }]
    else:
        cells = get_experiment_cells(args.mode)

    print(f"\nExperiment mode: {args.mode} ({len(cells)} cells)")
    print(f"Output dir: {args.output_dir}")

    # Run cells
    all_summaries = []
    skipped = 0

    for i, cell in enumerate(cells):
        exp_id = make_experiment_id(
            cell["checkpoint"], cell["fault_type"],
            cell["injection_rate"], cell["strategy"]
        )

        # Skip if exists
        if args.skip_existing:
            summary_path = Path(args.output_dir) / f"{exp_id}_summary.json"
            if summary_path.exists():
                print(f"[{i+1}/{len(cells)}] Skipping (exists): {exp_id}")
                skipped += 1
                continue

        print(f"\n[{i+1}/{len(cells)}] {exp_id}")
        try:
            summary = run_cell(
                cell=cell,
                tasks=tasks,
                output_dir=args.output_dir,
                manifest_path=args.manifest,
                verbose=args.verbose,
            )
            all_summaries.append(summary)
        except KeyboardInterrupt:
            print("\nInterrupted. Saving partial results.")
            break
        except Exception as e:
            print(f"  ERROR in cell {exp_id}: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"\n{'='*60}")
    print(f"Completed {len(all_summaries)} cells "
          f"({'skipped ' + str(skipped) if skipped else ''})")

    # Build combined CSV
    csv_path = build_full_results_csv(args.output_dir)
    if csv_path:
        print(f"Combined results saved to: {csv_path}")

    print("Done.")


if __name__ == "__main__":
    main()
