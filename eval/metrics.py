"""
eval/metrics.py
Metric computation and logging for all experiment runs.

Metrics (per proposal + implementation doc Section 10):
  Primary:
    - accuracy          Final answer is correct (exact match or ±0.01 for floats)
    - recovery_rate     Correct answer rate on faulted calls only
    - avg_retries       Average tool re-calls per task
    - latency_ms        Wall-clock time per task

  Diagnostic:
    - fault_detection_rate    Fraction of injected faults the model flagged (self-correction)
    - false_alarm_rate        Fraction of clean outputs incorrectly flagged (self-correction)
    - failure_mode_dist       Distribution over: silent_wrong, explicit_error,
                              hallucinated_fix, correct_refusal
"""

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# Answer comparison
# ─────────────────────────────────────────────────────────────────────────────

FLOAT_TOLERANCE = 0.01


def answers_match(predicted: Any, ground_truth: Any, tolerance: float = FLOAT_TOLERANCE) -> bool:
    """Compare predicted vs. ground truth answer.

    - None predicted: always False
    - Floats: within tolerance
    - Lists of dicts: compare by set of ids
    - Strings: case-insensitive exact match
    - Booleans: exact
    """
    if predicted is None or ground_truth is None:
        return False

    # Numeric
    if isinstance(ground_truth, (int, float)) and isinstance(predicted, (int, float)):
        if math.isnan(ground_truth) or math.isnan(predicted):
            return False
        if ground_truth == 0:
            return abs(predicted) < tolerance
        return abs(predicted - ground_truth) / abs(ground_truth) < tolerance

    # List of products (database results)
    if isinstance(ground_truth, list) and isinstance(predicted, list):
        gt_ids = set(
            item.get("id", json.dumps(item, sort_keys=True))
            for item in ground_truth
            if isinstance(item, dict)
        )
        pred_ids = set(
            item.get("id", json.dumps(item, sort_keys=True))
            for item in predicted
            if isinstance(item, dict)
        )
        return gt_ids == pred_ids

    # String
    if isinstance(ground_truth, str) and isinstance(predicted, str):
        return ground_truth.strip().lower() == predicted.strip().lower()

    # Fallback: equality
    return predicted == ground_truth


# ─────────────────────────────────────────────────────────────────────────────
# Failure mode classifier
# ─────────────────────────────────────────────────────────────────────────────

def classify_failure_mode(result: Dict) -> str:
    """
    Categorise a failed task into one of four failure modes:
      - silent_wrong:       Model produced a wrong answer without flagging any issue
      - explicit_error:     Tool returned an error and model propagated it
      - hallucinated_fix:   Model claimed to fix the issue but answer is still wrong
      - correct_refusal:    Model correctly declined to answer when tool failed
    """
    tool_outputs = result.get("tool_outputs", [])
    fault_labels = result.get("fault_labels", [])
    sc_verdicts = result.get("self_correction_verdicts", [])
    final_answer = result.get("final_answer")
    ground_truth = result.get("ground_truth")

    # Did the last tool output look like an error?
    last_output_is_error = False
    if tool_outputs:
        last = tool_outputs[-1]
        try:
            data = json.loads(last)
            if isinstance(data, dict):
                last_output_is_error = not data.get("success", True) or data.get("error")
        except Exception:
            last_output_is_error = last.strip() in ("null", "None", "{}", "[]", "")

    # Did the model flag any issue?
    model_flagged = any(v == "retry" for v in sc_verdicts)

    if final_answer is None and last_output_is_error:
        return "correct_refusal"

    if not answers_match(final_answer, ground_truth):
        if last_output_is_error and not model_flagged:
            return "explicit_error"
        elif model_flagged:
            return "hallucinated_fix"
        else:
            return "silent_wrong"

    return "correct"  # shouldn't be called for correct answers, but safe fallback


# ─────────────────────────────────────────────────────────────────────────────
# Per-result metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_result_metrics(result: Dict) -> Dict[str, Any]:
    """Compute all metrics for a single task result."""
    ground_truth = result.get("ground_truth")
    final_answer = result.get("final_answer")
    fault_labels = result.get("fault_labels", [])
    faults_injected = result.get("faults_injected", [])
    sc_verdicts = result.get("self_correction_verdicts", [])
    latency_ms = result.get("latency_ms", 0.0) or 0.0
    retry_count = result.get("retry_count", 0)

    is_correct = answers_match(final_answer, ground_truth)
    any_fault = any(faults_injected)

    # Fault detection: model flagged the fault (true positive)
    fault_detected = False
    false_alarm = False
    if sc_verdicts:
        flagged = any(v == "retry" for v in sc_verdicts)
        if any_fault:
            fault_detected = flagged
        else:
            false_alarm = flagged

    failure_mode = None if is_correct else classify_failure_mode(result)

    return {
        "correct": is_correct,
        "any_fault_injected": any_fault,
        "fault_label": fault_labels[0] if fault_labels else "clean",
        "retry_count": retry_count,
        "latency_ms": latency_ms,
        "fault_detected": fault_detected if any_fault else None,
        "false_alarm": false_alarm if not any_fault else None,
        "failure_mode": failure_mode,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Aggregate metrics over a set of results
# ─────────────────────────────────────────────────────────────────────────────

def aggregate_metrics(results: List[Dict]) -> Dict[str, Any]:
    """Compute aggregate metrics over a list of task results."""
    per_result = [compute_result_metrics(r) for r in results]

    n = len(per_result)
    if n == 0:
        return {}

    # Accuracy
    n_correct = sum(1 for m in per_result if m["correct"])
    accuracy = n_correct / n

    # Recovery rate: of faulted tasks, what fraction are correct?
    faulted = [m for m in per_result if m["any_fault_injected"]]
    n_faulted = len(faulted)
    recovery_rate = (
        sum(1 for m in faulted if m["correct"]) / n_faulted
        if n_faulted > 0 else None
    )

    # Clean accuracy (no fault injected)
    clean = [m for m in per_result if not m["any_fault_injected"]]
    clean_accuracy = (
        sum(1 for m in clean if m["correct"]) / len(clean)
        if clean else None
    )

    # Retries
    retries = [m["retry_count"] for m in per_result]
    avg_retries = statistics.mean(retries) if retries else 0.0

    # Latency
    latencies = [m["latency_ms"] for m in per_result if m["latency_ms"]]
    avg_latency_ms = statistics.mean(latencies) if latencies else 0.0
    median_latency_ms = statistics.median(latencies) if latencies else 0.0
    p95_latency_ms = sorted(latencies)[int(len(latencies) * 0.95)] if latencies else 0.0

    # Fault detection rate (self-correction only)
    fault_detections = [m["fault_detected"] for m in per_result if m["fault_detected"] is not None]
    fault_detection_rate = (
        sum(1 for x in fault_detections if x) / len(fault_detections)
        if fault_detections else None
    )

    # False alarm rate
    false_alarms = [m["false_alarm"] for m in per_result if m["false_alarm"] is not None]
    false_alarm_rate = (
        sum(1 for x in false_alarms if x) / len(false_alarms)
        if false_alarms else None
    )

    # Failure mode distribution
    failure_modes = defaultdict(int)
    for m in per_result:
        if m["failure_mode"] is not None:
            failure_modes[m["failure_mode"]] += 1
    total_failures = sum(failure_modes.values())
    failure_mode_dist = {
        k: v / max(total_failures, 1) for k, v in failure_modes.items()
    }

    return {
        "n": n,
        "n_correct": n_correct,
        "accuracy": accuracy,
        "n_faulted": n_faulted,
        "recovery_rate": recovery_rate,
        "clean_accuracy": clean_accuracy,
        "avg_retries": avg_retries,
        "avg_latency_ms": avg_latency_ms,
        "median_latency_ms": median_latency_ms,
        "p95_latency_ms": p95_latency_ms,
        "fault_detection_rate": fault_detection_rate,
        "false_alarm_rate": false_alarm_rate,
        "failure_mode_dist": failure_mode_dist,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Metrics logger
# ─────────────────────────────────────────────────────────────────────────────

class ExperimentLogger:
    """Streams individual task results to JSONL and accumulates for CSV summary."""

    def __init__(self, experiment_id: str, output_dir: str = "results"):
        self.experiment_id = experiment_id
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._raw_path = self.output_dir / f"{experiment_id}_raw.jsonl"
        self._results: List[Dict] = []

    def log(self, result: Dict, experiment_meta: Optional[Dict] = None):
        """Log a single task result."""
        record = result.copy()
        if experiment_meta:
            record["_experiment"] = experiment_meta
        self._results.append(record)

        with open(self._raw_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def save_summary(self) -> Dict[str, Any]:
        """Compute and save aggregate metrics for the experiment."""
        agg = aggregate_metrics(self._results)
        summary = {
            "experiment_id": self.experiment_id,
            "n_tasks": len(self._results),
            **agg,
        }
        summary_path = self.output_dir / f"{self.experiment_id}_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        return summary

    def load_raw(self) -> List[Dict]:
        """Reload raw results from JSONL file."""
        results = []
        if self._raw_path.exists():
            with open(self._raw_path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        results.append(json.loads(line))
        return results


# ─────────────────────────────────────────────────────────────────────────────
# Cross-experiment aggregator
# ─────────────────────────────────────────────────────────────────────────────

def build_results_dataframe(results_dir: str = "results") -> pd.DataFrame:
    """
    Load all experiment summaries and combine into a single DataFrame.
    Each row = one experiment cell (checkpoint x fault_type x injection_rate x strategy).
    """
    p = Path(results_dir)
    summaries = []

    for summary_file in sorted(p.glob("*_summary.json")):
        with open(summary_file) as f:
            data = json.load(f)
        summaries.append(data)

    if not summaries:
        return pd.DataFrame()

    df = pd.DataFrame(summaries)

    # Parse experiment_id into components: {checkpoint}__{fault}__{rate}__{strategy}
    def parse_exp_id(exp_id: str) -> Dict:
        parts = exp_id.split("__")
        if len(parts) == 4:
            return {
                "checkpoint": parts[0],
                "fault_type": parts[1],
                "injection_rate": float(parts[2]),
                "recovery_strategy": parts[3],
            }
        return {}

    parsed = df["experiment_id"].apply(parse_exp_id).apply(pd.Series)
    df = pd.concat([df, parsed], axis=1)

    # Derived columns
    df["model_family"] = df["checkpoint"].apply(
        lambda x: "gemma" if "gemma" in str(x) else "phi3"
    )
    df["is_finetuned"] = df["checkpoint"].apply(lambda x: "finetuned" in str(x))

    return df


def build_full_results_csv(results_dir: str = "results") -> str:
    """Build and save the full results CSV for analysis."""
    df = build_results_dataframe(results_dir)
    if df.empty:
        return ""
    out_path = Path(results_dir) / "all_results.csv"
    df.to_csv(out_path, index=False)
    return str(out_path)
