"""
analysis/plots.py
Generates all figures and tables for the NeurIPS paper (Section 16).

Figures produced:
  Fig 1: Recovery rate table (4 checkpoints × 3 fault types, pre/post fine-tuning)
  Fig 2: Fault severity curves (accuracy vs. injection rate)
  Fig 3: Recovery strategy comparison (grouped bar)
  Fig 4: Model comparison - delta in recovery rate
  Fig 5: Forgetting table (MMLU, ARC, GSM8K)
  Fig 6: Failure mode breakdown (stacked bar)

Run:
    python -m analysis.plots --results_dir results --output_dir analysis/figures
"""

import argparse
import json
import warnings
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Style
# ─────────────────────────────────────────────────────────────────────────────

PALETTE = {
    "gemma_base":       "#4C72B0",
    "gemma_finetuned":  "#55A868",
    "phi3_base":        "#C44E52",
    "phi3_finetuned":   "#DD8452",
}

STRATEGY_PALETTE = {
    "none":             "#8172B3",
    "self_correction":  "#64B5CD",
    "majority_voting":  "#D65F5F",
}

FAULT_ORDER = ["clean", "null_return", "wrong_output", "bad_format"]
FAULT_LABELS = {
    "clean":        "Clean",
    "null_return":  "Null Return",
    "wrong_output": "Wrong Output",
    "bad_format":   "Bad Format",
}

CHECKPOINT_LABELS = {
    "gemma_base":       "Gemma 2B\n(Base)",
    "gemma_finetuned":  "Gemma 2B\n(Fine-tuned)",
    "phi3_base":        "Phi-3 Mini\n(Base)",
    "phi3_finetuned":   "Phi-3 Mini\n(Fine-tuned)",
}

STRATEGY_LABELS = {
    "none":            "No Recovery",
    "self_correction": "Self-Correction",
    "majority_voting": "Majority Voting",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_results(results_dir: str) -> pd.DataFrame:
    """Load all experiment summaries into a DataFrame."""
    p = Path(results_dir)
    rows = []
    for f in sorted(p.glob("*__*_summary.json")):
        with open(f) as fp:
            d = json.load(fp)
        rows.append(d)

    if not rows:
        raise FileNotFoundError(
            f"No summary files found in {results_dir}. "
            "Run experiments first."
        )

    df = pd.DataFrame(rows)

    # Parse experiment_id
    def parse(eid: str):
        parts = eid.split("__")
        if len(parts) == 4:
            return {"checkpoint": parts[0], "fault_type": parts[1],
                    "injection_rate": float(parts[2]), "strategy": parts[3]}
        return {}

    parsed = df["experiment_id"].apply(parse).apply(pd.Series)
    df = pd.concat([df, parsed], axis=1)
    df["model_family"] = df["checkpoint"].apply(lambda x: "gemma" if "gemma" in str(x) else "phi3")
    df["is_finetuned"] = df["checkpoint"].apply(lambda x: "finetuned" in str(x))

    return df


def load_forgetting(results_dir: str) -> Optional[pd.DataFrame]:
    """Load forgetting benchmark results."""
    p = Path(results_dir) / "forgetting"
    rows = []
    for f in p.glob("*_forgetting_summary.json"):
        with open(f) as fp:
            d = json.load(fp)
        rows.append(d)
    if not rows:
        return None
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1: Recovery rate table
# ─────────────────────────────────────────────────────────────────────────────

def fig1_recovery_rate_table(df: pd.DataFrame, output_dir: Path):
    """
    Heatmap: 4 checkpoints × 3 fault types showing recovery_rate.
    Cells colored by recovery rate, annotated with value.
    """
    fault_types = ["null_return", "wrong_output", "bad_format"]
    checkpoints = ["gemma_base", "gemma_finetuned", "phi3_base", "phi3_finetuned"]

    # Filter: injection_rate=0.3, strategy=none (baseline recovery)
    sub = df[
        (df["fault_type"].isin(fault_types)) &
        (df["injection_rate"].between(0.29, 0.31)) &
        (df["strategy"] == "none")
    ]

    pivot = sub.pivot(index="checkpoint", columns="fault_type", values="recovery_rate")
    pivot = pivot.reindex(index=checkpoints, columns=fault_types)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.heatmap(
        pivot.astype(float),
        ax=ax,
        annot=True,
        fmt=".3f",
        cmap="RdYlGn",
        vmin=0, vmax=1,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Recovery Rate", "shrink": 0.8},
    )
    ax.set_xticklabels([FAULT_LABELS[f] for f in fault_types], rotation=15, ha="right")
    ax.set_yticklabels(
        [CHECKPOINT_LABELS[c].replace("\n", " ") for c in pivot.index],
        rotation=0
    )
    ax.set_xlabel("Fault Type")
    ax.set_ylabel("Model Checkpoint")
    ax.set_title(
        "Figure 1: Recovery Rate by Checkpoint and Fault Type\n"
        "(injection_rate=0.30, no recovery strategy)",
        fontsize=12, pad=15
    )

    fig.tight_layout()
    out = output_dir / "fig1_recovery_rate_table.pdf"
    fig.savefig(out)
    fig.savefig(str(out).replace(".pdf", ".png"))
    plt.close(fig)
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2: Fault severity curves
# ─────────────────────────────────────────────────────────────────────────────

def fig2_fault_severity_curves(df: pd.DataFrame, output_dir: Path):
    """
    Line charts: accuracy vs. injection rate for each fault type.
    One subplot per fault type, one line per checkpoint.
    """
    fault_types = ["null_return", "wrong_output", "bad_format"]
    checkpoints = ["gemma_base", "gemma_finetuned", "phi3_base", "phi3_finetuned"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

    for ax, fault_type in zip(axes, fault_types):
        for ckpt in checkpoints:
            sub = df[
                (df["checkpoint"] == ckpt) &
                (df["fault_type"] == fault_type) &
                (df["strategy"] == "none")
            ].sort_values("injection_rate")

            if sub.empty:
                continue

            # Add clean baseline (rate=0)
            clean_row = df[
                (df["checkpoint"] == ckpt) &
                (df["fault_type"] == "clean") &
                (df["strategy"] == "none")
            ]
            clean_acc = clean_row["accuracy"].mean() if not clean_row.empty else None

            rates = sub["injection_rate"].tolist()
            accs = sub["accuracy"].tolist()

            if clean_acc is not None:
                rates = [0.0] + rates
                accs = [clean_acc] + accs

            label = CHECKPOINT_LABELS[ckpt].replace("\n", " ")
            ax.plot(
                rates, accs,
                marker="o", linewidth=2, markersize=6,
                color=PALETTE[ckpt], label=label,
            )

        ax.set_xlabel("Fault Injection Rate")
        ax.set_ylabel("Accuracy" if ax == axes[0] else "")
        ax.set_title(FAULT_LABELS[fault_type])
        ax.set_xlim(-0.05, 0.75)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xticks([0.0, 0.30, 0.70])
        ax.axhline(0.5, linestyle="--", color="gray", alpha=0.4, linewidth=1)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    handles = [
        mpatches.Patch(color=PALETTE[c], label=CHECKPOINT_LABELS[c].replace("\n", " "))
        for c in checkpoints
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle(
        "Figure 2: Accuracy vs. Fault Injection Rate (no recovery strategy)",
        fontsize=13, y=1.02
    )
    fig.tight_layout()
    out = output_dir / "fig2_fault_severity_curves.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(str(out).replace(".pdf", ".png"), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3: Recovery strategy comparison
# ─────────────────────────────────────────────────────────────────────────────

def fig3_strategy_comparison(df: pd.DataFrame, output_dir: Path):
    """
    Grouped bar chart: 3 strategies × 3 fault types, showing accuracy.
    One plot per model family (Gemma / Phi-3), averaged over pre/post fine-tuning.
    """
    fault_types = ["null_return", "wrong_output", "bad_format"]
    strategies = ["none", "self_correction", "majority_voting"]
    model_families = ["gemma", "phi3"]

    sub = df[
        (df["fault_type"].isin(fault_types)) &
        (df["injection_rate"].between(0.29, 0.31))
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    for ax, family in zip(axes, model_families):
        fam_df = sub[sub["model_family"] == family]

        x = np.arange(len(fault_types))
        bar_width = 0.25
        offsets = [-bar_width, 0, bar_width]

        for strat, offset in zip(strategies, offsets):
            heights = []
            errors = []
            for ft in fault_types:
                cell = fam_df[(fam_df["strategy"] == strat) & (fam_df["fault_type"] == ft)]
                acc_vals = cell["accuracy"].dropna().tolist()
                heights.append(np.mean(acc_vals) if acc_vals else 0)
                errors.append(np.std(acc_vals) if len(acc_vals) > 1 else 0)

            ax.bar(
                x + offset, heights,
                width=bar_width - 0.02,
                color=STRATEGY_PALETTE[strat],
                label=STRATEGY_LABELS[strat],
                alpha=0.85,
                yerr=errors,
                capsize=4,
                error_kw={"elinewidth": 1.2},
            )

        family_label = "Gemma 2B" if family == "gemma" else "Phi-3 Mini"
        ax.set_title(f"{family_label}")
        ax.set_xticks(x)
        ax.set_xticklabels([FAULT_LABELS[f] for f in fault_types])
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("Accuracy" if family == "gemma" else "")
        ax.axhline(0, color="black", linewidth=0.5)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    handles = [
        mpatches.Patch(color=STRATEGY_PALETTE[s], label=STRATEGY_LABELS[s])
        for s in strategies
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.10))
    fig.suptitle(
        "Figure 3: Recovery Strategy Comparison by Fault Type\n"
        "(injection_rate=0.30, averaged over base & fine-tuned)",
        fontsize=13
    )
    fig.tight_layout()
    out = output_dir / "fig3_strategy_comparison.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(str(out).replace(".pdf", ".png"), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 4: Fine-tuning delta in recovery rate
# ─────────────────────────────────────────────────────────────────────────────

def fig4_finetuning_delta(df: pd.DataFrame, output_dir: Path):
    """
    Bar chart: delta in recovery rate (fine-tuned minus base) for Gemma vs Phi-3.
    Positive = fine-tuning helped recovery; negative = hurt.
    """
    fault_types = ["null_return", "wrong_output", "bad_format"]
    sub = df[
        (df["fault_type"].isin(fault_types)) &
        (df["injection_rate"].between(0.29, 0.31)) &
        (df["strategy"] == "none")
    ]

    results = []
    for family in ["gemma", "phi3"]:
        for ft in fault_types:
            base = sub[
                (sub["model_family"] == family) &
                (~sub["is_finetuned"]) &
                (sub["fault_type"] == ft)
            ]["recovery_rate"].dropna()
            fted = sub[
                (sub["model_family"] == family) &
                (sub["is_finetuned"]) &
                (sub["fault_type"] == ft)
            ]["recovery_rate"].dropna()

            delta = (fted.mean() - base.mean()) if len(fted) > 0 and len(base) > 0 else None
            results.append({
                "model_family": family,
                "fault_type": ft,
                "delta": delta,
            })

    res_df = pd.DataFrame(results)

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(fault_types))
    bar_width = 0.35

    for i, (family, color) in enumerate([("gemma", PALETTE["gemma_base"]),
                                          ("phi3", PALETTE["phi3_base"])]):
        heights = [
            res_df[(res_df["model_family"] == family) & (res_df["fault_type"] == ft)]["delta"].values
            for ft in fault_types
        ]
        heights = [float(h[0]) if len(h) > 0 and h[0] is not None else 0 for h in heights]
        label = "Gemma 2B" if family == "gemma" else "Phi-3 Mini"
        offset = (i - 0.5) * bar_width
        bars = ax.bar(x + offset, heights, width=bar_width - 0.02,
                      color=color, label=label, alpha=0.85)

        for bar, h in zip(bars, heights):
            ypos = h + 0.01 if h >= 0 else h - 0.025
            ax.text(bar.get_x() + bar.get_width() / 2, ypos,
                    f"{h:+.3f}", ha="center", va="bottom" if h >= 0 else "top",
                    fontsize=9)

    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([FAULT_LABELS[f] for f in fault_types])
    ax.set_ylabel("Δ Recovery Rate (fine-tuned − base)")
    ax.set_title(
        "Figure 4: Effect of Fine-Tuning on Recovery Rate\n"
        "Positive = fine-tuning improved fault recovery",
        fontsize=12
    )
    ax.legend()
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.set_ylim(min(-0.15, res_df["delta"].min() - 0.05 if not res_df["delta"].isna().all() else -0.15),
                max(0.25, res_df["delta"].max() + 0.05 if not res_df["delta"].isna().all() else 0.25))

    fig.tight_layout()
    out = output_dir / "fig4_finetuning_delta.pdf"
    fig.savefig(out)
    fig.savefig(str(out).replace(".pdf", ".png"))
    plt.close(fig)
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 5: Forgetting table
# ─────────────────────────────────────────────────────────────────────────────

def fig5_forgetting_table(forgetting_df: pd.DataFrame, output_dir: Path):
    """
    Table visualization: MMLU, ARC, GSM8K before/after fine-tuning.
    """
    benchmarks = ["mmlu_accuracy", "arc_accuracy", "gsm8k_accuracy"]
    bench_labels = ["MMLU (5-shot)", "ARC-Challenge", "GSM8K"]
    checkpoints = ["gemma_base", "gemma_finetuned", "phi3_base", "phi3_finetuned"]

    pivot = forgetting_df.set_index("checkpoint").reindex(checkpoints)[benchmarks]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis("off")

    col_labels = ["Checkpoint"] + bench_labels
    rows_data = []
    for ckpt in checkpoints:
        if ckpt not in pivot.index:
            continue
        row = [CHECKPOINT_LABELS[ckpt].replace("\n", " ")]
        for b in benchmarks:
            val = pivot.loc[ckpt, b]
            row.append(f"{val:.3f}" if val is not None and not np.isnan(val) else "N/A")
        rows_data.append(row)

    table = ax.table(
        cellText=rows_data,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.4, 2.0)

    # Colour header
    for j in range(len(col_labels)):
        table[0, j].set_facecolor("#2C3E50")
        table[0, j].set_text_props(color="white", fontweight="bold")

    # Alternate row colours
    for i in range(len(rows_data)):
        bg = "#ECF0F1" if i % 2 == 0 else "white"
        for j in range(len(col_labels)):
            table[i + 1, j].set_facecolor(bg)

    ax.set_title(
        "Figure 5: Catastrophic Forgetting Benchmarks\n"
        "Accuracy before and after QLoRA fine-tuning on glaive-function-calling-v2",
        fontsize=12, pad=20
    )

    fig.tight_layout()
    out = output_dir / "fig5_forgetting_table.pdf"
    fig.savefig(out)
    fig.savefig(str(out).replace(".pdf", ".png"))
    plt.close(fig)
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 6: Failure mode breakdown
# ─────────────────────────────────────────────────────────────────────────────

def fig6_failure_modes(df: pd.DataFrame, output_dir: Path):
    """
    Stacked bar: failure mode distribution per fault type per model checkpoint.
    """
    fault_types = ["null_return", "wrong_output", "bad_format"]
    checkpoints = ["gemma_base", "gemma_finetuned", "phi3_base", "phi3_finetuned"]
    failure_modes = ["silent_wrong", "explicit_error", "hallucinated_fix", "correct_refusal"]

    mode_colors = {
        "silent_wrong":     "#E74C3C",
        "explicit_error":   "#F39C12",
        "hallucinated_fix": "#9B59B6",
        "correct_refusal":  "#2ECC71",
    }

    sub = df[
        (df["fault_type"].isin(fault_types)) &
        (df["injection_rate"].between(0.29, 0.31)) &
        (df["strategy"] == "none")
    ]

    n_faults = len(fault_types)
    n_ckpts = len(checkpoints)
    fig, axes = plt.subplots(1, n_faults, figsize=(15, 6))

    for ax, ft in zip(axes, fault_types):
        x = np.arange(n_ckpts)
        bottoms = np.zeros(n_ckpts)

        for mode in failure_modes:
            heights = []
            for ckpt in checkpoints:
                cell = sub[
                    (sub["checkpoint"] == ckpt) &
                    (sub["fault_type"] == ft)
                ]
                if cell.empty or "failure_mode_dist" not in cell.columns:
                    heights.append(0)
                    continue
                # failure_mode_dist is stored as a dict in the JSON
                fmd = cell["failure_mode_dist"].values[0]
                if isinstance(fmd, str):
                    try:
                        fmd = json.loads(fmd)
                    except Exception:
                        fmd = {}
                heights.append(fmd.get(mode, 0) if isinstance(fmd, dict) else 0)

            ax.bar(x, heights, width=0.6, bottom=bottoms,
                   color=mode_colors[mode], label=mode.replace("_", " ").title())
            bottoms += np.array(heights)

        ax.set_title(FAULT_LABELS[ft])
        ax.set_xticks(x)
        ax.set_xticklabels(
            [CHECKPOINT_LABELS[c].replace("\n", "\n") for c in checkpoints],
            fontsize=9
        )
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Proportion of Failures" if ax == axes[0] else "")
        ax.grid(axis="y", linestyle=":", alpha=0.4)

    handles = [
        mpatches.Patch(color=mode_colors[m], label=m.replace("_", " ").title())
        for m in failure_modes
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(
        "Figure 6: Failure Mode Distribution by Fault Type and Checkpoint",
        fontsize=13, y=1.01
    )
    fig.tight_layout()
    out = output_dir / "fig6_failure_modes.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(str(out).replace(".pdf", ".png"), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Statistical tests
# ─────────────────────────────────────────────────────────────────────────────

def run_statistical_tests(df: pd.DataFrame, output_dir: Path):
    """
    Run pairwise significance tests between key comparisons.
    Saves a report to statistical_tests.txt.
    """
    report = []
    report.append("Statistical Significance Tests")
    report.append("=" * 60)

    fault_types = ["null_return", "wrong_output", "bad_format"]
    sub = df[
        (df["fault_type"].isin(fault_types)) &
        (df["injection_rate"].between(0.29, 0.31)) &
        (df["strategy"] == "none")
    ]

    # Test 1: Does fine-tuning improve accuracy for each model?
    report.append("\n1. Effect of fine-tuning on accuracy (by model family)")
    for family in ["gemma", "phi3"]:
        base_accs = sub[
            (sub["model_family"] == family) & (~sub["is_finetuned"])
        ]["accuracy"].dropna().tolist()
        ft_accs = sub[
            (sub["model_family"] == family) & (sub["is_finetuned"])
        ]["accuracy"].dropna().tolist()

        if len(base_accs) >= 2 and len(ft_accs) >= 2:
            stat, p = stats.mannwhitneyu(ft_accs, base_accs, alternative="greater")
            report.append(
                f"  {family}: base_mean={np.mean(base_accs):.3f} "
                f"ft_mean={np.mean(ft_accs):.3f} "
                f"p={p:.4f} {'*' if p < 0.05 else ''}"
            )

    # Test 2: Does recovery strategy matter?
    report.append("\n2. Recovery strategy effect on accuracy")
    for strat in ["self_correction", "majority_voting"]:
        baseline = df[
            (df["fault_type"].isin(fault_types)) &
            (df["injection_rate"].between(0.29, 0.31)) &
            (df["strategy"] == "none")
        ]["accuracy"].dropna().tolist()
        with_strat = df[
            (df["fault_type"].isin(fault_types)) &
            (df["injection_rate"].between(0.29, 0.31)) &
            (df["strategy"] == strat)
        ]["accuracy"].dropna().tolist()

        if len(baseline) >= 2 and len(with_strat) >= 2:
            stat, p = stats.mannwhitneyu(with_strat, baseline, alternative="two-sided")
            report.append(
                f"  vs. {strat}: baseline={np.mean(baseline):.3f} "
                f"with_strat={np.mean(with_strat):.3f} "
                f"p={p:.4f} {'*' if p < 0.05 else ''}"
            )

    # Test 3: Fault type severity
    report.append("\n3. Fault type severity (Kruskal-Wallis)")
    groups = [
        df[
            (df["fault_type"] == ft) &
            (df["injection_rate"].between(0.29, 0.31)) &
            (df["strategy"] == "none")
        ]["accuracy"].dropna().tolist()
        for ft in fault_types
    ]
    groups = [g for g in groups if len(g) >= 2]
    if len(groups) >= 2:
        stat, p = stats.kruskal(*groups)
        report.append(f"  H={stat:.3f} p={p:.4f} {'*' if p < 0.05 else ''}")

    report_str = "\n".join(report)
    print("\n" + report_str)

    out = output_dir / "statistical_tests.txt"
    with open(out, "w") as f:
        f.write(report_str)
    print(f"\n  Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate all paper figures")
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--output_dir", default="analysis/figures")
    parser.add_argument("--skip_forgetting", action="store_true")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Loading results from {args.results_dir} …")
    df = load_results(args.results_dir)
    print(f"  Loaded {len(df)} experiment summaries.")
    print(f"  Checkpoints: {df['checkpoint'].unique().tolist()}")
    print(f"  Fault types: {df['fault_type'].unique().tolist()}")

    print("\nGenerating figures …")

    print("\nFig 1: Recovery rate table")
    try:
        fig1_recovery_rate_table(df, out)
    except Exception as e:
        print(f"  Warning: {e}")

    print("\nFig 2: Fault severity curves")
    try:
        fig2_fault_severity_curves(df, out)
    except Exception as e:
        print(f"  Warning: {e}")

    print("\nFig 3: Recovery strategy comparison")
    try:
        fig3_strategy_comparison(df, out)
    except Exception as e:
        print(f"  Warning: {e}")

    print("\nFig 4: Fine-tuning delta")
    try:
        fig4_finetuning_delta(df, out)
    except Exception as e:
        print(f"  Warning: {e}")

    if not args.skip_forgetting:
        print("\nFig 5: Forgetting table")
        try:
            forgetting_df = load_forgetting(args.results_dir)
            if forgetting_df is not None and not forgetting_df.empty:
                fig5_forgetting_table(forgetting_df, out)
            else:
                print("  No forgetting data found — run eval/forgetting_benchmark.py first.")
        except Exception as e:
            print(f"  Warning: {e}")

    print("\nFig 6: Failure mode breakdown")
    try:
        fig6_failure_modes(df, out)
    except Exception as e:
        print(f"  Warning: {e}")

    print("\nStatistical tests")
    try:
        run_statistical_tests(df, out)
    except Exception as e:
        print(f"  Warning: {e}")

    print(f"\nAll figures saved to {out}/")


if __name__ == "__main__":
    main()
