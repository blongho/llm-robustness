#!/usr/bin/env python3
"""Generate report plots from full_results.csv.

This version separates question answering and summarization into distinct figures.

Generated figures:
  1. clean_scores_qa.(png|pdf)
  2. clean_scores_summarization.(png|pdf)
  3. drop_by_perturbation_qa.(png|pdf)
  4. drop_by_perturbation_summarization.(png|pdf)
  5. stability_by_perturbation_qa.(png|pdf)
  6. stability_by_perturbation_summarization.(png|pdf)

Usage:
    python generate_plots.py \
        --input /path/to/full_results.csv \
        --output-dir report_assets
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODEL_LABELS: Dict[str, str] = {
    "deepseek-7b-chat": "DeepSeek",
    "mistral-7b": "Mistral",
}

TASK_LABELS: Dict[str, str] = {
    "qa": "Question Answering",
    "summarization": "Summarization",
}

TASK_STEMS: Dict[str, str] = {
    "qa": "qa",
    "summarization": "summarization",
}

TASK_SCORE_LABELS: Dict[str, str] = {
    "qa": "F1",
    "summarization": "ROUGE-1",
}

PERTURBATION_LABELS: Dict[str, str] = {
    "typo_swap": "Typo swap",
    "random_insert": "Random insert",
    "paraphrase": "Paraphrase",
}

MODEL_ORDER = ["deepseek-7b-chat", "mistral-7b"]
TASK_ORDER = ["qa", "summarization"]
PERTURBATION_ORDER = ["typo_swap", "random_insert", "paraphrase"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate report plots from full_results.csv")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("/mnt/data/full_results.csv"),
        help="Path to full_results.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("report_assets"),
        help="Directory where plots will be saved",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Output DPI for PNG files",
    )
    return parser.parse_args()



def load_results(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    df = pd.read_csv(path)
    required = {
        "model",
        "task",
        "sample_id",
        "perturbation",
        "seed",
        "score_clean",
        "score_perturbed",
        "drop",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    return df.copy()



def prepare_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["model_label"] = df["model"].map(MODEL_LABELS).fillna(df["model"])
    df["task_label"] = df["task"].map(TASK_LABELS).fillna(df["task"])
    df["perturbation_label"] = df["perturbation"].map(PERTURBATION_LABELS).fillna(df["perturbation"])
    return df



def compute_clean_summary(df: pd.DataFrame) -> pd.DataFrame:
    clean = (
        df[["model", "task", "sample_id", "score_clean"]]
        .drop_duplicates()
        .groupby(["model", "task"], as_index=False)["score_clean"]
        .mean()
    )
    clean["model_label"] = clean["model"].map(MODEL_LABELS).fillna(clean["model"])
    clean["task_label"] = clean["task"].map(TASK_LABELS).fillna(clean["task"])
    return clean



def compute_drop_summary(df: pd.DataFrame) -> pd.DataFrame:
    clean = compute_clean_summary(df)[["model", "task", "score_clean"]]

    pert = (
        df.groupby(["model", "task", "perturbation"], as_index=False)["score_perturbed"]
        .mean()
    )
    out = pert.merge(clean, on=["model", "task"], how="left")
    out["aggregate_drop_pct"] = np.where(
        out["score_clean"] != 0,
        (out["score_clean"] - out["score_perturbed"]) / out["score_clean"] * 100.0,
        0.0,
    )
    out["model_label"] = out["model"].map(MODEL_LABELS).fillna(out["model"])
    out["task_label"] = out["task"].map(TASK_LABELS).fillna(out["task"])
    out["perturbation_label"] = out["perturbation"].map(PERTURBATION_LABELS).fillna(out["perturbation"])
    return out



def compute_stability_summary(df: pd.DataFrame) -> pd.DataFrame:
    sample_level = (
        df.groupby(["model", "task", "perturbation", "sample_id"], as_index=False)["score_perturbed"]
        .std()
        .rename(columns={"score_perturbed": "sample_seed_std"})
    )
    out = (
        sample_level.groupby(["model", "task", "perturbation"], as_index=False)["sample_seed_std"]
        .mean()
        .rename(columns={"sample_seed_std": "instability"})
    )
    out["model_label"] = out["model"].map(MODEL_LABELS).fillna(out["model"])
    out["task_label"] = out["task"].map(TASK_LABELS).fillna(out["task"])
    out["perturbation_label"] = out["perturbation"].map(PERTURBATION_LABELS).fillna(out["perturbation"])
    return out



def save_figure(fig: plt.Figure, output_dir: Path, stem: str, dpi: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.png", dpi=dpi, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)



def annotate_bars(ax: plt.Axes, fmt: str = "{:.3f}", offset_frac: float = 0.015) -> None:
    ymin, ymax = ax.get_ylim()
    span = ymax - ymin if ymax > ymin else 1.0
    offset = span * offset_frac
    for patch in ax.patches:
        height = patch.get_height()
        x = patch.get_x() + patch.get_width() / 2.0
        if height >= 0:
            y = height + offset
            va = "bottom"
        else:
            y = height - offset
            va = "top"
        ax.text(x, y, fmt.format(height), ha="center", va=va, fontsize=10)



def plot_clean_scores_by_task(clean: pd.DataFrame, output_dir: Path, dpi: int) -> None:
    for task in TASK_ORDER:
        task_df = clean[clean["task"] == task].set_index("model").reindex(MODEL_ORDER)
        fig, ax = plt.subplots(figsize=(7, 4.6), constrained_layout=True)

        x = np.arange(len(MODEL_ORDER))
        values = task_df["score_clean"].values
        ax.bar(x, values, width=0.55)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER])
        ax.set_xlabel("Model")
        ax.set_ylabel(f"Mean clean {TASK_SCORE_LABELS[task]}")
        #ax.set_title(f"{TASK_LABELS[task]}: clean baseline")
        ax.set_ylim(0, float(np.nanmax(values)) * 1.18)
        ax.grid(axis="y", alpha=0.35)
        ax.set_axisbelow(True)
        annotate_bars(ax, fmt="{:.3f}")

        save_figure(fig, output_dir, f"clean_scores_{TASK_STEMS[task]}", dpi)



def plot_drop_by_perturbation_by_task(drop_df: pd.DataFrame, output_dir: Path, dpi: int) -> None:
    all_vals = drop_df["aggregate_drop_pct"]
    ymin = min(-5.0, float(all_vals.min()) - 4.0)
    ymax = float(all_vals.max()) * 1.12

    for task in TASK_ORDER:
        task_df = drop_df[drop_df["task"] == task]
        fig, ax = plt.subplots(figsize=(8.2, 4.8), constrained_layout=True)

        x = np.arange(len(PERTURBATION_ORDER))
        width = 0.36
        for i, model in enumerate(MODEL_ORDER):
            model_data = (
                task_df[task_df["model"] == model]
                .set_index("perturbation")
                .reindex(PERTURBATION_ORDER)
            )
            offsets = x + (i - 0.5) * width
            ax.bar(offsets, model_data["aggregate_drop_pct"].values, width=width, label=MODEL_LABELS.get(model, model))

        ax.set_xticks(x)
        ax.set_xticklabels([PERTURBATION_LABELS[p] for p in PERTURBATION_ORDER])
        ax.set_xlabel("Perturbation")
        ax.set_ylabel("Relative drop from mean clean score (%)")
        #ax.set_title(f"{TASK_LABELS[task]}: aggregate drop by perturbation")
        ax.set_ylim(ymin, ymax)
        ax.grid(axis="y", alpha=0.35)
        ax.axhline(0, color="black", linewidth=1)
        ax.set_axisbelow(True)
        annotate_bars(ax, fmt="{:.1f}", offset_frac=0.01)
        ax.legend(title="Model")

        save_figure(fig, output_dir, f"drop_by_perturbation_{TASK_STEMS[task]}", dpi)



def plot_stability_by_perturbation_by_task(stability: pd.DataFrame, output_dir: Path, dpi: int) -> None:
    ymax = float(stability["instability"].max()) * 1.12

    for task in TASK_ORDER:
        task_df = stability[stability["task"] == task]
        fig, ax = plt.subplots(figsize=(8.2, 4.8), constrained_layout=True)

        x = np.arange(len(PERTURBATION_ORDER))
        width = 0.36
        for i, model in enumerate(MODEL_ORDER):
            model_data = (
                task_df[task_df["model"] == model]
                .set_index("perturbation")
                .reindex(PERTURBATION_ORDER)
            )
            offsets = x + (i - 0.5) * width
            ax.bar(offsets, model_data["instability"].values, width=width, label=MODEL_LABELS.get(model, model))

        ax.set_xticks(x)
        ax.set_xticklabels([PERTURBATION_LABELS[p] for p in PERTURBATION_ORDER])
        ax.set_xlabel("Perturbation")
        ax.set_ylabel("Instability (mean std. dev. across seeds)")
       #ax.set_title(f"{TASK_LABELS[task]}: stability by perturbation")
        ax.set_ylim(0, ymax)
        ax.grid(axis="y", alpha=0.35)
        ax.set_axisbelow(True)
        annotate_bars(ax, fmt="{:.3f}", offset_frac=0.01)
        ax.legend(title="Model")

        save_figure(fig, output_dir, f"stability_by_perturbation_{TASK_STEMS[task]}", dpi)



def write_summary_tables(clean: pd.DataFrame, drop_df: pd.DataFrame, stability: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    clean_out = (
        clean[["model_label", "task_label", "score_clean"]]
        .sort_values(["task_label", "model_label"])
        .rename(columns={
            "model_label": "model",
            "task_label": "task",
            "score_clean": "mean_clean_score",
        })
    )
    clean_out.to_csv(output_dir / "clean_summary.csv", index=False)

    drop_out = (
        drop_df[["model_label", "task_label", "perturbation_label", "score_perturbed", "aggregate_drop_pct"]]
        .sort_values(["task_label", "perturbation_label", "model_label"])
        .rename(columns={
            "model_label": "model",
            "task_label": "task",
            "perturbation_label": "perturbation",
            "score_perturbed": "mean_perturbed_score",
        })
    )
    drop_out.to_csv(output_dir / "drop_summary.csv", index=False)

    stability_out = (
        stability[["model_label", "task_label", "perturbation_label", "instability"]]
        .sort_values(["task_label", "perturbation_label", "model_label"])
        .rename(columns={
            "model_label": "model",
            "task_label": "task",
            "perturbation_label": "perturbation",
        })
    )
    stability_out.to_csv(output_dir / "stability_summary.csv", index=False)



def main() -> None:
    args = parse_args()

    df = prepare_labels(load_results(args.input))
    clean = compute_clean_summary(df)
    drop_df = compute_drop_summary(df)
    stability = compute_stability_summary(df)

    plot_clean_scores_by_task(clean, args.output_dir, args.dpi)
    plot_drop_by_perturbation_by_task(drop_df, args.output_dir, args.dpi)
    plot_stability_by_perturbation_by_task(stability, args.output_dir, args.dpi)
    write_summary_tables(clean, drop_df, stability, args.output_dir)

    print(f"Saved plots and summaries to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
