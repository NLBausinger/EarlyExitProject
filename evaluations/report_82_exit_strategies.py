"""Build a per-checkpoint PDF from completed 82-exit condition records, without inference."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from evaluations.compare_82_exit_reports import write_comparison
from models.resnet56 import ALL_EXIT_IDS
from utils.experiment_state import directory_lock


OUT = Path("results/82_exit_strategies")
NAMES = {"confidence": "Confidence", "patience": "Agreement", "hybrid": "Confidence + agreement",
         "e2cm": "Class means", "nearest_neighbor": "Nearest neighbor"}


def setting_label(setting):
    p = json.loads(setting)
    if "patience" in p:
        return f"{p['patience']} matches"
    cutoff = str(p["threshold"])
    return f"{cutoff}, k={p['k']}" if "k" in p else cutoff


def hybrid_breakdown(pdf, data, spec):
    """Pool correct and total counts before computing accuracy within each routing group."""
    hybrid = data[data.strategy == "hybrid"].copy()
    if "first_confidence_correct" not in hybrid:  # Older records have only stop counts.
        return
    hybrid["threshold"] = hybrid.strategy_hyperparameters.map(lambda s: json.loads(s)["threshold"])
    groups = (("first_confidence", "First-head confidence"), ("later_agreement", "Later agreement"),
              ("full_depth", "Full-depth fallback"))
    for level, subset in hybrid.groupby("level"):
        totals = subset.groupby("threshold").sum(numeric_only=True)
        table = []
        for threshold, row in totals.iterrows():
            cells = [f"{threshold:.2f}"]
            for key, _ in groups:
                count = int(row[f"{key}_count"])
                accuracy = f"{100 * row[f'{key}_correct'] / count:.1f}%" if count else "n/a"
                cells.extend([f"{count:,}", accuracy])
            table.append(cells)
        condition = "Clean validation" if level == -1 else "Clean test" if level == 0 else (
            f"Severity {level}, pooled over {subset.variant.nunique()} corruptions")
        fig, ax = plt.subplots(figsize=(11, 6))
        ax.axis("off")
        ax.set_title(f"Why hybrid stopped | {spec['dataset'].upper()} | epoch {spec['epoch']}\n{condition}",
                     loc="left", pad=15)
        headers = ["Threshold"]
        for _, label in groups:
            headers.extend([f"{label}\nImages", "Accuracy"])
        grid = ax.table(cellText=table, colLabels=headers, loc="center", cellLoc="center",
                        colWidths=[.10, .20, .08, .16, .08, .18, .08])
        grid.auto_set_font_size(False)
        grid.set_fontsize(9)
        grid.scale(1, 2)
        fig.text(.12, .08, "Accuracy is among images in that group. Each image contributes once per setting and condition.")
        pdf.savefig(fig)
        plt.close(fig)


def write_report(folder):
    spec = json.loads((folder / "manifest.json").read_text())["specification"]
    if tuple(spec["exit_ids"]) != ALL_EXIT_IDS:
        raise ValueError(f"Expected metrics from all 82 exits in {folder}")
    data = pd.read_csv(folder / "summary.csv")
    data["level"] = np.where(data.split == "validation", -1, data.noise_severity).astype(int)
    levels = sorted(data.level.unique())
    # For the depth heatmap, pool counts over completed corruptions. Clean-only pilots
    # instead show the official clean test set or, when absent, clean validation.
    conditions = data[["variant", "level"]].drop_duplicates()
    noisy = conditions[conditions.level > 0]
    selected = list(noisy.variant) or ["clean" if "clean" in set(conditions.variant) else "validation"]
    depth_counts = {}
    for key in selected:
        record = json.loads((folder / f"{key}.json").read_text())
        details = record["details"]
        if details["classification_positions"] != [*ALL_EXIT_IDS, "final"]:
            raise ValueError(f"Unexpected exit order in {key}")
        for row, counts in zip(record["rows"], details["exit_counts_by_policy"], strict=True):
            pair = row["strategy"], row["strategy_hyperparameters"]
            if len(counts) != 83 or sum(counts) != row["sample_count"]:
                raise ValueError(f"Incomplete exit counts in {key}")
            if pair not in depth_counts:
                depth_counts[pair] = np.zeros(83, dtype=np.int64)
            depth_counts[pair] += counts

    run = folder.parent.parent
    output = OUT / spec["dataset"] / run.name / f"{folder.name}.pdf"
    output.parent.mkdir(parents=True, exist_ok=True)
    coverage = f"{len(conditions)} of 97 conditions recorded · {len(noisy)} corruption/severity combinations"
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        with PdfPages(staged) as pdf:
            for method, title in NAMES.items():
                subset = data[data.strategy == method]
                if subset.empty:
                    raise ValueError(f"Missing {method} rows in {folder}")
                settings = sorted(subset.strategy_hyperparameters.unique(),
                                  key=lambda s: tuple(sorted(json.loads(s).items())))
                fig = plt.figure(figsize=(11, 8.5))
                fig.text(.075,.935, f"{title}  ·  82 exits", size=21, weight="bold", color="#183645")
                fig.text(.075,.89, f"{spec['dataset'].upper()}  /  epoch {spec['epoch']}  /  {coverage}", size=11)
                grid = fig.add_gridspec(2, 2, left=.09, right=.95, top=.81, bottom=.20, hspace=.66, wspace=.27)
                accuracy, savings = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
                depth = fig.add_subplot(grid[1, :])
                matrix = []
                for name in settings:
                    rows = subset[subset.strategy_hyperparameters == name]
                    means = rows.groupby("level").mean(numeric_only=True).reindex(levels)
                    accuracy.plot(levels, 100*means.accuracy, marker="o", label=setting_label(name))
                    savings.plot(levels, 100*means.compute_savings, marker="o")
                    counts = depth_counts[method, name]
                    matrix.append(100*counts/counts.sum())
                # Full-depth and oracle class predictions are common across settings within a method.
                baseline = subset.groupby("level")[["final_classifier_accuracy", "oracle_accuracy"]].mean().reindex(levels)
                accuracy.plot(levels, 100*baseline.final_classifier_accuracy, "k--", marker="x", label="Full depth")
                accuracy.plot(levels, 100*baseline.oracle_accuracy, "k:", marker="+", label="Oracle")
                savings.axhline(0, color="black", linestyle="--", lw=.8)
                ticks = ["Val." if level == -1 else "Clean" if level == 0 else str(level) for level in levels]
                for ax, label in ((accuracy,"Accuracy (%)"), (savings,"Estimated compute saved (%)")):
                    ax.set(ylabel=label, xticks=levels, xticklabels=ticks)
                    ax.grid(alpha=.2)
                where = f"{len(noisy)} corrupted conditions" if len(noisy) else selected[0]
                im = depth.imshow(matrix, aspect="auto", interpolation="nearest", vmin=0, vmax=100, cmap="Blues")
                depth.set(title=f"Where predictions stopped · {where}", xlabel="Exit head in backbone order",
                          yticks=range(len(settings)), yticklabels=[setting_label(s) for s in settings])
                # The last intermediate and final positions are adjacent.
                depth.set_xticks([0, 9, 19, 29, 39, 49, 59, 69, 79, 82],
                                 ["1","10","20","30","40","50","60","70","80","F"])
                fig.colorbar(im, ax=depth, label="Images (%)", pad=.012)
                fig.legend(*accuracy.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5,.085),
                           ncol=5, fontsize=9, frameon=False)
                fig.text(.075,.05,"Severity 1–5 averages the recorded corruptions at each level. F is the final head. "
                         "Compute savings include decision costs.", size=9)
                if method == "hybrid":
                    fig.text(.075,.025,"Hybrid checks confidence at the first exit, then stops at the first matching pair.",size=9)
                pdf.savefig(fig)
                plt.close(fig)
            hybrid_breakdown(pdf, data, spec)
        os.replace(staged, output)
    print(f"Report: {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--two-head-run", type=Path, help="Also rebuild the cross-epoch patience comparison.")
    args = parser.parse_args()
    for folder in args.metrics_dir:
        if not (folder / "summary.csv").is_file():
            parser.error(f"Missing summary.csv in {folder}. Finish the requested evaluation first.")
        with directory_lock(folder):
            write_report(folder)
    if args.two_head_run:
        write_comparison(args.metrics_dir, args.two_head_run)
