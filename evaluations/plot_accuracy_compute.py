"""Plot clean validation accuracy versus estimated FLOP savings in each run's metrics folder."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter


# Shapes also distinguish thresholds when a report is printed in grayscale.
STYLES = {
    0.50: ("#146488", "o"), 0.60: ("#33836b", "v"),
    0.70: ("#9a7514", "P"), 0.75: ("#bc5418", "^"),
    0.80: ("#b24b74", "X"), 0.90: ("#705299", "s"),
    0.95: ("#566781", "h"), 0.99: ("#373c42", "d"),
}
LOSS_BUDGET_PP = 0.50


@dataclass(frozen=True)
class Point:
    threshold: float
    epoch: int | None
    saved: float
    accuracy: float


def load_points(run_dir):
    points = []
    reference = None
    # Older runs have just the original three thresholds. Require a complete set for either layout.
    prefix, suffix = "two_exits_validation_threshold_", "_metrics.json"
    thresholds = sorted(float(p.name[len(prefix):-len(suffix)]) for p in
                        (run_dir / "metrics").glob(f"{prefix}*{suffix}"))
    if thresholds not in ([0.5, 0.75, 0.9], sorted(STYLES)):
        raise ValueError(f"Expected a complete three- or eight-threshold history in {run_dir}; found {thresholds}")
    for threshold in thresholds:
        path = run_dir / "metrics" / f"two_exits_validation_threshold_{threshold}_metrics.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["threshold"] != threshold:
            raise ValueError(f"Threshold in {path} disagrees with its filename.")
        # Older single-checkpoint reports store the measurements at the top level.
        rows = report.get("epochs", [report])
        if not rows:
            raise ValueError(f"No measurements in {path}")
        first = rows[0]
        signature = (
            report.get("dataset", run_dir.parent.name),
            first["samples"], first["full_depth_accuracy"],
            [(row.get("epoch"), row.get("checkpoint")) for row in rows],
            report.get("backbone_sha256"),
        )
        if reference is not None and signature != reference:
            raise ValueError(f"Reports cover different runs or epochs in {run_dir}.")
        reference = signature
        for row in rows:
            if (row["samples"], row["full_depth_accuracy"]) != signature[1:3]:
                raise ValueError(f"Validation baseline changed within {path}.")
            points.append(Point(threshold, row.get("epoch"),
                                100 * row["estimated_compute_savings_fraction"],
                                100 * row["policy_accuracy"]))
    dataset, samples, baseline, _, _ = reference
    return dataset, samples, 100 * baseline, points


def plot_run(run_dir):
    metrics = run_dir / "metrics"
    dataset, samples, baseline, points = load_points(run_dir)
    name = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}.get(dataset, dataset)
    draw_figure(metrics, name, samples, baseline, points)
    for threshold in sorted({p.threshold for p in points}):
        group = [p for p in points if p.threshold == threshold]
        draw_figure(metrics, name, samples, baseline, group, threshold)

    oracle_path = metrics / "two_exits_validation_oracle_metrics.json"
    if oracle_path.exists():
        history = json.loads(oracle_path.read_text(encoding="utf-8"))
        if "epochs" in history:
            plot_oracle(metrics, name, samples, baseline, points, history["epochs"])


def plot_oracle(metrics, name, samples, baseline, points, epochs):
    """Show hindsight results across epochs and a matched final-epoch comparison."""
    reference_epochs = [p.epoch for p in points if p.threshold == 0.5]
    if [row["epoch"] for row in epochs] != reference_epochs or any(
        row["samples"] != samples or 100 * row["full_depth_accuracy"] != baseline for row in epochs
    ):
        raise ValueError(f"Oracle and threshold validation histories disagree in {metrics}")
    last = epochs[-1]
    fig, ax = plt.subplots(figsize=(8.2, 5.4), layout="constrained")
    ax.scatter([100 * r["estimated_compute_savings_fraction"] for r in epochs],
               [100 * r["oracle_accuracy"] for r in epochs], color="#94ad9c", s=18,
               label="Oracle across epochs")
    ax.scatter(100 * last["estimated_compute_savings_fraction"], 100 * last["oracle_accuracy"],
               marker="*", s=145, color="#166642", label=f"Oracle at epoch {last['epoch']}")
    ax.scatter(0, baseline, marker="D", facecolor="white", edgecolor="#24313a", label="Full depth")
    for p in points:
        if p.epoch == last["epoch"]:
            color, marker = STYLES[p.threshold]
            ax.scatter(p.saved, p.accuracy, color=color, marker=marker,
                       label=f"Threshold {p.threshold:.2f} at epoch {p.epoch}")
    ax.set(title=f"{name}  |  Earliest correct exit on clean validation",
           xlabel="Estimated FLOPs saved relative to full depth (%)", ylabel="Validation accuracy (%)")
    ax.grid(alpha=.2)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
    try:
        for suffix in ("png", "pdf"):
            fig.savefig(metrics / f"oracle_accuracy_vs_compute.{suffix}", dpi=300)
    finally:
        plt.close(fig)


def draw_figure(metrics, name, samples, baseline, points, selected_threshold=None):
    stem = "accuracy_vs_compute"
    title = f"{name}  |  Accuracy vs. compute saved"
    if selected_threshold is not None:
        stem += f"_threshold_{selected_threshold:.2f}"
        title = f"{name}  |  Confidence threshold {selected_threshold:.2f}"
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    combined_grid = len({p.threshold for p in points}) > 3
    fig.subplots_adjust(left=.115, right=.965, top=.77, bottom=.32 if combined_grid else .26)
    fig.text(.07, .925, title, fontsize=19,
             weight="bold", color="#193442")
    fig.text(.07, .862, f"Clean validation · {samples:,} images · {len(points)} observations"
             f" · full-depth accuracy {baseline:.2f}%", fontsize=10, color="#405866")

    for threshold, (color, marker) in STYLES.items():
        group = [p for p in points if p.threshold == threshold]
        if not group:
            continue
        ax.scatter([p.saved for p in group], [p.accuracy for p in group],
                   color=color, marker=marker, s=26, linewidth=.35, edgecolor="white",
                   alpha=.84, zorder=3, label=f"Threshold {threshold:.2f}")

    # Scan from greatest savings. A frontier point must improve on every point to its right.
    pairs = {(p.saved, p.accuracy) for p in points} | {(0.0, baseline)}
    frontier = []
    for saved, accuracy in sorted(pairs, reverse=True):
        if not frontier or accuracy > frontier[-1][1]:
            frontier.append((saved, accuracy))
    ax.plot(*zip(*frontier), color="#596773", lw=1.1, zorder=2, label="Pareto frontier")
    ax.axhline(baseline, color="#566674", lw=.8, ls=(0, (4, 3)), zorder=1)
    ax.scatter(0, baseline, marker="D", facecolor="white", edgecolor="#24313a",
               s=45, zorder=4, label="Full depth")

    # Round only the comparison to avoid dropping exact boundary cases due to float error.
    eligible = [p for p in points if round(baseline - p.accuracy, 10) <= LOSS_BUDGET_PP and p.saved > 0]
    if eligible:
        best = max(eligible, key=lambda p: (p.saved, p.accuracy))
        ax.scatter(best.saved, best.accuracy, s=120, facecolor="none",
                   edgecolor="#172831", lw=1.4, zorder=5)
        epoch = f"Epoch {best.epoch}, " if best.epoch is not None else ""
        note = (f"{epoch}threshold {best.threshold:.2f} · accuracy {best.accuracy:.2f}%"
                f" · estimated savings {best.saved:.2f}%")
        heading = f"Circled point: greatest savings within {LOSS_BUDGET_PP:.2f} percentage points of full depth"
    else:
        heading = f"Accuracy budget: {LOSS_BUDGET_PP:.2f} percentage points below full depth"
        note = "No measured early-exit policy saves compute within this budget."

    ax.set_xlabel("Estimated FLOPs saved relative to full depth (%)")
    ax.set_ylabel("Validation accuracy (%)")
    ax.grid(color="#dde5e9", lw=.65)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#92a2ab")
    ax.tick_params(colors="#405564", labelsize=9)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(nbins=6))
        axis.set_major_formatter(StrMethodFormatter("{x:g}"))
    fig.legend(loc="lower center", bbox_to_anchor=(.5, .113), ncol=5,
               frameon=False, fontsize=8.3, handlelength=1.4, columnspacing=1.25)
    fig.text(.07, .082, heading, fontsize=9, color="#405866")
    fig.text(.07, .041, note, fontsize=10, weight="bold", color="#193442")
    try:
        for suffix in ("png", "pdf"):
            path = metrics / f"{stem}.{suffix}"
            fig.savefig(path, dpi=300, facecolor="white")
            print(f"Saved {path}")
    finally:
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path, nargs="+",
                        help="One or more checkpoint run directories containing metrics/")
    for folder in parser.parse_args().run_dir:
        plot_run(folder)
