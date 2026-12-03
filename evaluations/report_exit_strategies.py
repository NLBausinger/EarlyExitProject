"""Build the threshold and strategy supplement from saved CIFAR-C metrics."""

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

from evaluations.report_cifar_c import CIFAR_C_CORRUPTIONS, NAMES, SAMPLED_EPOCHS, collect
from utils.experiment_data import file_sha256

METHODS = {
    "confidence": ("Confidence", "Stop at the first early head whose top class probability reaches the cutoff."),
    "patience": ("Agreement", "Stop at head 2 if the two early heads predict the same class."),
    "hybrid": ("Confidence + agreement", "Stop at head 1 if it reaches the cutoff. Otherwise stop at head 2 if the predictions agree."),
    "e2cm": ("Class means (E²CM)", "Compare the image features with class averages fitted on training images.\nAn early head predicts the closest class after distance scaling and exits if its score exceeds the cutoff."),
    "nearest_neighbor": ("Nearest neighbor", "Find training examples with similar head outputs. Exit if the fraction supporting the current\nprediction exceeds the cutoff. The saved runs used 50 neighbors for CIFAR-10 and 200 for CIFAR-100."),
}
INK = "#183645"
TEAL = "#187985"
GOLD = "#ba652c"
EPOCH_COLORS = ("#174b66", "#167e83", "#77843c", "#ce802e", "#972f48")
OUT = Path("results/cifar_c/strategy_supplement.pdf")


def setting_key(param):
    return tuple(sorted(json.loads(param).items()))


def load_runs(root):
    runs = [root / dataset / f"{label.lower()}-final-linear-mlp-heads" for dataset, label in NAMES.items()]
    # Import the same checked, path-FLOP confidence series used by the original PDF.
    original = collect(runs, SAMPLED_EPOCHS)
    frames = []
    expected = {"validation", "clean"} | {f"{name}_{s}" for name in CIFAR_C_CORRUPTIONS for s in range(1, 6)}
    for (dataset, label), run in zip(NAMES.items(), runs):
        for epoch in SAMPLED_EPOCHS:
            folder = run / "metrics" / f"epoch_{epoch:03d}_exit_strategies_all"
            spec = json.loads((folder / "manifest.json").read_text())["specification"]
            frame = pd.read_csv(folder / "summary.csv")
            policies = {(p["strategy"], tuple(sorted((k, v) for k, v in p.items()
                        if k != "strategy" and v is not None))) for p in spec["policies"]}
            frame["parameters"] = frame.strategy_hyperparameters.map(setting_key)
            groups = frame.groupby(["strategy", "parameters"])
            valid = (spec["checkpoint_sha256"] == file_sha256(run / "heads" / f"epoch_{epoch:03d}.pt")
                     and spec["epoch"] == epoch and spec["dataset"] == dataset
                     and set(frame.dataset) == {dataset} and set(frame.epoch) == {epoch}
                     and set(frame.strategy) == set(METHODS) and set(groups.groups) == policies
                     and frame.sample_count.eq(np.where(frame.variant == "validation", 5000, 10000)).all()
                     and (frame.exit1_count + frame.exit2_count + frame.final_count).eq(frame.sample_count).all()
                     and not frame.duplicated(["strategy", "parameters", "variant"]).any()
                     and all(set(group.variant) == expected for _, group in groups))
            if not valid:
                raise ValueError(f"Incomplete or inconsistent results in {folder}")
            frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data["savings"] = data.compute_savings * 100
    data["oracle_saved"] = data.oracle_compute_savings * 100
    # Other methods include routing costs. For confidence detail pages use the archived convention.
    old = original.set_index(["dataset", "epoch", "corruption", "severity", "policy"])
    confidence = data[(data.strategy == "confidence") & (data.split == "test")]
    keys = [(NAMES[r.dataset], r.epoch, r.noise_type, r.noise_severity) for r in confidence.itertuples()]
    selected = old.loc[[(*k, f"{dict(p)['threshold']:.2f}") for k, p in zip(keys, confidence.parameters)]]
    oracle = old.loc[[(*k, "Oracle") for k in keys]]
    if not np.allclose(selected.accuracy_pct, confidence.accuracy * 100, atol=1e-8, rtol=0):
        raise ValueError("Confidence accuracies differ between the two saved sweeps.")
    data.loc[confidence.index, "savings"] = selected.flops_saved_pct.to_numpy()
    data.loc[confidence.index, "oracle_saved"] = oracle.flops_saved_pct.to_numpy()
    data["wrong_early"] = (data.early_exit_count * (1 - data.early_exit_accuracy.fillna(0))).round()
    return data


def make_sections(data):
    sections = []
    for method in METHODS:
        grids = []
        for dataset in NAMES:
            subset = data[(data.dataset == dataset) & (data.strategy == method)]
            grid = sorted(set(subset.parameters))
            if any(set(group.parameters) != set(grid) for _, group in subset.groupby("epoch")):
                raise ValueError(f"Policy grid changed across epochs for {dataset}/{method}")
            grids.append(grid)
        for pair in zip(*grids, strict=True):
            sections.append((method, pair))
    return sections


def setting_label(params):
    p = dict(params)
    if "patience" in p:
        return "2 matching heads"
    label = f"cutoff {p['threshold']:.2f}" if round(p["threshold"], 2) == p["threshold"] else f"cutoff {p['threshold']:g}"
    return f"{label}, k={p['k']}" if "k" in p else label


def sheet(title, subtitle, number):
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(.07, .94, title, size=20, weight="bold", color=INK)
    fig.text(.07, .90, subtitle, size=10, color="#456575")
    fig.text(.94, .035, str(number), ha="right", color=INK, size=9)
    return fig


def save(pdf, fig):
    pdf.savefig(fig)
    plt.close(fig)

def guide(pdf, sections):
    fig = sheet("Five ways to stop early", "CIFAR-C supplement   /   Clean-trained ResNet-56   /   Two early heads and one full-depth head", 1)
    fig.text(.07, .833, "An image reaches the final classifier whenever neither early exit stops it.", size=12, color=INK)
    y = .76
    for method, (title, description) in METHODS.items():
        pages = [3 + 2*i for i, (name, _) in enumerate(sections) if name == method]
        fig.text(.07, y, title, size=12.5, weight="bold", color=TEAL)
        fig.text(.93, y, f"pp. {min(pages)}–{max(pages)+1}", ha="right", size=11, color=INK)
        fig.text(.07, y-.033, description, size=10, va="top", linespacing=1.4)
        y -= .112
    fig.text(.07, .165, "Reading the figures", size=12, weight="bold", color=INK)
    fig.text(.07, .133,
             "Page 2 compares every setting on clean validation. Each subsequent pair of pages covers one setting per dataset.\n"
             "Test plots use 10,000 recurring image IDs and average 19 corruptions equally. One training seed per dataset.\n"
             "The oracle uses the true label to choose the earliest correct prediction. E²CM has its own early predictions.\n"
             "Savings estimate arithmetic per image. A value below zero means more work than full-depth classification.",
             size=9.5, va="top", linespacing=1.45)
    save(pdf, fig)


def validation_page(pdf, data):
    fig = sheet("Accuracy and compute on clean validation", "Epoch 100   /   All saved settings   /   5,000 held-out images per dataset", 2)
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.08, right=.96, bottom=.22, top=.78, wspace=.27)
    styles = zip(METHODS, ("o", "s", "^", "D", "v"), (*EPOCH_COLORS,))
    selected = data[(data.epoch == 100) & (data.split == "validation")]
    for method, marker, color in styles:
        for ax, dataset in zip(axes, NAMES):
            points = selected[(selected.dataset == dataset) & (selected.strategy == method)]
            ax.scatter(points.compute_savings*100, points.accuracy*100, marker=marker, s=43,
                       facecolors="none", edgecolors=color, label=METHODS[method][0])
    for ax, (dataset, label) in zip(axes, NAMES.items()):
        baseline = selected.loc[selected.dataset == dataset, "final_classifier_accuracy"].iloc[0]
        ax.scatter(0, baseline*100, marker="*", s=110, color=INK, label="Full depth")
        ax.set(title=label, xlabel="Estimated compute saved (%)", ylabel="Accuracy (%)")
        ax.grid(alpha=.18)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5,.09), ncol=3)
    fig.text(.07, .04, "All five methods include decision costs here. Overlapping points can have different settings.", size=9)
    save(pdf, fig)


def section_title(method, pair):
    return "    /    ".join(f"{label} · {setting_label(p)}" for label, p in zip(NAMES.values(), pair))


def severity_axis(ax):
    ax.set_xticks(range(6), ["Clean", "1", "2", "3", "4", "5"])
    ax.grid(alpha=.18)


def tradeoffs(pdf, method, pair, frames, number):
    fig = sheet(METHODS[method][0] + " · Epoch and severity", section_title(method, pair), number)
    axes = fig.subplots(3, 2)
    fig.subplots_adjust(left=.10, right=.96, top=.81, bottom=.13, wspace=.28, hspace=.51)
    for col, (frame, label) in enumerate(zip(frames, NAMES.values())):
        ax = axes[0, col]
        mean = frame[frame.noise_severity > 0].groupby("epoch")[["savings", "accuracy"]].mean()
        ax.plot(mean.savings, mean.accuracy*100, color="#86969a", lw=1)
        for (ep, row), color in zip(mean.iterrows(), EPOCH_COLORS):
            ax.scatter(row.savings, row.accuracy*100, label=str(ep), color=color, s=30)
        ax.ticklabel_format(useOffset=False)
        ax.set(title=label, xlabel="Estimated compute saved (%)", ylabel="Accuracy (%)")
        ax.grid(alpha=.18)
        severity = frame[frame.epoch == 100].groupby("noise_severity").mean(numeric_only=True)
        for ax, policy, full, oracle, ylabel in (
            (axes[1,col], severity.accuracy*100, severity.final_classifier_accuracy*100,
             severity.oracle_accuracy*100, "Accuracy (%)"),
            (axes[2,col], severity.savings, np.zeros(len(severity)), severity.oracle_saved, "Compute saved (%)"),
        ):
            ax.plot(range(6), policy, "o-", color=TEAL, label="Strategy")
            ax.plot(range(6), full, "--", color="#546576", label="Full depth")
            ax.plot(range(6), oracle, ":", color=GOLD, lw=2, label="Oracle")
            ax.set(ylabel=ylabel)
            severity_axis(ax)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5,.892),
               ncol=5, fontsize=8, title="Head-training epoch · mean across 95 corrupted conditions", title_fontsize=9)
    fig.legend(*axes[1,0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5,.052), ncol=3, fontsize=9)
    note = ("Historical path FLOPs, matching the confidence report." if method == "confidence" else
            "Compute includes the strategy’s decision costs.")
    fig.text(.07, .034, f"Middle and bottom panels show epoch 100 by severity. {note}", size=9)
    save(pdf, fig)


def behavior(pdf, method, pair, frames, number):
    fig = sheet(METHODS[method][0] + " · Corruptions and exit errors", section_title(method, pair), number)
    grid = fig.add_gridspec(1, 2, left=.105, right=.97, top=.80, bottom=.43, wspace=.45)
    lower = fig.subplots(1, 4, gridspec_kw={"left":.075,"right":.97,"top":.31,"bottom":.12,"wspace":.42})
    for col, (frame, label) in enumerate(zip(frames, NAMES.values())):
        epoch = frame[frame.epoch == 100]
        corrupt = epoch[epoch.noise_severity > 0].groupby("noise_type").mean(numeric_only=True)
        corrupt = corrupt.sort_values("accuracy_difference")
        sub = grid[0,col].subgridspec(1, 2, wspace=.15)
        for i, (key, title, scale, color) in enumerate((
            ("accuracy_difference", "Accuracy change (pp)", 100, TEAL),
            ("savings", "Compute saved (%)", 1, GOLD),
        )):
            ax = fig.add_subplot(sub[0,i])
            y = np.arange(len(corrupt))
            ax.barh(y, scale*corrupt[key], color=color, height=.7)
            ax.set_yticks(y, [s.replace("_", " ") for s in corrupt.index] if i == 0 else [""]*len(y))
            ax.tick_params(axis="y", labelsize=6.8, length=0, pad=2)
            ax.set_ylim(len(y)-.4, -.6)
            ax.axvline(0, color=INK, lw=.6)
            ax.set_title(title, fontsize=8)
            ax.grid(axis="x", alpha=.15)
        fig.text((.265,.777)[col], .845, label, ha="center", weight="bold", color=INK)
        groups = epoch.groupby("noise_severity")
        totals = groups[["early_exit_count","sample_count","wrong_early","final_only_correct_count"]].sum()
        counts = totals.early_exit_count
        lines = (counts/totals.sample_count, totals.wrong_early/counts.where(counts>0),
                 totals.final_only_correct_count/totals.sample_count, groups.accuracy_difference.mean())
        for ax, values, title in zip(lower, lines, ("Early exits\n(% of all)", "Wrong early answers\n(% of early exits)",
                                                   "Wrong early, final correct\n(% of all)", "Accuracy vs. full depth\n(percentage points)")):
            ax.plot(range(6), values*100, marker=("o","s")[col], markersize=3.5, color=(TEAL,GOLD)[col], label=label)
            ax.set_title(title, fontsize=8.5)
            severity_axis(ax)
            ax.tick_params(labelsize=8)
    fig.legend(*lower[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5,.055), ncol=2, fontsize=9)
    fig.text(.07, .033, "Epoch 100. Bars average five severities per corruption. Error rates pool image counts within severity.", size=9)
    save(pdf, fig)


def write_explanations(example):
    """Explain the repeated panels using the four plotted rates from one saved test row."""
    output = OUT.with_name("strategy_supplement_explanations.pdf")
    fig = plt.figure(figsize=(8.5, 11))
    width, height = fig.get_size_inches() * 72

    def text(x, y, words, size=10, color=INK, weight="normal"):
        fig.text(x / width, 1 - y / height, words, va="top", fontsize=size,
                 color=color, weight=weight, linespacing=1.28)

    def section(y, words):
        text(36, y, words, 12, TEAL, "bold")

    def row(y, name, explanation):
        text(36, y, name, 10, weight="bold")
        text(206, y, explanation)

    text(36, 30, "Strategy supplement explanations", 22, weight="bold")
    text(36, 62, "An early exit gives an answer before the last layer. Full depth runs the whole network.")
    section(92, "Page 2   |   Compare all five strategies")
    row(114, "Accuracy and compute", "Each marker is one setting on 5,000 clean validation images. Higher\n"
        "means more correct answers. Farther right means more work saved.\n"
        "The star is full depth. At similar savings, prefer the higher point.")

    section(170, "Odd pages 3–59   |   Follow one setting through training and corruption")
    row(193, "Top · Training epoch", "Each color marks a training epoch (20, 40, 60, 80 or 100). Higher\n"
        "means greater accuracy. Farther right means more compute saved.\n"
        "Each dot averages 19 corruptions at five severity levels.")
    row(239, "Middle · Accuracy", "At epoch 100, read from clean images to the strongest corruption (5).\n"
        "At each level, the gap between the strategy and full depth shows how\n"
        "much accuracy changes when the model can stop early.")
    row(285, "Bottom · Compute saved", "At the same severity, 20% saved means about one fifth less arithmetic\n"
        "per image than full depth. Below zero means extra work. The dotted\n"
        "oracle uses the true label to pick the earliest correct answer in hindsight.")

    section(344, "Even pages 4–60   |   Compare corruptions and exit errors")
    row(367, "Left bars · Accuracy change", "Each row is one corruption averaged over its five severities. A bar at\n"
        "−3 percentage points means three fewer correct answers per 100 images.")
    row(400, "Right bars · Compute saved", "Read across the same row to see the work saved on that corruption.\n"
        "A long savings bar can come with a large accuracy loss.")
    text(36, 444, "Four small graphs across the bottom", 11, weight="bold")
    text(36, 462, "Read left to right within each graph for severity. The two lines compare CIFAR-10 and CIFAR-100.")
    row(487, "1 · Early exits", "Out of all images, what percentage stopped at either early head?")
    row(509, "2 · Wrong early answers", "Of just the images that stopped early, what percentage were wrong?")
    row(531, "3 · Wrong early, final correct", "Out of all images, what percentage stopped with a wrong answer\n"
        "that the final head would have corrected?")
    row(565, "4 · Accuracy vs. full depth", "What is the net accuracy change? An early answer can also be right\n"
        "when full depth is wrong. Those gains offset some of the losses.")

    n = int(example.sample_count)
    early = int(example.early_exit_count)
    wrong = round(early * (1 - example.early_exit_accuracy))
    losses, gains = int(example.final_only_correct_count), int(example.strategy_only_correct_count)
    box = plt.Rectangle((28 / width, 1 - 700 / height), (width - 56) / width, 86 / height,
                        transform=fig.transFigure, facecolor="#edf5f5", edgecolor="none")
    fig.add_artist(box)
    text(39, 624, "Read the four graphs together  ·  Page 10, clean CIFAR-10, confidence 0.75", 11, TEAL, "bold")
    text(39, 646, f"Of {n:,} images, {early:,} exited early ({early/n:.2%}). Of those, {wrong:,} were wrong ({wrong/early:.2%}).\n"
         f"Full depth would have corrected {losses:,} of the early mistakes ({losses/n:.2%} of all images). Early exits also\n"
         f"got {gains:,} images right that full depth missed. That leaves {losses-gains:,} fewer correct answers, a {100*(losses-gains)/n:.2f}-point loss.")

    text(36, 719, "Comparing compute estimates", 10, weight="bold")
    text(36, 736, "Page 2 includes the work of deciding whether to exit for every strategy. Use it to compare strategies.\n"
         "Confidence detail pages count the network layers used. Timing a GPU measures actual speed.", 9)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        fig.savefig(staged, metadata={"Title": "Strategy supplement explanations"})
        plt.close(fig)
        os.replace(staged, output)
    print(f"Wrote the graph reading guide to {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, default=Path("checkpoints"))
    parser.add_argument("--explanations-only", action="store_true",
                        help="Build just the one-page companion guide to the graphs.")
    args = parser.parse_args()
    if args.explanations_only:
        folder = args.checkpoint_root / "cifar10/cifar-10-final-linear-mlp-heads/metrics/epoch_100_exit_strategies_all"
        data = pd.read_csv(folder / "summary.csv")
    else:
        data = load_runs(args.checkpoint_root)
    rows = data[(data.dataset == "cifar10") & (data.epoch == 100) & (data.variant == "clean")
                & (data.strategy == "confidence")]
    example = rows[rows.strategy_hyperparameters.map(json.loads) == {"threshold": .75}]
    if len(example) != 1:
        raise ValueError("Expected one CIFAR-10 epoch-100 clean test row for the 0.75 worked example.")
    write_explanations(example.iloc[0])
    if args.explanations_only:
        return
    sections = make_sections(data)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        staged = Path(tmp) / OUT.name
        with PdfPages(staged, metadata={"Title": "CIFAR-C early-exit strategies and thresholds"}) as pdf:
            guide(pdf, sections)
            validation_page(pdf, data)
            grouped = data[data.split == "test"].groupby(["strategy", "dataset", "parameters"])
            for idx, (method, pair) in enumerate(sections):
                frames = [grouped.get_group((method, dataset, params)) for dataset, params in zip(NAMES, pair)]
                tradeoffs(pdf, method, pair, frames, 3 + 2*idx)
                behavior(pdf, method, pair, frames, 4 + 2*idx)
            pages = pdf.get_pagecount()
        os.replace(staged, OUT)
    print(f"Wrote {pages} pages covering {len(sections)} operating settings per dataset to {OUT}.")


if __name__ == "__main__":
    main()
