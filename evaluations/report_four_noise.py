"""Plot four CIFAR-C noises from committed condition records without running inference."""
import argparse
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from evaluations.compare_82_exit_reports import baseline_folder
from evaluations.compare_exit_strategies import DEFAULT_EPOCHS
from evaluations.report_82_exit_strategies import OUT
from models.resnet56 import ALL_EXIT_IDS, STAGE_EXIT_IDS
from models.train_exit_heads import VALIDATION_THRESHOLDS
from utils.experiment_state import file_digest

NOISES = {"gaussian_noise": "Gaussian", "impulse_noise": "Salt and pepper",
          "shot_noise": "Poisson", "speckle_noise": "Speckle"}
CONDITIONS = [("clean", 0)] + [(noise, level) for noise in NOISES for level in range(1, 6)]
METHODS = {"confidence": "Confidence", "hybrid": "Confidence + agreement", "patience": "Patience",
           "e2cm": "Class means", "nearest_neighbor": "Nearest neighbor"}
DATASETS = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}
COLORS = dict(zip(DEFAULT_EPOCHS, ("#17517d", "#c45316", "#167b6a", "#885192", "#96521f")))
EPOCH_MARKERS = dict(zip(DEFAULT_EPOCHS, ("o", "s", "^", "D", "X")))
SETTING_MARKERS = ("o", "s", "^", "D", "P", "v", "X", "*")


def condition_key(noise, level):
    return f"{noise}_{level}" if level else "clean"


def coverage(folder):
    return [condition_key(noise, level) for noise, level in CONDITIONS
            if not (folder / f"{condition_key(noise, level)}.json").is_file()]


def policy_key(method, params):
    return method, tuple(sorted((k, v) for k, v in params.items() if k != "strategy" and v is not None))


def read_rows(record, expected, dataset, epoch, noise, level, arch):
    key = condition_key(noise, level)
    if (record["dataset"], record["variant"]) != (dataset, key):
        raise ValueError(f"Unexpected input record at epoch {epoch}, condition {key}")
    seen = set()
    result = []
    for row in record["rows"]:
        method = row["strategy"]
        if arch == "Original mixed" and method not in ("confidence", "patience"):
            continue
        params = json.loads(row["strategy_hyperparameters"])
        policy = policy_key(method, params)
        if (policy in seen or (row["dataset"], row["epoch"], row["split"], row["variant"],
                row["noise_type"], row["noise_severity"], row["sample_count"])
                != (dataset, epoch, "test", key, noise, level, 10000)):
            raise ValueError(f"Duplicate or mismatched row at {epoch}/{key}/{policy}")
        seen.add(policy)
        result.append(point(row, arch, method, params, noise, level, epoch))
    if seen != expected:
        raise ValueError(f"Incomplete policy grid at {epoch}/{key}/{arch}")
    return result


def point(row, arch, method, params, noise, level, epoch):
    accuracy, final, savings = row["accuracy"], row["final_classifier_accuracy"], row["compute_savings"]
    if not (0 <= accuracy <= 1 and 0 <= final <= 1 and isfinite(savings) and savings <= 1):
        raise ValueError(f"Invalid accuracy or savings at {epoch}/{noise}/{level}")
    return dict(arch=arch, method=method, setting=params.get("threshold", params.get("patience")),
                neighbors=params.get("k"), noise=noise, level=level, epoch=epoch,
                accuracy=100*accuracy, final=100*final, savings=100*savings)


def collect(dataset, folders, mixed_run):
    points = []
    identities = {}
    study = None
    for epoch, folder in sorted(folders.items()):
        manifest = json.loads((folder / "manifest.json").read_text())
        spec = manifest["specification"]
        snapshot = folder.parent.parent / "heads" / f"epoch_{epoch:03d}.pt"
        if (tuple(spec["exit_ids"]) != ALL_EXIT_IDS or (spec["dataset"], spec["epoch"]) != (dataset, epoch)
                or spec["checkpoint_sha256"] != file_digest(snapshot)):
            raise ValueError(f"Unexpected dense checkpoint for {folder}")
        profiles = manifest["compute_profiles"]
        original, _ = baseline_folder(mixed_run, spec, profiles["patience:None"])
        old_manifest = json.loads((original / "manifest.json").read_text())
        for method in ("confidence", "patience"):
            a, b = profiles[f"{method}:None"], old_manifest["compute_profiles"][f"{method}:None"]
            if (a["full_depth"], a["convention"]) != (b["full_depth_cost"], b["convention"]):
                raise ValueError(f"Different {method} compute accounting at epoch {epoch}")
        dense_grid = {policy_key(p["strategy"], p) for p in spec["policies"]}
        mixed_grid = {policy_key(p["strategy"], p) for p in old_manifest["specification"]["policies"]
                      if p["strategy"] in ("confidence", "patience")}
        confidence_grid = {policy_key("confidence", {"threshold": t}) for t in VALIDATION_THRESHOLDS}
        if (dense_grid & confidence_grid != confidence_grid or
                mixed_grid != confidence_grid | {policy_key("patience", {"patience": 2})}):
            raise ValueError("Missing expected confidence thresholds or original patience control.")
        current = (spec["source_backbone_sha256"], dense_grid, profiles)
        if study is not None and study != current:
            raise ValueError("Epochs differ in backbone, cost profiles or policy settings.")
        study = current
        for noise, level in CONDITIONS:
            key = condition_key(noise, level)
            dense = json.loads((folder / f"{key}.json").read_text())
            mixed = json.loads((original / f"{key}.json").read_text())
            identity = identities.setdefault(key, dense["input_identity"])
            if identity != mixed["input_identity"] or identity != dense["input_identity"]:
                raise ValueError(f"Image identity differs for {key}.")
            # Pair the actual image rows and final predictions before comparing architectures.
            with np.load(folder / dense["arrays"]) as left, np.load(original / mixed["arrays"]) as right:
                for field in ("sample_indices", "labels", "final_predictions"):
                    if not np.array_equal(left[field], right[field]):
                        raise ValueError(f"Unpaired {field} at {epoch}/{key}")
            points.extend(read_rows(dense, dense_grid, dataset, epoch, noise, level, "82 linear"))
            points.extend(read_rows(mixed, mixed_grid, dataset, epoch, noise, level, "Original mixed"))
            control = dense["details"]["two_site_control"]
            if (control["classification_positions"] != [*STAGE_EXIT_IDS, "final"] or control["patience"] != 2
                    or control["metrics"]["sample_count"] != 10000):
                raise ValueError(f"Unexpected two-site control at {epoch}/{key}")
            points.append(point(control["metrics"], "Two linear", "patience", {"patience": 2}, noise, level, epoch))
    data = pd.DataFrame(points)
    if (data.groupby(["noise", "level"]).final.nunique() != 1).any():
        raise ValueError("Full-depth accuracy differs across matched conditions.")
    return data


def handle(label, color, marker, line="-"):
    return Line2D([], [], label=label, color=color, marker=marker, linestyle=line, markersize=6)


def page(dataset, title, subtitle, labels, xlabel, ylabel):
    # A single clean panel replaces four copies of the same clean test set.
    single = len(labels) == 1
    fig, axes = plt.subplots(1 if single else 2, 1 if single else 2, figsize=(10, 7.5),
                             squeeze=False, sharex=True, sharey=True)
    fig.subplots_adjust(left=.115, right=.95, bottom=.24, top=.80, wspace=.16, hspace=.37)
    fig.text(.075, .945, f"{DATASETS[dataset]}   /   Four noise types", fontsize=11, color="#45616d")
    fig.text(.075, .895, title, fontsize=19, weight="bold", color="#163b4a")
    fig.text(.075, .851, subtitle, fontsize=10, color="#334c58")
    for ax, label in zip(axes.flat, labels, strict=True):
        ax.set_title(label, loc="left", size=11, weight="bold")
        ax.grid(alpha=.20)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    fig.supxlabel(xlabel, y=.158, fontsize=11)
    fig.supylabel(ylabel, x=.025, fontsize=11)
    return fig, axes.flat


def finish(pdf, fig, epochs, extra=(), *, show_epochs=True):
    if show_epochs:
        handles = [handle(f"Epoch {e}", COLORS[e], EPOCH_MARKERS[e], "") for e in epochs]
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5,.115), ncol=5, frameon=False, fontsize=9)
    if extra:
        fig.legend(handles=extra, loc="center", bbox_to_anchor=(.5,.066), ncol=min(8,len(extra)),
                   frameon=False, fontsize=8, columnspacing=1.1)
    fig.text(.075,.016,"10,000 test images per condition. Compute saved is estimated relative to the full-depth model.",
             fontsize=8, color="#45616d")
    pdf.savefig(fig)
    plt.close(fig)


def cutoff_label(value):
    """Keep two decimals where exact, preserving finer CIFAR-100 class-mean cutoffs."""
    label = f"{value:.2f}"
    return label if float(label) == value else str(value)


def setting_name(method, setting, subset):
    if method == "patience":
        return f"Patience {int(setting)}"
    if method == "nearest_neighbor":
        return f"Agreement {cutoff_label(setting)}, k = {int(subset.neighbors.iloc[0])}"
    return f"Threshold {cutoff_label(setting)}"


def severity_page(pdf, dataset, subset, setting, metric):
    method = subset.method.iloc[0]
    label = "Accuracy (%)" if metric == "accuracy" else "Estimated compute saved (%)"
    selected = subset[subset.setting == setting]
    epochs = sorted(selected.epoch.unique())
    fig, axes = page(dataset, f"{METHODS[method]} | {label.split(' (')[0]} by severity",
                     f"82 linear heads   /   {setting_name(method, setting, selected)}   /   0 = clean test",
                     NOISES.values(), "Corruption severity", label)
    for ax, noise in zip(axes, NOISES):
        panel = selected[selected.noise.isin(("clean", noise))]
        for epoch, series in panel.groupby("epoch"):
            series = series.sort_values("level")
            ax.plot(series.level, series[metric], color=COLORS[epoch], marker=EPOCH_MARKERS[epoch], ms=4, lw=1.5)
        if metric == "accuracy":
            ax.plot(series.level, series.final, ls="--", color="#404849", lw=1.25)
            ax.set_ylim(0, 101)
        else:
            ax.axhline(0, ls="--", color="#404849", lw=.8)
        ax.set_xticks(range(6))
    baseline = [handle("Full-depth accuracy", "#404849", "", "--")] if metric == "accuracy" else []
    finish(pdf, fig, epochs, baseline)


def trade_page(pdf, dataset, subset, level, *, fixed=None, compare_epoch=None):
    """One dot per saved operating point; only connect settings within the same snapshot."""
    method = subset.method.iloc[0]
    data = subset[subset.level == level]
    if fixed is not None:
        data = data[data.setting == fixed]
    if compare_epoch is not None:
        data = data[data.epoch == compare_epoch]
    epochs = sorted(data.epoch.unique())
    settings = sorted(data.setting.unique())
    markers = dict(zip(settings, SETTING_MARKERS))
    location = f"Severity {level}" if level else "Clean test"
    title = f"{METHODS[method]} | Accuracy and compute saved"
    if compare_epoch is not None:
        subtitle = f"{location}   /   Architecture comparison   /   Head-training epoch {compare_epoch}"
    elif fixed is not None:
        subtitle = f"{location}   /   82 linear heads   /   {setting_name(method, fixed, data)}"
    else:
        subtitle = f"{location}   /   82 linear heads   /   Each curve follows one epoch across settings"
    noises = NOISES if level else {"clean": "Clean test"}
    fig, axes = page(dataset, title, subtitle, noises.values(), "Estimated compute saved (%)", "Accuracy (%)")
    arch_styles = {"82 linear": ("#17517d", "-"), "Original mixed": ("#c45316", "--"),
                  "Two linear": ("#167b6a", ":")}
    for ax, noise in zip(axes, noises):
        panel = data[data.noise == noise]
        if fixed is not None:
            for row in panel.itertuples():
                ax.plot(row.savings, row.accuracy, color=COLORS[row.epoch], marker=EPOCH_MARKERS[row.epoch],
                        ms=7, linestyle="none", fillstyle="none", mew=1.4)
        else:
            for group, series in panel.groupby("arch" if compare_epoch is not None else "epoch"):
                series = series.sort_values("setting")
                color, style = arch_styles[group] if compare_epoch is not None else (COLORS[group], "-")
                ax.plot(series.savings, series.accuracy, color=color, ls=style, lw=1.35)
                for row in series.itertuples():
                    # The sparse patience references each have one operating point.
                    marker = {"Original mixed": "X", "Two linear": "s"}.get(group, markers[row.setting]) if (
                        compare_epoch is not None and method == "patience") else markers[row.setting]
                    ax.plot(row.savings, row.accuracy, color=color, marker=marker, ms=5, ls="none")
        ax.margins(.10)
    setting_handles = []
    if fixed is None:
        for value in settings:
            label = f"P{int(value)}" if method == "patience" else cutoff_label(value)
            setting_handles.append(handle(label, "#495a61", markers[value], ""))
    if compare_epoch is not None:
        arches = [a for a in arch_styles if a in set(data.arch)]
        handles = [handle(a, arch_styles[a][0], {"Original mixed":"X","Two linear":"s"}.get(a, "o")
                          if method == "patience" else "", arch_styles[a][1]) for a in arches]
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5,.115), ncol=3, frameon=False, fontsize=9)
    elif fixed is None:
        handles = [handle(f"Epoch {e}", COLORS[e], "") for e in epochs]
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5,.115), ncol=5, frameon=False, fontsize=9)
    finish(pdf, fig, epochs, setting_handles, show_epochs=fixed is not None)


def build_reports(dataset, data, out):
    dense = data[data.arch == "82 linear"]
    out.mkdir(parents=True, exist_ok=True)
    # Stage the entire set first so a plotting error cannot replace finished figures.
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        confidence = dense[dense.method == "confidence"]
        for threshold in VALIDATION_THRESHOLDS:
            folder = stage / "confidence" / f"threshold_{threshold:.2f}"
            folder.mkdir(parents=True)
            for metric, name in (("accuracy", "accuracy_vs_severity"), ("savings", "compute_saved_vs_severity")):
                with PdfPages(folder / f"{name}.pdf") as pdf:
                    severity_page(pdf, dataset, confidence, threshold, metric)
            with PdfPages(folder / "accuracy_vs_compute_by_severity.pdf") as pdf:
                for level in range(6):
                    trade_page(pdf, dataset, confidence, level, fixed=threshold)
        for method, subset in dense.groupby("method"):
            folder = stage / method
            folder.mkdir(exist_ok=True)
            name = "threshold_overview" if method == "confidence" else "four_noise_report"
            with PdfPages(folder / f"{name}.pdf") as pdf:
                if method != "confidence":
                    for setting in sorted(subset.setting.unique()):
                        for metric in ("accuracy", "savings"):
                            severity_page(pdf, dataset, subset, setting, metric)
                for level in range(6):
                    trade_page(pdf, dataset, subset, level)
        for method in ("confidence", "patience"):
            subset = data[data.method == method]
            with PdfPages(stage / method / "architecture_comparison.pdf") as pdf:
                for level in range(6):
                    for epoch in sorted(subset.epoch.unique()):
                        trade_page(pdf, dataset, subset, level, compare_epoch=epoch)
        files = sorted(stage.rglob("*.pdf"))
        for file in files:
            target = out / file.relative_to(stage)
            target.parent.mkdir(parents=True, exist_ok=True)
            file.replace(target)
    print(f"Published {len(files)} PDFs in {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--epochs", type=int, nargs="+", choices=DEFAULT_EPOCHS, default=DEFAULT_EPOCHS)
    parser.add_argument("--status", action="store_true", help="Show saved conditions per epoch without plotting.")
    parser.add_argument("--metrics-dir", type=Path, nargs="+",
                        help="Explicit dense metrics folders, e.g. when an evaluation used a version suffix.")
    args = parser.parse_args()
    dataset = args.dataset
    stem = DATASETS[dataset].lower()
    root = Path("checkpoints") / dataset
    run = root / f"{stem}-final-82-linear-heads"
    mixed = root / f"{stem}-final-linear-mlp-heads"
    epochs = sorted(set(args.epochs))
    folders = {e: run / "metrics" / f"epoch_{e:03d}_exit_strategies_all" for e in epochs}
    if args.metrics_dir:
        folders = {}
        for folder in args.metrics_dir:
            spec = json.loads((folder / "manifest.json").read_text())["specification"]
            if spec["dataset"] != dataset or spec["epoch"] in folders:
                parser.error("Supply one dense metrics directory per requested epoch from this dataset.")
            folders[spec["epoch"]] = folder
        if set(folders) != set(epochs) or len({f.parent.parent.resolve() for f in folders.values()}) != 1:
            parser.error("--metrics-dir must cover exactly the selected epochs of a single dense run.")
        run = next(iter(folders.values())).parent.parent
    ready = True
    for epoch, folder in sorted(folders.items()):
        missing = coverage(folder)
        print(f"Epoch {epoch:3d}  {len(CONDITIONS)-len(missing):2d}/{len(CONDITIONS)} focused conditions saved")
        if missing:
            print("  Missing: " + ", ".join(missing))
            ready = False
    if args.status:
        return
    if not ready:
        parser.exit(2, "Waiting for the listed conditions. No PDFs generated. Use --epochs for a subset preview.\n")
    data = collect(dataset, folders, mixed)
    out = OUT / dataset / run.name / "four_noise"
    if epochs != list(DEFAULT_EPOCHS):
        out = out / ("preview_epochs_" + "_".join(f"{e:03d}" for e in epochs))
    build_reports(dataset, data, out)


if __name__ == "__main__":
    main()
