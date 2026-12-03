"""Pair dense patience results with the original two exits on identical images and costs."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import torch

from models.resnet56 import ALL_EXIT_IDS, STAGE_EXIT_IDS
from utils.experiment_state import digest, file_digest


def baseline_folder(two_head_run, spec, profile):
    epoch = spec["epoch"]
    folder = two_head_run / "metrics" / f"epoch_{epoch:03d}_exit_strategies_all"
    manifest = json.loads((folder / "manifest.json").read_text())
    old = manifest["specification"]
    snapshot = two_head_run / "heads" / f"epoch_{epoch:03d}.pt"
    if (old["dataset"] != spec["dataset"] or old["epoch"] != epoch
            or file_digest(snapshot) != old["checkpoint_sha256"]):
        raise ValueError(f"Two-exit metrics do not identify the expected checkpoint: {folder}")
    weights = torch.load(snapshot, map_location="cpu", weights_only=True)
    if (weights["base_sha256"] != spec["source_backbone_sha256"]
            or weights["exit_head_architecture"] != "linear-mlp"
            or tuple(weights["exit_heads"]) != STAGE_EXIT_IDS):
        raise ValueError(f"Expected original mixed heads from the same frozen backbone: {snapshot}")
    old_cost = manifest["compute_profiles"]["patience:None"]
    if old_cost["full_depth_cost"] != profile["full_depth"] or old_cost["convention"] != profile["convention"]:
        raise ValueError("The two runs use different full-depth compute accounting.")
    return folder, old["checkpoint_sha256"]


def paired_points(path, original_folder):
    record = json.loads(path.read_text())
    old = json.loads((original_folder / path.name).read_text())
    if (record["dataset"], record["variant"], record["input_identity"]) != (
            old["dataset"], old["variant"], old["input_identity"]):
        raise ValueError(f"Inputs differ for {path.name}.")
    with np.load(path.parent / record["arrays"]) as dense, np.load(original_folder / old["arrays"]) as mixed:
        for key in ("sample_indices", "labels", "final_predictions"):
            if not np.array_equal(dense[key], mixed[key]):
                raise ValueError(f"Cannot pair {path.name}: {key} differ.")
    control = record["details"]["two_site_control"]
    if (old["details"]["classification_positions"] != [*STAGE_EXIT_IDS, "final"]
            or control["classification_positions"] != [*STAGE_EXIT_IDS, "final"]
            or control["patience"] != 2):
        raise ValueError(f"Unexpected stage-end control for {path}.")
    rows = [row for row in record["rows"] if row["strategy"] == "patience"]
    by_streak = {json.loads(row["strategy_hyperparameters"])["patience"]: row for row in rows}
    if len(rows) != 5 or set(by_streak) != {2, 3, 4, 5, 6}:
        raise ValueError(f"Incomplete dense patience sweep in {path}")
    original, = [row for row in old["rows"] if row["strategy"] == "patience"
                 and json.loads(row["strategy_hyperparameters"]) == {"patience": 2}]
    settings = [(f"P{p}", row) for p, row in sorted(by_streak.items())]
    settings.extend([("Two linear", control["metrics"]), ("Original mixed", original)])
    for label, row in settings:
        yield {"setting": label, "accuracy": 100 * row["accuracy"], "savings": 100 * row["compute_savings"],
               "final": 100 * row["final_classifier_accuracy"], "severity": original["noise_severity"],
               "variant": record["variant"], "epoch": original["epoch"]}


def draw_page(pdf, data, title, reference_name):
    epochs = sorted(data.epoch.unique())
    fig, axes = plt.subplots(math.ceil(len(epochs) / 3), 3, figsize=(12, 8), squeeze=False,
                             sharex=True, sharey=True)
    for ax, epoch in zip(axes.flat, epochs):
        means = data[data.epoch == epoch].groupby("setting").mean(numeric_only=True)
        dense = means.loc[[f"P{p}" for p in range(2, 7)]]
        ax.plot(dense.savings, dense.accuracy, color="#197486", lw=1)
        for p, (_, point) in enumerate(dense.iterrows(), 2):
            ax.scatter(point.savings, point.accuracy, s=36, color=plt.get_cmap("viridis")((p-2)/5),
                       edgecolors="black", linewidths=.3, label=f"Patience {p}")
        for label, marker, color in (("Two linear", "s", "#dc7f23"), ("Original mixed", "x", "#923758")):
            point = means.loc[label]
            ax.scatter(point.savings, point.accuracy, marker=marker, color=color, s=75, label=label)
        ax.axhline(means.final.iloc[0], color="0.4", lw=.8, ls="--", label="Full-depth accuracy")
        ax.set_title(f"Head-training epoch {epoch}")
        ax.grid(alpha=.2)
    for ax in list(axes.flat)[len(epochs):]:
        ax.set_visible(False)
    fig.suptitle(title, fontsize=16)
    fig.supxlabel("Estimated compute saved vs. the full-depth backbone (%)", y=.15)
    fig.supylabel("Classification accuracy (%)")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower center", ncol=4,
               bbox_to_anchor=(.5,.03), frameon=False)
    fig.text(.5, .01, f"Two linear = dense heads 28 and 55 only. Original mixed = {reference_name}, patience 2.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(.025,.20,1,.94))
    pdf.savefig(fig)
    plt.close(fig)


def write_comparison(folders, two_head_run):
    """Use completed conditions shared by every requested epoch. No model inference."""
    folders = sorted(map(Path, folders))
    runs = {folder.parent.parent.resolve() for folder in folders}
    if len(runs) != 1:
        raise ValueError("Choose metrics folders from one dense run.")
    run, = runs
    common = None
    pairs = []
    epochs = set()
    identities = []
    for folder in folders:
        manifest = json.loads((folder / "manifest.json").read_text())
        spec = manifest["specification"]
        if tuple(spec["exit_ids"]) != ALL_EXIT_IDS or spec["epoch"] in epochs:
            raise ValueError("Expected one 82-head folder per distinct epoch.")
        epochs.add(spec["epoch"])
        original, checkpoint_hash = baseline_folder(two_head_run, spec, manifest["compute_profiles"]["patience:None"])
        keys = {p.name for p in folder.glob("*.json") if p.name != "manifest.json"}
        common = keys if common is None else common & keys
        pairs.append((folder, original))
        identities.append((digest(spec), checkpoint_hash))
    if not common:
        raise ValueError("The selected epochs have no completed conditions in common.")
    data = pd.DataFrame(point for folder, original in pairs for key in sorted(common)
                        for point in paired_points(folder / key, original))
    out = Path("results/82_exit_strategies") / spec["dataset"] / run.name
    out.mkdir(parents=True, exist_ok=True)
    tag = "_".join(f"{e:03d}" for e in sorted(epochs))
    output = out / f"patience_comparison_epochs_{tag}_{digest(identities)[:10]}.pdf"
    with TemporaryDirectory(dir=out) as tmp:
        staged = Path(tmp) / output.name
        with PdfPages(staged) as pdf:
            for key, label in (("validation", "Clean validation"), ("clean", "Clean test")):
                subset = data[data.variant == key]
                if not subset.empty:
                    draw_page(pdf, subset, f"{spec['dataset'].upper()} | {label}", two_head_run.name)
            noisy = data[data.severity > 0]
            for severity, subset in noisy.groupby("severity"):
                count = subset.variant.nunique()
                draw_page(pdf, subset, f"{spec['dataset'].upper()}-C | Severity {severity}, mean over {count} corruptions",
                          two_head_run.name)
        staged.replace(output)
    print(f"Paired patience report ({len(common)} shared conditions): {output}", flush=True)
    return output
