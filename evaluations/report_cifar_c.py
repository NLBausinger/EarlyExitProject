"""Build the CIFAR-C report from completed five-checkpoint sweeps (no inference)."""

import argparse
import hashlib
import json
import os
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

from evaluations.gaussian_sweep import CIFAR_C_CORRUPTIONS

EPOCHS = (20, 40, 60, 80, 100)
NAMES = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}
POLICIES = ("0.50", "0.75", "0.90", "Full depth", "Oracle")
COLORS = ("#28799a", "#c85929", "#835d97", "#475569", "#28826c")
OUT = Path("results/cifar_c")
INK = "#183645"


def collect(runs):
    rows = []
    for dataset, run in zip(NAMES, runs):
        for epoch in EPOCHS:
            checkpoint = run / "heads" / f"epoch_{epoch:03d}.pt"
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            directory = run / "metrics" / f"epoch_{epoch:03d}_cifar_c_test"
            conditions = [("clean", 0)] + [(c, s) for c in CIFAR_C_CORRUPTIONS for s in range(1, 6)]
            for corruption, severity in conditions:
                name = f"{corruption}_{severity}" if severity else "clean"
                path = directory / f"{name}.json"
                r = json.loads(path.read_text())
                oracle = r["oracle"]
                measured = r["threshold_metrics"]
                if not (
                    (r["dataset"], r["evaluation"]["epoch"], r["evaluation"]["checkpoint_sha256"])
                    == (dataset, epoch, digest)
                    and (r["corruption"], r["severity"]) == (corruption if severity else None, severity or None)
                    and r["source"] == ("cifar-c" if severity else "clean")
                    and r["split"] == "test" and not r["exclude_test_duplicates"]
                    and [m["threshold"] for m in measured] == [0.5, 0.75, 0.9]
                    and all(m["samples"] == 10000 and m["full_depth_accuracy"] == oracle["full_depth_accuracy"]
                            and sum(e["count"] for e in m["exits"].values()) == 10000 for m in [*measured, oracle])
                ):
                    raise ValueError(f"Inconsistent sweep report: {path}")
                base = 100 * oracle["full_depth_accuracy"]
                common = dict(dataset=NAMES[dataset], epoch=epoch, corruption=corruption, severity=severity,
                              samples=10000, full_accuracy_pct=base, source=os.path.relpath(path, OUT))
                for m, label in zip([*measured, None, oracle], POLICIES):
                    accuracy = base if m is None else 100 * (m["oracle_accuracy"] if label == "Oracle" else m["policy_accuracy"])
                    saved = 0 if m is None else 100 * m["estimated_compute_savings_fraction"]
                    early = 0 if m is None else 100 * (1 - m["exits"]["final"]["fraction"])
                    behavior = {}
                    if label in POLICIES[:3]:
                        exited = m["early_exit_count"]
                        wrong = m["wrong_early_exit_count"]
                        lost = m["underthinking_count"]
                        if not (0 <= lost <= wrong <= exited <= m["samples"]
                                and exited == m["samples"] - m["exits"]["final"]["count"]
                                and wrong == sum(e["wrong_routed_count"] for name, e in m["exits"].items()
                                                 if name != "final")):
                            raise ValueError(f"Inconsistent early-exit counts: {path}")
                        behavior = dict(early_exit_count=exited, wrong_early_exit_count=wrong,
                                        underthinking_count=lost, wrong_among_early_pct=100 * wrong / exited if exited else None,
                                        underthinking_pct=100 * lost / m["samples"])
                    rows.append(dict(**behavior, **common, policy=label, accuracy_pct=accuracy, flops_saved_pct=saved,
                                     accuracy_change_pp=accuracy-base, early_exit_pct=early))
    return pd.DataFrame(rows)


def page(title, subtitle):
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(.075, .92, title, fontsize=21, weight="bold", color=INK)
    fig.text(.075, .875, subtitle, fontsize=10.5, color="#486470")
    return fig


def finish(pdf, fig, number, note):
    fig.text(.075, .048, note, fontsize=9, color="#486470")
    fig.text(.93, .048, str(number), ha="right", fontsize=9)
    pdf.savefig(fig)
    plt.close(fig)


def overview(pdf, df):
    fig = page("How corruption changes early exits", "CIFAR-C  /  Clean-trained ResNet-56  /  Two frozen-backbone exits  /  Seed 42")
    fig.text(.075, .79, "At threshold 0.75, more exit training buys different returns on the two datasets.",
             fontsize=13, color=INK, weight="bold")
    noisy = df[(df.severity > 0) & (df.policy == "0.75")]
    means = noisy.groupby(["dataset", "epoch"]).mean(numeric_only=True)
    lines = [["Dataset", "Head epoch", "Full accuracy", "Policy accuracy", "Change", "FLOPs saved"]]
    for d in NAMES.values():
        for e in (20, 100):
            r = means.loc[d, e]
            lines.append([d, str(e), f"{r.full_accuracy_pct:.2f}%", f"{r.accuracy_pct:.2f}%",
                          f"{r.accuracy_change_pp:+.2f} pp", f"{r.flops_saved_pct:.2f}%"])
    ax = fig.add_axes([.075, .48, .85, .24])
    ax.axis("off")
    t = ax.table(cellText=lines, bbox=[0, 0, 1, 1], cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(10.5)
    for (i, _), cell in t.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(INK if i == 0 else ("#eaf2f3" if i % 2 else "#f4f7f7"))
        if i == 0:
            cell.set_text_props(color="white", weight="bold")
    fig.text(.075, .413, "How to read the results", fontsize=14, weight="bold", color=INK)
    fig.text(.075, .355, "Each entry averages 19 corruptions × 5 severities equally. Clean results are shown separately.\n"
             "The same 10,000 test image IDs recur across conditions. The five head checkpoints share a backbone.",
             fontsize=10.5, linespacing=1.6)
    fig.text(.075, .244, "Change is policy accuracy minus full-depth accuracy on the same images, in percentage points (pp).\n"
             "FLOPs saved estimates arithmetic per image. The oracle uses the true label to take the earliest correct exit.",
             fontsize=10.5, linespacing=1.6)
    fig.text(.075, .124, "2   Epoch tradeoffs     /     3–4   Severity and policy     /     5–6   Corruptions     /     7   Early-exit errors",
             color=INK, fontsize=10, weight="bold")
    finish(pdf, fig, 1, "One training seed per dataset. The results describe these checkpoints.")


def epoch_figure(pdf, df):
    fig = page("What does a later checkpoint buy?", "Threshold 0.75  /  Each point averages all 95 corrupted conditions  /  Labels show head-training epoch")
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.09, right=.96, top=.76, bottom=.21, wspace=.32)
    for ax, dataset in zip(axes, NAMES.values()):
        m = df[(df.dataset == dataset) & (df.severity > 0) & (df.policy == "0.75")].groupby("epoch").mean(numeric_only=True)
        ax.plot(m.flops_saved_pct, m.accuracy_pct, "-o", color=COLORS[1])
        for epoch, r in m.iterrows():
            offset = (-11, 12) if epoch == 80 else (0, -17) if epoch == 100 else (4, 8)
            ax.annotate(str(epoch), (r.flops_saved_pct, r.accuracy_pct), xytext=offset, textcoords="offset points")
        ax.margins(x=.14, y=.17)
        ax.set(title=dataset, xlabel="Estimated FLOPs saved (%)", ylabel="Policy accuracy (%)")
        ax.grid(alpha=.2)
    fig.text(.09, .112, "Farther right means greater savings. Higher means more correct classifications. Axis ranges differ by dataset.",
             fontsize=10)
    fig.savefig(OUT / "epoch_tradeoff.png", dpi=240)
    finish(pdf, fig, 2, "Epochs 80 and 100 nearly overlap for CIFAR-10 when averaged across conditions.")


def severity_page(pdf, df, dataset, number):
    fig = page(f"{dataset} across severity levels", "Epoch 100  /  Clean test baseline followed by the mean across 19 corruptions at each severity")
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.09, right=.96, bottom=.24, top=.75, wspace=.32)
    subset = df[(df.dataset == dataset) & (df.epoch == 100)]
    for ax, col, title in zip(axes, ["accuracy_pct", "flops_saved_pct"], ["Accuracy (%)", "Estimated FLOPs saved (%)"]):
        for policy, color in zip(POLICIES, COLORS):
            m = subset[subset.policy == policy].groupby("severity")[col].mean()
            ax.plot(m.index, m.values, marker="o", color=color, label=policy,
                    linestyle="--" if policy in ("Full depth", "Oracle") else "-")
        ax.set(title=title, xlabel="CIFAR-C severity", xticks=range(6), xticklabels=["Clean", "1", "2", "3", "4", "5"])
        ax.grid(alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5,.11), ncol=5, frameon=False)
    finish(pdf, fig, number, "Compare policies at the same severity. The full-depth path defines zero FLOP savings.")


def detail_page(pdf, df, dataset, number):
    fig = page(f"{dataset} by corruption", "Epoch 100  /  Threshold 0.75  /  Mean across the five severities  /  Ordered by accuracy change")
    m = df[(df.dataset == dataset) & (df.epoch == 100) & (df.severity > 0) & (df.policy == "0.75")]
    m = m.groupby("corruption").mean(numeric_only=True).sort_values("accuracy_change_pp")
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=.20, right=.95, top=.77, bottom=.14, wspace=.18)
    labels = [s.replace("_", " ") for s in m.index]
    for ax, col, color, title in zip(axes, ["accuracy_change_pp", "flops_saved_pct"], [COLORS[0], COLORS[1]],
                                     ["Accuracy change vs. full depth (pp)", "Estimated FLOPs saved (%)"]):
        ax.barh(labels, m[col], color=color, height=.65)
        ax.set_title(title, fontsize=11)
        ax.axvline(0, color=INK, linewidth=.7)
        ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    finish(pdf, fig, number, "Use the condition index for exact values at each severity and other epochs or thresholds.")


def behavior_page(pdf, df):
    fig = page("When does an early exit cost a correct answer?",
               "Epoch 100  /  Confidence threshold 0.75  /  Paired with full depth on the same test images")
    subset = df[(df.epoch == 100) & (df.policy == "0.75")]
    groups = subset.groupby(["dataset", "severity"])
    totals = groups[["samples", "early_exit_count", "wrong_early_exit_count", "underthinking_count"]].sum()
    # Pool counts first so a corruption with very few exits cannot dominate the conditional error rate.
    totals["early_pct"] = 100 * totals.early_exit_count / totals.samples
    totals["error_pct"] = 100 * totals.wrong_early_exit_count / totals.early_exit_count.where(totals.early_exit_count > 0)
    totals["lost_pct"] = 100 * totals.underthinking_count / totals.samples
    totals["change_pp"] = groups.accuracy_change_pp.mean()  # Every condition has 10,000 samples.
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=.09, right=.95, top=.77, bottom=.29, wspace=.25, hspace=.47)
    panels = (
        ("early_pct", "Early exits (% of all predictions)"),
        ("error_pct", "Wrong answers (% of early exits)"),
        ("lost_pct", "Wrong early, correct at full depth (% of all)"),
        ("change_pp", "Policy accuracy minus full depth (pp)"),
    )
    for ax, (column, title) in zip(axes.flat, panels):
        for dataset, marker, color in zip(NAMES.values(), ("o", "s"), (COLORS[0], COLORS[1])):
            row = totals.loc[dataset]
            ax.plot(row.index, row[column], marker=marker, color=color, label=dataset)
        ax.set(xticks=range(6), xticklabels=["Clean", "1", "2", "3", "4", "5"])
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=.2)
        if column == "change_pp":
            ax.axhline(-2, ls=":", color=INK, linewidth=1)
        else:
            ax.set_ylim(bottom=0)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5,.855), ncol=2, frameon=False)
    cells = [[dataset, *[f"{int(n):,}" for n in totals.loc[dataset].early_exit_count]] for dataset in NAMES.values()]
    table_ax = fig.add_axes([.09,.125,.86,.095])
    table_ax.axis("off")
    table_ax.table(cellText=cells, colLabels=["Early exits", "Clean", "Level 1", "Level 2", "Level 3", "Level 4", "Level 5"],
                   cellLoc="center", colColours=["#eaf2f3"]*7, bbox=[0,0,1,1])
    fig.text(.075,.083,"Clean covers 10,000 predictions. Each level pools 190,000 predictions on the same 10,000 IDs across 19 corruptions.",
             fontsize=9)
    fig.savefig(OUT / "early_exit_behavior.png", dpi=240)
    finish(pdf, fig, 7, "Dotted line: illustrative two-point accuracy-loss budget. An early answer can also correct a full-depth mistake.")


def write_index(df):
    common = df[df.policy == "0.75"]
    body = []
    for r in common.itertuples():
        condition = escape(r.corruption.replace("_", " "))
        body.append(f'<tr><td>{r.dataset}</td><td>{r.epoch}</td><td>{condition}</td><td>{r.severity or "clean"}</td>'
                    f'<td>{r.full_accuracy_pct:.2f}</td><td>{r.accuracy_pct:.2f}</td><td>{r.flops_saved_pct:.2f}</td>'
                    f'<td><a href="{escape(r.source, quote=True)}">Raw JSON</a></td></tr>')
    html = """<!doctype html><html lang="en"><meta charset="utf-8"><title>CIFAR-C condition index</title>
<style>body{font:16px system-ui;color:#183645;max-width:1050px;margin:2rem auto;padding:0 1rem}
table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:.55rem;border-bottom:1px solid #ddd}
th{position:sticky;top:0;background:#eaf2f3}input{padding:.6rem;width:23rem;max-width:90%}a{color:#146488}</style>
<h1>CIFAR-C condition index</h1><p><a href="report.pdf">Read the report</a> · <a href="all_policies.csv">All policy measurements (CSV)</a></p>
<p>Each row shows threshold 0.75 on 10,000 test images. The raw report contains all three thresholds and the oracle.</p>
<label>Filter by dataset, epoch, corruption or severity <input id="q" placeholder="e.g. CIFAR-100 80 shot noise"></label>
<p id="count" aria-live="polite"></p><table><thead><tr><th>Dataset</th><th>Epoch</th><th>Corruption</th><th>Severity</th>
<th>Full accuracy %</th><th>Policy accuracy %</th><th>FLOPs saved %</th><th>Source</th></tr></thead><tbody>"""
    js = r"""</tbody></table><script>
const q=document.querySelector('#q'), rows=[...document.querySelectorAll('tbody tr')];
const terms=rows.map(r=>[...r.cells].slice(0,4).map(c=>c.textContent.toLowerCase()).join(' '));
function update(){const words=q.value.toLowerCase().trim().split(/\s+/);let n=0;
rows.forEach((r,i)=>{r.hidden=!words.every(w=>terms[i].includes(w));if(!r.hidden)n++});
document.querySelector('#count').textContent=n+' conditions';} q.oninput=update;update();</script></html>"""
    (OUT / "index.html").write_text(html + "\n".join(body) + js, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs=2, metavar=("CIFAR10", "CIFAR100"), default=[
        Path("checkpoints/cifar10/seed42-5070ti-wd1e-4-head-curves"),
        Path("checkpoints/cifar100/seed42-5070ti-wd5e-4-head-curves")])
    args = parser.parse_args()
    df = collect(args.runs)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "all_policies.csv", index=False, float_format="%.6f")
    write_index(df)
    with PdfPages(OUT / "report.pdf") as pdf:
        overview(pdf, df)
        epoch_figure(pdf, df)
        for i, dataset in enumerate(NAMES.values()):
            severity_page(pdf, df, dataset, 3+i)
        for i, dataset in enumerate(NAMES.values()):
            detail_page(pdf, df, dataset, 5+i)
        behavior_page(pdf, df)
    print(f"Wrote {len(df)} policy rows and seven report pages to {OUT}")


if __name__ == "__main__":
    main()
