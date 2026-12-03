"""Export slide-ready four-noise figures and decision-inclusive measurements from saved records."""
import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from evaluations.presentation_records import DEFAULT_EPOCHS, DENSE, KEYS, METHODS, extract
from evaluations.report_four_noise import DATASETS, NOISES

TITLES = {"confidence":"Confidence", "nearest_neighbor":"Nearest neighbor", "e2cm":"E²CM",
          "patience":"Patience", "hybrid":"Hybrid"}
RULES = {"confidence":"First head meeting the softmax confidence cutoff",
         "nearest_neighbor":"First head exceeding the neighbor agreement cutoff",
         "e2cm":"First class-mean score above the cutoff",
         "patience":"First streak of matching intermediate predictions",
         "hybrid":"First-head confidence, then two consecutive matching predictions"}
# Muted colors plus distinct markers and dash patterns for coincident series.
COLORS = ("#332288","#117733","#882255","#0077aa","#aa6611","#aa4499","#447799","#669900")
MARKERS = ("o","s","^","D","v","P","X","h")
DASHES = ("-", (0,(6,2)), (0,(2,1.2)), (0,(7,1.5,1.4,1.5)),
          "-", (0,(4,1.5)), (0,(2.3,1.3)), (0,(8,2)))
INK, MUTED, ORACLE = "#183540", "#455a65", "#37474f"


def saturation(data):
    fields = ["dataset","model_architecture","epoch","checkpoint_sha256","strategy","threshold","patience","k",
              "split","noise_type","severity","sample_count","early_exit_count","full_depth_count",
              "early_exit_rate_pct","full_depth_rate_pct","compute_saved_pct","accuracy_pct","accuracy_delta_pp",
              "wrong_early_exit_count","fallback_with_correct_intermediate_count",
              "fallback_without_correct_intermediate_count","oracle_source","source_file"]
    sat = data[fields].copy()
    sat["zero_early_exits"] = sat.early_exit_count.eq(0)
    sat["routing_status"] = np.select([sat.zero_early_exits, sat.early_exit_rate_pct <= 1],
                                       ["complete saturation","near saturation"], default="above 1% early exits")
    # Savings and routing frequency answer different questions. Keep both flags.
    sat["net_compute_benefit"] = sat.compute_saved_pct > 0
    sat["saves_at_least_5pct"] = sat.compute_saved_pct >= 5
    return sat


def styles(i):
    return dict(color=COLORS[i], marker=MARKERS[i], linestyle=DASHES[i], lw=1.8, ms=5.3,
                markeredgewidth=.65)


def figure(ds, method, rows, grid, epoch, folder):
    param = "patience" if method == "patience" else "threshold"
    settings = sorted(grid[param].dropna().unique())
    checksum = grid.checkpoint_sha256.iloc[0][:10]
    missing = grid.four_noise_conditions.lt(len(KEYS)).any()
    fig = plt.figure(figsize=(16,9))
    groups = fig.add_gridspec(2,2, left=.066, right=.982, top=.777, bottom=.211, wspace=.15,hspace=.79)
    fig.text(.04,.936,f"{DATASETS[ds]}   /   {TITLES[method]}", fontsize=32, weight="bold", color=INK)
    desc = RULES[method]
    if method == "nearest_neighbor":
        desc += f"   ·   k = {int(grid.k.dropna().iloc[0])}"
    fig.text(.042,.886,desc,fontsize=16,color=MUTED)
    fig.text(.978,.944,"CIFAR ResNet-56   ·   82 linear exits + final",ha="right",fontsize=15,color=INK)
    fig.text(.978,.897,f"Head epoch {epoch}   ·   {checksum}" + ("   ·   INCOMPLETE" if missing else ""),
             ha="right",fontsize=13,color=MUTED)
    # Share one scale across the four noises; the full NN search can exceed the entire backbone.
    low = min(0.0, rows.compute_saved_pct.min(), rows.oracle_compute_saved_pct.min())
    if low >= 0:
        low = -3
    elif low > -8:
        low = math.floor(low) - 2
    else:
        low = math.floor(low/25)*25 - 4
    oracle_label = "Class-mean oracle" if method == "e2cm" else "Trained-head oracle"
    oracle_style = dict(color=ORACLE, linestyle=(0,(1,1.6)), lw=1.9, marker="*", ms=6)
    base_style = dict(color="#141a1d", linestyle=(0,(6,3)), lw=1.65)
    levels = range(6)
    for idx,(noise,title) in enumerate(NOISES.items()):
        group = groups[idx//2,idx%2].subgridspec(1,2,wspace=.29)
        ax_a=fig.add_subplot(group[0,0])
        ax_s=fig.add_subplot(group[0,1])
        bounds=ax_a.get_position()
        fig.text(bounds.x0,bounds.y1+.067,title,fontsize=18,weight="bold",color=INK)
        panel=rows[rows.noise_type.isin(["clean",noise])]
        for i,setting in enumerate(settings):
            selected=panel[panel[param]==setting].set_index("severity").reindex(levels)
            style=styles(i)
            # Offset marker *locations along existing data* to expose overlapping lines.
            marked=[i%6,(i+3)%6]
            for ax,col in [(ax_a,"accuracy_pct"),(ax_s,"compute_saved_pct")]:
                ax.plot(levels,selected[col],markevery=marked,**style)
        refcols=["full_depth_accuracy_pct","oracle_accuracy_pct","oracle_compute_saved_pct"]
        if not panel.empty and (panel.groupby("severity")[refcols].nunique()>1).any().any():
            raise ValueError(f"Reference varies across settings in {ds}/{method}/{noise}")
        ref=panel.groupby("severity")[refcols].first().reindex(levels)
        ax_a.plot(levels,ref.full_depth_accuracy_pct,**base_style)
        ax_s.axhline(0,**base_style)
        ax_a.plot(levels,ref.oracle_accuracy_pct,**oracle_style)
        ax_s.plot(levels,ref.oracle_compute_saved_pct,**oracle_style)
        for ax,label,lim in [(ax_a,"Classification accuracy (%)",(-3,103)),
                             (ax_s,"Estimated compute saved (%)",(low,103))]:
            ax.set_title(label,loc="left",fontsize=12.7,color=MUTED,pad=6)
            ax.set(xlim=(-.12,5.12),ylim=lim,xticks=list(levels),xticklabels=["Clean","1","2","3","4","5"])
            if lim[0]>=-10:
                ax.set_yticks([0,25,50,75,100])
            else:
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,2,2.5,5,10]))
            ax.spines[["top","right"]].set_visible(False)
            for side in ["left","bottom"]:ax.spines[side].set_color("#99a9ae")
            ax.tick_params(axis="both",labelsize=12,length=3,color="#8c9da2")
            ax.set_axisbelow(True)
            ax.grid(axis="y",color="#d9e1e3",lw=.75)
    labels = [f"P{int(v)}" if param == "patience" else
              (f"{v:.2f}" if round(v, 2) == v else f"{v:g}") for v in settings]
    handles = [Line2D([], [], label=label, **styles(i)) for i, label in enumerate(labels)]
    handles += [Line2D([],[],label="Full depth / zero savings",**base_style),
                Line2D([],[],label=oracle_label,**oracle_style)]
    fig.text(.5,.142,"CIFAR-C severity   ·   Clean = 0 (official test set)",ha="center",color=MUTED,fontsize=13)
    fig.legend(handles=handles,loc="center",bbox_to_anchor=(.5,.089),ncol=len(handles),
               frameon=False,fontsize=12,columnspacing=1.05,handlelength=1.85,handletextpad=.38)
    minimum=rows.compute_saved_pct.min()
    fig.text(.04,.026,"10,000 images per condition   ·   Estimated operations include routing overhead",
             fontsize=12,color=MUTED)
    fig.text(.978,.026,f"Lowest measured policy savings: {minimum:+.2f}%",ha="right",fontsize=12,color=INK)
    file=folder/f"{ds}_{method}"
    fig.savefig(file.with_suffix(".png"),dpi=160,facecolor="white")
    fig.savefig(file.with_suffix(".pdf"),facecolor="white",metadata={"Title":f"{DATASETS[ds]} | {TITLES[method]} | epoch {epoch}"})
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epoch",type=int,choices=DEFAULT_EPOCHS,default=100)
    parser.add_argument("--out",type=Path,help="Default: results/presentation, or its epoch-specific supplement.")
    parser.add_argument("--metrics-dir",type=Path,action="append",default=[],
                        help="Select a specific version when multiple compatible records exist; repeat per run/epoch.")
    parser.add_argument("--verify-images",action="store_true",help="Rehash official local test images and labels.")
    args=parser.parse_args()
    out=args.out or Path("results/presentation")
    if args.out is None and args.epoch!=100:
        out=out/"supplements"/f"epoch_{args.epoch:03d}"
    data,inventory=extract(args.epoch,args.metrics_dir,args.verify_images)
    out.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage=Path(tmp)
        figures=stage/"figures";figures.mkdir()
        tables=stage/"data";tables.mkdir()
        inventory.to_csv(tables/"completeness_report.csv",index=False)
        if not data.empty:
            data=data.sort_values(["dataset","strategy","threshold","patience","noise_type","severity"],na_position="last")
            data.to_csv(tables/"four_noise_results.csv",index=False)
            saturation(data).to_csv(tables/"threshold_saturation.csv",index=False)
        else:
            raise ValueError(f"No verified primary measurements for epoch {args.epoch}.")
        for ds in DATASETS:
            for method in METHODS:
                grid=inventory[(inventory.dataset==ds)&(inventory.model_architecture==DENSE)
                               &(inventory.epoch==args.epoch)&(inventory.strategy==method)]
                selected=data[(data.dataset==ds)&(data.strategy==method)]
                if not selected.empty:
                    figure(ds,method,selected,grid,args.epoch,figures)
                if grid.four_noise_conditions.lt(len(KEYS)).any():
                    print(f"Incomplete {ds}/{method}. See missing_conditions in completeness_report.csv.")
        for file in sorted(stage.glob("*/*")):
            target=out/file.relative_to(stage)
            target.parent.mkdir(parents=True,exist_ok=True)
            file.replace(target)
    print(f"Wrote {len(data)} policy-condition rows and paired PNG/PDF figures to {out}.")


if __name__=="__main__":
    main()
