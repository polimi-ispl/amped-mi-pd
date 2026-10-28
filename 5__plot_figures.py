"""
Reproduces Fig. 1 (SS-EER vs. DD-EER) and Fig. 2 (direction alignment vs. transfer gap)
from results/pairwise_diagnostics.csv (script 4). Saved as PDF and PNG in results/figures/.
"""

import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from src.args import MODEL_CHOICES


plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.6,
    "grid.linewidth": 0.4,
})

REGIME_COLORS = {
    "axis_mismatch": "tab:red",
    "clean_transfer": "tab:green",
    "coincidental_transfer": "tab:gray",
    "intrinsic_overlap": "tab:orange",
}


def save(fig, out_dir, name):
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"Saved {out_dir / name}.{{pdf,png}}")


def plot_fig1(diagnostics, out_dir):
    with plt.rc_context({"axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7}):
        fig, ax = plt.subplots(figsize=(3.3, 2.8))
        lims = (0, 65)
        ax.plot(lims, lims, color="black", linewidth=0.7, linestyle="--", alpha=0.5, zorder=1)

        for backbone, g in diagnostics.groupby("backbone"):
            ax.scatter(g["ss_eer"], g["dd_eer"], s=22, alpha=0.8, edgecolor="white", linewidth=0.3,
                       label=backbone, zorder=2)

        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xlabel("SS-EER (%)")
        ax.set_ylabel("DD-EER (%)")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False,
                  handletextpad=0.3, columnspacing=1.0)
        fig.tight_layout()
        save(fig, out_dir, "fig1_ss_vs_dd_eer")


def plot_fig2(diagnostics, summary, models, out_dir):
    with plt.rc_context({"axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "legend.fontsize": 6.5, "axes.linewidth": 0.5,
                         "grid.linewidth": 0.35}):
        fig, axes = plt.subplots(1, len(models), figsize=(8.5, 2), sharex=True, sharey=True, squeeze=False)
        axes = axes.ravel()

        handles = {}
        for ax, backbone in zip(axes, models):
            sub = diagnostics[diagnostics["backbone"] == backbone]
            medians = summary.set_index("backbone").loc[backbone]

            for regime, g in sub.groupby("regime"):
                handles[regime] = ax.scatter(g["direction_alignment"], g["transfer_gap"], s=32, alpha=0.85,
                                             color=REGIME_COLORS[regime], edgecolor="white", linewidth=0.3)

            ax.axvline(medians["alignment_median"], color="black", linewidth=0.5, linestyle="--", alpha=0.5)
            ax.axhline(medians["gap_median"], color="black", linewidth=0.5, linestyle="--", alpha=0.5)
            ax.set_title(backbone, pad=3)
            ax.grid(alpha=0.15)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.tick_params(pad=1)

        axes[0].set_ylabel("Transfer gap")
        fig.subplots_adjust(left=0.045, right=0.995, top=0.90, bottom=0.34, wspace=0.15)
        fig.text(0.52, 0.19, "Direction of alignment", ha="center", fontsize=8.5)

        order = [r for r in REGIME_COLORS if r in handles]
        fig.legend([handles[r] for r in order], [r.replace("_", " ").title() for r in order],
                   loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, columnspacing=1.5)
        save(fig, out_dir, "fig2_transfer_regimes")


def main(args):
    results = Path(args.results_path)
    out_dir = results / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    diagnostics = pd.read_csv(results / "pairwise_diagnostics.csv")
    summary = pd.read_csv(results / "backbone_summary.csv")

    plot_fig1(diagnostics, out_dir)
    plot_fig2(diagnostics, summary, args.models, out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reproduce paper figures from results/")
    parser.add_argument("--results_path", type=str, default="./results")
    parser.add_argument("--models", type=str, nargs="+", default=MODEL_CHOICES)
    main(parser.parse_args())
