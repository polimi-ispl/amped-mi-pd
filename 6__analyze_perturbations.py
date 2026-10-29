"""
Robustness of the transfer regimes to perturbed target audio (replaces the former notebooks).

For every backbone, each perturbed condition is compared with the clean one ('none') on the
cross-corpus (source, target) pairs. The transfer regime of a pair is defined by the per-backbone
*clean* medians of direction alignment and transfer gap (same definition as script 4); the
perturbed conditions are classified with those same clean thresholds.

Reads
    {perturb_path}/{model}/{ss_eer,direction_alignment,transfer_gap}_{tag}.csv   (run_perturbations.sh -> script 2)
    {results_path}/eer_matrices/dd_eer_{model}.csv                               (script 4; only sizes the markers of the diagnostic maps)

Writes, to {perturb_path}/
    perturbation_diagnostics.csv   one row per (backbone, perturbation, source, target) cross-corpus pair
    regime_summary.csv             regime counts and retention (share of pairs keeping their clean regime) per (backbone, perturbation)
    regime_transitions.csv         clean regime -> perturbed regime counts and fractions per (backbone, perturbation family)
    regime_retention.csv           regime retention (%) per (backbone, family, strength)
    figures/transition_matrices.pdf             regime transitions per perturbation family (all backbones pooled)
    figures/transition_matrices_backbone.pdf    the same, one row per backbone
    figures/retention_backbone_plot.pdf         regime retention vs perturbation strength, one panel per backbone
    figures/rq1_diagnostic_quadrant_pert_{tag}.pdf   clean -> perturbed diagnostic map, one per perturbation

The families and their three strengths (weak -> strong) are defined in src/perturbation_grid.py.
SS-EER and transfer gap are reported in %, as in script 4.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from src.args import MODEL_CHOICES, TRAIN_DATASET_CHOICES, DATASET_CHOICES
from src.perturbation_grid import sort_tags, perturbation_label, PERTURBATION_FAMILIES, STRENGTHS


GEOMETRY = ("ss_eer", "direction_alignment", "transfer_gap")
IN_PERCENT = ("ss_eer", "transfer_gap")  # stored as fractions by script 2

REGIMES = {
    # (high alignment, high gap) -> regime; same definition as 4__export_results.py
    (True, True): "clean_transfer",
    (False, True): "coincidental_transfer",
    (True, False): "intrinsic_overlap",
    (False, False): "axis_mismatch",
}
REGIME_ORDER = ["clean_transfer", "coincidental_transfer", "intrinsic_overlap", "axis_mismatch"]
REGIME_COLORS = {
    "axis_mismatch": "tab:red",
    "clean_transfer": "tab:green",
    "coincidental_transfer": "tab:gray",
    "intrinsic_overlap": "tab:orange",
}
REGIME_ABBREV = {"clean_transfer": "CT", "coincidental_transfer": "CoT", "intrinsic_overlap": "IO", "axis_mismatch": "AM"}
FAMILY_COLORS = {
    "MP3 compression": "#56B4E9",
    "AAC compression": "#E69F00",
    "Opus compression": "#009E73",
    "Additive white noise": "#0072B2",
    "Additive pink noise": "#CC79A7",
    "Additive brown noise": "#7A5C3E",
    "Bandpass filtering": "#D55E00",
}
# Legend order and names of the retention plot
FAMILY_SHORT = {
    "AAC compression": "AAC", "MP3 compression": "MP3", "Opus compression": "Opus",
    "Additive white noise": "White noise", "Additive pink noise": "Pink noise",
    "Additive brown noise": "Brown noise", "Bandpass filtering": "Bandpass filtering",
}
DATASET_SHORT = {
    "asvspoof19": "ASV19", "asvspoof5": "ASV5", "spoofceleb": "SC", "diffssd": "DSSD",
    "for": "FOR", "in_the_wild": "ITW", "mlaad": "MLAAD",
}


# ---------------------------------- Loading ---------------------------------- #

def read_matrix(perturb_path, model, metric, tag, sources, targets):
    """(source x target) matrix written by script 2, in % for SS-EER and transfer gap."""
    df = pd.read_csv(Path(perturb_path) / model / f"{metric}_{tag}.csv", index_col=0).loc[sources, targets]
    return df * 100 if metric in IN_PERCENT else df


def load_pairs(perturb_path, model, tag, sources, targets):
    """Cross-corpus pairs of one backbone under one condition: source, target, ss_eer, direction_alignment, transfer_gap."""
    columns = [read_matrix(perturb_path, model, metric, tag, sources, targets)
               .rename_axis(index="source", columns="target").stack().rename(metric)
               for metric in GEOMETRY]
    df = pd.concat(columns, axis=1).reset_index()
    return df[df["source"] != df["target"]].reset_index(drop=True)


def available_tags(perturb_path, models):
    """Perturbations with all three matrices for every backbone, in plotting order ('none' excluded)."""
    per_model = []
    for model in models:
        tags = set()
        for f in (Path(perturb_path) / model).glob(f"{GEOMETRY[0]}_*.csv"):
            tag = f.stem[len(GEOMETRY[0]) + 1:]
            if all((f.parent / f"{metric}_{tag}.csv").exists() for metric in GEOMETRY):
                tags.add(tag)
        per_model.append(tags)

    common = set.intersection(*per_model)
    if "none" not in common:
        raise SystemExit(f"No clean ('none') matrices for every backbone in {perturb_path}. "
                         f"Run: ./run_perturbations.sh --perturbations none")

    for model, tags in zip(models, per_model):
        missing = sorted(set.union(*per_model) - tags)
        if missing:
            print(f"[WARN] {model}: missing {len(missing)} perturbation(s), left out for all backbones: {missing}")

    return sort_tags(common - {"none"})


def check_baseline(perturb_path, results_path, models, sources, targets, tol=0.05):
    """The clean matrices of the perturbation runs must equal the paper's SS-EER matrices (results/eer_matrices)."""
    worst = {}
    for model in models:
        reference = Path(results_path) / "eer_matrices" / f"ss_eer_{model}.csv"
        if not reference.exists():
            return
        ours = read_matrix(perturb_path, model, "ss_eer", "none", sources, targets)
        theirs = pd.read_csv(reference, index_col=0).loc[sources, targets]
        worst[model] = float((ours - theirs).abs().max().max())

    off = {m: round(d, 2) for m, d in worst.items() if d > tol}
    if off:
        print(f"\n[WARN] The clean matrices in {perturb_path} differ from the paper's results/eer_matrices "
              f"(max |SS-EER difference|, in pp: {off}).\n"
              f"       They were produced by a different version of the pipeline; recompute with "
              f"./run_perturbations.sh --overwrite\n")


# ---------------------------------- Diagnostics ---------------------------------- #

def classify(alignment, gap, alignment_median, gap_median):
    return [np.nan if np.isnan(a) or np.isnan(g) else REGIMES[(a >= alignment_median, g >= gap_median)]
            for a, g in zip(alignment, gap)]


def build_diagnostics(perturb_path, results_path, models, tags, sources, targets):
    """One row per (backbone, perturbation, source, target), clean condition ('none') included."""
    frames = []
    for model in models:
        clean = load_pairs(perturb_path, model, "none", sources, targets)
        alignment_median, gap_median = clean["direction_alignment"].median(), clean["transfer_gap"].median()

        dd_path = Path(results_path) / "eer_matrices" / f"dd_eer_{model}.csv"
        dd = pd.read_csv(dd_path, index_col=0).loc[sources, targets] if dd_path.exists() else None

        for tag in ["none"] + tags:
            df = clean.copy() if tag == "none" else load_pairs(perturb_path, model, tag, sources, targets)
            df = df.merge(clean.rename(columns={m: f"{m}_clean" for m in GEOMETRY}), on=["source", "target"])

            df["dd_eer"] = [dd.loc[s, t] if dd is not None else np.nan for s, t in zip(df["source"], df["target"])]
            df["ss_eer_delta"] = df["ss_eer"] - df["ss_eer_clean"]
            df["alignment_delta"] = df["direction_alignment"] - df["direction_alignment_clean"]
            df["gap_delta"] = df["transfer_gap"] - df["transfer_gap_clean"]
            df["regime_clean"] = classify(df["direction_alignment_clean"], df["transfer_gap_clean"],
                                          alignment_median, gap_median)
            df["regime"] = classify(df["direction_alignment"], df["transfer_gap"], alignment_median, gap_median)
            df["alignment_median"], df["gap_median"] = alignment_median, gap_median

            df.insert(0, "perturbation", tag)
            df.insert(0, "backbone", model)
            frames.append(df.drop(columns=[f"{m}_clean" for m in GEOMETRY]))
    return pd.concat(frames, ignore_index=True)


def regime_summary(diag, models, tags):
    """Regime counts per (backbone, perturbation), and the share of pairs that keep their clean regime."""
    index = pd.MultiIndex.from_product([models, ["none"] + tags], names=["backbone", "perturbation"])
    counts = (diag.groupby(["backbone", "perturbation", "regime"]).size().unstack(fill_value=0)
              .reindex(columns=list(REGIME_COLORS), fill_value=0).reindex(index, fill_value=0))
    retention = (diag.assign(kept=diag["regime"] == diag["regime_clean"])
                 .groupby(["backbone", "perturbation"])["kept"].mean().reindex(index))
    return counts.assign(regime_retention=retention).reset_index()


def family_transitions(diag, models):
    """Clean regime -> regime under perturbation, per backbone and perturbation family (strengths summed).
    'fraction' is row-normalised: the share of the pairs of a clean regime that end up in each regime."""
    index = pd.MultiIndex.from_product([models, REGIME_ORDER, REGIME_ORDER], names=["backbone", "regime_clean", "regime"])
    frames = []
    for family, family_tags in PERTURBATION_FAMILIES.items():
        sub = diag[diag["perturbation"].isin(family_tags)]
        if sub.empty:
            continue
        counts = sub.groupby(["backbone", "regime_clean", "regime"]).size().reindex(index, fill_value=0).rename("count")
        totals = counts.groupby(level=["backbone", "regime_clean"]).transform("sum")
        frame = pd.concat([counts, (counts / totals.where(totals > 0)).rename("fraction")], axis=1).reset_index()
        frames.append(frame.assign(family=family)[["backbone", "family", "regime_clean", "regime", "count", "fraction"]])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["backbone", "family", "regime_clean", "regime", "count", "fraction"])


def transition_counts(transitions, family, backbone=None):
    """4 x 4 matrix of counts (rows: clean regime, columns: regime under perturbation) of one family,
    for one backbone or (backbone=None) summed over all of them."""
    t = transitions[transitions["family"] == family]
    if backbone is not None:
        t = t[t["backbone"] == backbone]
    return (t.pivot_table(index="regime_clean", columns="regime", values="count", aggfunc="sum")
            .reindex(index=REGIME_ORDER, columns=REGIME_ORDER, fill_value=0))


def retention_by_family(regimes, models):
    """Regime retention (%) of each backbone at the three strengths (weak -> strong) of each family."""
    retention = regimes.set_index(["backbone", "perturbation"])["regime_retention"]
    rows = []
    for model in models:
        for family, family_tags in PERTURBATION_FAMILIES.items():
            for level, tag in enumerate(family_tags, start=1):
                if (model, tag) in retention.index:
                    rows.append({"backbone": model, "family": family, "perturbation": tag, "level": level,
                                 "strength": STRENGTHS[level - 1], "retention": 100 * retention[(model, tag)]})
    return pd.DataFrame(rows, columns=["backbone", "family", "perturbation", "level", "strength", "retention"])


# ---------------------------------- Figures ---------------------------------- #

def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def white_cmap(color):
    return LinearSegmentedColormap.from_list("custom", ["white", color])


def plot_matrix(ax, counts, title, cmap):
    """One transition matrix as row percentages (rows: clean regime, columns: regime under perturbation)."""
    pct = counts.div(counts.sum(axis=1), axis=0).fillna(0) * 100
    pct.index = [REGIME_ABBREV[r] for r in pct.index]
    pct.columns = [REGIME_ABBREV[r] for r in pct.columns]

    sns.heatmap(pct, annot=True, fmt=".1f", cmap=cmap, vmin=0, vmax=100, linewidths=0.5, square=True,
                cbar=False, ax=ax, annot_kws={"size": 18})
    ax.set_title(title, size=16)
    ax.tick_params(axis="both", labelrotation=0, labelsize=16)
    ax.set_xlabel("Perturbed regime", size=16)
    ax.set_ylabel("Clean regime", size=16)


def plot_aggregated_transition_matrix(transitions, path):
    """One transition matrix per perturbation family, all backbones pooled."""
    families = list(dict.fromkeys(transitions["family"]))
    fig, axes = plt.subplots(1, len(families), figsize=(4.5 * len(families), 4.5), squeeze=False)
    for ax, family in zip(axes[0], families):
        plot_matrix(ax, transition_counts(transitions, family), family, white_cmap(FAMILY_COLORS[family]))
    fig.suptitle("Aggregated perturbation regime transitions (%)", fontsize=22, y=1.02)
    fig.tight_layout()
    save(fig, path)


def plot_aggregated_transition_matrix_backbone(transitions, models, path):
    """One transition matrix per perturbation family (columns) and backbone (rows)."""
    families = list(dict.fromkeys(transitions["family"]))
    fig, axes = plt.subplots(len(models), len(families), figsize=(4.5 * len(families), 4.5 * len(models)), squeeze=False)
    for row, model in enumerate(models):
        for col, family in enumerate(families):
            ax = axes[row, col]
            plot_matrix(ax, transition_counts(transitions, family, model), family, white_cmap(FAMILY_COLORS[family]))
            if col == 0:  # backbone name on the first column only
                ax.annotate(model, xy=(-0.35, 0.5), xycoords="axes fraction", rotation=90, ha="center", va="center",
                            fontsize=12, fontweight="bold")
    fig.suptitle("Aggregated perturbation regime transitions (%)", fontsize=20, y=1.01)
    fig.tight_layout()
    save(fig, path)


def plot_regime_retention_by_backbone(retention, models, path):
    """Share of the cross-corpus pairs keeping their clean regime vs perturbation strength, one panel per backbone."""
    x_labels = ["Clean", "Low", "Mid", "High"]
    fig, axes = plt.subplots(1, len(models), figsize=(25 / 6 * len(models), 5), sharex=True, sharey=True, squeeze=False)

    for ax, model in zip(axes[0], models):
        for family, name in FAMILY_SHORT.items():
            group = (retention[(retention["backbone"] == model) & (retention["family"] == family)]
                     .set_index("strength").reindex(list(STRENGTHS)))
            ax.plot(x_labels, [100, *group["retention"]], marker="o", linewidth=1.8, label=name,
                    color=FAMILY_COLORS[family])
        ax.set_title(model)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        sns.despine(ax=ax)

    fig.supxlabel("Perturbation strength", y=0.11)
    fig.supylabel("Regime retention (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, -0.015))
    fig.tight_layout(rect=[0.01, 0.075, 1, 1])
    save(fig, path)


def plot_diagnostic_map(diag, tag, models, limits, path):
    """Clean -> perturbed displacement of every pair in the (direction alignment, transfer gap) plane."""
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 6), sharex=True, sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models):
        d = diag[diag["backbone"] == model]
        old = d[d["perturbation"] == "none"].set_index(["source", "target"])
        new = d[d["perturbation"] == tag].set_index(["source", "target"]).loc[old.index]

        for pair, o in old.iterrows():
            n = new.loc[pair]
            ax.annotate("", xy=(n["direction_alignment"], n["transfer_gap"]),
                        xytext=(o["direction_alignment"], o["transfer_gap"]),
                        arrowprops=dict(arrowstyle="->", color=REGIME_COLORS[o["regime"]], alpha=0.45,
                                        linewidth=0.9, shrinkA=4, shrinkB=4), zorder=1)
            ax.annotate(f"{DATASET_SHORT[pair[0]]} → {DATASET_SHORT[pair[1]]}",
                        xy=(o["direction_alignment"], o["transfer_gap"]), xytext=(4, 4),
                        textcoords="offset points", fontsize=7, alpha=0.8, zorder=3)

        for regime, g in old.groupby("regime"):
            ax.scatter(g["direction_alignment"], g["transfer_gap"], s=20 + g["dd_eer"].fillna(0) * 4, alpha=0.75,
                       color=REGIME_COLORS[regime], edgecolor="none", label=regime.replace("_", " ").title(), zorder=2)
        for regime, g in new.groupby("regime"):
            ax.scatter(g["direction_alignment"], g["transfer_gap"], s=20 + g["dd_eer"].fillna(0) * 4, alpha=0.75,
                       color=REGIME_COLORS[regime], edgecolor="none", zorder=2)

        ax.axvline(old["alignment_median"].iloc[0], color="black", linewidth=0.8, linestyle="--", alpha=0.5)
        ax.axhline(old["gap_median"].iloc[0], color="black", linewidth=0.8, linestyle="--", alpha=0.5)
        ax.set_title(model)
        ax.set_xlabel("Direction alignment")
        ax.grid(alpha=0.25)

    axes[0, 0].set_ylabel("Transfer gap (%)")
    axes[0, -1].legend(title="Regime (clean)", loc="best", fontsize=8)
    plt.setp(axes[0, 0], xlim=limits[0], ylim=limits[1])
    fig.suptitle(f"{perturbation_label(tag).replace(chr(10), ' ')}: clean → perturbed, "
                 f"dashed lines = clean median, marker size = DD-EER")
    fig.tight_layout()
    save(fig, path)


# ---------------------------------- Main ---------------------------------- #

def main(args):
    out_dir = Path(args.perturb_path)
    models, sources, targets = args.models, args.train_datasets, args.test_datasets

    tags = available_tags(out_dir, models)
    print(f"{len(models)} backbones x {len(tags)} perturbations (+ clean)")
    check_baseline(out_dir, args.results_path, models, sources, targets)

    diag = build_diagnostics(out_dir, args.results_path, models, tags, sources, targets)
    regimes = regime_summary(diag, models, tags)
    transitions = family_transitions(diag, models)
    retention = retention_by_family(regimes, models)

    diag.round({"ss_eer": 2, "dd_eer": 2, "transfer_gap": 2, "direction_alignment": 4, "ss_eer_delta": 2,
                "alignment_delta": 4, "gap_delta": 2, "alignment_median": 4, "gap_median": 2}).to_csv(
        out_dir / "perturbation_diagnostics.csv", index=False)
    regimes.round({"regime_retention": 4}).to_csv(out_dir / "regime_summary.csv", index=False)
    transitions.round({"fraction": 4}).to_csv(out_dir / "regime_transitions.csv", index=False)
    retention.round({"retention": 2}).to_csv(out_dir / "regime_retention.csv", index=False)

    print("\nClean regimes per backbone:")
    print(regimes[regimes["perturbation"] == "none"].drop(columns=["perturbation", "regime_retention"])
          .to_string(index=False))
    if not retention.empty:
        print("\nRegime retention (%) at the strongest setting of each family:")
        strongest = (retention[retention["strength"] == STRENGTHS[-1]]
                     .pivot(index="backbone", columns="family", values="retention")
                     .reindex(index=models, columns=[f for f in FAMILY_SHORT if f in set(retention["family"])])
                     .rename(columns=FAMILY_SHORT))
        print(strongest.to_string(float_format=lambda x: f"{x:.1f}"))
    print(f"\nTables saved to {out_dir}/")

    figures = out_dir / "figures"
    if transitions.empty:
        print("[WARN] None of the perturbation families of src/perturbation_grid.py is available: "
              "skipping transition matrices and retention plot")
    else:
        plot_aggregated_transition_matrix(transitions, figures / "transition_matrices.pdf")
        plot_aggregated_transition_matrix_backbone(transitions, models, figures / "transition_matrices_backbone.pdf")
        plot_regime_retention_by_backbone(retention, models, figures / "retention_backbone_plot.pdf")

    if not args.no_diagnostic_maps:
        # Common axes, so that the maps of different perturbations are comparable
        pad = lambda lo, hi: (lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
        limits = (pad(diag["direction_alignment"].min(), diag["direction_alignment"].max()),
                  pad(diag["transfer_gap"].min(), diag["transfer_gap"].max()))
        for tag in tags:
            plot_diagnostic_map(diag, tag, models, limits, figures / f"rq1_diagnostic_quadrant_pert_{tag}.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Robustness of the transfer regimes under perturbed target audio")
    parser.add_argument("--perturb_path", type=str, default="./results/perturbations",
                        help="Outputs of script 2 for every perturbation; the analysis is written here too")
    parser.add_argument("--results_path", type=str, default="./results", help="Exported paper results (script 4)")
    parser.add_argument("--models", type=str, nargs="+", default=MODEL_CHOICES)
    parser.add_argument("--train_datasets", type=str, nargs="+", default=TRAIN_DATASET_CHOICES)
    parser.add_argument("--test_datasets", type=str, nargs="+", default=DATASET_CHOICES)
    parser.add_argument("--no_diagnostic_maps", action="store_true",
                        help="Skip the clean -> perturbed diagnostic map of every perturbation (one PDF each)")
    main(parser.parse_args())
