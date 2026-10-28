"""
Combines the data-driven (script 3) and statistical (script 2) probes into the results
reported in the paper, and exports them to results/:

    eer_matrices/dd_eer_{model}.csv, eer_matrices/ss_eer_{model}.csv
        Full source x target EER matrices (%), in-domain pairs on the diagonal.
    pairwise_diagnostics.csv
        One row per cross-corpus (backbone, source, target) pair: DD-EER, SS-EER,
        direction alignment, transfer gap and the resulting transfer regime.
    backbone_summary.csv
        Per backbone: Spearman correlation between SS-EER and DD-EER (Table 3) and the
        median thresholds defining the regimes (Fig. 2).

With --markdown, also prints the tables shown in the README.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.args import MODEL_CHOICES, TRAIN_DATASET_CHOICES, DATASET_CHOICES


REGIMES = {
    # (high alignment, high gap) -> regime
    (True, True): "clean_transfer",
    (False, True): "coincidental_transfer",
    (True, False): "intrinsic_overlap",
    (False, False): "axis_mismatch",
}

REGIME_MARKDOWN = {
    "clean_transfer": "🟢 CT",
    "coincidental_transfer": "⚪ CoT",
    "intrinsic_overlap": "🟠 IO",
    "axis_mismatch": "🔴 AM",
}

DATASET_NAMES = {
    "asvspoof19": "ASVspoof 2019", "asvspoof5": "ASVspoof 5", "spoofceleb": "SpoofCeleb",
    "diffssd": "DiffSSD", "for": "FakeOrReal", "in_the_wild": "In-the-Wild", "mlaad": "MLAAD",
}


def load_dd_eer(save_path, model, train_datasets, test_datasets):
    """DD-EER matrix (%), index = source, columns = target."""
    rows = {}
    for source in train_datasets:
        df = pd.read_csv(Path(save_path) / "eval" / f"dd_eer_{model}_train-{source}.csv")
        rows[source] = df.set_index("dataset")["eer"] * 100
    return pd.DataFrame(rows).T.loc[train_datasets, test_datasets]


def load_geometry(save_path, model, metric, tag, train_datasets, test_datasets):
    """Matrix written by script 2, index = source, columns = target."""
    df = pd.read_csv(Path(save_path) / model / f"{metric}_{tag}.csv", index_col=0)
    return df.loc[train_datasets, test_datasets]


def permutation_test_corr(x, y, n_perm=10000, seed=42):
    """Spearman rho with a two-sided permutation p-value (shuffles the pairing between x and y)."""
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    observed_rho, _ = spearmanr(x, y)

    null_rhos = np.empty(n_perm)
    for i in range(n_perm):
        null_rhos[i], _ = spearmanr(x, rng.permutation(y))

    p_value = float(np.mean(np.abs(null_rhos) >= np.abs(observed_rho)))
    return float(observed_rho), p_value


def to_long(matrix, name):
    return matrix.rename_axis(index="source", columns="target").stack().rename(name)


def markdown_matrix(matrix, fmt):
    cols = list(matrix.columns)
    lines = ["| Source \\ Target | " + " | ".join(DATASET_NAMES[c] for c in cols) + " |",
             "|---|" + "---|" * len(cols)]
    for source, row in matrix.iterrows():
        lines.append(f"| **{DATASET_NAMES[source]}** | " + " | ".join(fmt(source, c, row[c]) for c in cols) + " |")
    return "\n".join(lines)


def print_markdown(models, dd, ss, diagnostics, summary):
    print("\n<!-- Table 3 -->")
    print("| Backbone | N | Spearman ρ | p-value | Median alignment | Median gap |")
    print("|---|---|---|---|---|---|")
    for _, r in summary.iterrows():
        p = "< 0.001" if r.p_value < 1e-3 else f"{r.p_value:.3f}"
        print(f"| `{r.backbone}` | {r.n_pairs} | {r.spearman_rho:.3f} | {p} | "
              f"{r.alignment_median:.3f} | {r.gap_median:.2f} |")

    for model in models:
        d = diagnostics[diagnostics.backbone == model].set_index(["source", "target"])
        print(f"\n<!-- {model} -->")
        print(f"<details>\n<summary><b><code>{model}</code></b></summary>\n")
        print("**DD-EER / SS-EER (%)** — diagonal: in-domain\n")
        print(markdown_matrix(dd[model], lambda s, t, v: (
            f"{v:.2f} / {ss[model].loc[s, t]:.2f}" if s != t else f"*{v:.2f} / {ss[model].loc[s, t]:.2f}*")))
        print("\n**Transfer regime** — alignment, gap\n")
        print(markdown_matrix(dd[model], lambda s, t, v: "—" if s == t else (
            f"{REGIME_MARKDOWN[d.loc[(s, t), 'regime']]}<br><sub>{d.loc[(s, t), 'direction_alignment']:.2f}, "
            f"{d.loc[(s, t), 'transfer_gap']:.1f}</sub>")))
        print("\n</details>")


def main(args):
    out_dir = Path(args.results_path)
    (out_dir / "eer_matrices").mkdir(parents=True, exist_ok=True)

    dd, ss, rows, summary = {}, {}, [], []
    for model in args.models:
        dd[model] = load_dd_eer(args.save_path, model, args.train_datasets, args.test_datasets)
        ss[model] = load_geometry(args.save_path, model, "ss_eer", args.tag, args.train_datasets, args.test_datasets) * 100
        align = load_geometry(args.save_path, model, "direction_alignment", args.tag, args.train_datasets, args.test_datasets)
        gap = load_geometry(args.save_path, model, "transfer_gap", args.tag, args.train_datasets, args.test_datasets) * 100

        dd[model].round(2).to_csv(out_dir / "eer_matrices" / f"dd_eer_{model}.csv", index_label="source")
        ss[model].round(2).to_csv(out_dir / "eer_matrices" / f"ss_eer_{model}.csv", index_label="source")

        df = pd.concat([to_long(dd[model], "dd_eer"), to_long(ss[model], "ss_eer"),
                        to_long(align, "direction_alignment"), to_long(gap, "transfer_gap")], axis=1).reset_index()
        df = df[df.source != df.target]  # cross-corpus pairs only
        df.insert(0, "backbone", model)

        # Median split per backbone (Sec. 4, Transfer Regimes)
        align_med, gap_med = df["direction_alignment"].median(), df["transfer_gap"].median()
        df["regime"] = [REGIMES[(a >= align_med, g >= gap_med)]
                        for a, g in zip(df["direction_alignment"], df["transfer_gap"])]
        rows.append(df)

        rho, p_value = permutation_test_corr(df["ss_eer"], df["dd_eer"], n_perm=args.n_perm, seed=args.seed)
        summary.append({"backbone": model, "n_pairs": len(df), "spearman_rho": rho, "p_value": p_value,
                        "alignment_median": align_med, "gap_median": gap_med})

    diagnostics = pd.concat(rows, ignore_index=True)
    summary = pd.DataFrame(summary)

    diagnostics.round({"dd_eer": 2, "ss_eer": 2, "direction_alignment": 4, "transfer_gap": 2}).to_csv(
        out_dir / "pairwise_diagnostics.csv", index=False)
    summary.round(4).to_csv(out_dir / "backbone_summary.csv", index=False)

    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nResults saved to {out_dir}/")

    if args.markdown:
        print_markdown(args.models, dd, ss, diagnostics, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export paper results (EER matrices, pairwise diagnostics)")
    parser.add_argument("--save_path", type=str, default="./outputs", help="Raw outputs of scripts 2 and 3")
    parser.add_argument("--results_path", type=str, default="./results")
    parser.add_argument("--tag", type=str, default="none", help="Perturbation tag of the script-2 outputs")
    parser.add_argument("--models", type=str, nargs="+", default=MODEL_CHOICES)
    parser.add_argument("--train_datasets", type=str, nargs="+", default=TRAIN_DATASET_CHOICES)
    parser.add_argument("--test_datasets", type=str, nargs="+", default=DATASET_CHOICES)
    parser.add_argument("--n_perm", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--markdown", action="store_true", help="Print README tables")
    main(parser.parse_args())
