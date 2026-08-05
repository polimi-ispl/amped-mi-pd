"""
Correlates:
  - frozen NN-divergence(train_corpus, test_corpus)  [from 2__analyze_space.py,
    run with --group_col corpus --perturbation none, no checkpoint]
  - post-fine-tuning EER(train_corpus -> test_corpus) [from 3__eval_models.py's
    per-train-corpus result CSVs]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def load_divergence_matrix(save_path, model, metric="divergence", group_col="corpus", sample_n=10000, perturbation="none"):
    path = Path(save_path) / model / metric / f"{metric}_{group_col}_{sample_n}_{perturbation}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing frozen {metric} matrix: {path}\n"
            f"Run: python 2__analyze_space.py --model {model} --group_col corpus "
            f"--perturbation none --test_datasets <your corpora>"
        )
    return pd.read_csv(path, index_col=0)


def load_eer_matrix(save_path, model, train_corpora):
    """Assembles a (train_corpus x test_corpus) EER matrix from the
    per-train-corpus CSVs saved by 3__eval_models.py."""
    rows = {}
    for train_corpus in train_corpora:
        path = Path(save_path) / "eval" / f"eval_{model}_train-{train_corpus}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing eval results: {path}\n"
                f"Run: python 3__eval_models.py --model {model} --train_corpus {train_corpus} "
                f"--checkpoint_path <path to the {train_corpus}-finetuned {model} checkpoint>"
            )
        df = pd.read_csv(path)
        rows[train_corpus] = df.set_index("dataset")["eer"]
    eer_df = pd.DataFrame(rows).T  # index=train_corpus, columns=test_corpus
    return eer_df.loc[train_corpora, train_corpora]


def off_diagonal_pairs(matrix_df):
    """Returns {(row, col): value} for all off-diagonal entries."""
    pairs = {}
    for row in matrix_df.index:
        for col in matrix_df.columns:
            if row != col:
                pairs[(row, col)] = matrix_df.loc[row, col]
    return pairs


def permutation_test_corr(x, y, n_perm=10000, seed=42):
    """
    Permutation test for Spearman correlation: shuffles the pairing between
    x and y, recomputes rho each time, and reports where the observed rho
    falls in that null distribution. Two-sided p-value.
    """
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    observed_rho, _ = spearmanr(x, y)

    null_rhos = np.empty(n_perm)
    for i in range(n_perm):
        null_rhos[i], _ = spearmanr(x, rng.permutation(y))

    p_value = float(np.mean(np.abs(null_rhos) >= np.abs(observed_rho)))
    return float(observed_rho), p_value


def main(args):
    train_corpora = args.corpora
    all_results = []

    metrics = args.metrics if hasattr(args, 'metrics') else ["divergence", "kmd", "mmd"]

    print(f"\n{'Metric':12s} | {'Backbone':10s} | {'N pairs':>7s} | {'Spearman rho':>12s} | {'perm. p-value':>13s}")
    print("-" * 70)

    for metric in metrics:
        for model in args.models:
            div_df = load_divergence_matrix(args.save_path, model, metric=metric)  # passa metric
            eer_df = load_eer_matrix(args.save_path, model, train_corpora)

            div_pairs = off_diagonal_pairs(div_df.loc[train_corpora, train_corpora])
            eer_pairs = off_diagonal_pairs(eer_df)

            keys = sorted(set(div_pairs) & set(eer_pairs))
            if len(keys) < len(div_pairs):
                missing = set(div_pairs) - set(eer_pairs)
                print(f"[{model}] WARNING: {len(missing)} pair(s) missing from eval results, skipping: {missing}")

            x = [div_pairs[k] for k in keys]
            y = [eer_pairs[k] for k in keys]

            rho, p_value = permutation_test_corr(x, y, n_perm=args.n_perm, seed=args.seed)

            print(f"{metric:12s} | {model:10s} | {len(keys):7d} | {rho:12.3f} | {p_value:13.4f}")

            for (train, test), div_val, eer_val in zip(keys, x, y):
                all_results.append({
                    "model": model, "train_corpus": train, "test_corpus": test,
                    "frozen_divergence": div_val, "eer": eer_val,
                })

    out_df = pd.DataFrame(all_results)
    out_path = Path(args.save_path) / "rq1_geometry_vs_generalization.csv"
    out_df.to_csv(out_path, index=False)
    print(f"\nSaved paired (divergence, EER) data -> {out_path}\n")

    return out_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Frozen geometry vs. cross-corpus generalization")
    parser.add_argument("--save_path", type=str, default="./outputs")
    parser.add_argument("--models", type=str, nargs="+", default=["w2v-base", "w2v-large", "xlsr"])
    parser.add_argument("--corpora", type=str, nargs="+", default=["asvspoof19", "asvspoof5", "spoofceleb"])
    parser.add_argument("--n_perm", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
