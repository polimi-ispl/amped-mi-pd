"""
Correlates:
  - frozen geometry metrics (train_domain, test_domain)
  - post-fine-tuning EER(train_domain -> test_domain)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.args import MODEL_CHOICES


DISTANCE_BASED_METRICS = {"divergence", "kmd", "mmd"}


def load_divergence_matrix(save_path, model, metric="divergence", group_col="dataset", sample_n=10000,
                            perturbation="none", distance_metric="euclidean"):
    if metric in DISTANCE_BASED_METRICS:
        # RQ1 metrics: filename includes distance_metric (euclidean/cosine)
        fname = f"{metric}_{group_col}_{sample_n}_{perturbation}_{distance_metric}_7.csv"
    else:
        # RQ3 Fisher-LDA family not distance-based, filename unchanged regardless of distance_metric.
        fname = f"{metric}_{group_col}_{sample_n}_{perturbation}_7.csv"
    path = Path(save_path) / model / metric / fname
    if not path.exists():
        raise FileNotFoundError(
            f"Missing frozen {metric} matrix: {path}\n"
            f"Run: python 2__analyze_space.py --model {model} "
            f"--perturbation none --test_datasets <your datasets> "
            f"(group_col defaults to 'dataset' in config/local.yaml)"
        )
    return pd.read_csv(path, index_col=0)

def load_eer_matrix(save_path, model, train_datasets):

    save_path = "./outputs"

    """Assembles a (train_dataset x test_datasets) EER matrix"""
    rows = {}
    for train_dataset in train_datasets:
        path = Path(save_path) / "eval" / f"eval_{model}_train-{train_dataset}_LP_7.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing eval results: {path}\n"
                f"Run: python 3__eval_models.py --model {model} --train_dataset {train_dataset} "
                f"--checkpoint_path <path to the {train_dataset}-finetuned {model} checkpoint>"
            )
        df = pd.read_csv(path)
        rows[train_dataset] = df.set_index("dataset")["eer"]
    eer_df = pd.DataFrame(rows).T  # index=train_dataset, columns=test_datasets
    return eer_df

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
    metrics = args.metrics
    train_datasets = args.train_datasets
    test_datasets = args.test_datasets
    all_results = []

    print(f"\n{'Metric':14s} | {'Backbone':10s} | {'N pairs':>7s} | {'Spearman rho':>12s} | {'perm. p-value':>13s}")
    print("-" * 72)

    for metric in metrics:
        for model in args.models:
            div_df = load_divergence_matrix(args.save_path, model, metric=metric,
                                             distance_metric=args.distance_metric)  # passa metric
            eer_df = load_eer_matrix(args.save_path, model, train_datasets)

            div_df = div_df.loc[train_datasets, test_datasets]
            eer_df = eer_df.loc[train_datasets, test_datasets]

            div_pairs = off_diagonal_pairs(div_df)
            eer_pairs = off_diagonal_pairs(eer_df)

            keys = sorted(set(div_pairs) & set(eer_pairs))
            if len(keys) < len(div_pairs):
                missing = set(div_pairs) - set(eer_pairs)
                print(f"[{model}] WARNING: {len(missing)} pair(s) missing from eval results, skipping: {missing}")

            x = [div_pairs[k] for k in keys]
            y = [eer_pairs[k] for k in keys]

            rho, p_value = permutation_test_corr(x, y, n_perm=args.n_perm, seed=args.seed)

            print(f"{metric:14s} | {model:10s} | {len(keys):7d} | {rho:12.3f} | {p_value:13.4f}")

            for (train, test), div_val, eer_val in zip(keys, x, y):
                all_results.append({
                    "metric": metric, "model": model, "train_dataset": train, "test_dataset": test,
                    "metric_value": div_val, "eer": eer_val,
                })

    out_df = pd.DataFrame(all_results)
    out_path = Path(args.save_path) / "rq1_geometry_vs_generalization.csv"
    out_df.to_csv(out_path, index=False)
    print(f"\nSaved paired (divergence, EER) data -> {out_path}\n")

    return out_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Frozen geometry vs. cross-dataset generalization")
    parser.add_argument("--save_path", type=str, default="./outputs_new")
    parser.add_argument("--models", type=str, nargs="+", default=MODEL_CHOICES)
    parser.add_argument("--metrics", type=str, nargs="+", default=["lda_transfer", "fisher_transfer"])
    parser.add_argument("--distance_metric", type=str, default="euclidean", choices=["euclidean", "cosine"],
                         help="Only used when --metrics includes divergence/kmd/mmd.")
    parser.add_argument("--train_datasets", type=str, nargs="+", default=["asvspoof19", "asvspoof5", "spoofceleb", "diffssd", "for"])
    parser.add_argument("--test_datasets", type=str, nargs="+", default=["asvspoof19", "asvspoof5", "spoofceleb", "diffssd", "for", "in_the_wild", "mlaad"])
    parser.add_argument("--n_perm", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)