import warnings
from pathlib import Path
from torch.utils.data import DataLoader
import os
from src.args import get_analysis_args
from src.utils import seed_everything, get_device, load_config
from src.data_utils import load_and_combine, stratified_subsample, BuildDataset
from src.model_utils import load_model, extract_embeddings
from src.analysis_utils import (compute_umap, compute_non_symmetric_divergence, compute_kmd, compute_mmd,
                                 compute_lda_transfer_score, compute_fisher_transfer_score, compute_cross_fisher)
import pandas as pd
import numpy as np
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def mantel_test(matrix1, matrix2, n_perm=10000, seed=42):
    """
    Mantel test: Spearman correlation between two distance matrices.
    Compares the structure of two matrices via permutation test.

    Returns:
        rho: observed Spearman correlation
        p_value: two-sided permutation p-value
    """
    rng = np.random.default_rng(seed)

    # Convert to numpy if needed
    m1 = matrix1.values if isinstance(matrix1, pd.DataFrame) else matrix1
    m2 = matrix2.values if isinstance(matrix2, pd.DataFrame) else matrix2

    # Flatten off-diagonal (condensed form)
    v1 = squareform(m1, checks=False)
    v2 = squareform(m2, checks=False)

    observed_rho, _ = spearmanr(v1, v2)

    # Permutation test: shuffle rows and columns of m2
    null_rhos = np.empty(n_perm)
    for i in range(n_perm):
        perm_idx = rng.permutation(len(m2))
        m2_perm = m2[np.ix_(perm_idx, perm_idx)]
        v2_perm = squareform(m2_perm, checks=False)
        null_rhos[i], _ = spearmanr(v1, v2_perm)

    p_value = float(np.mean(np.abs(null_rhos) >= np.abs(observed_rho)))
    return float(observed_rho), p_value

def run_mantel_comparison(save_path, metric="kmd", group_col="dataset", subsample_n=None,
                              perturbation="none", models=None, n_perm=10000):
    """
    Loads the metric matrices for each backbone and runs pairwise Mantel tests.
    """
    if models is None:
        models = ["w2v-base", "w2v-large", "xlsr"]

    print(f"\n{'=' * 70}")
    print(f"Geometric Matrix Coherence Across Backbones (Mantel Test)")
    print(f"Metric: {metric} | Group: {group_col} | Perturbation: {perturbation}")
    print(f"{'=' * 70}\n")

    # Load matrices
    matrices = {}
    for model in models:
        matrix_path = (Path(save_path) / model / metric /
                       f"{metric}_{group_col}_{subsample_n}_{perturbation}.csv")
        if not matrix_path.exists():
            print(f"[WARN] Missing {metric} for {model}: {matrix_path}")
            continue
        matrices[model] = pd.read_csv(matrix_path, index_col=0)

    if len(matrices) < 2:
        print("[ERROR] Need at least 2 backbone matrices to compare. Skipping RQ1.")
        return

    # Pairwise Mantel tests
    model_list = sorted(matrices.keys())
    results = []

    print(f"{'Model 1':15s} | {'Model 2':15s} | {'Spearman rho':>12s} | {'perm. p-value':>13s}")
    print("-" * 60)

    for i, m1_name in enumerate(model_list):
        for m2_name in model_list[i + 1:]:
            rho, p_value = mantel_test(matrices[m1_name], matrices[m2_name],
                                       n_perm=n_perm, seed=42)
            print(f"{m1_name:15s} | {m2_name:15s} | {rho:12.3f} | {p_value:13.4f}")
            results.append({
                "metric": metric,
                "model_1": m1_name,
                "model_2": m2_name,
                "mantel_rho": rho,
                "perm_p_value": p_value,
                "significant": "Yes" if p_value < 0.05 else "No"
            })

    # Save results
    results_df = pd.DataFrame(results)
    out_path = Path(save_path) / f"rq1_mantel_{metric}_{perturbation}.csv"
    results_df.to_csv(out_path, index=False)
    print(f"\nSaved RQ1 results -> {out_path}\n")

    return results_df


def main(args):
    device = get_device(args.gpu)

    print(f"Model: {args.model}")
    print(f"Test datasets: {args.test_datasets}")
    print(f"Perturbation: {args.perturbation}, params: {args.perturbation_params}\n")

    # MODEL
    model, processor, _, _ = load_model(args.model)
    model = model.to(device)
    args.save_path = os.path.join(args.save_path, f"{args.model}")

    # DATA
    test_df = {}
    for name in args.test_datasets:
        df = load_and_combine([name], args)
        test_df[name] = df

    print(f"Loaded datasets: {list(test_df.keys())}\n")

    if args.subsample_n is not None:
        print(f"WARNING -- Subsampled each {args.group_col} to {args.subsample_n} samples.\n")
        for name in test_df:
            test_df[name] = stratified_subsample(test_df[name], args.subsample_n, seed=42).reset_index(drop=True)

    test_df = pd.concat(test_df.values(), ignore_index=True)

    dataset = BuildDataset(test_df, processor, args.sampling_rate, args.win_len, deterministic=True,
                           perturbation=args.perturbation, perturbation_params=args.perturbation_params,
                           perturbation_datasets=args.perturbation_datasets)
    data_loader = DataLoader(dataset, batch_size=args.batch_size_test, shuffle=False,
                             num_workers=args.n_workers, prefetch_factor=args.prefetch)

    # EMBEDDINGS
    print(f"Extracting {args.model} embeddings...")
    emb_matrix = extract_embeddings(model, data_loader, device)

    # ANALYSIS: UMAP, divergence, KMD, MMD, LDA transfer
    # compute_umap(emb_matrix, test_df, args)
    # div_df = compute_non_symmetric_divergence(emb_matrix, test_df, args)
    # _, kmd_df = compute_kmd(emb_matrix, test_df, args)
    # mmd_df = compute_mmd(emb_matrix, test_df, args)
    lda_df = compute_lda_transfer_score(emb_matrix, test_df, args)
    f_lda_df = compute_fisher_transfer_score(emb_matrix, test_df, args)
    f_ratio_df = compute_cross_fisher(emb_matrix, test_df, args)

    # for name, matrix_df in [("divergence", div_df), ("kmd", kmd_df), ("mmd", mmd_df)]:
    #     out_dir = Path(args.save_path) / name
    #     out_dir.mkdir(parents=True, exist_ok=True)
    #     out_path = out_dir / f"{name}_{args.group_col}_{args.subsample_n}_{args.perturbation}.csv"
    #     matrix_df.to_csv(out_path)
    #     print(f"Saved {name} matrix -> {out_path}")

    for name, matrix_df in [("lda_transfer", lda_df), ("fisher_transfer", f_lda_df), ("cross_fisher", f_ratio_df)]:
        out_dir = Path(args.save_path) / name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{name}_{args.group_col}_{args.subsample_n}_{args.perturbation}.csv"
        matrix_df.to_csv(out_path)
        print(f"Saved {name} matrix -> {out_path}")


# conditions = {
#     "clean": ("none", {}),
#     "mp3_32k": ("mp3", {"bitrate": "32k"}),
#     "telephone": ("telephone", {"lowcut": 300, "highcut": 3400, "order": 5}),
#     "white_noise_10db": ("white_noise", {"snr_db": 10}), }


if __name__ == "__main__":

    args = get_analysis_args()
    cfg = load_config("config/local.yaml")

    for k, v in cfg.items():
        setattr(args, k, v)

    seed_everything(args.seed)

    # Compare geometric matrices across all backbones
    if args.model == "rq1":
        print("\nRunning Mantel test for geometric coherence across backbones...")
        for metric in ["divergence", "kmd", "mmd"]:
            run_mantel_comparison(
                save_path=args.save_path,
                metric=metric,
                group_col=args.group_col,
                subsample_n=args.subsample_n,
                perturbation=args.perturbation,
                models=["w2v-base", "w2v-large", "xlsr"],
                n_perm=10000
            )
    else:
        # Standard mode: analyze single backbone
        main(args)