import warnings
from pathlib import Path
from itertools import permutations
from math import factorial
from torch.utils.data import DataLoader
import os
from src.args import get_analysis_args, MODEL_CHOICES
from src.utils import seed_everything, get_device, load_config
from src.data_utils import load_and_combine, load_train_domain_df, stratified_subsample, BuildDataset
from src.model_utils import load_model, extract_embeddings
from src.analysis_utils_OLD import (compute_umap, compute_non_symmetric_divergence, compute_kmd, compute_mmd,
                                    compute_lda_transfer_score, compute_fisher_transfer_score,
                                    compute_direction_alignment, compute_transfer_gap)
import pandas as pd
import numpy as np
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Above this, exact enumeration of all n! permutations gets slow -- fall back
# to Monte Carlo sampling with replacement (as before). Below it, always
# enumerate exactly: it's both cheaper (8! = 40320 < typical n_perm=10000
# would have been *redundant* sampling of a small space anyway) and exact --
# no seed-dependent p-value, no silent resolution floor. See _permutation_iter.
EXACT_ENUM_MAX_N = 8


def _permutation_iter(n, n_perm, rng):
    """
    Yields permutation index arrays of range(n) to build a permutation-test
    null distribution.

    If n! <= EXACT_ENUM_MAX_N's factorial cap, enumerates ALL n! permutations
    exactly (including the identity) -- the textbook-correct permutation test,
    with a resolution floor of exactly 1/n! that's reported honestly rather
    than implied to be finer via a large n_perm. This matters most for small
    n (e.g. n_rows=5 trainable source domains -> only 120 distinct row
    permutations): drawing n_perm=10000 *with replacement* from a 120-element
    space is mostly redundant resampling of the same 120 outcomes, and the
    resulting p-value is seed-dependent noise around the true k/120 value
    rather than a genuinely finer-grained estimate.

    Otherwise (n too large to enumerate exhaustively), falls back to drawing
    n_perm random permutations via rng.permutation(n), as before.
    """
    if factorial(n) <= factorial(EXACT_ENUM_MAX_N):
        yield from permutations(range(n))
    else:
        for _ in range(n_perm):
            yield tuple(rng.permutation(n))


def mantel_test(matrix1, matrix2, n_perm=10000, seed=42):
    """
    Mantel test: Spearman correlation between two distance matrices.
    Compares the structure of two matrices via permutation test.

    Returns:
        rho: observed Spearman correlation
        p_value: two-sided permutation p-value (exact if n <= 8, else Monte
            Carlo over n_perm draws -- see _permutation_iter)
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
    null_rhos = []
    for perm_idx in _permutation_iter(len(m2), n_perm, rng):
        perm_idx = np.array(perm_idx)
        m2_perm = m2[np.ix_(perm_idx, perm_idx)]
        v2_perm = squareform(m2_perm, checks=False)
        rho_i, _ = spearmanr(v1, v2_perm)
        null_rhos.append(rho_i)
    null_rhos = np.array(null_rhos)

    p_value = float(np.mean(np.abs(null_rhos) >= np.abs(observed_rho)))
    return float(observed_rho), p_value

def mantel_test_rectangular(matrix1, matrix2, n_perm=10000, seed=42, exclude_indomain=True):
    """
    Mantel test variant for RECTANGULAR (train_domain x test_domain) score
    matrices -- e.g. lda_transfer / fisher_transfer, which are
    directional and asymmetric by construction (rows = source/train domains
    with a train split; columns = all target/test domains, possibly more
    numerous since MLAAD/In-the-Wild are eval-only).

    Unlike the square-matrix `mantel_test` (KMD/MMD/divergence), there is no
    trivial zero-diagonal to strip via squareform, since these matrices are
    not symmetric and rows/columns are not the same set in general. Cell
    selection is instead done by domain-name identity: an (row, col) cell is
    "in-domain" if row_name == col_name (i.e. train_domain == test_domain),
    and excluded by default -- for consistency with how RQ3's geometry<->EER
    correlation also excludes in-domain (train==test) pairs, since those
    reflect in-domain performance, not cross-corpus generalization.

    Requires both matrices to share identical row and column domain labels
    and order (i.e. computed over the same set of backbones' test_datasets).

    Permutation null: rows of matrix2 are shuffled as raw data (columns and
    the position-based in-domain mask are kept fixed), which destroys any
    row-wise correspondence between matrix1 and matrix2 while preserving
    matrix2's marginal value distribution -- the standard permutation-test
    logic, adapted to a non-square matrix with a fixed exclusion mask rather
    than squareform's fixed off-diagonal. Uses `_permutation_iter` over
    n_rows (exact enumeration when n_rows! <= EXACT_ENUM_MAX_N!, i.e. always
    in practice here with 5 trainable source domains), same as `mantel_test`.

    Returns:
        rho: observed Spearman correlation over off in-domain cells
        p_value: two-sided permutation p-value
        n_pairs: number of valid (non-NaN, non-excluded) cells used
    """
    row_names = list(matrix1.index)
    col_names = list(matrix1.columns)

    if row_names != list(matrix2.index) or col_names != list(matrix2.columns):
        raise ValueError("Rectangular Mantel test requires both matrices to share identical "
                          "row/column domain labels and order.")

    rng = np.random.default_rng(seed)

    if exclude_indomain:
        mask = np.array([[r != c for c in col_names] for r in row_names])
    else:
        mask = np.ones((len(row_names), len(col_names)), dtype=bool)

    m1 = matrix1.values if isinstance(matrix1, pd.DataFrame) else matrix1
    m2 = matrix2.values if isinstance(matrix2, pd.DataFrame) else matrix2

    v1_full = m1[mask]
    v2_full = m2[mask]

    valid = ~np.isnan(v1_full) & ~np.isnan(v2_full)
    v1 = v1_full[valid]
    v2 = v2_full[valid]

    n_pairs = len(v1)
    if n_pairs < 4:
        raise ValueError(f"Too few valid cells ({n_pairs}) for a meaningful rectangular Mantel test.")

    observed_rho, _ = spearmanr(v1, v2)

    n_rows = len(row_names)
    null_rhos = []
    for perm_idx in _permutation_iter(n_rows, n_perm, rng):
        perm_idx = np.array(perm_idx)
        m2_perm = m2[perm_idx, :]
        v2_perm = m2_perm[mask][valid]
        rho_i, _ = spearmanr(v1, v2_perm)
        null_rhos.append(rho_i)
    null_rhos = np.array(null_rhos)

    p_value = float(np.mean(np.abs(null_rhos) >= np.abs(observed_rho)))
    return float(observed_rho), p_value, n_pairs

def run_directional_mantel_comparison(save_path, metric="fisher_transfer", group_col="dataset",
                                       subsample_n=None, perturbation="none", models=None,
                                       n_perm=10000, exclude_indomain=True):
    """
    RQ1 (extended): is the directional, class-conditional geometry
    (lda_transfer / fisher_transfer) coherent across backbones,
    the same way KMD is? Companion to run_mantel_comparison, adapted for
    rectangular train_domain x test_domain matrices.
    """
    if models is None:
        models = MODEL_CHOICES

    print(f"\n{'=' * 70}")
    print(f"Directional Geometry Coherence Across Backbones (Rectangular Mantel Test)")
    print(f"Metric: {metric} | Group: {group_col} | Perturbation: {perturbation} | "
          f"Exclude in-domain: {exclude_indomain}")
    print(f"{'=' * 70}\n")

    matrices = {}
    for model in models:
        matrix_path = (Path(save_path) / model / metric /
                       f"{metric}_{group_col}_{subsample_n}_{perturbation}_{len(args.test_datasets)}.csv")
        if not matrix_path.exists():
            print(f"[WARN] Missing {metric} for {model}: {matrix_path}")
            continue
        matrices[model] = pd.read_csv(matrix_path, index_col=0)

    if len(matrices) < 2:
        print("[ERROR] Need at least 2 backbone matrices to compare. Skipping.")
        return

    model_list = sorted(matrices.keys())
    results = []

    print(f"{'Model 1':15s} | {'Model 2':15s} | {'N pairs':>7s} | {'Spearman rho':>12s} | {'perm. p-value':>13s}")
    print("-" * 70)

    for i, m1_name in enumerate(model_list):
        for m2_name in model_list[i + 1:]:
            try:
                rho, p_value, n_pairs = mantel_test_rectangular(
                    matrices[m1_name], matrices[m2_name],
                    n_perm=n_perm, seed=42, exclude_indomain=exclude_indomain)
            except ValueError as e:
                print(f"[ERROR] {m1_name} vs {m2_name}: {e}")
                continue

            print(f"{m1_name:15s} | {m2_name:15s} | {n_pairs:7d} | {rho:12.3f} | {p_value:13.4f}")
            results.append({
                "metric": metric,
                "model_1": m1_name,
                "model_2": m2_name,
                "n_pairs": n_pairs,
                "mantel_rho": rho,
                "perm_p_value": p_value,
                "significant": "Yes" if p_value < 0.05 else "No"
            })

    results_df = pd.DataFrame(results)
    out_path = Path(save_path) / f"rq1_mantel_{metric}_{perturbation}_{len(args.test_datasets)}.csv"
    results_df.to_csv(out_path, index=False)
    print(f"\nSaved results -> {out_path}\n")

    return results_df

def run_mantel_comparison(save_path, metric="kmd", group_col="dataset", subsample_n=None,
                              perturbation="none", distance_metric="euclidean", models=None, n_perm=10000):
    """
    Loads the metric matrices for each backbone and runs pairwise Mantel tests.
    """
    if models is None:
        models = MODEL_CHOICES

    print(f"\n{'=' * 70}")
    print(f"Geometric Matrix Coherence Across Backbones (Mantel Test)")
    print(f"Metric: {metric} | Group: {group_col} | Perturbation: {perturbation} | "
          f"Distance: {distance_metric}")
    print(f"{'=' * 70}\n")

    # Load matrices
    matrices = {}
    for model in models:
        matrix_path = (Path(save_path) / model / metric /
                       f"{metric}_{group_col}_{subsample_n}_{perturbation}_{distance_metric}_{len(args.test_datasets)}.csv")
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
    out_path = Path(save_path) / f"rq1_mantel_{metric}_{perturbation}_{distance_metric}_{len(args.test_datasets)}.csv"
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

    if args.subsample_n is not None:
        print(f"\nWARNING -- Subsampled each test {args.group_col} to {args.subsample_n} samples.\n")
        for name in test_df:
            test_df[name] = stratified_subsample(test_df[name], args.subsample_n, seed=42).reset_index(drop=True)

    test_df = pd.concat(test_df.values(), ignore_index=True)

    dataset = BuildDataset(test_df, processor, args.sampling_rate, args.win_len, deterministic=True,
                           perturbation=args.perturbation, perturbation_params=args.perturbation_params,
                           perturbation_datasets=args.perturbation_datasets)
    data_loader = DataLoader(dataset, batch_size=args.batch_size_test, shuffle=False,
                             num_workers=args.n_workers, prefetch_factor=args.prefetch)

    # EMBEDDINGS (eval/target role -- used both for KMD/MMD-style and as the
    # 'test_domain' side of directional class-conditional metrics)
    print(f"Extracting {args.model} embeddings (eval/target split)...")
    emb_matrix = extract_embeddings(model, data_loader, device)

    # SOURCE-ROLE DATA: TRAIN split only, for domains that have one.
    # Required for directional class-conditional metrics
    # to be aligned with what checkpoints actually saw.
    source_dfs = {}
    for name in args.test_datasets:
        train_df = load_train_domain_df(name, args)
        if train_df is not None:
            source_dfs[name] = train_df

    if len(source_dfs) == 0:
        raise RuntimeError("No corpus with a train split found among test_datasets -- "
                            "cannot compute directional class-conditional metrics.")

    source_df = pd.concat(source_dfs.values(), ignore_index=True)
    if args.subsample_n is not None:
        source_df = stratified_subsample(source_df, args.subsample_n, seed=42, strat_col="generator").reset_index(drop=True)

    source_dataset = BuildDataset(source_df, processor, args.sampling_rate, args.win_len, deterministic=True,
                                   perturbation="none", perturbation_params=None, perturbation_datasets=None)
    source_loader = DataLoader(source_dataset, batch_size=args.batch_size_test, shuffle=False,
                                num_workers=args.n_workers, prefetch_factor=args.prefetch)

    print(f"Extracting {args.model} embeddings (train/source split, domains: {list(source_dfs.keys())})...")
    source_emb_matrix = extract_embeddings(model, source_loader, device)

    # ANALYSIS

    # compute_umap(emb_matrix, test_df, args)
    # div_df = compute_non_symmetric_divergence(emb_matrix, test_df, args)
    # _, kmd_df = compute_kmd(emb_matrix, test_df, args)
    # mmd_df = compute_mmd(emb_matrix, test_df, args)
    #
    # for name, matrix_df in [("divergence", div_df), ("kmd", kmd_df), ("mmd", mmd_df)]:
    #     out_dir = Path(args.save_path) / name
    #     out_dir.mkdir(parents=True, exist_ok=True)
    #     # distance_metric in the filename -- euclidean and cosine runs must not overwrite each other.
    #     out_path = out_dir / f"{name}_{args.group_col}_{args.subsample_n}_{args.perturbation}_{args.distance_metric}_{len(args.test_datasets)}.csv"
    #     matrix_df.to_csv(out_path)
    #     print(f"Saved {name} matrix -> {out_path}")

    lda_df = compute_lda_transfer_score(source_emb_matrix, source_df, emb_matrix, test_df, args)
    f_lda_df = compute_fisher_transfer_score(source_emb_matrix, source_df, emb_matrix, test_df, args, shrinkage=0.1)
    align_df = compute_direction_alignment(source_emb_matrix, source_df, emb_matrix, test_df, args)
    gap_df = compute_transfer_gap(f_lda_df)  # embedding-free, derived from fisher_transfer

    for name, matrix_df in [("lda_transfer", lda_df), ("fisher_transfer", f_lda_df),
                             ("direction_alignment", align_df), ("transfer_gap", gap_df)]:
        out_dir = Path(args.save_path) / name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{name}_{args.group_col}_{args.subsample_n}_{args.perturbation}_{len(args.test_datasets)}.csv"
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
        # NN-div/KMD/MMD are distance-based -- run the comparison for both
        # euclidean and cosine, whichever CSVs are already on disk (missing
        # ones are skipped with a [WARN], not a hard failure).
        for dist_metric in ["euclidean", "cosine"]:
            for metric in ["divergence", "mmd", "kmd"]:
                run_mantel_comparison(
                    save_path=args.save_path,
                    metric=metric,
                    group_col=args.group_col,
                    subsample_n=args.subsample_n,
                    perturbation=args.perturbation,
                    distance_metric=dist_metric,
                    models=MODEL_CHOICES,
                    n_perm=10000
                )
        # print("\nRunning rectangular Mantel test for directional class-conditional metrics...")
        # # lda_transfer/fisher_transfer are covariance/projection-based, not distance-based -- unaffected by distance_metric, run once.
        # for metric in ["lda_transfer", "fisher_transfer"]:
        #     run_directional_mantel_comparison(
        #         save_path=args.save_path,
        #         metric=metric,
        #         group_col=args.group_col,
        #         subsample_n=args.subsample_n,
        #         perturbation=args.perturbation,
        #         models=MODEL_CHOICES,
        #         n_perm=10000,
        #         exclude_indomain=True)

    else:
        # Standard mode: analyze single backbone (now automatized over all backbones)
        base_save_path = args.save_path  # main() appends f"/{model}" to this -- must reset each time
        for model in MODEL_CHOICES:
            args.model = model
            args.save_path = base_save_path
            main(args)