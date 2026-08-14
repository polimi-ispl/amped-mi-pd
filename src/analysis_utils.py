from collections import defaultdict
from datetime import datetime
from pathlib import Path
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import umap
from tqdm import tqdm


# ---------------------------------- Helper functions ---------------------------------- #

def _group_embeddings(emb_matrix, df, group_col):
    groups = list(df[group_col])
    grouped = defaultdict(list)
    for emb, g in zip(emb_matrix, groups):
        grouped[g].append(emb)
    return {g: np.vstack(v) for g, v in grouped.items()}

def _save_heatmap(matrix, names, args, subdir, xlabel, ylabel, cmap="viridis", row_labels=None):
    """
    names: column labels (test/target domains).
    row_labels: row labels (train/source domains). If None, assumed same as
        `names` (square matrix case, e.g. KMD/MMD between corpora).
    """
    row_names = row_labels if row_labels is not None else names
    n_cols = len(names)
    n_rows = len(row_names)
    plt.figure(figsize=(max(8, n_cols), max(6, n_rows * 0.75)))
    sns.heatmap(matrix, xticklabels=names, yticklabels=row_names, cmap=cmap,
                 square=(row_labels is None), annot=True, fmt=".3f", annot_kws={"size": 6})
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(f"Metric: {subdir.upper()}")
    plt.tight_layout()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.save_path) / subdir
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{timestamp}.pdf"
    plt.savefig(output_path, format="pdf")
    plt.close()
    print(f"{subdir} heatmap saved @ {output_path}\n")

def _chunked_pairwise_min(A, B, chunk_size, device, exclude_diag=False):
    """
    Returns, for every row in A, its minimum distance to any row in B
    """
    min_dists = torch.full((A.shape[0],), float("inf"), device=device)
    min_idx = torch.zeros(A.shape[0], dtype=torch.long, device=device)

    for r0 in range(0, A.shape[0], chunk_size):
        rows = A[r0:r0 + chunk_size]
        row_best_dist = torch.full((rows.shape[0],), float("inf"), device=device)
        row_best_idx = torch.zeros(rows.shape[0], dtype=torch.long, device=device)

        for c0 in range(0, B.shape[0], chunk_size):
            cols = B[c0:c0 + chunk_size]
            d = torch.cdist(rows, cols)

            if exclude_diag:
                abs_rows = torch.arange(r0, r0 + rows.shape[0], device=device)
                abs_cols = torch.arange(c0, c0 + cols.shape[0], device=device)
                same = abs_rows.unsqueeze(1) == abs_cols.unsqueeze(0)
                d[same] = float("inf")

            chunk_min, chunk_argmin = d.min(dim=1)
            improved = chunk_min < row_best_dist
            row_best_dist = torch.where(improved, chunk_min, row_best_dist)
            row_best_idx = torch.where(improved, chunk_argmin + c0, row_best_idx)

        min_dists[r0:r0 + rows.shape[0]] = row_best_dist
        min_idx[r0:r0 + rows.shape[0]] = row_best_idx

    return min_dists, min_idx

def _kmd_eta(embeddings, labels, chunk_size=4096, device=None):
    """
    Kernel Measure of multi-sample Dissimilarity (Huang & Sen, 2023)
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = torch.from_numpy(embeddings).float().to(device)
    labels = np.asarray(labels)
    n = X.shape[0]

    if n < 3:
        return float("nan"), float("nan"), float("nan")

    _, nn_idx = _chunked_pairwise_min(X, X, chunk_size, device, exclude_diag=True)
    nn_idx = nn_idx.cpu().numpy()

    p_match = float(np.mean(labels[nn_idx] == labels))

    _, counts = np.unique(labels, return_counts=True)
    p_same = float(np.sum(counts * (counts - 1)) / (n * (n - 1)))

    denom = 1.0 - p_same
    eta = (p_match - p_same) / denom if denom > 1e-12 else float("nan")
    return eta, p_match, p_same

# TODO: check whether high-dim embeddings lead to inconsistency/instability,
#  might be worth using multiple sigma values and averaging, or using a more robust bandwidth selection method.
def _median_bandwidth(emb_matrix, sample_size=2000, seed=0):
    """Median-heuristic RBF bandwidth"""
    rng = np.random.RandomState(seed)
    n = emb_matrix.shape[0]
    idx = rng.choice(n, size=min(sample_size, n), replace=False)
    sample = torch.from_numpy(emb_matrix[idx]).float()
    d = torch.cdist(sample, sample)
    d = d[d > 0]
    return d.median().item()

def _class_centroids(embeddings, labels):
    """Returns (mu_bonafide, mu_spoof) centroids. label: 0=bonafide, 1=spoof."""
    mu_real = embeddings[labels == 0].mean(axis=0)
    mu_fake = embeddings[labels == 1].mean(axis=0)
    return mu_real, mu_fake

def _pooled_within_class_scatter(embeddings, labels, shrinkage=0.1):
    """
    Regularized (shrinkage) pooled within-class covariance, 2-class case.
    """
    mu_real = embeddings[labels == 0].mean(axis=0)
    mu_fake = embeddings[labels == 1].mean(axis=0)
    resid = np.vstack([embeddings[labels == 0] - mu_real, embeddings[labels == 1] - mu_fake])
    n, d = resid.shape
    cov = (resid.T @ resid) / max(n - 1, 1)
    target = np.eye(d) * (np.trace(cov) / d)
    return (1 - shrinkage) * cov + shrinkage * target

def _domain_class_stats(embeddings, labels):
    """
    Per-domain, per-class centroid + scalar spread (mean squared L2 distance
    to that class's own centroid -- i.e. trace of the class covariance).
    """
    mu_real = embeddings[labels == 0].mean(axis=0)
    mu_fake = embeddings[labels == 1].mean(axis=0)
    var_real = float(np.mean(np.sum((embeddings[labels == 0] - mu_real) ** 2, axis=1)))
    var_fake = float(np.mean(np.sum((embeddings[labels == 1] - mu_fake) ** 2, axis=1)))
    return mu_real, mu_fake, var_real, var_fake


# ---------------------------------- Geometry Metrics ---------------------------------- #

def compute_umap(emb_matrix, df, args):
    print("\nTraining UMAP...")
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine",
                          random_state=args.seed, verbose=False)
    embedding_2d = reducer.fit_transform(emb_matrix)

    groups = df[args.group_col]
    group_ids, group_names = pd.factorize(groups)

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(embedding_2d[:, 0], embedding_2d[:, 1],
                            c=group_ids, cmap="tab10", alpha=0.8, s=25)

    handles = [
        plt.Line2D([], [], marker="o", color=scatter.cmap(scatter.norm(i)),
                    linestyle="", markersize=8, label=name)
        for i, name in enumerate(group_names)
    ]
    plt.legend(handles=handles, title=args.group_col, bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.xlabel("UMAP-1")
    plt.ylabel("UMAP-2")
    plt.tight_layout()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.save_path) / "umap"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{timestamp}.pdf"
    plt.savefig(output_path, format="pdf")
    plt.close()
    print(f"UMAP plot saved @ {output_path}\n")

def compute_non_symmetric_divergence(emb_matrix, df, args, chunk_size=4096):
    """
    For each (source, target) group pair, finds each source sample's nearest
    neighbor in the target group and averages those distances.

    When source == target (diagonal cells), self-matches are explicitly
    excluded -- otherwise every point's nearest neighbor is itself at
    distance 0, and the diagonal is meaningless.
    """
    grouped = _group_embeddings(emb_matrix, df, args.group_col)
    names = list(grouped.keys())
    n = len(names)

    sizes = {g: len(v) for g, v in grouped.items()}
    print(f"Group sizes for divergence computation ({args.group_col}): {sizes}")
    if max(sizes.values()) > 5000:
        print(f"WARNING: some groups exceed 5000 samples at {emb_matrix.shape[1]}-D. "
              f"This is a lot of pairwise distance computation -- consider "
              f"--subsample_n to cap group size for exploratory runs.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tensors = {g: torch.from_numpy(v).float().to(device) for g, v in grouped.items()}

    div_matrix = np.zeros((n, n))
    for i, source in enumerate(names):
        source_t = tensors[source]
        for j, target in enumerate(tqdm(names, desc=f"Divergence from {source}", leave=False)):
            target_t = tensors[target]
            min_dists = torch.full((source_t.shape[0],), float("inf"), device=device)

            for start in range(0, target_t.shape[0], chunk_size):
                chunk = target_t[start:start + chunk_size]
                d = torch.cdist(source_t, chunk)  # (n_source, chunk_len)

                if i == j:
                    # Mask out self-distance (row idx == absolute col idx).
                    rows = torch.arange(source_t.shape[0], device=device)
                    cols = rows - start
                    valid = (cols >= 0) & (cols < chunk.shape[0])
                    d[rows[valid], cols[valid]] = float("inf")

                min_dists = torch.minimum(min_dists, d.min(dim=1).values)

            div_matrix[i, j] = min_dists.mean().item()

    plt.figure(figsize=(max(8, n), max(6, n * 0.75)))
    sns.heatmap(div_matrix, xticklabels=names, yticklabels=names, cmap="viridis",
                 square=True, annot=True, fmt=".2f", annot_kws={"size": 6})
    plt.xlabel(f"Target ({args.group_col})")
    plt.ylabel(f"Source ({args.group_col})")
    plt.title(f"Non-symmetric Divergence")
    plt.tight_layout()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.save_path) / "divergence"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{timestamp}.pdf"
    plt.savefig(output_path, format="pdf")
    plt.close()
    print(f"Divergence matrix saved @ {output_path}")

    return pd.DataFrame(div_matrix, index=names, columns=names)

def compute_kmd(emb_matrix, df, args, chunk_size=4096):
    """
    Reports:
    1. A single global KMD score.
    2. A pairwise KMD matrix.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups = df[args.group_col].values

    global_eta, global_p_match, global_p_same = _kmd_eta(emb_matrix, groups, chunk_size, device)
    print(f"\nGlobal KMD (all {df[args.group_col].nunique()} '{args.group_col}' groups at once): "
          f"eta={global_eta:.4f}  (1-NN same-group rate={global_p_match:.4f}, "
          f"chance rate={global_p_same:.4f})")
    print("eta close to 0 -> groups largely indistinguishable in this space; "
          "eta close to 1 -> groups are near-perfectly separable.")

    grouped = _group_embeddings(emb_matrix, df, args.group_col)
    names = list(grouped.keys())
    n = len(names)
    kmd_matrix = np.full((n, n), np.nan)

    for i, gi in enumerate(names):
        for j, gj in enumerate(tqdm(names, desc=f"KMD from {gi}", leave=False)):
            if j < i:
                kmd_matrix[i, j] = kmd_matrix[j, i]
                continue
            if i == j:
                kmd_matrix[i, j] = 0.0
                continue

            pair_emb = np.vstack([grouped[gi], grouped[gj]])
            pair_labels = np.array([gi] * len(grouped[gi]) + [gj] * len(grouped[gj]))
            eta, _, _ = _kmd_eta(pair_emb, pair_labels, chunk_size, device)
            kmd_matrix[i, j] = eta

    _save_heatmap(kmd_matrix, names, args, "kmd",
                   xlabel=args.group_col, ylabel=args.group_col)

    return global_eta, pd.DataFrame(kmd_matrix, index=names, columns=names)

def compute_mmd(emb_matrix, df, args, chunk_size=4096):
    """
    Pairwise squared MMD with an RBF kernel.
    Unlike the NN-divergence or KMD, compares overall distributional
    shape rather than closest matches.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sigma = _median_bandwidth(emb_matrix)
    gamma = 1.0 / (2 * sigma ** 2)
    print(f"MMD RBF bandwidth (median heuristic over pooled sample): sigma={sigma:.4f}")

    grouped = _group_embeddings(emb_matrix, df, args.group_col)
    names = list(grouped.keys())
    n = len(names)
    tensors = {g: torch.from_numpy(v).float().to(device) for g, v in grouped.items()}

    def mean_kernel(A, B, exclude_diag=False):
        total, count = 0.0, 0
        for r0 in range(0, A.shape[0], chunk_size):
            rows = A[r0:r0 + chunk_size]
            for c0 in range(0, B.shape[0], chunk_size):
                cols = B[c0:c0 + chunk_size]
                d2 = torch.cdist(rows, cols).pow(2)
                k = torch.exp(-gamma * d2)

                if exclude_diag:
                    abs_rows = torch.arange(r0, r0 + rows.shape[0], device=device)
                    abs_cols = torch.arange(c0, c0 + cols.shape[0], device=device)
                    same = abs_rows.unsqueeze(1) == abs_cols.unsqueeze(0)
                    k[same] = 0.0
                    total += k.sum().item()
                    count += k.numel() - int(same.sum().item())
                else:
                    total += k.sum().item()
                    count += k.numel()
        return total / count

    # Precompute each group's within-group mean kernel once (self-comparison,
    # excluding self-matches) rather than recomputing it per pair.
    self_kernel = {g: mean_kernel(tensors[g], tensors[g], exclude_diag=True) for g in names}

    mmd_matrix = np.zeros((n, n))
    for i, gi in enumerate(names):
        for j in tqdm(range(i + 1, n), desc=f"MMD from {gi}", leave=False):
            gj = names[j]
            k_xy = mean_kernel(tensors[gi], tensors[gj])
            mmd2 = self_kernel[gi] + self_kernel[gj] - 2 * k_xy
            mmd = float(np.sqrt(max(mmd2, 0.0)))
            mmd_matrix[i, j] = mmd
            mmd_matrix[j, i] = mmd

    _save_heatmap(mmd_matrix, names, args, "mmd",
                   xlabel=args.group_col, ylabel=args.group_col)

    return pd.DataFrame(mmd_matrix, index=names, columns=names)


def compute_cross_fisher(source_emb, source_df, target_emb, target_df, args):
    """
    Class-conditional, cross-domain Fisher-style ratio:
      F_cross(A->B) = ||mu_bonafide_A - mu_spoof_B||^2 / (var_bonafide_A + var_spoof_B)
                     + ||mu_spoof_A - mu_bonafide_B||^2 / (var_spoof_A + var_bonafide_B)

    A (train_domain) statistics come from the TRAIN split (source_emb/source_df);
    B (test_domain) statistics come from the EVAL split (target_emb/target_df),
    matching what 3__eval_models.py actually trains/evaluates on.
    """
    for name, d in [("source_df", source_df), ("target_df", target_df)]:
        if "dataset" not in d.columns or "label" not in d.columns:
            raise ValueError(f"compute_cross_fisher requires explicit 'dataset' and 'label' columns in {name}.")

    train_domains = sorted(source_df["dataset"].unique())
    test_domains = sorted(target_df["dataset"].unique())

    source_stats = {}
    for d in train_domains:
        mask = (source_df["dataset"] == d).values
        emb_d = source_emb[mask]
        labels_d = source_df.loc[mask, "label"].values
        if (labels_d == 0).sum() == 0 or (labels_d == 1).sum() == 0:
            print(f"[WARN] train domain '{d}' is missing one class -- skipped in cross-Fisher.")
            source_stats[d] = None
            continue
        source_stats[d] = _domain_class_stats(emb_d, labels_d)

    target_stats = {}
    for d in test_domains:
        mask = (target_df["dataset"] == d).values
        emb_d = target_emb[mask]
        labels_d = target_df.loc[mask, "label"].values
        if (labels_d == 0).sum() == 0 or (labels_d == 1).sum() == 0:
            print(f"[WARN] test domain '{d}' is missing one class -- skipped in cross-Fisher.")
            target_stats[d] = None
            continue
        target_stats[d] = _domain_class_stats(emb_d, labels_d)

    score_matrix = np.full((len(train_domains), len(test_domains)), np.nan)

    for i, train_domain in enumerate(train_domains):
        if source_stats[train_domain] is None:
            continue
        mu_real_A, mu_fake_A, var_real_A, var_fake_A = source_stats[train_domain]

        for j, test_domain in enumerate(test_domains):
            if target_stats[test_domain] is None:
                continue
            mu_real_B, mu_fake_B, var_real_B, var_fake_B = target_stats[test_domain]

            term1 = np.sum((mu_real_A - mu_fake_B) ** 2) / (var_real_A + var_fake_B + 1e-12)
            term2 = np.sum((mu_fake_A - mu_real_B) ** 2) / (var_fake_A + var_real_B + 1e-12)
            score_matrix[i, j] = float(term1 + term2)

    _save_heatmap(score_matrix, test_domains, args, "cross_fisher",
                  xlabel="Test domain (eval split)", ylabel="Train domain (train split)",
                  row_labels=train_domains)

    return pd.DataFrame(score_matrix, index=train_domains, columns=test_domains)

def compute_lda_transfer_score(source_emb, source_df, target_emb, target_df, args):
    """
    Directional, class-conditional geometry score.

    For each ordered pair (train_domain -> test_domain):
      1. Build the discriminant direction w = mu_spoof(train) - mu_bonafide(train)
         from the TRAIN split of train_domain (source_emb/source_df).
      2. Project the EVAL split of test_domain (target_emb/target_df) onto w.
      3. Report a d-prime-like separability score between projected
         bonafide/spoof in the test domain.

    Args:
        source_emb, source_df: embeddings/df from TRAIN splits only, used to
            derive discriminant directions. Only domains with a train split
            appear here (see load_train_domain_df).
        target_emb, target_df: embeddings/df from EVAL splits, used to score
            transfer. All domains appear here, matching what 3__eval_models.py
            evaluates EER on.

    Returns a directed DataFrame (index=train_domain [source-only],
    columns=test_domain [all domains]).
    """
    for name, d in [("source_df", source_df), ("target_df", target_df)]:
        if "dataset" not in d.columns or "label" not in d.columns:
            raise ValueError(f"compute_lda_transfer_score requires explicit 'dataset' and 'label' columns in {name}.")

    train_domains = sorted(source_df["dataset"].unique())
    test_domains = sorted(target_df["dataset"].unique())

    # Precompute discriminant direction from the TRAIN split of each source domain.
    directions = {}
    for d in train_domains:
        mask = (source_df["dataset"] == d).values
        emb_d = source_emb[mask]
        labels_d = source_df.loc[mask, "label"].values
        if (labels_d == 0).sum() == 0 or (labels_d == 1).sum() == 0:
            print(f"[WARN] train domain '{d}' is missing one class -- skipped in LDA transfer score.")
            directions[d] = None
            continue
        mu_real_train, mu_fake_train = _class_centroids(emb_d, labels_d)
        w = mu_fake_train - mu_real_train
        norm = np.linalg.norm(w)
        if norm < 1e-12:
            print(f"[WARN] degenerate discriminant direction for '{d}' -- skipped.")
            directions[d] = None
            continue
        directions[d] = w / norm

    score_matrix = np.full((len(train_domains), len(test_domains)), np.nan)

    for i, train_domain in enumerate(train_domains):
        w = directions[train_domain]
        if w is None:
            continue

        for j, test_domain in enumerate(test_domains):
            mask = (target_df["dataset"] == test_domain).values
            emb_test = target_emb[mask]
            labels_test = target_df.loc[mask, "label"].values

            proj = emb_test @ w
            proj_real = proj[labels_test == 0]
            proj_fake = proj[labels_test == 1]
            if len(proj_real) == 0 or len(proj_fake) == 0:
                continue

            mean_diff = proj_fake.mean() - proj_real.mean()
            pooled_var = proj_real.var() + proj_fake.var()
            score_matrix[i, j] = float(np.abs(mean_diff) / np.sqrt(pooled_var + 1e-12))

    _save_heatmap(score_matrix, test_domains, args, "lda_transfer",
                   xlabel="Test domain (eval split)", ylabel="Train domain (train split, discriminant axis)",
                   row_labels=train_domains)

    return pd.DataFrame(score_matrix, index=train_domains, columns=test_domains)

def compute_fisher_transfer_score(source_emb, source_df, target_emb, target_df, args, shrinkage=0.1):
    """
    True Fisher LDA transfer score -- same directional transfer logic as
    compute_lda_transfer_score, but the discriminant direction is whitened
    by the (shrinkage-regularized) within-class covariance:

        w = Sigma_w^-1 (mu_spoof - mu_bonafide)

    instead of the plain centroid difference. This is the actual Fisher
    discriminant axis: it downweights directions with high within-class
    variance (noisy dimensions) and upweights low-variance, high-separation
    ones -- closer to what a regularized linear probe would learn than a
    raw difference-of-means direction.

    Args:
        as above.
    """
    for name, d in [("source_df", source_df), ("target_df", target_df)]:
        if "dataset" not in d.columns or "label" not in d.columns:
            raise ValueError(f"compute_fisher_transfer_score requires explicit 'dataset' and 'label' columns in {name}.")

    train_domains = sorted(source_df["dataset"].unique())
    test_domains = sorted(target_df["dataset"].unique())

    directions = {}
    for d in train_domains:
        mask = (source_df["dataset"] == d).values
        emb_d = source_emb[mask]
        labels_d = source_df.loc[mask, "label"].values
        if (labels_d == 0).sum() == 0 or (labels_d == 1).sum() == 0:
            print(f"[WARN] train domain '{d}' is missing one class -- skipped in Fisher transfer score.")
            directions[d] = None
            continue
        mu_real, mu_fake = _class_centroids(emb_d, labels_d)
        Sw = _pooled_within_class_scatter(emb_d, labels_d, shrinkage=shrinkage)
        try:
            w = np.linalg.solve(Sw, mu_fake - mu_real)
        except np.linalg.LinAlgError:
            print(f"[WARN] singular within-class covariance for '{d}' -- skipped.")
            directions[d] = None
            continue
        norm = np.linalg.norm(w)
        if norm < 1e-12:
            print(f"[WARN] degenerate Fisher direction for '{d}' -- skipped.")
            directions[d] = None
            continue
        directions[d] = w / norm

    score_matrix = np.full((len(train_domains), len(test_domains)), np.nan)

    for i, train_domain in enumerate(train_domains):
        w = directions[train_domain]
        if w is None:
            continue

        for j, test_domain in enumerate(test_domains):
            mask = (target_df["dataset"] == test_domain).values
            emb_test = target_emb[mask]
            labels_test = target_df.loc[mask, "label"].values

            proj = emb_test @ w
            proj_real = proj[labels_test == 0]
            proj_fake = proj[labels_test == 1]
            if len(proj_real) == 0 or len(proj_fake) == 0:
                continue

            mean_diff = proj_fake.mean() - proj_real.mean()
            pooled_var = proj_real.var() + proj_fake.var()
            score_matrix[i, j] = float(np.abs(mean_diff) / np.sqrt(pooled_var + 1e-12))

    _save_heatmap(score_matrix, test_domains, args, "fisher_transfer",
                  xlabel="Test domain (eval split)", ylabel="Train domain (train split, Fisher axis)",
                  row_labels=train_domains)

    return pd.DataFrame(score_matrix, index=train_domains, columns=test_domains)


# ---------------------------------- F. LDA Analysis ---------------------------------- #

def compute_direction_alignment(source_emb, source_df, target_emb, target_df, args, shrinkage=0.1):
    """
    Cosine similarity between each source domain's Fisher discriminant axis
    (learned on its TRAIN split, same as compute_fisher_transfer_score) and
    each target domain's OWN native Fisher axis (learned on its EVAL split --
    the only labeled data available for eval-only domains like MLAAD /
    In-the-Wild, so this is computed uniformly from the eval split for every
    target domain, including those that also have a train split).

    This disentangles two distinct reasons fisher_transfer(A->B) can be low:
      - direction_alignment(A,B) LOW: "what spoofing looks like" is oriented
        differently in A and B (different generators/artifacts) -- transfer
        fails because the axis itself doesn't apply.
      - direction_alignment(A,B) HIGH but fisher_transfer(A,B) still low:
        the axis is right, but B has intrinsically more class overlap
        (noise, quality) independent of which axis you use.

    Returns a directed DataFrame (index=train_domain [source-only],
    columns=test_domain [all domains]), same shape as fisher_transfer.
    """
    for name, d in [("source_df", source_df), ("target_df", target_df)]:
        if "dataset" not in d.columns or "label" not in d.columns:
            raise ValueError(f"compute_direction_alignment requires explicit 'dataset' and 'label' columns in {name}.")

    train_domains = sorted(source_df["dataset"].unique())
    test_domains = sorted(target_df["dataset"].unique())

    def _fisher_direction(emb, df, domain, shrinkage):
        mask = (df["dataset"] == domain).values
        emb_d = emb[mask]
        labels_d = df.loc[mask, "label"].values
        if (labels_d == 0).sum() == 0 or (labels_d == 1).sum() == 0:
            return None
        mu_real, mu_fake = _class_centroids(emb_d, labels_d)
        Sw = _pooled_within_class_scatter(emb_d, labels_d, shrinkage=shrinkage)
        try:
            w = np.linalg.solve(Sw, mu_fake - mu_real)
        except np.linalg.LinAlgError:
            return None
        norm = np.linalg.norm(w)
        if norm < 1e-12:
            return None
        return w / norm

    source_directions = {}
    for d in train_domains:
        w = _fisher_direction(source_emb, source_df, d, shrinkage)
        if w is None:
            print(f"[WARN] could not compute source Fisher axis for '{d}' -- skipped in direction alignment.")
        source_directions[d] = w

    target_directions = {}
    for d in test_domains:
        w = _fisher_direction(target_emb, target_df, d, shrinkage)
        if w is None:
            print(f"[WARN] could not compute target Fisher axis for '{d}' -- skipped in direction alignment.")
        target_directions[d] = w

    score_matrix = np.full((len(train_domains), len(test_domains)), np.nan)
    for i, a in enumerate(train_domains):
        w_a = source_directions[a]
        if w_a is None:
            continue
        for j, b in enumerate(test_domains):
            w_b = target_directions[b]
            if w_b is None:
                continue
            score_matrix[i, j] = float(np.dot(w_a, w_b))

    _save_heatmap(score_matrix, test_domains, args, "direction_alignment",
                  xlabel="Test domain (native eval-split axis)",
                  ylabel="Train domain (train-split axis)",
                  row_labels=train_domains, cmap="coolwarm")

    return pd.DataFrame(score_matrix, index=train_domains, columns=test_domains)

def compute_transfer_gap(transfer_score_df):
    """
    Post-hoc, embedding-free decomposition of a directional transfer-score
    matrix (e.g. output of compute_fisher_transfer_score / lda_transfer):

        transfer_gap(A, B) = score(A, A) - score(A, B)

    score(A, A) is domain A's own best-case separability (its discriminant
    axis applied to itself, no domain shift at all) -- an intrinsic ceiling
    for that source domain. The gap tells you how much of the drop from A to
    B is attributable to the cross-domain transfer itself, controlling for
    how separable A already was on its own.

    Only defined for train_domain values that also appear as a column (i.e.
    were also evaluated as a test domain, which is normally the case since
    training corpora are typically included in test_datasets). Other cells
    are NaN.

    Args:
        transfer_score_df: DataFrame, index=train_domain, columns=test_domain
            (rectangular, as returned by compute_fisher_transfer_score etc.)

    Returns:
        DataFrame, same shape as input, with the transfer gap.
    """
    gap = pd.DataFrame(index=transfer_score_df.index, columns=transfer_score_df.columns, dtype=float)

    for a in transfer_score_df.index:
        if a not in transfer_score_df.columns:
            print(f"[WARN] '{a}' has no in-domain (A->A) score available -- gap left as NaN for this row.")
            gap.loc[a, :] = np.nan
            continue
        indomain_score = transfer_score_df.loc[a, a]
        gap.loc[a, :] = indomain_score - transfer_score_df.loc[a, :]

    return gap