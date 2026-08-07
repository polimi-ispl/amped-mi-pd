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

def _save_heatmap(matrix, names, args, subdir, xlabel, ylabel, cmap="viridis"):
    n = len(names)
    plt.figure(figsize=(max(8, n), max(6, n * 0.75)))
    sns.heatmap(matrix, xticklabels=names, yticklabels=names, cmap=cmap,
                 square=True, annot=True, fmt=".3f", annot_kws={"size": 6})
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


def compute_lda_transfer_score(emb_matrix, df, args):
    """
    Directional, class-conditional geometry score.

    For each ordered pair (train_domain -> test_domain):
      1. Build the discriminant direction w = mu_spoof(train) - mu_bonafide(train).
      2. Project test_domain embeddings onto w.
      3. Report a d-prime-like separability score between projected
         bonafide/spoof in the test domain..

    Returns a directed DataFrame (index=train_domain, columns=test_domain).
    """
    if "dataset" not in df.columns or "label" not in df.columns:
        raise ValueError("compute_lda_transfer_score requires explicit 'dataset' and 'label' columns.")

    domains = sorted(df["dataset"].unique())
    n = len(domains)

    # Precompute per-domain class centroids once.
    centroids = {}
    for d in domains:
        mask = (df["dataset"] == d).values
        emb_d = emb_matrix[mask]
        labels_d = df.loc[mask, "label"].values
        if (labels_d == 0).sum() == 0 or (labels_d == 1).sum() == 0:
            print(f"[WARN] domain '{d}' is missing one class -- skipped in LDA transfer score.")
            centroids[d] = None
            continue
        centroids[d] = _class_centroids(emb_d, labels_d)

    score_matrix = np.full((n, n), np.nan)

    for i, train_domain in enumerate(domains):
        if centroids[train_domain] is None:
            continue
        mu_real_train, mu_fake_train = centroids[train_domain]
        w = mu_fake_train - mu_real_train
        norm = np.linalg.norm(w)
        if norm < 1e-12:
            print(f"[WARN] degenerate discriminant direction for '{train_domain}' -- skipped.")
            continue
        w = w / norm

        for j, test_domain in enumerate(domains):
            mask = (df["dataset"] == test_domain).values
            emb_test = emb_matrix[mask]
            labels_test = df.loc[mask, "label"].values

            proj = emb_test @ w
            proj_real = proj[labels_test == 0]
            proj_fake = proj[labels_test == 1]
            if len(proj_real) == 0 or len(proj_fake) == 0:
                continue

            mean_diff = proj_fake.mean() - proj_real.mean()
            pooled_var = proj_real.var() + proj_fake.var()
            score_matrix[i, j] = float(np.abs(mean_diff) / np.sqrt(pooled_var + 1e-12))

    _save_heatmap(score_matrix, domains, args, "lda_transfer",
                   xlabel="Test domain", ylabel="Train domain (discriminant axis)")

    return pd.DataFrame(score_matrix, index=domains, columns=domains)

def compute_fisher_transfer_score(emb_matrix, df, args, shrinkage=0.1):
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
    """
    if "dataset" not in df.columns or "label" not in df.columns:
        raise ValueError("compute_fisher_transfer_score requires explicit 'dataset' and 'label' columns.")

    domains = sorted(df["dataset"].unique())
    n = len(domains)

    directions = {}
    for d in domains:
        mask = (df["dataset"] == d).values
        emb_d = emb_matrix[mask]
        labels_d = df.loc[mask, "label"].values
        if (labels_d == 0).sum() == 0 or (labels_d == 1).sum() == 0:
            print(f"[WARN] domain '{d}' is missing one class -- skipped in Fisher transfer score.")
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

    score_matrix = np.full((n, n), np.nan)

    for i, train_domain in enumerate(domains):
        w = directions[train_domain]
        if w is None:
            continue

        for j, test_domain in enumerate(domains):
            mask = (df["dataset"] == test_domain).values
            emb_test = emb_matrix[mask]
            labels_test = df.loc[mask, "label"].values

            proj = emb_test @ w
            proj_real = proj[labels_test == 0]
            proj_fake = proj[labels_test == 1]
            if len(proj_real) == 0 or len(proj_fake) == 0:
                continue

            mean_diff = proj_fake.mean() - proj_real.mean()
            pooled_var = proj_real.var() + proj_fake.var()
            score_matrix[i, j] = float(np.abs(mean_diff) / np.sqrt(pooled_var + 1e-12))

    _save_heatmap(score_matrix, domains, args, "fisher_transfer",
                  xlabel="Test domain", ylabel="Train domain (Fisher axis)")

    return pd.DataFrame(score_matrix, index=domains, columns=domains)

def compute_cross_fisher(emb_matrix, df, args):
    """
    Class-conditional, cross-domain Fisher-style ratio:
      F_cross(A->B) = ||mu_bonafide_A - mu_spoof_B||^2 / (var_bonafide_A + var_spoof_B)
                     + ||mu_spoof_A - mu_bonafide_B||^2 / (var_spoof_A + var_bonafide_B)
    """
    if "dataset" not in df.columns or "label" not in df.columns:
        raise ValueError("compute_cross_fisher requires explicit 'dataset' and 'label' columns.")

    domains = sorted(df["dataset"].unique())
    n = len(domains)

    stats = {}
    for d in domains:
        mask = (df["dataset"] == d).values
        emb_d = emb_matrix[mask]
        labels_d = df.loc[mask, "label"].values
        if (labels_d == 0).sum() == 0 or (labels_d == 1).sum() == 0:
            print(f"[WARN] domain '{d}' is missing one class -- skipped in cross-Fisher.")
            stats[d] = None
            continue
        stats[d] = _domain_class_stats(emb_d, labels_d)

    score_matrix = np.full((n, n), np.nan)

    for i, train_domain in enumerate(domains):
        if stats[train_domain] is None:
            continue
        mu_real_A, mu_fake_A, var_real_A, var_fake_A = stats[train_domain]

        for j, test_domain in enumerate(domains):
            if stats[test_domain] is None:
                continue
            mu_real_B, mu_fake_B, var_real_B, var_fake_B = stats[test_domain]

            term1 = np.sum((mu_real_A - mu_fake_B) ** 2) / (var_real_A + var_fake_B + 1e-12)
            term2 = np.sum((mu_fake_A - mu_real_B) ** 2) / (var_fake_A + var_real_B + 1e-12)
            score_matrix[i, j] = float(term1 + term2)

    _save_heatmap(score_matrix, domains, args, "cross_fisher",
                  xlabel="Test domain", ylabel="Train domain")

    return pd.DataFrame(score_matrix, index=domains, columns=domains)