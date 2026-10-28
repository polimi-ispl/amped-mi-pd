from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import roc_curve

# ---------------------------------- Helper functions ---------------------------------- #
def _save_heatmap(matrix, names, args, subdir, xlabel, ylabel, cmap="viridis", row_labels=None, dist_metric=None):
    """
    names: column labels (test/target domains).
    row_labels: row labels (train/source domains). If None, assumed same as
        `names` (square matrix case, e.g. KMD/MMD between corpora).
    dist_metric: optional distance-metric label (e.g. "euclidean"/"cosine")
        shown in the title for distance-based metrics (KMD/MMD/divergence).
    """
    row_names = row_labels if row_labels is not None else names
    n_cols = len(names)
    n_rows = len(row_names)
    plt.figure(figsize=(max(8, n_cols), max(6, n_rows * 0.75)))
    sns.heatmap(matrix, xticklabels=names, yticklabels=row_names, cmap=cmap,
                 square=(row_labels is None), annot=True, fmt=".3f", annot_kws={"size": 6})
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    title = f"Metric: {subdir.upper()}"
    if dist_metric is not None:
        title += f" ({dist_metric})"
    plt.title(title)
    plt.tight_layout()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.save_path) / subdir
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{timestamp}.pdf"
    plt.savefig(output_path, format="pdf")
    plt.close()
    print(f"{subdir} heatmap saved @ {output_path}\n")

def _class_centroids(embeddings, labels):
    """Returns (mu_bonafide, mu_spoof) centroids. label: 0=bonafide, 1=spoof."""
    mu_real = embeddings[labels == 0].mean(axis=0)
    mu_fake = embeddings[labels == 1].mean(axis=0)
    return mu_real, mu_fake

def _pooled_within_class_scatter(embeddings, labels, shrinkage=0.1):
    """
    Regularized (shrinkage) pooled within-class covariance.
    """
    mu_real = embeddings[labels == 0].mean(axis=0)
    mu_fake = embeddings[labels == 1].mean(axis=0)
    resid = np.vstack([embeddings[labels == 0] - mu_real, embeddings[labels == 1] - mu_fake])
    n, d = resid.shape # n = tot no. of embeddings; d = no. of embedding dimensions
    cov = (resid.T @ resid) / max(n - 1, 1) # sample covariance matrix (d × d); max(n-1, 1) avoids division by 0
    target = np.eye(d) * (np.trace(cov) / d)  # target = covariance matrix if the space was isotropic
    return (1 - shrinkage) * cov + shrinkage * target  # push covariance matrix towards isotropy a little

# ---------------------------------- Geometry Metrics ---------------------------------- #

def compute_simplified_lda_score(source_emb, source_df, target_emb, target_df, args):
    """
    Directional, class-conditional geometry score.

    Args:
        source_emb, source_df: embeddings/df from TRAIN splits only, used to derive discriminant directions.
        target_emb, target_df: embeddings/df from EVAL splits, used to score transfer.

    Returns a DataFrame (index=train_domain [source-only], columns=test_domain [all domains]).
    """
    for name, d in [("source_df", source_df), ("target_df", target_df)]:
        if "dataset" not in d.columns or "label" not in d.columns:
            raise ValueError(f"compute_lda_transfer_score requires explicit 'dataset' and 'label' columns in {name}.")

    train_domains = sorted(source_df["dataset"].unique())
    test_domains = sorted(target_df["dataset"].unique())

    # Precompute discriminant direction from the TRAIN split of each source domain.
    directions = {}
    domain_stats = {}

    for d in train_domains:
        mask = (source_df["dataset"] == d).values
        emb_d = source_emb[mask]
        labels_d = source_df.loc[mask, "label"].values

        # Standardization params
        mean_d = emb_d.mean(axis=0)
        std_d = emb_d.std(axis=0) + 1e-8
        emb_d = (emb_d - mean_d) / std_d
        domain_stats[d] = (mean_d, std_d)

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
        mean_d, std_d = domain_stats[train_domain]
        if w is None:
            continue

        for j, test_domain in enumerate(test_domains):
            mask = (target_df["dataset"] == test_domain).values
            # emb_test = target_emb[mask]
            emb_test = (target_emb[mask] - mean_d) / std_d
            labels_test = target_df.loc[mask, "label"].values

            proj = emb_test @ w
            proj_real = proj[labels_test == 0]
            proj_fake = proj[labels_test == 1]
            if len(proj_real) == 0 or len(proj_fake) == 0:
                continue

            # # OPT 1) Transfer Score
            # mean_diff = proj_fake.mean() - proj_real.mean()
            # pooled_var = proj_real.var() + proj_fake.var()
            # score_matrix[i, j] = float(np.abs(mean_diff) / np.sqrt(pooled_var + 1e-12))

            # OPT 2) Projection EER
            fpr, tpr, thresholds = roc_curve(labels_test, proj, pos_label=1)
            fnr = 1 - tpr
            idx = np.nanargmin(np.abs(fpr - fnr))
            eer = (fpr[idx] + fnr[idx]) / 2
            score_matrix[i, j] = eer

    _save_heatmap(score_matrix, test_domains, args, "lda_transfer",
                   xlabel="Test domain (eval split)", ylabel="Train domain (train split, discriminant axis)",
                   row_labels=train_domains)

    return pd.DataFrame(score_matrix, index=train_domains, columns=test_domains)

def compute_fisher_lda_score(source_emb, source_df, target_emb, target_df, args, shrinkage=0.1):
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
    domain_stats = {}

    for d in train_domains:
        mask = (source_df["dataset"] == d).values
        emb_d = source_emb[mask]
        labels_d = source_df.loc[mask, "label"].values

        # Standardization params
        mean_d = emb_d.mean(axis=0)
        std_d = emb_d.std(axis=0) + 1e-8
        emb_d = (emb_d - mean_d) / std_d
        domain_stats[d] = (mean_d, std_d)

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
        mean_d, std_d = domain_stats[train_domain]
        if w is None:
            continue

        for j, test_domain in enumerate(test_domains):
            mask = (target_df["dataset"] == test_domain).values
            # emb_test = target_emb[mask]
            emb_test = (target_emb[mask] - mean_d) / std_d
            labels_test = target_df.loc[mask, "label"].values

            proj = emb_test @ w  # matmul(emb_test, w)
            proj_real = proj[labels_test == 0]
            proj_fake = proj[labels_test == 1]
            if len(proj_real) == 0 or len(proj_fake) == 0:
                continue

            # # OPT 1) Transfer Score
            # mean_diff = proj_fake.mean() - proj_real.mean()
            # pooled_var = proj_real.var() + proj_fake.var()
            # score_matrix[i, j] = float(np.abs(mean_diff) / np.sqrt(pooled_var + 1e-12))

            # OPT 2) Projection EER
            fpr, tpr, thresholds = roc_curve(labels_test, proj, pos_label=1)
            fnr = 1 - tpr
            idx = np.nanargmin(np.abs(fpr - fnr))
            eer = (fpr[idx] + fnr[idx]) / 2
            score_matrix[i, j] = eer

    _save_heatmap(score_matrix, test_domains, args, "fisher_transfer",
                  xlabel="Test domain (eval split)", ylabel="Train domain (train split, Fisher axis)",
                  row_labels=train_domains)

    return pd.DataFrame(score_matrix, index=train_domains, columns=test_domains)

def compute_mahalanobis_distance(emb_d, labels_d, target_emb, target_df):
    '''
    min_dist:
      absolute distance from the closest class centroid.
      High -> point is far from the training domain.

    diff:
      absolute difference between distances to the two class centroids.
      Low  -> point is ambiguous between the two classes.
      High -> point is clearly closer to one class.
    '''

    # Standardization params
    mean_d = emb_d.mean(axis=0)
    std_d = emb_d.std(axis=0) + 1e-8
    emb_d_std = (emb_d - mean_d) / std_d

    # Compute class-conditional statistics.
    mean_real, mean_fake = _class_centroids(emb_d_std, labels_d)

    # Pooled within-class covariance
    cov = _pooled_within_class_scatter(emb_d_std, labels_d, shrinkage=0.1)
    # Inverse covariance
    precision = np.linalg.inv(cov)

    # Standardize ALL target embeddings using SOURCE-domain statistics
    emb_test = (target_emb - mean_d) / std_d

    # Mahalanobis distances to the two class centroids
    diff_real = emb_test - mean_real
    diff_fake = emb_test - mean_fake

    d_real = np.sqrt(np.maximum(0, np.einsum("ij,jk,ik->i", diff_real, precision, diff_real)))
    d_fake = np.sqrt(np.maximum(0, np.einsum("ij,jk,ik->i", diff_fake, precision, diff_fake)))

    # Min and Dist values
    min_dist = np.minimum(d_real, d_fake)
    diff = np.abs(d_real - d_fake)

    # Optional: predicted class
    predicted_class = np.where(d_real <= d_fake, 0,1)

    # Put everything in a dataframe so that the thresholds can be applied later without recomputing the distances.
    mahalanobis_df = target_df.copy().reset_index(drop=True)

    mahalanobis_df["d_real"] = d_real
    mahalanobis_df["d_fake"] = d_fake
    mahalanobis_df["min_dist"] = min_dist
    mahalanobis_df["diff"] = diff
    mahalanobis_df["predicted_class"] = predicted_class

    return mahalanobis_df

# ---------------------------------- LDA Analysis ---------------------------------- #

def compute_direction_alignment(source_emb, source_df, target_emb, target_df, args, shrinkage=0.1):
    for name, d in [("source_df", source_df), ("target_df", target_df)]:
        if "dataset" not in d.columns or "label" not in d.columns:
            raise ValueError(f"compute_direction_alignment requires explicit 'dataset' and 'label' columns in {name}.")

    train_domains = sorted(source_df["dataset"].unique())
    test_domains = sorted(target_df["dataset"].unique())

    def _domain_stats(emb, df, domain):
        mask = (df["dataset"] == domain).values
        emb_d = emb[mask]
        mean = emb_d.mean(axis=0)
        std = emb_d.std(axis=0)
        std[std < 1e-12] = 1.0  # guard against degenerate dims
        return mean, std

    def _fisher_direction(emb, df, domain, shrinkage, ref_mean, ref_std):
        mask = (df["dataset"] == domain).values
        emb_d = emb[mask]
        labels_d = df.loc[mask, "label"].values
        if (labels_d == 0).sum() == 0 or (labels_d == 1).sum() == 0:
            return None

        # Standardize with the SOURCE domain's own statistics, matching the
        # SS-EER(A, B) convention: both w_A and w_B live in the same
        # A-standardized coordinate system, so their cosine is meaningful.
        emb_d = (emb_d - ref_mean) / ref_std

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

    score_matrix = np.full((len(train_domains), len(test_domains)), np.nan)

    for i, a in enumerate(train_domains):
        mean_a, std_a = _domain_stats(source_emb, source_df, a)

        w_a = _fisher_direction(source_emb, source_df, a, shrinkage, mean_a, std_a)
        if w_a is None:
            print(f"[WARN] could not compute source Fisher axis for '{a}' -- skipped in direction alignment.")
            continue

        for j, b in enumerate(test_domains):
            # w_b recomputed per source anchor 'a', standardized with a's stats
            w_b = _fisher_direction(target_emb, target_df, b, shrinkage, mean_a, std_a)
            if w_b is None:
                print(f"[WARN] could not compute target Fisher axis for '{b}' relative to source '{a}' -- skipped.")
                continue
            score_matrix[i, j] = float(np.abs(np.dot(w_a, w_b)))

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