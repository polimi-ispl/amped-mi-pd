"""
LDA-based geometric probes of a frozen embedding space (paper, Sec. 2).

All functions take:
    source_emb, source_df: embeddings/df of the TRAIN splits (source domains A).
    target_emb, target_df: embeddings/df of the EVAL splits (target domains B).
Both dataframes must have explicit 'dataset' and 'label' columns (0 = real, 1 = fake).
Each returns a DataFrame with index = source domain, columns = target domain.
"""

import numpy as np
import pandas as pd

from src.utils import compute_eer


# ---------------------------------- Helpers ---------------------------------- #

def _check_columns(source_df, target_df):
    for name, d in [("source_df", source_df), ("target_df", target_df)]:
        if "dataset" not in d.columns or "label" not in d.columns:
            raise ValueError(f"Explicit 'dataset' and 'label' columns are required in {name}.")


def _class_centroids(embeddings, labels):
    """Returns (mu_real, mu_fake)."""
    mu_real = embeddings[labels == 0].mean(axis=0)
    mu_fake = embeddings[labels == 1].mean(axis=0)
    return mu_real, mu_fake


def _pooled_within_class_scatter(embeddings, labels, shrinkage=0.1):
    """Pooled within-class covariance, shrunk toward a scaled identity (Eq. 2)."""
    mu_real, mu_fake = _class_centroids(embeddings, labels)
    resid = np.vstack([embeddings[labels == 0] - mu_real, embeddings[labels == 1] - mu_fake])
    n, d = resid.shape
    cov = (resid.T @ resid) / max(n - 1, 1)
    target = np.eye(d) * (np.trace(cov) / d)
    return (1 - shrinkage) * cov + shrinkage * target


def _fisher_direction(emb, labels, shrinkage=0.1):
    """
    Unit-norm Fisher discriminant direction (Eq. 3) of already standardized embeddings:
        w = Sigma_reg^-1 (mu_fake - mu_real) / ||.||
    Returns None if a class is missing or the direction is degenerate.
    """
    if (labels == 0).sum() == 0 or (labels == 1).sum() == 0:
        return None

    mu_real, mu_fake = _class_centroids(emb, labels)
    Sw = _pooled_within_class_scatter(emb, labels, shrinkage=shrinkage)
    try:
        w = np.linalg.solve(Sw, mu_fake - mu_real)
    except np.linalg.LinAlgError:
        return None

    norm = np.linalg.norm(w)
    if norm < 1e-12:
        return None
    return w / norm


def _domain(emb, df, domain):
    mask = (df["dataset"] == domain).values
    return emb[mask], df.loc[mask, "label"].values


# ---------------------------------- Probes ---------------------------------- #

def compute_ss_eer(source_emb, source_df, target_emb, target_df, shrinkage=0.1):
    """
    Statistical EER, SS-EER(A, B): EER of the target embeddings projected onto the
    source Fisher direction w_A (Eq. 1 with w = w_A). All embeddings are standardized
    with the source training statistics.
    """
    _check_columns(source_df, target_df)
    train_domains = sorted(source_df["dataset"].unique())
    test_domains = sorted(target_df["dataset"].unique())

    score_matrix = np.full((len(train_domains), len(test_domains)), np.nan)

    for i, a in enumerate(train_domains):
        emb_a, labels_a = _domain(source_emb, source_df, a)
        mean_a = emb_a.mean(axis=0)
        std_a = emb_a.std(axis=0) + 1e-8

        w_a = _fisher_direction((emb_a - mean_a) / std_a, labels_a, shrinkage=shrinkage)
        if w_a is None:
            print(f"[WARN] could not compute Fisher direction for '{a}' -- skipped.")
            continue

        for j, b in enumerate(test_domains):
            emb_b, labels_b = _domain(target_emb, target_df, b)
            if (labels_b == 0).sum() == 0 or (labels_b == 1).sum() == 0:
                continue
            proj = ((emb_b - mean_a) / std_a) @ w_a
            score_matrix[i, j], _ = compute_eer(labels_b, proj)

    return pd.DataFrame(score_matrix, index=train_domains, columns=test_domains)


def compute_direction_alignment(source_emb, source_df, target_emb, target_df, shrinkage=0.1):
    """
    Direction alignment, align(A, B) = w_A . w_B (Eq. 4), the cosine similarity of the
    two unit-norm directions. The target direction w_B is
    estimated on B's embeddings standardized with A's statistics, so that both
    directions live in the same coordinate system.
    """
    _check_columns(source_df, target_df)
    train_domains = sorted(source_df["dataset"].unique())
    test_domains = sorted(target_df["dataset"].unique())

    score_matrix = np.full((len(train_domains), len(test_domains)), np.nan)

    for i, a in enumerate(train_domains):
        emb_a, labels_a = _domain(source_emb, source_df, a)
        mean_a = emb_a.mean(axis=0)
        std_a = emb_a.std(axis=0)
        std_a[std_a < 1e-12] = 1.0  # guard against degenerate dims

        w_a = _fisher_direction((emb_a - mean_a) / std_a, labels_a, shrinkage=shrinkage)
        if w_a is None:
            print(f"[WARN] could not compute source Fisher direction for '{a}' -- skipped.")
            continue

        for j, b in enumerate(test_domains):
            emb_b, labels_b = _domain(target_emb, target_df, b)
            w_b = _fisher_direction((emb_b - mean_a) / std_a, labels_b, shrinkage=shrinkage)
            if w_b is None:
                print(f"[WARN] could not compute target Fisher direction for '{b}' (source '{a}') -- skipped.")
                continue
            score_matrix[i, j] = float(np.dot(w_a, w_b))

    return pd.DataFrame(score_matrix, index=train_domains, columns=test_domains)


def compute_transfer_gap(ss_eer_df):
    """
    Transfer gap, gap(A->B) = SS-EER(A, A) - SS-EER(A, B) (Eq. 5).
    Embedding-free: derived from the SS-EER matrix.
    """
    gap = pd.DataFrame(index=ss_eer_df.index, columns=ss_eer_df.columns, dtype=float)

    for a in ss_eer_df.index:
        if a not in ss_eer_df.columns:
            print(f"[WARN] '{a}' has no in-domain SS-EER -- gap left as NaN for this row.")
            continue
        gap.loc[a, :] = ss_eer_df.loc[a, a] - ss_eer_df.loc[a, :]

    return gap
