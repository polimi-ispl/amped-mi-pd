from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import umap
from tqdm import tqdm


def _group_embeddings(emb_matrix, df, group_col):
    groups = list(df[group_col])
    grouped = defaultdict(list)
    for emb, g in zip(emb_matrix, groups):
        grouped[g].append(emb)
    return {g: np.vstack(v) for g, v in grouped.items()}


def compute_umap(emb_matrix, df, args):
    print("\nTraining UMAP...")
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine",
                          random_state=args.seed, verbose=False)
    embedding_2d = reducer.fit_transform(emb_matrix)

    # groups = list(df[args.group_col])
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


import torch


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
    sns.heatmap(div_matrix, xticklabels=names, yticklabels=names, cmap="bwr",
                 square=True, annot=True, fmt=".2f", annot_kws={"size": 6})
    plt.xlabel(f"Target ({args.group_col})")
    plt.ylabel(f"Source ({args.group_col})")
    plt.tight_layout()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.save_path) / "divergence"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{timestamp}.pdf"
    plt.savefig(output_path, format="pdf")
    plt.close()
    print(f"Divergence matrix saved @ {output_path}\n")

    return pd.DataFrame(div_matrix, index=names, columns=names)


def compute_class_centroids(emb_matrix, df, args):
    """
    Pick two real-real sources as a reference axis, then report
    the angle of every other source's centroid relative
    to that axis. Pass --ref_sources <name1> <name2> to enable.
    """
    grouped = _group_embeddings(emb_matrix, df, args.group_col)
    centroids = {g: emb.mean(axis=0) for g, emb in grouped.items()}

    if not args.ref_sources:
        print("No --ref_sources given, skipping centroid-angle analysis.")
        return centroids

    ref_a, ref_b = args.ref_sources
    if ref_a not in centroids or ref_b not in centroids:
        print(f"Reference sources {args.ref_sources} not found among "
              f"groups {list(centroids.keys())}; skipping angle analysis.")
        return centroids

    ref_axis = centroids[ref_b] - centroids[ref_a]
    ref_axis /= np.linalg.norm(ref_axis)

    angles = {}
    for g, c in centroids.items():
        if g in (ref_a, ref_b):
            angles[g] = 0.0
            continue
        vec = c - centroids[ref_a]
        norm = np.linalg.norm(vec)
        if norm == 0:
            continue
        vec /= norm
        cos_theta = np.clip(np.dot(vec, ref_axis), -1.0, 1.0)
        angles[g] = np.degrees(np.arccos(cos_theta))

    print(f"\nGenerators sorted by angle from the {ref_a}-{ref_b} axis:")
    for g, angle in sorted(angles.items(), key=lambda x: x[1]):
        print(f"  {g}: {angle:.2f} degrees")
    print()

    return centroids