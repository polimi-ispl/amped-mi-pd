import warnings
from pathlib import Path
from torch.utils.data import DataLoader
import os
from src.args import get_analysis_args, MODEL_CHOICES
from src.utils import seed_everything, get_device, load_config
from src.data_utils import load_and_combine, load_train_domain_df, stratified_subsample, BuildDataset
from src.model_utils import load_model, extract_embeddings
from src.analysis_utils import (compute_simplified_lda_score, compute_fisher_lda_score,
                                compute_direction_alignment, compute_transfer_gap,
                                mahalanobis_qq_plot, compute_mahalanobis_distance)
import pandas as pd
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
import matplotlib.pyplot as plt
import numpy as np


def main(args):
    device = get_device(args.gpu)

    print(f"Model: {args.model}")
    print(f"Test datasets: {args.test_datasets}")
    print(f"Perturbation: {args.perturbation}, params: {args.perturbation_params}\n")

    # MODEL
    model, processor, _, _ = load_model(args.model)
    model = model.to(device)
    args.save_path = os.path.join(args.save_path, f"{args.model}")

    # SOURCE DATA
    source_dfs = {}
    for name in args.test_datasets:
        train_df, _ = load_train_domain_df(name, args)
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

    print(f"\nExtracting {args.model} embeddings (train/source split...")
    source_emb_matrix = extract_embeddings(model, source_loader, device)


    # TARGET DATA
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

    print(f"Extracting {args.model} embeddings (eval/target split)...")
    emb_matrix = extract_embeddings(model, data_loader, device)


    # # LDA ANALYSIS
    # lda_df = compute_lda_transfer_score(source_emb_matrix, source_df, emb_matrix, test_df, args)
    # f_lda_df = compute_fisher_transfer_score(source_emb_matrix, source_df, emb_matrix, test_df, args, shrinkage=0.1)
    # align_df = compute_direction_alignment(source_emb_matrix, source_df, emb_matrix, test_df, args)
    # gap_df = compute_transfer_gap(f_lda_df)  # embedding-free, derived from fisher_transfer
    #
    # for name, matrix_df in [("lda_transfer", lda_df), ("fisher_transfer", f_lda_df),
    #                          ("direction_alignment", align_df), ("transfer_gap", gap_df)]:
    #     out_dir = Path(args.save_path) / name
    #     out_dir.mkdir(parents=True, exist_ok=True)
    #     out_path = out_dir / f"{name}_{args.group_col}_{args.subsample_n}_{args.perturbation}_{len(args.test_datasets)}.csv"
    #     matrix_df.to_csv(out_path)
    #     print(f"Saved {name} matrix -> {out_path}")


    # # MAHALANOBIS QQ TEST
    # qq_dir = Path(args.save_path) / "mahalanobis_qq"
    # qq_dir.mkdir(parents=True, exist_ok=True)
    #
    # train_domains = sorted(source_df["dataset"].unique())
    # for d in train_domains:
    #     mask = (source_df["dataset"] == d).values
    #     emb_d = source_emb_matrix[mask]
    #     labels_d = source_df.loc[mask, "label"].values
    #
    #     mean_d = emb_d.mean(axis=0)
    #     std_d = emb_d.std(axis=0) + 1e-8
    #     emb_d_std = (emb_d - mean_d) / std_d
    #
    #     for class_label, class_name in [(0, "bonafide"), (1, "spoof")]:
    #         if (labels_d == class_label).sum() == 0:
    #             continue
    #         fig, d2 = mahalanobis_qq_plot(
    #             emb_d_std, labels_d, class_label, shrinkage=0.1,
    #             title=f"{args.model} | {d} | {class_name}"
    #         )
    #         fig.savefig(qq_dir / f"{d}_{class_name}.png", dpi=120)
    #         plt.close(fig)


    # MAHALANOBIS DIST ANALYSIS
    mahalanobis_dir = Path(args.save_path) / "mahalanobis_dist"
    mahalanobis_dir.mkdir(parents=True, exist_ok=True)

    train_domains = sorted(source_df["dataset"].unique())
    for d in train_domains:
        mask = (source_df["dataset"] == d).values
        emb_d = source_emb_matrix[mask]
        labels_d = source_df.loc[mask, "label"].values

        print(f"\nComputing mahalanobis distance for {d}...")
        mahalanobis_df = compute_mahalanobis_distance(emb_d, labels_d, emb_matrix, test_df)
        print("Done.")

        print(f"\nNow the validation set...")
        _, val_df_d = load_train_domain_df(d, args)
        print("Done.")

        val_dataset = BuildDataset(val_df_d, processor, args.sampling_rate, args.win_len, deterministic=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size_test, shuffle=False, num_workers=args.n_workers, prefetch_factor=args.prefetch)

        val_emb_matrix = extract_embeddings(model, val_loader, device)
        val_mahalanobis_df = compute_mahalanobis_distance(emb_d, labels_d, val_emb_matrix, val_df_d)

        val_mahalanobis_path = mahalanobis_dir / f"mahalanobis_validation_source-{d}.csv"
        val_mahalanobis_df.to_csv(val_mahalanobis_path, index=False)
        print(f"Saved @ {val_mahalanobis_path}\n")

        mahalanobis_path = mahalanobis_dir / f"mahalanobis_scores_source-{d}.csv"
        mahalanobis_df.to_csv(mahalanobis_path, index=False)
        print(f"Saved @ {mahalanobis_path}\n")



if __name__ == "__main__":

    args = get_analysis_args()
    cfg = load_config("config/local.yaml")

    for k, v in cfg.items():
        setattr(args, k, v)

    seed_everything(args.seed)

    # Automatized over all backbones, just leave a random model name to the CLI and it will run all of them.
    base_save_path = args.save_path
    for model in MODEL_CHOICES:
        args.model = model
        args.save_path = base_save_path
        main(args)