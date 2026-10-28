"""
Statistical (LDA) probe of the frozen embedding space, for every backbone:
SS-EER, direction alignment and transfer gap between every source and target corpus.

Writes, per backbone, one (source x target) matrix per quantity:
    {save_path}/{model}/{ss_eer,direction_alignment,transfer_gap}_{perturbation tag}.csv
"""

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from pathlib import Path
import pandas as pd
from torch.utils.data import DataLoader

from src.args import get_analysis_args
from src.utils import seed_everything, get_device
from src.data_utils import load_and_combine, load_train_domain_df, stratified_subsample, BuildDataset
from src.model_utils import load_model, extract_embeddings
from src.analysis_utils import compute_ss_eer, compute_direction_alignment, compute_transfer_gap


PERTURBATION_PARAM_KEYS = {
    "mp3": ["bitrate"], "aac": ["bitrate"], "opus": ["bitrate"],
    "white_noise": ["snr_db"], "colored_noise": ["color", "snr_db"],
    "bandpass": ["lowcut", "highcut"], "lowpass": ["cutoff"], "highpass": ["cutoff"],
}


def perturbation_tag(args):
    """'none', or e.g. 'white_noise_snr_db-10', so different perturbation strengths do not overwrite each other."""
    if args.perturbation == "none":
        return "none"
    params = args.perturbation_params or {}
    return "_".join([args.perturbation] + [f"{k}-{params[k]}" for k in PERTURBATION_PARAM_KEYS[args.perturbation]])


def main(model_name, args, device):

    print(f"Model: {model_name}")
    print(f"Test datasets: {args.test_datasets}")
    print(f"Perturbation: {args.perturbation}, params: {args.perturbation_params}\n")

    # MODEL
    model, processor, _, _ = load_model(model_name)
    model = model.to(device)

    # SOURCE DATA (train splits, clean)
    source_dfs = {}
    for name in args.test_datasets:
        train_df, _ = load_train_domain_df(name, args)
        if train_df is not None:
            source_dfs[name] = train_df

    if len(source_dfs) == 0:
        raise RuntimeError("No corpus with a train split found among test_datasets.")

    source_df = pd.concat(source_dfs.values(), ignore_index=True)
    if args.subsample_n is not None:
        source_df = stratified_subsample(source_df, args.subsample_n, seed=42, strat_col="generator").reset_index(drop=True)

    source_dataset = BuildDataset(source_df, processor, args.sampling_rate, args.win_len, deterministic=True)
    source_loader = DataLoader(source_dataset, batch_size=args.batch_size_test, shuffle=False,
                                num_workers=args.n_workers, prefetch_factor=args.prefetch)

    print(f"\nExtracting {model_name} embeddings (train/source split)...")
    source_emb_matrix = extract_embeddings(model, source_loader, device)

    # TARGET DATA (eval splits, optionally perturbed)
    test_df = {}
    for name in args.test_datasets:
        df = load_and_combine([name], args)
        if args.subsample_n is not None:
            df = stratified_subsample(df, args.subsample_n, seed=42).reset_index(drop=True)
        test_df[name] = df

    test_df = pd.concat(test_df.values(), ignore_index=True)

    dataset = BuildDataset(test_df, processor, args.sampling_rate, args.win_len, deterministic=True,
                           perturbation=args.perturbation, perturbation_params=args.perturbation_params,
                           perturbation_datasets=args.perturbation_datasets)
    data_loader = DataLoader(dataset, batch_size=args.batch_size_test, shuffle=False,
                             num_workers=args.n_workers, prefetch_factor=args.prefetch)

    print(f"Extracting {model_name} embeddings (eval/target split)...")
    emb_matrix = extract_embeddings(model, data_loader, device)

    # LDA ANALYSIS
    ss_eer_df = compute_ss_eer(source_emb_matrix, source_df, emb_matrix, test_df, shrinkage=0.1)
    align_df = compute_direction_alignment(source_emb_matrix, source_df, emb_matrix, test_df, shrinkage=0.1)
    gap_df = compute_transfer_gap(ss_eer_df)

    out_dir = Path(args.save_path) / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = perturbation_tag(args)
    for name, matrix_df in [("ss_eer", ss_eer_df), ("direction_alignment", align_df), ("transfer_gap", gap_df)]:
        out_path = out_dir / f"{name}_{tag}.csv"
        matrix_df.to_csv(out_path)
        print(f"Saved {name} matrix -> {out_path}")


if __name__ == "__main__":
    args = get_analysis_args()
    seed_everything(args.seed)
    device = get_device(args.gpu)

    for model_name in args.models:
        main(model_name, args, device)
