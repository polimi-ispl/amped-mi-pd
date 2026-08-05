import warnings
from pathlib import Path
from torch.utils.data import DataLoader
import os
from src.args import get_analysis_args
from src.utils import seed_everything, get_device, load_config
from src.data_utils import load_and_combine, stratified_subsample, BuildDataset
from src.model_utils import load_model, extract_embeddings
from src.analysis_utils import compute_umap, compute_non_symmetric_divergence, compute_kmd, compute_mmd
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def main(args):
    device = get_device(args.gpu)

    print(f"Model: {args.model}")
    print(f"Test datasets: {args.test_datasets}")
    print(f"Perturbation: {args.perturbation}, params: {args.perturbation_params}\n")
    if args.checkpoint_path:
        print(f"Checkpoint: {args.checkpoint_path} \n")
    else:
        print("No checkpoint given -- using the plain pretrained backbone.")

    # MODEL
    model, processor, _, _ = load_model(args.model, checkpoint_path=args.checkpoint_path)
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

    # ANALYSIS
    compute_umap(emb_matrix, test_df, args)
    div_df = compute_non_symmetric_divergence(emb_matrix, test_df, args)
    _, kmd_df = compute_kmd(emb_matrix, test_df, args)
    mmd_df = compute_mmd(emb_matrix, test_df, args)

    for name, matrix_df in [("divergence", div_df), ("kmd", kmd_df), ("mmd", mmd_df)]:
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
    main(args)