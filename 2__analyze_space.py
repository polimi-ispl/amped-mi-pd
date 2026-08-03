import warnings
from torch.utils.data import DataLoader
import os
from src.args import get_analysis_args
from src.utils import seed_everything, get_device, load_config
from src.data_utils import load_and_combine, subsample_for_analysis, BuildDataset
from src.model_utils import load_model, extract_embeddings
from src.analysis_utils import compute_umap, compute_non_symmetric_divergence, compute_kmd, compute_mmd

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def main(args):
    device = get_device(args.gpu)

    print(f"Model: {args.model}")
    print(f"Test datasets: {args.test_datasets}")
    if args.checkpoint_path:
        print(f"Checkpoint: {args.checkpoint_path} \n")
    else:
        print("No checkpoint given -- using the plain pretrained backbone \n")

    # MODEL
    model, processor, _, _ = load_model(args.model, checkpoint_path=args.checkpoint_path)
    model = model.to(device)
    args.save_path = os.path.join(args.save_path, f"{args.model}")

    # DATA
    test_df = load_and_combine(args.test_datasets, args)
    print(f"Total no. of samples: {len(test_df)}")
    print(f"Total no. of {args.group_col} groups: {test_df[args.group_col].nunique()}\n")

    if args.subsample_n is not None:
        test_df = subsample_for_analysis(
            test_df, args.subsample_n,
            group_col=args.group_col,
            seed=args.seed,
        )
        print(f"Subsampled to {len(test_df)} samples across {test_df[args.group_col].nunique()} groups\n")

    print(f"Perturbation: {args.perturbation}, params: {args.perturbation_params}\n")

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
    compute_non_symmetric_divergence(emb_matrix, test_df, args)
    compute_kmd(emb_matrix, test_df, args)
    compute_mmd(emb_matrix, test_df, args)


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