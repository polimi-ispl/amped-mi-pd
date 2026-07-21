"""
Central place for CLI arguments.
"""
import argparse


MODEL_CHOICES = ["w2v-base", "w2v-large", "xlsr"]

# Names to pass to --train_datasets / --test_datasets.
DATASET_CHOICES = [
    "asvspoof19",
    "asvspoof5",
    "in_the_wild",
    # "mlaad",
    # "diffssd",
]


def base_parser():
    p = argparse.ArgumentParser(add_help=False)

    # Reproducibility / hardware
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, default=-1,
                    help="-1: auto-select least-used GPU, -2: force CPU, N: use GPU index N")

    # Backbone
    p.add_argument("--model", type=str, default="w2v-base", choices=MODEL_CHOICES)

    # Audio front-end
    p.add_argument("--sampling_rate", type=int, default=16000)
    p.add_argument("--win_len", type=int, default=64000,
                    help="Fixed audio window length in samples (4s @ 16kHz)")

    # Dataloader
    p.add_argument("--n_workers", type=int, default=4)
    p.add_argument("--prefetch", type=int, default=2)

    # I/O
    p.add_argument("--save_path", type=str, default="./outputs",
                    help="Root directory for checkpoints, plots, logs")

    # Dataset roots
    p.add_argument("--asv19_root", type=str, default=None, help="Path to ASVspoof2019 LA")
    p.add_argument("--asv5_root", type=str, default=None, help="Path to ASVspoof5")
    p.add_argument("--in_the_wild_root", type=str, default=None, help="Path to In The Wild")


    p.add_argument("--mlaad_fake_root", type=str, default=None, help="Path to MLAAD")
    p.add_argument("--mlaad_real_root", type=str, default=None, help="Path to M-AILABS")



    return p


def get_train_args():
    parser = argparse.ArgumentParser(parents=[base_parser()],
                                       description="Train")

    parser.add_argument("--train_datasets", type=str, nargs="+", default=["mlaad"],
                         choices=DATASET_CHOICES)
    parser.add_argument("--val_size", type=float, default=0.1)
    parser.add_argument("--test_size", type=float, default=0.2)

    parser.add_argument("--batch_size_train", type=int, default=32)
    parser.add_argument("--batch_size_val", type=int, default=64)

    parser.add_argument("--learning_rate", type=float, default=1e-4,
                         help="LR for the classification head (and backbone, "
                              "unless --backbone_lr is set)")
    parser.add_argument("--backbone_lr", type=float, default=None,
                         help="Separate LR for the wav2vec2 backbone. "
                              "Defaults to learning_rate / 100 if fine-tuning.")
    parser.add_argument("--grad_clip", type=float, default=1.0,
                         help="Max grad norm; wav2vec2 fine-tuning is unstable "
                              "without this. Set <=0 to disable.")

    parser.add_argument("--freeze", type=str, default="feature_extractor",
                         choices=["none", "feature_extractor", "backbone"],
                         help="none: fine-tune everything (risky, see README). "
                              "feature_extractor: freeze only the CNN front-end "
                              "(recommended default for fine-tuning). "
                              "backbone: freeze all of wav2vec2, train head only "
                              "(linear probe, closest to the CLIP-paper setting).")

    parser.add_argument("--nb_epochs", type=int, default=50)
    parser.add_argument("--early_stopping", type=int, default=10)

    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints")
    parser.add_argument("--resume", type=str, default=None,
                         help="Path to a checkpoint to resume training from")

    return parser.parse_args()


def get_analysis_args():
    parser = argparse.ArgumentParser(parents=[base_parser()],
                                       description="Analyze")

    parser.add_argument("--test_datasets", type=str, nargs="+", default=["mlaad"],
                         choices=DATASET_CHOICES)
    parser.add_argument("--batch_size_test", type=int, default=128)

    parser.add_argument("--checkpoint_path", type=str, default=None,
                         help="Path to a fine-tuned checkpoint. If omitted, "
                              "embeddings are extracted from the plain "
                              "pretrained backbone.")

    parser.add_argument("--subsample_n", type=int, default=None,
                         help="Cap samples per group (args.group_col) for faster exploratory runs.")
    parser.add_argument("--group_col", type=str, default="dataset",
                         help="Column used to group samples for analysis (e.g. 'generator' or 'dataset')")

    parser.add_argument("--ref_sources", type=str, nargs=2, default=None,
                         help="Two references real-real axis for the centroid-angle analysis. "
                              "If omitted, angle analysis is skipped.")
    
    parser.add_argument("--perturbation", type=str, default="none",
                        choices=["none", "mp3", "white_noise", "colored_noise", "telephone"],
                        help="Perturbation to apply to the audio before extracting embeddings.")
    parser.add_argument("--perturbation_params", type=str, default="{}",
                        help="Perturbation parameters. In the YAML config, provide this as a native mapping "
                          "(e.g. mp3 -> 'bitrate: 32k' / "
                          "white_noise -> 'snr_db: 10' / "
                          "colored_noise -> 'color: pink' / 'snr_db: 10' / "
                          "telephone -> 'lowcut: 300' / 'highcut: 3400' / 'order: 5' "
                          "under 'perturbation_params:'). ")

    return parser.parse_args()