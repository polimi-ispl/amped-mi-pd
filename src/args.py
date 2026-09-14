"""
Central place for CLI arguments.
"""
import argparse


MODEL_CHOICES = ["w2v-base", "w2v-large",
                 "xlsr",
                 "wavlm-base", "wavlm-large",
                 "hubert-base"]

# Names to pass to --train_datasets
DATASET_CHOICES = [
    "asvspoof19",
    "asvspoof5",
    "spoofceleb",
    "diffssd",
    "for",
    "in_the_wild",
    "mlaad",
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

    # Data
    p.add_argument("--val_size", type=float, default=0.1)
    p.add_argument("--max_train_size", type=int, default=None,
                    help="Subsample each dataset's (train+dev) pool down to this many "
                         "rows before the train/val split.")

    p.add_argument("--n_workers", type=int, default=4)
    p.add_argument("--prefetch", type=int, default=2)

    # I/O
    p.add_argument("--save_path", type=str, default="./outputs_new",
                    help="Root directory for checkpoints, plots, logs")

    # Dataset roots
    p.add_argument("--asv19_root", type=str, default=None, help="Path to ASVspoof2019 LA")
    p.add_argument("--asv5_root", type=str, default=None, help="Path to ASVspoof5")
    p.add_argument("--spoofceleb_root", type=str, default=None, help="Path to SpoofCeleb")

    p.add_argument("--in_the_wild_root", type=str, default=None, help="Path to In The Wild")
    p.add_argument("--mlaad_fake_root", type=str, default=None, help="Path to MLAAD")
    p.add_argument("--mlaad_real_root", type=str, default=None, help="Path to M-AILABS")
    p.add_argument("--diffssd_root", type=str, default=None, help="Path to DiffSSD")
    p.add_argument('--mod_diffssd_csv', action='store_true')
    p.add_argument('--for_root', type=str, default=None, help="Path to FakeOrReal original wavs")

    return p


def get_train_args():
    parser = argparse.ArgumentParser(parents=[base_parser()], description="Train")

    parser.add_argument("--train_datasets", type=str, nargs="+", default="asvspoof19", choices=DATASET_CHOICES)

    parser.add_argument("--batch_size_train", type=int, default=64)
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

    parser.add_argument("--freeze", type=str, default="backbone",
                         choices=["none", "feature_extractor", "backbone"],
                         help="none: fine-tune everything. "
                              "feature_extractor: freeze only the CNN front-end. "
                              "backbone: freeze all of wav2vec2, train head only.")

    parser.add_argument("--nb_epochs", type=int, default=100)
    parser.add_argument("--early_stopping", type=int, default=10)

    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints")
    parser.add_argument("--resume", type=str, default=None,
                         help="Path to a checkpoint to resume training from")

    return parser.parse_args()


def get_analysis_args():
    parser = argparse.ArgumentParser(parents=[base_parser()], description="Analyze")

    parser.add_argument("--batch_size_test", type=int, default=128)

    parser.add_argument("--test_datasets", type=str, nargs="+", default=["asvspoof19"])

    parser.add_argument("--group_col", type=str, default="dataset",
                         help="Column used to group samples for analysis.")

    parser.add_argument("--subsample_n", type=int, default=None,
                         help="Cap samples per group (args.group_col) for faster exploratory runs.")

    parser.add_argument("--distance_metric", type=str, default="euclidean", choices=["euclidean", "cosine"],
                         help="Distance metric for RQ1 geometry metrics (NN-divergence, KMD, MMD). Does not affect the RQ3 Fisher-LDA family "
                              "which is covariance/projection-based, not distance-based.")

    parser.add_argument("--perturbation", type=str, default="none",
                        choices=["none", "mp3", "aac", "opus", "white-noise", "colored-noise", "bandpass", "lowpass", "highpass"],
                        help="Perturbation to apply to the audio before extracting embeddings.")

    parser.add_argument("--perturbation_params", type=str, default="{}", nargs="+",
                        help="Perturbation parameters. In the YAML config, provide this as a native mapping "
                          "(e.g. mp3 -> 'bitrate: 32k' / "
                          "aac -> 'bitrate: 32k' / "
                          "opus -> 'bitrate: 32k' / "
                          "white-noise -> 'snr-db: 10' / "
                          "colored-noise -> 'color: pink' / 'snr-db: 10' / "
                          "bandpass -> 'lowcut: 300' / 'highcut: 3400' / 'order: 5' "
                          "lowpass -> 'cutoff: 3000' / 'order: 5' "
                          "highpass -> 'cutoff: 300' / 'order: 5' "
                          "under 'perturbation_params:'). ")

    parser.add_argument( "--perturbation_datasets", nargs="+", default=None,
                         help="Datasets on which to apply perturbation")

    return parser.parse_args()


def get_eval_args():
    parser = argparse.ArgumentParser(parents=[base_parser()], description="Evaluate")

    parser.add_argument("--batch_size_test", type=int, default=128)

    parser.add_argument("--test_datasets", type=str, nargs="+", default=["asvspoof19"],
                         help="Dataset names as registered in DATASET_REGISTRY.")

    parser.add_argument("--checkpoint_path", type=str, default=None,
                         help="Path to the fine-tuned checkpoint to evaluate.")

    return parser.parse_args()