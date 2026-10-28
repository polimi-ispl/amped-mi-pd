"""
Central place for CLI arguments.

Defaults are read from a YAML config (default: config/local.yaml, see config/example.yaml);
any flag passed on the command line takes precedence over the config.
"""
import argparse
import os

import yaml

from src.utils import load_config


MODEL_CHOICES = ["w2v-base", "w2v-large",
                 "xlsr",
                 "wavlm-base", "wavlm-large",
                 "hubert-base"]

# Corpora with a train split (source domains)
TRAIN_DATASET_CHOICES = ["asvspoof19", "asvspoof5", "spoofceleb", "diffssd", "for"]

# All corpora (target domains)
DATASET_CHOICES = TRAIN_DATASET_CHOICES + ["in_the_wild", "mlaad"]

PERTURBATION_CHOICES = ["none", "mp3", "aac", "opus", "white_noise", "colored_noise",
                        "bandpass", "lowpass", "highpass"]


def base_parser():
    p = argparse.ArgumentParser(add_help=False)

    p.add_argument("--config", type=str, default="config/local.yaml")

    # Reproducibility / hardware
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, default=-1,
                    help="-1: auto-select least-used GPU, -2: force CPU, N: use GPU index N")

    # Backbones (scripts 2 and 3 loop over all of them)
    p.add_argument("--models", type=str, nargs="+", default=MODEL_CHOICES, choices=MODEL_CHOICES)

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
    p.add_argument("--save_path", type=str, default="./outputs",
                    help="Root directory for raw outputs (EER and geometry matrices)")
    p.add_argument("--checkpoint_dir", type=str, default="./checkpoints")

    # Dataset roots
    p.add_argument("--asv19_root", type=str, default=None, help="Path to ASVspoof2019 LA")
    p.add_argument("--asv5_root", type=str, default=None, help="Path to ASVspoof5")
    p.add_argument("--spoofceleb_root", type=str, default=None, help="Path to SpoofCeleb")
    p.add_argument("--in_the_wild_root", type=str, default=None, help="Path to In The Wild")
    p.add_argument("--mlaad_fake_root", type=str, default=None, help="Path to MLAAD")
    p.add_argument("--mlaad_real_root", type=str, default=None, help="Path to M-AILABS")
    p.add_argument("--diffssd_root", type=str, default=None, help="Path to DiffSSD")
    p.add_argument("--mod_diffssd_csv", action="store_true",
                    help="Remap DiffSSD real-speech paths to local copies (site-specific)")
    p.add_argument("--for_root", type=str, default=None, help="Path to FakeOrReal original wavs")

    return p


def _parse(parser):
    """Uses the YAML config as defaults, so that CLI flags override it."""
    pre_args, _ = parser.parse_known_args()
    if os.path.exists(pre_args.config):
        parser.set_defaults(**load_config(pre_args.config))
    return parser.parse_args()


def get_train_args():
    parser = argparse.ArgumentParser(parents=[base_parser()], description="Train linear probes")

    parser.add_argument("--model", type=str, default="w2v-base", choices=MODEL_CHOICES)
    parser.add_argument("--train_dataset", type=str, default="asvspoof19", choices=TRAIN_DATASET_CHOICES)

    parser.add_argument("--batch_size_train", type=int, default=64)
    parser.add_argument("--batch_size_val", type=int, default=64)

    parser.add_argument("--learning_rate", type=float, default=1e-4,
                         help="LR for the classification head (and backbone, "
                              "unless --backbone_lr is set)")
    parser.add_argument("--backbone_lr", type=float, default=None,
                         help="Separate LR for the backbone. "
                              "Defaults to learning_rate / 100 if fine-tuning.")
    parser.add_argument("--grad_clip", type=float, default=1.0,
                         help="Max grad norm. Set <=0 to disable.")

    parser.add_argument("--freeze", type=str, default="backbone",
                         choices=["none", "feature_extractor", "backbone"],
                         help="none: fine-tune everything. "
                              "feature_extractor: freeze only the CNN front-end. "
                              "backbone: freeze the whole backbone, train the head only (linear probe, as in the paper).")

    parser.add_argument("--nb_epochs", type=int, default=100)
    parser.add_argument("--early_stopping", type=int, default=10)
    parser.add_argument("--resume", type=str, default=None,
                         help="Path to a checkpoint to resume training from")

    return _parse(parser)


def get_analysis_args():
    parser = argparse.ArgumentParser(parents=[base_parser()], description="LDA analysis of the embedding space")

    parser.add_argument("--batch_size_test", type=int, default=128)
    parser.add_argument("--test_datasets", type=str, nargs="+", default=DATASET_CHOICES)
    parser.add_argument("--subsample_n", type=int, default=None,
                         help="Stratified subsample size (source pool, and each target corpus).")

    parser.add_argument("--perturbation", type=str, default="none", choices=PERTURBATION_CHOICES,
                        help="Perturbation applied to the target audio before extracting embeddings.")
    parser.add_argument("--perturbation_params", type=str, default="{}",
                        help="Perturbation parameters. In the YAML config, provide this as a native mapping "
                             "under 'perturbation_params:' "
                             "(e.g. mp3/aac/opus -> 'bitrate: 32k' / "
                             "white_noise -> 'snr_db: 10' / "
                             "colored_noise -> 'color: pink', 'snr_db: 10' / "
                             "bandpass -> 'lowcut: 300', 'highcut: 3400', 'order: 5' / "
                             "lowpass, highpass -> 'cutoff: 3000', 'order: 5').")
    parser.add_argument("--perturbation_datasets", nargs="+", default=None,
                        help="Datasets on which to apply the perturbation (default: all targets)")

    args = _parse(parser)
    if isinstance(args.perturbation_params, str):  # passed on the CLI, e.g. '{snr_db: 10}'
        args.perturbation_params = yaml.safe_load(args.perturbation_params)
    return args


def get_eval_args():
    parser = argparse.ArgumentParser(parents=[base_parser()], description="Evaluate linear probes")

    parser.add_argument("--batch_size_test", type=int, default=128)
    parser.add_argument("--train_datasets", type=str, nargs="+", default=TRAIN_DATASET_CHOICES)
    parser.add_argument("--test_datasets", type=str, nargs="+", default=DATASET_CHOICES)
    parser.add_argument("--subsample_n", type=int, default=None,
                         help="Stratified subsample size of each target corpus.")

    return _parse(parser)
