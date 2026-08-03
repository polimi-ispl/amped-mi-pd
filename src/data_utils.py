"""
Dataset loading.

Every loader returns a DataFrame with a fixed schema:
    path      : str  - path to the audio file
    label     : int  - 0 = real/bona fide, 1 = synthetic/spoof
    language  : str
    dataset   : str  - name of the source dataset (e.g. "mlaad", "librispeech")
    generator : str  - fine-grained source: TTS/vocoder system name for fakes,
                        or the dataset name itself for real audio

Add a new dataset by writing a `load_<name>(root, ...) -> pd.DataFrame` function
and registering it in DATASET_REGISTRY.
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from src.perturbations import apply_perturbation


def load_asvspoof19(args, language="en"):
    root = Path(args.asv19_root)

    splits = {
        "train": (
            root / "ASVspoof2019_LA_train" / "flac",
            root / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.train.trn.txt",
        ),
        "dev": (
            root / "ASVspoof2019_LA_dev" / "flac",
            root / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.dev.trl.txt",
        ),
        "eval": (
            root / "ASVspoof2019_LA_eval" / "flac",
            root / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.eval.trl.txt",
        ),
    }

    dfs = []
    for split, (audio_dir, protocol_file) in splits.items():
        df = pd.read_csv(protocol_file, sep=r"\s+", header=None)

        df["path"] = df[1].apply(lambda x: str(audio_dir / f"{x}.flac"))
        df["label"] = df[4].map({"bonafide": 0, "spoof": 1})
        df["language"] = language
        df["dataset"] = "asvspoof19"
        df["split"] = split
        df["generator"] = df.apply(lambda r: "real" if r["label"] == 0 else r[3], axis=1)

        # dfs.append(df[["path", "label", "language", "dataset", "generator", "split"]])
        dfs.append(df[["path", "label", "language", "dataset", "generator"]])

    df = pd.concat(dfs, ignore_index=True)
    print(f"[asvspoof19] real: {(df.label == 0).sum()} | fake: {(df.label == 1).sum()}")

    train_df, val_df, test_df = split_dataset(df, val_size=args.val_size, test_size=args.test_size, seed=args.seed)

    test_df_real = test_df[test_df.label == 0].reset_index(drop=True)
    test_df_real['dataset'] = 'vctk'
    test_df_fake = test_df[test_df.label == 1].reset_index(drop=True)

    return train_df, val_df, test_df_real, test_df_fake

def load_asvspoof5(args, language="en"):
    root = Path(args.asv5_root)
    splits = {
        "train": (
            root / "flac_T",
            root / "ASVspoof5.train.tsv",
        ),
        "dev": (
            root / "flac_D",
            root / "ASVspoof5.dev.track_1.tsv",
        ),
        "eval": (
            root / "flac_E_eval",
            root / "ASVspoof5.eval.track_1.tsv",
        ),
    }

    dfs = []
    for split, (audio_dir, tsv_file) in splits.items():
        df = pd.read_csv(tsv_file, sep=" ", header=None)
        df["path"] = df[1].apply(lambda x: str(audio_dir / f"{x}.flac"))
        df["label"] = df[8].map({"bonafide": 0, "spoof": 1})
        df["language"] = language
        df["dataset"] = "asvspoof5"
        df["split"] = split
        df["generator"] = df.apply(lambda r: "real" if r["label"] == 0 else r[7], axis=1)
        df = df[df[3] == '-']

        dfs.append(df[["path", "label", "language", "dataset", "generator"]])

    df = pd.concat(dfs, ignore_index=True)
    print(f"[asvspoof5] real: {(df.label == 0).sum()} | fake: {(df.label == 1).sum()}")

    train_df, val_df, test_df = split_dataset(df, val_size=args.val_size, test_size=args.test_size, seed=args.seed)

    test_df_real = test_df[test_df.label == 0].reset_index(drop=True)
    test_df_real['dataset'] = 'mls'
    test_df_fake = test_df[test_df.label == 1].reset_index(drop=True)

    return train_df, val_df, test_df_real, test_df_fake

def load_in_the_wild(args, language="en"):
    df = pd.read_csv(os.path.join(args.in_the_wild_root, "meta.csv"))

    df["path"] = df["file"].apply(lambda x: str(Path(args.in_the_wild_root) / "wavs" / x))
    df["label"] = df["label"].map({"spoof": 1, "bona-fide": 0})
    df["language"] = language
    df["dataset"] = "in_the_wild"
    # no generator metadata available:
    df["generator"] = df["label"].map({0: "real", 1: "unknown_fake"})

    df = df[["path", "label", "language", "dataset", "generator"]]
    print(f"[in_the_wild] real: {(df.label == 0).sum()} | fake: {(df.label == 1).sum()}")

    train_df, val_df, test_df = split_dataset(df, val_size=args.val_size, test_size=args.test_size, seed=args.seed)

    test_df_real = test_df[test_df.label == 0].reset_index(drop=True)
    test_df_real['dataset'] = 'youtube'
    test_df_fake = test_df[test_df.label == 1].reset_index(drop=True)

    return train_df, val_df, test_df_real, test_df_fake

def load_mlaad(args, language="en"):
    fake_root = args.mlaad_fake_root
    real_root = args.mlaad_real_root

    if fake_root is None or real_root is None:
        raise ValueError(
            "MLAAD requires --mlaad_fake_root and --mlaad_real_root to be set."
        )

    rows = []
    fake_root = Path(fake_root)
    lang_path = fake_root / language
    if not lang_path.is_dir():
        raise FileNotFoundError(f"Language folder not found: {lang_path}")

    for generator_dir in sorted(lang_path.iterdir()):
        if not generator_dir.is_dir():
            continue
        for f in generator_dir.glob("*.wav"):
            rows.append([str(f), 1, language, "mlaad", generator_dir.name])

    real_root = Path(real_root)
    for f in real_root.rglob("*.wav"):
        rows.append([str(f), 0, language, "mlaad", "real"])

    df = pd.DataFrame(rows, columns=["path", "label", "language", "dataset", "generator"])
    print(f"[mlaad] real: {len(df[df.label == 0])} | fake: {len(df[df.label == 1])}")

    def filter_shared_filenames(df):
        """
        All fakes have a paired real sample with the same filename. Not all real samples have a paired fake.
        This function filters the df to keep only shared filenames, so that the real/fake pairs
        are balanced  and can be used for analysis or training.
        """
        df = df.copy()
        df["filename"] = df["path"].apply(lambda x: Path(x).name)

        real_files = set(df[df["label"] == 0]["filename"])
        fake_files = set(df[df["label"] == 1]["filename"])

        shared = real_files & fake_files
        df_filtered = df[df["filename"].isin(shared)].copy()

        return df_filtered

    df = filter_shared_filenames(df)
    df.drop(columns=["filename"], inplace=True)
    print(f"post fnames filter -- [mlaad] real: {len(df[df.label == 0])} | fake: {len(df[df.label == 1])}")

    return df

def load_diffssd(args, language="en"):
    root = Path(args.diffssd_root)

    protocol_file = root / "train_val_test_splits.csv"

    df = pd.read_csv(protocol_file, header=0)
    df.drop(columns=["category", "source"], inplace=True)
    df = df.rename(columns={"filename": "path", "method_name": "generator", "set": "split", "target": "label"})

    df["path"] = df["path"].apply(lambda x: str(root / x))
    df["language"] = language
    df["dataset"] = "diffssd"


    print(f"[diffssd] real: {(df.label == 0).sum()} | fake: {(df.label == 1).sum()}")
    return df


DATASET_REGISTRY = {
    "asvspoof19": load_asvspoof19,
    "asvspoof5": load_asvspoof5,
    "in_the_wild": load_in_the_wild,
    # "mlaad": load_mlaad,
    # "diffssd": load_diffssd,
}


def load_dataset(name, args):
    """Dispatch a single dataset by name using paths/params from `args`."""
    if name not in DATASET_REGISTRY:
        raise ValueError(f"Dataset '{name}' not recognized. "
                          f"Available: {list(DATASET_REGISTRY.keys())}")

    if name == 'asvspoof19':
        return load_asvspoof19(args)

    if name == 'asvspoof5':
        return load_asvspoof5(args)

    if name == "in_the_wild":
        return load_in_the_wild(args)

    # if name == "mlaad":
    #     return load_mlaad(args)

    # if name == "diffssd":
    #     return load_diffssd(args)

    return DATASET_REGISTRY[name](root=None)


def load_and_combine(names, args):
    dfs = []
    print(names)
    for name in names:
        _, _, test_df_real, test_df_fake = load_dataset(name, args)
        dfs.extend([test_df_real, test_df_fake])

    df = pd.concat(dfs, ignore_index=True)
    return df

def split_dataset(df, val_size, test_size, seed, stratify_cols=("label", "generator"),):
    """
    Split a dataframe into train/validation/test.
    """
    assert val_size + test_size < 1.0
    strat_cols = list(stratify_cols)

    try:
        strat = df[strat_cols] if len(strat_cols) > 1 else df[strat_cols[0]]

        # First split: train vs (val + test)
        train_df, temp_df = train_test_split( df, test_size=val_size + test_size, stratify=strat, random_state=seed)

        # Second split: val vs test
        temp_strat = (temp_df[strat_cols] if len(strat_cols) > 1 else temp_df[strat_cols[0]])
        val_df, test_df = train_test_split( temp_df, test_size=test_size / (val_size + test_size), stratify=temp_strat, random_state=seed)

    except ValueError:
        print("Stratification by (label, generator) failed (some group too small); "
            "falling back to stratifying by label only.")

        train_df, temp_df = train_test_split(df, test_size=val_size + test_size,  stratify=df["label"], random_state=seed)
        val_df, test_df = train_test_split(temp_df, test_size=test_size / (val_size + test_size), stratify=temp_df["label"], random_state=seed)

    return train_df, val_df, test_df


def subsample_for_analysis(df, n_per_group, group_col="dataset", seed=42):
    """Utility to keep UMAP/divergence runs fast. Samples up to n_per_group
    rows per group_col value, then keeps only n_groups of those groups.
    """
    df = (df.groupby(group_col, group_keys=False).sample(n=n_per_group, random_state=seed, replace=False))
    return df.reset_index(drop=True)


# ------------------------------------------------------------------------------
# Dataset class for DataLoader, can use for all training/validation/test splits
# ------------------------------------------------------------------------------

import torch
import torchaudio
from torch.utils.data import Dataset


class BuildDataset(Dataset):
    """
    Loads audio, resamples/mono-mixes it, crops/tiles to a fixed length, and
    runs it through the feature extractor. Everything stays a torch
    tensor end-to-end.

    deterministic=False -> random crop (use for training)
    deterministic=True  -> fixed centered crop (use for validation/test)
    """

    def __init__(self, df, processor, sampling_rate, win_len, deterministic=False,
                 perturbation="none", perturbation_params=None, perturbation_datasets=None):
        self.df = df.reset_index(drop=True)
        self.processor = processor
        self.sampling_rate = sampling_rate
        self.win_len = win_len
        self.deterministic = deterministic
        self.perturbation = perturbation
        self.perturbation_params = perturbation_params
        self.perturbation_datasets = perturbation_datasets

    def __len__(self):
        return len(self.df)

    def _to_fixed_length(self, x: torch.Tensor) -> torch.Tensor:
        x_len = x.shape[0]

        if x_len == 0:
            raise ValueError("Encountered an empty audio signal.")

        if x_len < self.win_len:
            n_repeats = -(-self.win_len // x_len)
            x = x.repeat(n_repeats)
            x_len = x.shape[0]

        last_valid_start = x_len - self.win_len
        if not self.deterministic:
            start = int(torch.randint(low=0, high=last_valid_start + 1, size=(1,)).item()) \
                if last_valid_start > 0 else 0
        else:
            start = last_valid_start // 2

        return x[start: start + self.win_len]

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        speech_tensor, sr = torchaudio.load(row["path"])

        if speech_tensor.size(0) > 1:
            speech_tensor = torch.mean(speech_tensor, dim=0, keepdim=True)
        speech_tensor = speech_tensor.squeeze(0)  # (T,)

        if (self.perturbation_datasets is None or row["dataset"] in self.perturbation_datasets):
            signal = speech_tensor.numpy().astype(np.float32)
            signal, sr = apply_perturbation(
                signal, sr,
                method=self.perturbation,
                params=self.perturbation_params
            )
            speech_tensor = torch.from_numpy(signal).float()

        if sr != self.sampling_rate:
            resampler = torchaudio.transforms.Resample(sr, self.sampling_rate)
            speech_tensor = resampler(speech_tensor)

        speech_tensor = self._to_fixed_length(speech_tensor)

        inputs = self.processor(
            speech_tensor, sampling_rate=self.sampling_rate, return_tensors="pt"
        ).input_values.squeeze(0)  # -> shape (win_len,); squeeze(0) only drops the
                                    # batch dim the processor adds

        return inputs, row["label"]


# from scipy.signal import stft
# import matplotlib.pyplot as plt
#
# f, t, Zxx = stft(signal, fs=sr, nperseg=512)
# plt.imshow(20 * np.log10(np.abs(Zxx) + 1e-10), origin='lower', aspect='auto')
# plt.show()