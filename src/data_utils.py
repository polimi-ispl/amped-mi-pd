"""
Dataset loading.
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from src.perturbations import apply_perturbation
import random
import torch
import torchaudio
from torch.utils.data import Dataset


def stratified_subsample(df, target_n, strat_col="generator", seed=42):
    """
    Subsamples df down to target_n rows, preserving the relative proportions of strat_col.
    """
    if target_n is None or target_n >= len(df):
        return df
    subsampled, _ = train_test_split(df, train_size=target_n, stratify=df[strat_col], random_state=seed)
    return subsampled.reset_index(drop=True)


def load_asvspoof19(args, language="en"):
    root = Path(args.asv19_root)

    splits = {
        "train": (root / "ASVspoof2019_LA_train" / "flac",
                  root / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.train.trn.txt"),
        "dev": (root / "ASVspoof2019_LA_dev" / "flac",
                root / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.dev.trl.txt"),
        "eval": (root / "ASVspoof2019_LA_eval" / "flac",
                 root / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.eval.trl.txt"),
    }

    dfs = {}
    for split, (audio_dir, protocol_file) in splits.items():
        df = pd.read_csv(protocol_file, sep=r"\s+", header=None)
        df["path"] = df[1].apply(lambda x: str(audio_dir / f"{x}.flac"))
        df["label"] = df[4].map({"bonafide": 0, "spoof": 1})
        df["language"] = language
        df["dataset"] = "asvspoof19"
        df["split"] = split
        df["generator"] = df.apply(lambda r: "real" if r["label"] == 0 else r[3], axis=1)

        dfs[split] = df[["path", "label", "language", "dataset", "generator"]]

    meta_df = pd.concat([dfs["train"], dfs["dev"]], ignore_index=True)
    meta_df = stratified_subsample(meta_df, args.max_train_size, strat_col="generator", seed=42)
    train_df, val_df = train_test_split(meta_df, test_size=args.val_size, random_state=42, stratify=meta_df["generator"])
    train_df.loc[train_df.label == 0, "corpus"] = "voxceleb"
    train_df.loc[train_df.label == 1, "corpus"] = "spoofceleb"

    df_test = dfs["eval"].copy()
    test_df_real = df_test[df_test.label == 0].reset_index(drop=True)
    test_df_real["corpus"] = "vctk"
    test_df_fake = df_test[df_test.label == 1].reset_index(drop=True)
    test_df_fake["corpus"] = "asvspoof19"

    print(f"ASVspoof 2019 -- Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(df_test)}")

    return train_df, val_df, test_df_real, test_df_fake

def load_asvspoof5(args, language="en"):
    root = Path(args.asv5_root)
    splits = {
        "train": (root / "flac_T", root / "ASVspoof5.train.tsv"),
        "dev": (root / "flac_D", root / "ASVspoof5.dev.track_1.tsv"),
        "eval": (root / "flac_E_eval", root / "ASVspoof5.eval.track_1.tsv"), }

    dfs = {}
    for split, (audio_dir, tsv_file) in splits.items():
        df = pd.read_csv(tsv_file, sep=" ", header=None)
        df["path"] = df[1].apply(lambda x: str(audio_dir / f"{x}.flac"))
        df["label"] = df[8].map({"bonafide": 0, "spoof": 1})
        df["language"] = language
        df["dataset"] = "asvspoof5"
        df["split"] = split
        df["generator"] = df[7]
        df.loc[df["label"] == 0, "generator"] = "real"

        dfs[split] = df[["path", "label", "language", "dataset", "generator"]]

    meta_df = pd.concat([dfs["train"], dfs["dev"]], ignore_index=True)
    meta_df = stratified_subsample(meta_df, args.max_train_size, strat_col="generator", seed=42)
    train_df, val_df = train_test_split(meta_df, test_size=args.val_size, random_state=42, stratify=meta_df["generator"])
    train_df.loc[train_df.label == 0, "corpus"] = "voxceleb"
    train_df.loc[train_df.label == 1, "corpus"] = "spoofceleb"

    df_test = dfs["eval"].copy()
    df_test["language"] = language
    test_df_real = df_test[df_test.label == 0].reset_index(drop=True)
    test_df_real['corpus'] = 'mls'
    test_df_fake = df_test[df_test.label == 1].reset_index(drop=True)
    test_df_fake["corpus"] = "asvspoof5"

    print(f"ASVspoof 5 -- Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(df_test)}")

    return train_df, val_df, test_df_real, test_df_fake

def load_spoofceleb(args, language="en"):
    root = Path(args.spoofceleb_root)

    df_train = pd.read_csv(os.path.join(root, "metadata/train.csv"), sep=',')
    df_train['label'] = df_train['attack'].apply(lambda x: 0 if x == 'a00' else 1)
    df_train['path'] = df_train['file'].apply(lambda x: os.path.join(root, "flac/train", f"{x}"))

    df_dev = pd.read_csv(os.path.join(root, "metadata/development.csv"), sep=',')
    df_dev['label'] = df_dev['attack'].apply(lambda x: 0 if x == 'a00' else 1)
    df_dev['path'] = df_dev['file'].apply(lambda x: os.path.join(root, "flac/development", f"{x}"))

    df_test = pd.read_csv(os.path.join(root, "metadata/evaluation.csv"), sep=',')
    df_test['label'] = df_test['attack'].apply(lambda x: 0 if x == 'a00' else 1)
    df_test['path'] = df_test['file'].apply(lambda x: os.path.join(root, "flac/evaluation", f"{x}"))

    for df in [df_train, df_dev, df_test]:
        df["generator"] = df["attack"].astype(str).replace({"a00": "real"})

    meta_df = pd.concat([df_train, df_dev], ignore_index=True)
    meta_df["language"] = language
    meta_df["dataset"] = "spoofceleb"
    meta_df = stratified_subsample(meta_df, args.max_train_size, strat_col="generator", seed=42)
    train_df, val_df = train_test_split(meta_df, test_size=args.val_size, random_state=42, stratify=meta_df['generator'])
    train_df.loc[train_df.label == 0, "corpus"] = "voxceleb"
    train_df.loc[train_df.label == 1, "corpus"] = "spoofceleb"

    df_test["language"] = language
    df_test["dataset"] = "spoofceleb"
    test_df_real = df_test[df_test.label == 0].reset_index(drop=True)
    test_df_real['corpus'] = 'voxceleb'
    test_df_fake = df_test[df_test.label == 1].reset_index(drop=True)
    test_df_fake["corpus"] = "spoofceleb"

    print(f"SpoofCeleb -- Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(df_test)}")

    return train_df, val_df, test_df_real, test_df_fake

def load_diffssd(args, language="en"):
    root = Path(args.diffssd_root)
    protocol_file = root / "train_val_test_splits.csv"

    df = pd.read_csv(protocol_file, header=0)
    df.drop(columns=["category", "source"], inplace=True)
    df = df.rename(columns={"filename": "path", "method_name": "generator", "set": "split", "target": "label"})

    if args.mod_diffssd_csv:
        df['path'] = (
            df['path']
            .str.replace('real_speech/librispeech', '/nas/public/dataset/LibriSpeech', regex=False)
            .str.replace('real_speech/ljspeech', '/nas/public/dataset/lj_speech', regex=False)
            .str.replace('/nas/public/dataset/LibriSpeech/dev-other',
                         '/nas/home/vnegroni/LibriSpeech/dev-other', regex=False)
            .str.replace('/nas/public/dataset/LibriSpeech/test-other',
                         '/nas/home/vnegroni/LibriSpeech/test-other', regex=False))

    df["path"] = df["path"].apply(lambda x: str(root / x))
    df["language"] = language
    df["dataset"] = "diffssd"
    df["generator"] = df["generator"].replace("ljspeech", "real")

    df["corpus"] = "diffssd"
    df.loc[ (df["label"] == 0) & df["path"].str.contains("librispeech", case=False), "corpus"] = "librispeech"
    df.loc[(df["label"] == 0) & df["path"].str.contains(r"lj[_]?speech", case=False, regex=True), "corpus"] = "ljspeech"

    df_train = df[df.split == "train"]
    df_dev = df[df.split == "val"]
    meta_df = pd.concat([df_train, df_dev], ignore_index=True)
    meta_df = stratified_subsample(meta_df, args.max_train_size, strat_col="generator", seed=42)
    train_df, val_df = train_test_split(meta_df, test_size=args.val_size, random_state=42, stratify=meta_df['generator'])

    test_df_real = df[(df.split == "test") & (df.label == 0)]
    test_df_fake = df[(df.split == "test") & (df.label == 1)]

    print(f"DiffSSD -- Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df_real)+len(test_df_fake)}")

    return train_df, val_df, test_df_real, test_df_fake

def load_for(args, language="en"):
    base = Path(args.for_root)
    dfs = []

    for subset in ["training", "validation", "testing"]:
        base_subset = base / subset

        real = pd.DataFrame({"path": base_subset.joinpath("real").glob("*.wav")})
        real["label"], real["corpus"], real["generator"] = 0, "compound", "real"

        fake = pd.DataFrame({"path": base_subset.joinpath("fake").glob("*.wav")})
        fake["label"], fake["corpus"], fake["generator"] = 1, "for", "unknown_fake"

        dfs.append(pd.concat([real, fake], ignore_index=True))

    df = pd.concat(dfs, ignore_index=True)
    df["path"] = df["path"].astype(str)
    df["split"] = df["path"].str.extract(r"/(training|validation|testing)/")[0].map(
        {"training": "train", "validation": "val", "testing": "test"})
    df["language"] = language
    df["dataset"] = "for"

    meta_df = df[df.split == "train"]
    meta_df = stratified_subsample(meta_df, args.max_train_size, strat_col="generator", seed=42)
    train_df, val_df = train_test_split(meta_df, test_size=args.val_size, random_state=42, stratify=meta_df['generator'])

    test_df_real = df[df.split.isin(["val", "test"]) & (df.label == 0)]
    test_df_fake = df[df.split.isin(["val", "test"]) & (df.label == 1)]

    # train_df = df[df.split == "train"]
    # val_df = df[df.split == "val"]
    # test_df_real = df[(df.split == "test") & (df.label == 0)]
    # test_df_fake = df[(df.split == "test") & (df.label == 1)]

    print(f"FakeOrReal -- Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df_real)+len(test_df_fake)}")

    return train_df, val_df, test_df_real, test_df_fake

def load_in_the_wild(args, language="en"):
    df = pd.read_csv(os.path.join(args.in_the_wild_root, "meta.csv"))

    df["path"] = df["file"].apply(lambda x: str(Path(args.in_the_wild_root) / "wavs" / x))
    df["label"] = df["label"].map({"spoof": 1, "bona-fide": 0})
    df["language"] = language
    df["corpus"] = "in_the_wild"
    # no generator metadata available:
    df["generator"] = df["label"].map({0: "real", 1: "unknown_fake"})

    df = df[["path", "label", "language", "corpus", "generator"]]
    print(f"In-The-Wild -- Test: {len(df)}")

    test_df_real = df[df.label == 0].reset_index(drop=True)
    test_df_real['corpus'] = 'youtube'
    test_df_fake = df[df.label == 1].reset_index(drop=True)

    test_df_real["dataset"] = "in_the_wild"
    test_df_fake["dataset"] = "in_the_wild"

    return None, None, test_df_real, test_df_fake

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

    df = pd.DataFrame(rows, columns=["path", "label", "language", "corpus", "generator"])
    # print(f"MLAAD -- Test real: {len(df[df.label == 0])} | Test fake: {len(df[df.label == 1])}")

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
    print(f"MLAAD -- Test: {len(df)}")

    test_df_real = df[df.label == 0].reset_index(drop=True)
    test_df_real['corpus'] = 'mailabs'
    test_df_fake = df[df.label == 1].reset_index(drop=True)

    test_df_real["dataset"] = "mlaad"
    test_df_fake["dataset"] = "mlaad"

    return None, None, test_df_real, test_df_fake


DATASET_REGISTRY = {
    "asvspoof19": load_asvspoof19,
    "asvspoof5": load_asvspoof5,
    "spoofceleb": load_spoofceleb,
    "diffssd": load_diffssd,
    "for": load_for,
    "in_the_wild": load_in_the_wild,
    "mlaad": load_mlaad,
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

    if name == 'spoofceleb':
        return load_spoofceleb(args)

    if name == "diffssd":
        return load_diffssd(args)

    if name == "for":
        return load_for(args)

    if name == "in_the_wild":
        return load_in_the_wild(args)

    if name == "mlaad":
        return load_mlaad(args)

    return DATASET_REGISTRY[name](root=None)


def load_train_domain_df(name, args):
    """
    Load the TRAIN split for a given corpus, to be used as the 'source' role
    in directional class-conditional metrics.
    """
    train_df, _, _, _ = load_dataset(name, args)
    if train_df is None:
        print(f"[INFO] '{name}' has no train split -- eval-only, skipped as train-domain role.")
        return None
    return train_df


def load_and_combine(names, args):
    dfs = []
    for name in names:
        _, _, test_df_real, test_df_fake = load_dataset(name, args)
        dfs.extend([test_df_real, test_df_fake])

    df = pd.concat(dfs, ignore_index=True)
    return df


# ------------------------------------------------------------------------------
# Dataset class for DataLoader, can use for all training/validation/test splits
# ------------------------------------------------------------------------------

class BuildDataset(Dataset):
    """
    Loads audio, resamples it, crops/tiles to a fixed length, runs it through the processor.
    deterministic=False -> random crop (use for training)
    deterministic=True  -> fixed centered crop (use for validation/test)
    """

    def __init__(self, df, processor, sampling_rate, win_len, deterministic=False, is_training=False,
                 perturbation="none", perturbation_params=None, perturbation_datasets=None):
        self.df = df.reset_index(drop=True)
        self.processor = processor
        self.sampling_rate = sampling_rate
        self.win_len = win_len
        self.deterministic = deterministic
        self.perturbation = perturbation
        self.perturbation_params = perturbation_params
        self.perturbation_datasets = perturbation_datasets

        self.is_training = is_training
        self.real_indices = self.df.index[self.df["label"] == 0].tolist()
        self.fake_indices = self.df.index[self.df["label"] == 1].tolist()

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

        if self.is_training:
            if idx % 2 == 0:
                selected_idx = random.choice(self.real_indices)
            else:
                selected_idx = random.choice(self.fake_indices)

            row = self.df.iloc[selected_idx]
        else:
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