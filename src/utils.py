import os
import random
import numpy as np
import torch
import yaml 


try:
    import GPUtil
    _HAS_GPUTIL = True
except ImportError:
    _HAS_GPUTIL = False


def get_device(gpu_arg=-1):
    """
    Resolve --gpu into a torch.device.

    gpu_arg == -2       -> force CPU
    gpu_arg == -1       -> auto-select least-used GPU if available, else CPU
    gpu_arg == N (>=0)  -> use GPU index N if it exists, else fall back
    """
    if gpu_arg == -2 or not torch.cuda.is_available():
        print("\nUsing CPU")
        return torch.device("cpu")

    if gpu_arg == -1:
        if _HAS_GPUTIL:
            try:
                idx = GPUtil.getFirstAvailable(order="memory")[0]
            except Exception:
                idx = 0
        else:
            idx = 0
    else:
        idx = gpu_arg
        if idx >= torch.cuda.device_count():
            print(f"\nGPU {idx} does not exist, falling back to GPU 0")
            idx = 0

    torch.cuda.set_device(idx)
    print(f"\nGPU selected: {idx} - {torch.cuda.get_device_name(idx)}")
    return torch.device(f"cuda:{idx}")


def seed_everything(seed: int):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def compute_eer(labels, scores):
    """
    Standard EER via the ROC curve.
    labels : 1 = spoof/positive class, 0 = bonafide
    scores : higher score = more "spoof"-like (e.g. P(spoof))
    Returns (eer, threshold) with eer in [0, 1].
    """
    from sklearn.metrics import roc_curve

    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    eer = (fpr[idx] + fnr[idx]) / 2
    return eer, thresholds[idx]
