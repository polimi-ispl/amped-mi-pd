import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

from src.args import get_eval_args
from src.utils import seed_everything, get_device, load_config, compute_eer
from src.data_utils import load_and_combine, BuildDataset
from src.model_utils import load_model, run_inference


def evaluate_on(df, name, model, processor, args, device):
    """Runs the model on `df` (already containing 'path'/'label') and prints AUC/EER."""
    dataset = BuildDataset(df, processor, args.sampling_rate, args.win_len, deterministic=True)
    loader = DataLoader(dataset, batch_size=args.batch_size_test, shuffle=False,
                          num_workers=args.n_workers, prefetch_factor=args.prefetch)

    labels, scores = run_inference(loader, model, device)

    auc = roc_auc_score(labels, scores)
    eer, _ = compute_eer(labels, scores)

    print(f"{name:15s} | {len(labels):7d} | {auc:6.4f} | {eer * 100:6.2f}%")
    return {"dataset": name, "n": len(labels), "auc": auc, "eer": eer}


def main(args):
    device = get_device(args.gpu)

    print(f"Model: {args.model}")
    print(f"Checkpoint: {args.checkpoint_path}")
    print(f"Test datasets: {args.test_datasets}\n")

    # MODEL
    model, processor, _, _ = load_model(args.model, checkpoint_path=args.checkpoint_path)
    model = model.to(device)

    # DATA + EVAL, one dataset at a time (each dataset's own held-out test split)
    results = []
    all_dfs = []

    print(f"{'Dataset':15s} | {'N':>7s} | {'AUC':>6s} | {'EER':>7s}")
    print("-" * 45)
    for name in args.test_datasets:
        df = load_and_combine([name], args)
        results.append(evaluate_on(df, name, model, processor, args, device))
        all_dfs.append(df)

    return results


if __name__ == "__main__":
    args = get_eval_args()
    cfg = load_config("config/local.yaml")

    for k, v in cfg.items():
        setattr(args, k, v)

    seed_everything(args.seed)
    main(args)
