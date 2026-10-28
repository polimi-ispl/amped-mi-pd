"""
Data-driven probe: evaluates every trained linear probe (backbone x source corpus)
on every target corpus.

Writes, per backbone and source corpus:
    {save_path}/eval/dd_eer_{model}_train-{source}.csv   (AUC and DD-EER per target)
    {save_path}/eval/scores_{model}_train-{source}.csv   (per-utterance scores)
"""

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from pathlib import Path
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

from src.args import get_eval_args
from src.utils import seed_everything, get_device, compute_eer
from src.data_utils import stratified_subsample, load_and_combine, BuildDataset
from src.model_utils import load_model, run_inference


def evaluate_on(df, name, model, processor, args, device):
    """Runs the model on `df` and returns aggregate metrics + per-utterance scores."""
    dataset = BuildDataset(df, processor, args.sampling_rate, args.win_len, deterministic=True)
    loader = DataLoader(dataset, batch_size=args.batch_size_test, shuffle=False,
                          num_workers=args.n_workers, prefetch_factor=args.prefetch)

    labels, scores = run_inference(loader, model, device)
    auc = roc_auc_score(labels, scores)
    eer, _ = compute_eer(labels, scores)

    print(f"{name:15s} | {len(labels):7d} | {auc:6.4f} | {eer * 100:6.2f}%")

    per_utt_df = pd.DataFrame({
        "path": df["path"].reset_index(drop=True),
        "label": labels,
        "score": scores,
        "dataset": name,
    })

    return {"dataset": name, "n": len(labels), "auc": auc, "eer": eer}, per_utt_df


def main(model_name, eval_data, args, device):

    print(f"\nModel: {model_name}")
    print(f"Train datasets: {args.train_datasets}")
    print(f"Test datasets: {args.test_datasets}\n")

    out_dir = Path(args.save_path) / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    for train_dataset in args.train_datasets:
        checkpoint_path = Path(args.checkpoint_dir) / f"{model_name}_{train_dataset}" / "best_val_loss_v1.pth"
        model, processor, _, _ = load_model(model_name, checkpoint_path=checkpoint_path)
        model = model.to(device)

        print(f"\n{'Dataset':15s} | {'N':>7s} | {'AUC':>6s} | {'EER':>7s}")
        print("-" * 45)

        results = []
        per_utt_dfs = []
        for name in args.test_datasets:
            agg_dict, per_utt_df = evaluate_on(eval_data[name], name, model, processor, args, device)
            results.append(agg_dict)
            per_utt_dfs.append(per_utt_df)

        results_df = pd.DataFrame(results)
        results_df.insert(0, "train_dataset", train_dataset)
        results_df.insert(0, "model", model_name)
        out_path = out_dir / f"dd_eer_{model_name}_train-{train_dataset}.csv"
        results_df.to_csv(out_path, index=False)
        print(f"Saved results -> {out_path} \n")

        per_utt_all = pd.concat(per_utt_dfs, ignore_index=True)
        per_utt_all.insert(0, "train_dataset", train_dataset)
        per_utt_all.insert(0, "model", model_name)
        per_utt_path = out_dir / f"scores_{model_name}_train-{train_dataset}.csv"
        per_utt_all.to_csv(per_utt_path, index=False)
        print(f"Saved per-utterance scores -> {per_utt_path} \n")


if __name__ == "__main__":
    args = get_eval_args()
    seed_everything(args.seed)
    device = get_device(args.gpu)

    # Load eval data once, shared by all backbones
    eval_data = {}
    for name in args.test_datasets:
        df = load_and_combine([name], args)
        if args.subsample_n is not None:
            df = stratified_subsample(df, args.subsample_n, seed=42).reset_index(drop=True)
        eval_data[name] = df

    for model_name in args.models:
        main(model_name, eval_data, args, device)
