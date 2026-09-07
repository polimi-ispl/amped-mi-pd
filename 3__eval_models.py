import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from pathlib import Path
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

from src.args import get_eval_args, MODEL_CHOICES
from src.utils import seed_everything, get_device, load_config, compute_eer
from src.data_utils import stratified_subsample, load_and_combine, BuildDataset
from src.model_utils import load_model, run_inference
import numpy as np

# def evaluate_on(df, name, model, processor, args, device):
#     """Runs the model on `df` (already containing 'path'/'label') and prints AUC/EER."""
#     dataset = BuildDataset(df, processor, args.sampling_rate, args.win_len, deterministic=True)
#     loader = DataLoader(dataset, batch_size=args.batch_size_test, shuffle=False,
#                           num_workers=args.n_workers, prefetch_factor=args.prefetch)
#
#     labels, scores = run_inference(loader, model, device)
#
#     auc = roc_auc_score(labels, scores)
#     eer, _ = compute_eer(labels, scores)
#
#     print(f"{name:15s} | {len(labels):7d} | {auc:6.4f} | {eer * 100:6.2f}%")
#     return {"dataset": name, "n": len(labels), "auc": auc, "eer": eer}

def evaluate_on(df, name, model, processor, args, device):
    """Runs the model on `df` and returns aggregate metrics + per-utterance scores."""
    dataset = BuildDataset(df, processor, args.sampling_rate, args.win_len, deterministic=True)
    loader = DataLoader(dataset, batch_size=args.batch_size_test, shuffle=False,
                          num_workers=args.n_workers, prefetch_factor=args.prefetch)

    labels, scores = run_inference(loader, model, device)

    auc = roc_auc_score(labels, scores)

    # # OPT 1) EER
    # eer, _ = compute_eer(labels, scores)

    # OPT 2) Transfer Score (keeping eer as variable name for simplicity)
    scores_real = scores[labels == 0]
    scores_fake = scores[labels == 1]
    mean_diff = scores_fake.mean() - scores_real.mean()
    pooled_var = scores_real.var() + scores_fake.var()
    eer = float(np.abs(mean_diff) / np.sqrt(pooled_var + 1e-12))

    print(f"{name:15s} | {len(labels):7d} | {auc:6.4f} | {eer * 100:6.2f}%")

    per_utt_df = pd.DataFrame({
        "path": df["path"].reset_index(drop=True),
        "label": labels,
        "score": scores,
        "dataset": name,
    })

    return {"dataset": name, "n": len(labels), "auc": auc, "eer": eer}, per_utt_df

def main(args):
    device = get_device(args.gpu)

    print(f"\nModel: {args.model}")
    print(f"Train datasets: {args.train_datasets}")
    print(f"Test datasets: {args.test_datasets}\n")

    # LOAD EVAL DATA ONCE

    eval_data = {}
    for name in args.test_datasets:
        df = load_and_combine([name], args)
        if args.subsample_n is not None:
            print(f"Subsampling {name} to {args.subsample_n} per dataset.\n")
            df = stratified_subsample(
                df,
                args.subsample_n,
                seed=42
            ).reset_index(drop=True)
        eval_data[name] = df

    # LOAD MODEL + EVALUATE

    for train_dataset in args.train_datasets:
        # MODEL
        args.checkpoint_path = f"checkpoints/{args.model}_{train_dataset}/best_val_loss_v1.pth"
        model, processor, _, _ = load_model(args.model, checkpoint_path=args.checkpoint_path)
        model = model.to(device)

        print(f"\n{'Dataset':15s} | {'N':>7s} | {'AUC':>6s} | {'EER':>7s}")
        print("-" * 45)

        # results = []
        # for name in args.test_datasets:
        #     df = eval_data[name]
        #     results.append(evaluate_on(df, name, model, processor, args, device))
        #
        # out_dir = Path(args.save_path) / "eval"
        # out_dir.mkdir(parents=True, exist_ok=True)
        # out_path = out_dir / f"eval_{args.model}_train-{train_dataset}_LP_{len(args.test_datasets)}.csv"
        #
        # results_df = pd.DataFrame(results)
        # results_df.insert(0, "train_dataset", train_dataset)
        # results_df.insert(0, "model", args.model)
        # results_df.to_csv(out_path, index=False)
        # print(f"Saved results -> {out_path} \n")

        results = []
        per_utt_dfs = []
        for name in args.test_datasets:
            df = eval_data[name]
            agg_dict, per_utt_df = evaluate_on(df, name, model, processor, args, device)
            results.append(agg_dict)
            per_utt_dfs.append(per_utt_df)

        out_dir = Path(args.save_path) / "eval"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"full_eval_{args.model}_train-{train_dataset}_LP_{len(args.test_datasets)}_TSCORE.csv"

        results_df = pd.DataFrame(results)
        results_df.insert(0, "train_dataset", train_dataset)
        results_df.insert(0, "model", args.model)
        results_df.to_csv(out_path, index=False)
        print(f"Saved results -> {out_path} \n")

        per_utt_all = pd.concat(per_utt_dfs, ignore_index=True)
        per_utt_all.insert(0, "train_dataset", train_dataset)
        per_utt_all.insert(0, "model", args.model)

        per_utt_path = out_dir / f"eval_scores_{args.model}_train-{train_dataset}_LP_{len(args.test_datasets)}_TSCORE.csv"
        per_utt_all.to_csv(per_utt_path, index=False)
        print(f"Saved per-utterance scores -> {per_utt_path} \n")



if __name__ == "__main__":
    args = get_eval_args()
    cfg = load_config("config/local.yaml")

    for k, v in cfg.items():
        setattr(args, k, v)

    seed_everything(args.seed)

    for model in MODEL_CHOICES:
        args.model = model
        main(args)
