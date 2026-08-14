import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from pathlib import Path
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

from src.args import get_eval_args
from src.utils import seed_everything, get_device, load_config, compute_eer
from src.data_utils import stratified_subsample, load_and_combine, BuildDataset
from src.model_utils import load_model, run_inference
import sys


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

        results = []
        for name in args.test_datasets:
            df = eval_data[name]
            results.append(evaluate_on(df, name, model, processor, args, device))

        out_dir = Path(args.save_path) / "eval"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"eval_{args.model}_train-{train_dataset}_LP_{len(args.test_datasets)}.csv"

        results_df = pd.DataFrame(results)
        results_df.insert(0, "train_dataset", train_dataset)
        results_df.insert(0, "model", args.model)
        results_df.to_csv(out_path, index=False)
        print(f"Saved results -> {out_path} \n")



def print_eer_summary(save_path="./outputs"):
    """Load all eval CSVs and print a clean backbone x (train→test) table."""

    models = ["w2v-base", "w2v-large", "xlsr"]
    datasets = ["asvspoof19", "asvspoof5", "spoofceleb", "mlaad", "in_the_wild"]

    all_data = {}
    available_models = []

    for model in models:
        eer_matrix = {}
        for train_dataset in datasets:
            csv_path = Path(save_path) / "eval" / f"eval_{model}_train-{train_dataset}_LP_5.csv"
            if not csv_path.exists():
                continue

            df = pd.read_csv(csv_path)
            for _, row in df.iterrows():
                test_dataset = row["dataset"]
                eer = row["eer"]
                eer_matrix[(train_dataset, test_dataset)] = eer

        if eer_matrix:  # Only add if has data
            all_data[model] = eer_matrix
            available_models.append(model)

    if not available_models:
        print("[ERROR] No eval CSVs found!")
        return

    print(f"[INFO] Found eval results for: {', '.join(available_models)}\n")

    # Print pretty tables — ONLY per available models
    for model in available_models:
        print(f"{'=' * 60}")
        print(f"Backbone: {model}")
        print(f"{'=' * 60}")
        print(f"{'Train':15s} | {'Test':15s} | {'EER':>7s}")
        print("-" * 45)

        for train in datasets:
            for test in datasets:
                key = (train, test)
                if key in all_data[model]:
                    eer_val = all_data[model][key]
                    print(f"{train:15s} | {test:15s} | {eer_val * 100:6.2f}%")

    print()

if __name__ == "__main__":
    args = get_eval_args()
    cfg = load_config("config/local.yaml")

    for k, v in cfg.items():
        setattr(args, k, v)

    seed_everything(args.seed)
    main(args)
    # print_eer_summary()
