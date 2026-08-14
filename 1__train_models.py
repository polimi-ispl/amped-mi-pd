import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
from torch.utils.data import DataLoader
from src.args import get_train_args
from src.utils import seed_everything, get_device, load_config
from src.model_utils import load_model, build_optimizer, training_loop, validation_loop
from src.data_utils import *


def main(args):
    device = get_device(args.gpu)

    print(f"Model: {args.model}")
    print(f"Train datasets: {args.train_datasets}")
    print(f"Freeze strategy: {args.freeze}\n")

    # MODEL
    model, processor, start_epoch, min_loss = load_model(args.model, checkpoint_path=args.resume)
    model.apply_freezing(args.freeze)
    model.check_freezing()
    model = model.to(device)

    if args.freeze == "none":
        print("WARNING: fine-tuning the full backbone (--freeze none). This is the "
              "highest-risk setting for overfitting/instability on small datasets, "
              "and it means any later topology analysis reflects the fine-tuned "
              "task-specific space rather than the general-purpose pretrained one. \n")

    # DATA
    if args.train_datasets == ["asvspoof19"]:
        train_df, val_df, _TR, _TF  = load_asvspoof19(args)
    elif args.train_datasets == ["asvspoof5"]:
        train_df, val_df, _TR, _TF  = load_asvspoof5(args)
    elif args.train_datasets == ["spoofceleb"]:
        train_df, val_df, _TR, _TF  = load_spoofceleb(args)
    elif args.train_datasets == ["diffssd"]:
        train_df, val_df, _TR, _TF  = load_diffssd(args)
    elif args.train_datasets == ["for"]:
        train_df, val_df, _TR, _TF  = load_for(args)
    else:
        print("ERROR: dataset not supported\n")

    print(f"Train samples: {len(train_df)} | Validation samples: {len(val_df)}\n")

    train_set = BuildDataset(train_df, processor, args.sampling_rate, args.win_len, deterministic=False)
    train_loader = DataLoader(train_set, batch_size=args.batch_size_train, shuffle=True,
                                num_workers=args.n_workers, prefetch_factor=args.prefetch)

    val_set = BuildDataset(val_df, processor, args.sampling_rate, args.win_len,  deterministic=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size_val, shuffle=False,
                              num_workers=args.n_workers, prefetch_factor=args.prefetch)

    # OPTIM
    optimizer = build_optimizer(model, args.learning_rate, args.backbone_lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min")

    class_counts = torch.bincount(torch.tensor(train_df["label"].values))
    weights = 1.0 / class_counts.float()
    weights = weights / weights.sum()
    criterion = torch.nn.CrossEntropyLoss( weight=weights.to(device))

    output_path = Path(args.checkpoint_dir) / f"{args.model}_{'-'.join(args.train_datasets)}"
    output_path.mkdir(parents=True, exist_ok=True)

    best_epoch = start_epoch
    early_stopping = 0

    for epoch in range(start_epoch, args.nb_epochs):
        if early_stopping >= args.early_stopping:
            print(f"Early stopping triggered after {epoch} epochs.")
            break

        print(f"Train Epoch: {epoch}/{args.nb_epochs}")
        train_loss, train_acc = training_loop(train_loader, model, optimizer, criterion, device, args.grad_clip)
        val_loss, val_acc = validation_loop(val_loader, model, criterion, device)
        scheduler.step(val_loss)

        print(f"Training Loss: {train_loss:.6f} | Training BA: {train_acc:.2f}%")
        print(f"Validation Loss: {val_loss:.6f} | Validation BA: {val_acc:.2f}%\n")

        if val_loss < min_loss:
            print(f"New best model on epoch {epoch}")
            min_loss, best_epoch, early_stopping = val_loss, epoch, 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "min_loss": min_loss,
                "args": vars(args),
            }, output_path / f"best_val_loss_v1.pth")
        else:
            early_stopping += 1

    print(f"Best validation loss: {min_loss:.6f} at epoch {best_epoch}\n")


if __name__ == "__main__":
    args = get_train_args()
    cfg = load_config("config/local.yaml")

    for k, v in cfg.items():
        setattr(args, k, v)

    seed_everything(args.seed)
    main(args)
