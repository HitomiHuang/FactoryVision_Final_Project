"""Train the detector and select the checkpoint with the best validation mAP at IoU 0.5."""

import argparse
import csv
import json
import shutil
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from model import DEFAULT_WEIGHTS, build_model, pretrained_source, resolve_device
from prepare_yolo import prepare_dataset
from seed import set_seed


# Ultralytics 8.3.239 selects best.pt by mAP@0.5:0.95 fitness, but the team selects by
# validation mAP@0.5, so every epoch is saved and the best one is chosen from results.csv.
MAP50_COLUMN = "metrics/mAP50(B)"
TRAIN_LOSS_COLUMNS = ("train/box_loss", "train/cls_loss", "train/dfl_loss")
VAL_LOSS_COLUMNS = ("val/box_loss", "val/cls_loss", "val/dfl_loss")
HISTORY_COLUMNS = {
    "precision": "metrics/precision(B)",
    "recall": "metrics/recall(B)",
    "map50": MAP50_COLUMN,
    "map50_95": "metrics/mAP50-95(B)",
}


def read_history(csv_path):
    """Read the Ultralytics epoch log into JSON-ready lists, one entry per epoch."""
    reader = csv.DictReader(csv_path.read_text(encoding="utf-8").splitlines())
    rows = [{key.strip(): value for key, value in row.items()} for row in reader]
    if not rows or MAP50_COLUMN not in rows[0]:
        raise ValueError(f"{csv_path}: missing per-epoch {MAP50_COLUMN} column")
    history = {"epoch": [int(float(row["epoch"])) for row in rows]}
    history["train_loss"] = [sum(float(row[c]) for c in TRAIN_LOSS_COLUMNS) for row in rows]
    history["val_loss"] = [sum(float(row[c]) for c in VAL_LOSS_COLUMNS) for row in rows]
    for key, column in HISTORY_COLUMNS.items():
        history[key] = [float(row[column]) for row in rows]
    return history


def select_best_epoch(history):
    """Pick the epoch with the highest validation mAP@0.5; on a tie keep the earlier one."""
    scores = history["map50"]
    best = max(range(len(scores)), key=lambda i: (scores[i], -i))
    return history["epoch"][best], scores[best]


def epoch_checkpoint(weights_dir, epoch, total_epochs):
    """Map a results.csv epoch number to the file saved by save_period=1."""
    # results.csv counts from 1 while save_period writes epoch0.pt first, and this version
    # keeps the final epoch only in last.pt.
    candidate = weights_dir / f"epoch{epoch - 1}.pt"
    if candidate.is_file():
        return candidate
    final = weights_dir / "last.pt"
    if epoch == total_epochs and final.is_file():
        return final
    raise FileNotFoundError(f"No saved weights for epoch {epoch} in {weights_dir}. "
                            f"Retrain with --save_period 1.")


def plot_curves(history, path):
    """Save the loss and validation mAP@0.5 curves for the Stage 3 report."""
    figure = Figure(figsize=(11, 4.2), layout="constrained")
    loss_ax, map_ax = figure.subplots(1, 2)
    epochs = history["epoch"]
    loss_ax.plot(epochs, history["train_loss"], label="Train")
    loss_ax.plot(epochs, history["val_loss"], label="Validation")
    loss_ax.set(xlabel="Epoch", ylabel="Total loss (box + cls + dfl)")
    loss_ax.legend()
    map_ax.plot(epochs, history["map50"], label="mAP@0.5")
    map_ax.plot(epochs, history["map50_95"], label="mAP@0.5:0.95")
    map_ax.set(xlabel="Epoch", ylabel="Validation mAP")
    map_ax.legend()
    for ax in (loss_ax, map_ax):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    figure.suptitle(f"{Path(path).stem.removesuffix('_curves')}: Training and Validation")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)


def train_detector(args, config):
    """Fine-tune public pretrained weights on the prepared course detection split."""
    from ultralytics.utils.torch_utils import strip_optimizer

    model = build_model(args.weights)
    results = model.train(
        data=str((args.dataset / "data.yaml").resolve()),
        epochs=args.epochs,
        batch=args.batch_size,
        imgsz=args.input_size,
        lr0=args.lr,
        weight_decay=args.weight_decay,
        workers=args.num_workers,
        device=resolve_device(args.device),
        seed=args.seed,
        deterministic=True,
        save_period=args.save_period,
        project=str(args.project),
        name=args.exp,
        exist_ok=False,
        val=True,
        plots=False,
        verbose=True,
    )
    run_dir = Path(results.save_dir)
    history = read_history(run_dir / "results.csv")
    best_epoch, best_map50 = select_best_epoch(history)
    source = epoch_checkpoint(run_dir / "weights", best_epoch, args.epochs)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    selected = args.checkpoint_dir / f"{args.exp}.pt"
    shutil.copyfile(source, selected)
    # epoch weights keep the optimizer state, which would inflate the reported model size,
    # so strip it exactly as Ultralytics strips its own best.pt and last.pt.
    strip_optimizer(selected)
    report = {
        "exp": args.exp,
        "stage": 3,
        "description": args.description,
        "settings": {
            "model_name": Path(args.weights).stem,
            "pretrained_source": args.pretrained_source,
            "input_size": args.input_size,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "class_order": config["class_order"],
        },
        "selection_metric": "validation mAP@0.5",
        "best_epoch": best_epoch,
        "best_map50": best_map50,
        "selected_from": source.name,
        "checkpoint_file": str(selected.as_posix()),
        "checkpoint_mb": selected.stat().st_size / (1024**2),
        "run_dir": str(run_dir.as_posix()),
        "history": history,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{args.exp}_train.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot_curves(history, args.out_dir / f"{args.exp}_curves.png")
    return report


def parse_args():
    """Parse the team's shared training arguments plus the Stage 3 detector options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", required=True, type=Path)
    parser.add_argument("--dataset", type=Path, default=Path("../data/factoryvision_yolo"))
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--pretrained_source")
    parser.add_argument("--description", default="Ultralytics YOLO detector")
    parser.add_argument("--exp", default="D1")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=0.0005)
    parser.add_argument("--input_size", type=int, default=320)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--save_period", type=int, default=1)
    parser.add_argument("--project", type=Path, default=Path("runs"))
    parser.add_argument("--checkpoint_dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out_dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.input_size < 1:
        parser.error("Use positive epochs, batch size and input size")
    if args.input_size % 32:
        parser.error("Use an input size divisible by 32 for this detector")
    if args.save_period != 1:
        parser.error("Keep --save_period 1 so every epoch can be selected by mAP@0.5")
    if not args.exp.isalnum():
        parser.error("Use an alphanumeric experiment ID such as D1")
    args.pretrained_source = args.pretrained_source or pretrained_source(args.weights)
    return args, json.loads(args.config.read_text(encoding="utf-8"))


def main():
    """Verify the prepared dataset, train, then save the best mAP@0.5 checkpoint."""
    args, config = parse_args()
    set_seed(args.seed)
    counts = prepare_dataset(args.data_root, args.dataset, config)
    print(f"[{args.exp}] dataset {json.dumps(counts)}")
    report = train_detector(args, config)
    print(f"[{args.exp}] best_epoch={report['best_epoch']} "
          f"val_map50={report['best_map50']:.4f} "
          f"checkpoint={report['checkpoint_file']} "
          f"(copy it to {config['checkpoint_file']} for the final model)")


if __name__ == "__main__":
    main()
