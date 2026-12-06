"""Evaluate the detector on the validation split and measure batch-one inference time."""

import argparse
import json
from pathlib import Path

from model import (LATENCY_RUNS, architecture_name, device_name, load_detector, load_image,
                   measure_latency, model_stats, resolve_device)
from prepare_yolo import detection_pairs, prepare_dataset, read_class_names
from seed import set_seed


def validate_detector(model, args, names):
    """Run the Ultralytics validation pass at the reported confidence and NMS thresholds."""
    results = model.val(
        data=str((args.dataset / "data.yaml").resolve()),
        split="val",
        imgsz=args.input_size,
        batch=1,
        conf=args.conf,
        iou=args.iou,
        workers=args.num_workers,
        device=resolve_device(args.device),
        project=str(args.project),
        name=f"{args.exp}_val",
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    box = results.box
    metrics = {"precision": float(box.mp), "recall": float(box.mr), "map50": float(box.map50)}
    per_class = {names[int(c)]: float(ap) for c, ap in zip(box.ap_class_index, box.ap50)}
    return metrics, {"map50_per_class": per_class, "map50_95": float(box.map)}


def build_report(args, config, names, metrics, extra, stats, latency, counts):
    """Assemble the Stage 3 detection result in the team's results JSON format."""
    report = {
        "exp": args.exp,
        "stage": 3,
        "description": args.description,
        "settings": {
            "model_name": args.model_name,
            "detector": config.get("detector"),
            "pretrained_source": config.get("pretrained_source"),
            "input_size": args.input_size,
            "batch_size": 1,
            "seed": args.seed,
            "class_order": names,
            "bbox_format": config["bbox_format"],
            "validation_images": counts["validation"]["images"],
            "validation_boxes": counts["validation"]["boxes"],
        },
        "metrics": metrics,
        "conf_threshold": args.conf,
        "nms_iou_threshold": args.iou,
        "params": stats["params"],
        "trainable_params": stats["trainable_params"],
        "checkpoint_mb": stats["checkpoint_mb"],
        "latency_ms": latency,
        "latency_device": device_name(args.device),
        "latency_runs": args.runs,
        "extra": extra,
    }
    train_report = args.out_dir / f"{args.exp}_train.json"
    if train_report.is_file():
        # Carry the training history and selected epoch, so the report has one source.
        trained = json.loads(train_report.read_text(encoding="utf-8"))
        report["settings"].update({key: trained["settings"][key] for key in
                                   ("epochs", "lr", "weight_decay") if key in trained["settings"]})
        report["best_epoch"] = trained["best_epoch"]
        report["history"] = trained["history"]
    return report


def parse_args():
    """Read the Stage 3 reporting thresholds from config unless explicitly overridden."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", required=True, type=Path)
    parser.add_argument("--dataset", type=Path, default=Path("../data/factoryvision_yolo"))
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--description", default="Ultralytics YOLO detector")
    parser.add_argument("--exp", default="D1")
    parser.add_argument("--input_size", type=int)
    parser.add_argument("--conf", type=float)
    parser.add_argument("--iou", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--runs", type=int, default=LATENCY_RUNS)
    parser.add_argument("--project", type=Path, default=Path("runs"))
    parser.add_argument("--out_dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    args.checkpoint = args.checkpoint or Path(config["checkpoint_file"])
    for name, key in (("input_size", "input_size"), ("conf", "confidence_threshold"),
                      ("iou", "nms_iou_threshold")):
        if getattr(args, name) is None:
            setattr(args, name, config[key])
        if getattr(args, name) is None:
            parser.error(f"Set {key} in the config or pass --{name} for this NMS detector")
    if args.input_size < 1 or not all(0 <= t <= 1 for t in (args.conf, args.iou)):
        parser.error("Use a positive input size and thresholds between 0 and 1")
    if args.runs < 1:
        parser.error("Use a positive number of timed runs; the team reports 100")
    if not args.exp.isalnum():
        parser.error("Use an alphanumeric experiment ID such as D1")
    return args, config


def main():
    """Validate the final checkpoint, time it and write results/<exp>.json."""
    args, config = parse_args()
    set_seed(args.seed)
    names = read_class_names(args.data_root, config)
    counts = prepare_dataset(args.data_root, args.dataset, config)
    model = load_detector(args.checkpoint, names, require_nms=True)
    args.model_name = architecture_name(model)
    metrics, extra = validate_detector(model, args, names)
    stats = model_stats(model, args.checkpoint)
    sample = detection_pairs(args.data_root, "validation")[0][0]
    latency = measure_latency(model, load_image(sample), args.input_size,
                              args.conf, args.iou, args.device, args.runs)
    report = build_report(args, config, names, metrics, extra, stats, latency, counts)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{args.exp}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[{args.exp}] precision={metrics['precision']:.4f} recall={metrics['recall']:.4f} "
          f"map50={metrics['map50']:.4f} latency={latency:.2f}ms "
          f"size={stats['checkpoint_mb']:.2f}MB report={args.out_dir / f'{args.exp}.json'}")


if __name__ == "__main__":
    main()
