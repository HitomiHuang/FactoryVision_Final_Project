"""Build or load the Ultralytics YOLO detector and measure its size and latency."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image


DEFAULT_WEIGHTS = "yolov8n.pt"
WARMUP_RUNS = 10
LATENCY_RUNS = 100

# Public COCO-pretrained weights published with Ultralytics. Keep the description
# factual: it is copied into config.json as the Stage 3 pretrained source.
PRETRAINED_SOURCES = {
    "yolov8n.pt": "Ultralytics YOLOv8n COCO-pretrained weights (public release asset)",
    "yolov8s.pt": "Ultralytics YOLOv8s COCO-pretrained weights (public release asset)",
    "yolov8m.pt": "Ultralytics YOLOv8m COCO-pretrained weights (public release asset)",
    "yolo11n.pt": "Ultralytics YOLO11n COCO-pretrained weights (public release asset)",
    "yolo11s.pt": "Ultralytics YOLO11s COCO-pretrained weights (public release asset)",
    "yolo11m.pt": "Ultralytics YOLO11m COCO-pretrained weights (public release asset)",
}


def resolve_device(device):
    """Resolve auto to CUDA if available, otherwise CPU, as an Ultralytics device string."""
    if str(device) == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return str(device)


def device_name(device):
    """Name the measuring device, so the team can compare latency across stages."""
    device = resolve_device(device)
    if device.startswith("cuda"):
        return torch.cuda.get_device_name(torch.device(device))
    return f"CPU ({torch.get_num_threads()} threads)"


def pretrained_source(weights):
    """Describe the public pretrained weights used to start training."""
    name = Path(weights).name
    if name not in PRETRAINED_SOURCES:
        raise ValueError(f"Unknown pretrained weights {name}. Pass --pretrained_source with the "
                         f"real public source, or add the name to PRETRAINED_SOURCES.")
    return PRETRAINED_SOURCES[name]


def build_model(weights=DEFAULT_WEIGHTS):
    """Load public pretrained detection weights for fine-tuning on the course classes."""
    from ultralytics import YOLO

    if Path(weights).suffix != ".pt":
        raise ValueError("Start from public pretrained .pt weights, not a YAML definition")
    model = YOLO(str(weights), task="detect")
    if model.task != "detect":
        raise ValueError(f"Expected a detection model, got task {model.task!r}")
    return model


def load_detector(checkpoint, class_order, require_nms=False):
    """Load a trained checkpoint and verify its task and six class names in order."""
    from ultralytics import YOLO

    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Local trained checkpoint required: {checkpoint}")
    model = YOLO(str(checkpoint), task="detect")
    names = [model.names[i] for i in range(len(model.names))]
    if model.task != "detect" or names != list(class_order):
        raise ValueError(f"Expected a detection checkpoint with class order {list(class_order)}, "
                         f"got task {model.task!r} and names {names}")
    if require_nms and getattr(model.model, "end2end", False):
        raise ValueError("This analysis expects a YOLO detector that uses NMS")
    return model


def architecture_name(model):
    """Name the weights the training run started from, for example yolov8n."""
    train_args = (getattr(model, "ckpt", None) or {}).get("train_args") or {}
    started_from = train_args.get("model") or ""
    if not started_from:
        started_from = getattr(model.model, "yaml", {}).get("yaml_file", "") or ""
    return Path(started_from).stem or "unknown"


def model_stats(model, ckpt_path):
    """Count parameters and measure the actual checkpoint in MiB.

    Ultralytics freezes every parameter while loading a checkpoint for inference, so the
    requires_grad count is 0 here. Stage 3 trains the whole network without frozen layers,
    so the full count is reported as trainable. Revisit this if a run freezes any layer.
    """
    parameters = list(model.model.parameters())
    params = sum(p.numel() for p in parameters)
    trainable = sum(p.numel() for p in parameters if p.requires_grad)
    return {
        "params": params,
        "trainable_params": trainable or params,
        "checkpoint_mb": Path(ckpt_path).stat().st_size / (1024**2),
    }


def load_image(path):
    """Read one image into the BGR array Ultralytics expects, outside any timed loop."""
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))[:, :, ::-1].copy()


@torch.inference_mode()
def measure_latency(model, image, input_size, conf, iou, device, runs=LATENCY_RUNS):
    """Return batch-one predict latency in ms, including NMS and excluding file reads."""
    if runs < 1:
        raise ValueError("runs must be positive; use 100 for the report")
    device = resolve_device(device)
    options = dict(imgsz=input_size, conf=conf, iou=iou, device=device,
                   batch=1, verbose=False, save=False, augment=False)
    for _ in range(WARMUP_RUNS):
        model.predict(source=image, **options)
    if device.startswith("cuda"):
        torch.cuda.synchronize(torch.device(device))
    start = perf_counter()
    for _ in range(runs):
        model.predict(source=image, **options)
        if device.startswith("cuda"):
            torch.cuda.synchronize(torch.device(device))
    return (perf_counter() - start) * 1000 / runs
