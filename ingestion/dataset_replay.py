
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

from data.dataset import load_dataset_config
from data.transforms import get_test_transforms
from models.resnet import create_resnet18
from ingestion.streaming import StreamingInference


def load_inference_model(
    checkpoint_path="checkpoints/best_resnet18.pth",
    device="auto",
):
    """Load the trained ResNet-18 checkpoint for inference."""

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    if device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    required_keys = {
        "epoch",
        "best_accuracy",
        "classes",
        "model_state_dict",
    }

    missing_keys = required_keys.difference(checkpoint.keys())

    if missing_keys:
        raise ValueError(
            f"Checkpoint is missing required keys: {sorted(missing_keys)}"
        )

    classes = checkpoint["classes"]

    model = create_resnet18(num_classes=len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, device, classes


def load_cifar10_replay_dataset(
    config_path="configs/dataset.yaml",
):
    """Load the official CIFAR-10 test dataset in deterministic order."""

    config = load_dataset_config(config_path)

    transform = get_test_transforms(
        config["normalization"]["mean"],
        config["normalization"]["std"],
    )

    dataset = CIFAR10(
        root=config["root"],
        train=False,
        download=config["download"],
        transform=transform,
    )

    return dataset


def replay_dataset(
    dataset,
    model,
    device,
    window_size=100,
    batch_size=64,
    num_workers=0,
):
    """
    Replay an ordered dataset and yield label-free monitoring windows.

    Uses StreamingInference for model inference, buffering,
    window construction, and prediction signal extraction.

    Ground-truth labels are deliberately excluded from yielded outputs.

    The final incomplete window is emitted for finite replay
    compatibility. It must not be passed to SequentialMonitor.
    """

    if window_size <= 0:
        raise ValueError("window_size must be positive.")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if len(dataset) == 0:
        raise ValueError("Dataset cannot be empty.")

    device = torch.device(device)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    stream = StreamingInference(
        model=model,
        device=device,
        window_size=window_size,
    )

    for images, _ in loader:

        windows = stream.process_batch(images)

        for window in windows:
            yield window

    # Preserve the legacy replay behaviour by emitting
    # the final incomplete window, if one exists.
    final_window = stream.flush_pending()

    if final_window is not None:
        yield final_window
