from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

from data.dataset import load_dataset_config
from data.transforms import get_test_transforms
from models.resnet import create_resnet18
from proxies.signals import extract_prediction_signals


def load_inference_model(
    checkpoint_path="checkpoints/best_resnet18.pth",
    device="auto"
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
        weights_only=False
    )

    required_keys = {
        "epoch",
        "best_accuracy",
        "classes",
        "model_state_dict"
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
    config_path="configs/dataset.yaml"
):
    """Load the official CIFAR-10 test dataset in deterministic order."""

    config = load_dataset_config(config_path)

    transform = get_test_transforms(
        config["normalization"]["mean"],
        config["normalization"]["std"]
    )

    dataset = CIFAR10(
        root=config["root"],
        train=False,
        download=config["download"],
        transform=transform
    )

    return dataset


def replay_dataset(
    dataset,
    model,
    device,
    window_size=100,
    batch_size=64,
    num_workers=0
):
    """
    Replay an ordered dataset and yield label-free monitoring windows.

    Ground-truth labels are deliberately excluded from yielded outputs.

    Each yielded window contains:
    - window_index
    - sample_count
    - logits
    - prediction_signals
    """

    if window_size <= 0:
        raise ValueError("window_size must be positive.")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if len(dataset) == 0:
        raise ValueError("Dataset cannot be empty.")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda"
    )

    model.eval()

    window_logits = []
    window_sample_count = 0
    window_index = 0

    with torch.inference_mode():

        for images, _ in loader:

            images = images.to(
                device,
                non_blocking=True
            )

            batch_logits = model(images)

            if not torch.isfinite(batch_logits).all():
                raise ValueError(
                    "Model produced non-finite logits."
                )

            batch_logits = batch_logits.detach().cpu()

            offset = 0

            while offset < batch_logits.shape[0]:

                remaining = window_size - window_sample_count

                take = min(
                    remaining,
                    batch_logits.shape[0] - offset
                )

                window_logits.append(
                    batch_logits[offset:offset + take]
                )

                window_sample_count += take
                offset += take

                if window_sample_count == window_size:

                    complete_logits = torch.cat(
                        window_logits,
                        dim=0
                    )

                    signals = extract_prediction_signals(
                        complete_logits
                    )

                    yield {
                        "window_index": window_index,
                        "sample_count": window_sample_count,
                        "logits": complete_logits,
                        "prediction_signals": signals
                    }

                    window_index += 1
                    window_logits = []
                    window_sample_count = 0

    # Yield the final incomplete window, if one exists.
    if window_sample_count > 0:

        complete_logits = torch.cat(
            window_logits,
            dim=0
        )

        signals = extract_prediction_signals(
            complete_logits
        )

        yield {
            "window_index": window_index,
            "sample_count": window_sample_count,
            "logits": complete_logits,
            "prediction_signals": signals
        }
