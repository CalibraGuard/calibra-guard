
import torch

from torch.utils.data import DataLoader

from models.resnet import create_resnet18
from data.corruption_dataset import CIFAR10CorruptionDataset

from calibration.metrics import (
    expected_calibration_error,
    negative_log_likelihood,
    brier_score,
    classification_accuracy
)


def evaluate_corruption(
    model,
    corruption,
    severity,
    device,
    batch_size=64
):
    dataset = CIFAR10CorruptionDataset(
        corruption=corruption,
        severity=severity
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    all_logits = []
    all_labels = []

    model.eval()

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(images)

            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())

    all_logits = torch.cat(all_logits, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    return {
        "corruption": corruption,
        "severity": severity,
        "accuracy": classification_accuracy(
            all_logits, all_labels
        ),
        "ece": expected_calibration_error(
            all_logits, all_labels
        ),
        "nll": negative_log_likelihood(
            all_logits, all_labels
        ),
        "brier": brier_score(
            all_logits, all_labels
        )
    }


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Evaluation device:", device)

    # Load the trained ResNet-18.
    checkpoint = torch.load(
        "checkpoints/best_resnet18.pth",
        map_location=device,
        weights_only=False
    )

    model = create_resnet18(num_classes=10)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    print("Loaded checkpoint from epoch:", checkpoint["epoch"])

    corruption = "gaussian_noise"

    print(f"\nEvaluating corruption: {corruption}")
    print("-" * 75)

    for severity in range(1, 6):

        results = evaluate_corruption(
            model=model,
            corruption=corruption,
            severity=severity,
            device=device
        )

        print(
            f"Severity {severity} | "
            f"Accuracy: {results['accuracy']:.2f}% | "
            f"ECE: {results['ece']:.4f} | "
            f"NLL: {results['nll']:.4f} | "
            f"Brier: {results['brier']:.4f}"
        )


if __name__ == "__main__":
    main()
