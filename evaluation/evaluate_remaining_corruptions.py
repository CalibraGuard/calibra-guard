
import json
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
    """Evaluate one corruption at one severity level."""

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

    results = {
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

    return results


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Evaluation device:", device)

    # Load the original trained ResNet-18 checkpoint.
    checkpoint = torch.load(
        "checkpoints/best_resnet18.pth",
        map_location=device,
        weights_only=False
    )

    model = create_resnet18(num_classes=10)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    print("Loaded checkpoint from epoch:", checkpoint["epoch"])

    # Preserve Gaussian Noise experiment separately.
    # Evaluate only the four remaining corruption types.
    corruptions = [
        "motion_blur",
        "fog",
        "brightness",
        "contrast"
    ]

    all_results = []

    for corruption in corruptions:

        print(f"\nEvaluating corruption: {corruption}")
        print("-" * 75)

        for severity in range(1, 6):

            results = evaluate_corruption(
                model=model,
                corruption=corruption,
                severity=severity,
                device=device
            )

            all_results.append(results)

            print(
                f"Severity {severity} | "
                f"Accuracy: {results['accuracy']:.2f}% | "
                f"ECE: {results['ece']:.4f} | "
                f"NLL: {results['nll']:.4f} | "
                f"Brier: {results['brier']:.4f}"
            )

    # Save results independently.
    output_path = (
        "experiments/remaining_corruption_results.json"
    )

    with open(output_path, "w") as file:

        json.dump(
            {
                "experiment": "cifar10_c_remaining_corruptions",
                "model": "ResNet-18",
                "checkpoint_epoch": checkpoint["epoch"],
                "corruptions": corruptions,
                "results": all_results
            },
            file,
            indent=4
        )

    print("\n" + "=" * 75)
    print("All remaining corruption experiments completed.")
    print("Total evaluations:", len(all_results))
    print("Results saved to:", output_path)


if __name__ == "__main__":
    main()
