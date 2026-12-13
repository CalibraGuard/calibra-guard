
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models.resnet import create_resnet18
from data.corruption_dataset import CIFAR10CorruptionDataset
from proxies.signals import (
    extract_prediction_signals,
    total_variation_distance
)


def evaluate_label_free_signals(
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

    model.eval()

    # Label-free monitoring path:
    # Ground-truth labels are deliberately ignored.
    with torch.no_grad():
        for images, _ in loader:

            images = images.to(device, non_blocking=True)

            logits = model(images)

            all_logits.append(logits.cpu())

    all_logits = torch.cat(all_logits, dim=0)

    signals = extract_prediction_signals(all_logits)

    return {
        "corruption": corruption,
        "severity": severity,
        "num_samples": len(all_logits),
        "signals": signals
    }


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Evaluation device:", device)

    # Load matched clean reference profile.
    with open(
        "experiments/clean_test_reference_profile.json", "r"
    ) as file:
        reference = json.load(file)

    reference_signals = reference["signals"]

    # Load the same trained model checkpoint.
    checkpoint = torch.load(
        "checkpoints/best_resnet18.pth",
        map_location=device,
        weights_only=False
    )

    model = create_resnet18(num_classes=10)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    print("Loaded checkpoint epoch:", checkpoint["epoch"])

    # LF-006: Evaluate four additional corruption types.
    corruption_types = [
        "motion_blur",
        "fog",
        "brightness",
        "contrast"
    ]

    all_results = []

    print("\n===== Multi-Corruption Label-Free Evaluation =====")
    print("-" * 85)

    for corruption in corruption_types:

        print(f"\nCorruption: {corruption}")
        print("-" * 75)

        for severity in range(1, 6):

            result = evaluate_label_free_signals(
                model=model,
                corruption=corruption,
                severity=severity,
                device=device
            )

            signals = result["signals"]

            # Compare current signals with clean reference.
            confidence_change = (
                signals["mean_confidence"]
                - reference_signals["mean_confidence"]
            )

            entropy_change = (
                signals["mean_entropy"]
                - reference_signals["mean_entropy"]
            )

            # Calculate predicted-class distribution drift.
            reference_distribution = reference_signals[
                "predicted_class_distribution"
            ]

            current_distribution = signals[
                "predicted_class_distribution"
            ]

            tvd = total_variation_distance(
                reference_distribution,
                current_distribution
            )

            result["reference_differences"] = {
                "mean_confidence_change": confidence_change,
                "mean_entropy_change": entropy_change,
                "total_variation_distance": tvd
            }

            all_results.append(result)

            print(
                f"Severity {severity} | "
                f"Confidence: {signals['mean_confidence']:.4f} | "
                f"Entropy: {signals['mean_entropy']:.4f} | "
                f"Normalized Entropy: "
                f"{signals['normalized_entropy']:.4f}"
            )

            print(
                f"  Confidence change: {confidence_change:+.4f} | "
                f"Entropy change: {entropy_change:+.4f} | "
                f"TVD: {tvd:.4f}"
            )

    # Save LF-006 results separately.
    output = {
        "experiment_id": "LF-006",
        "experiment_name": "multi_corruption_label_free_signal_analysis",
        "dataset": "CIFAR-10-C",
        "model": "ResNet-18",
        "checkpoint_epoch": checkpoint["epoch"],
        "reference_profile": "clean_test_reference_profile.json",
        "corruption_types": corruption_types,
        "severity_levels": [1, 2, 3, 4, 5],
        "results": all_results
    }

    output_path = Path(
        "experiments/multi_corruption_label_free_signals.json"
    )

    with open(output_path, "w") as file:
        json.dump(output, file, indent=4)

    print("\nTotal evaluations:", len(all_results))
    print("Saved results to:", output_path)


if __name__ == "__main__":
    main()
