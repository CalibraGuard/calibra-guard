
import json
from pathlib import Path

import torch

from models.resnet import create_resnet18
from data.dataset import get_cifar10_train_val_test_loaders
from proxies.signals import extract_prediction_signals


def build_clean_test_reference():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Evaluation device:", device)

    # Load the official CIFAR-10 test loader.
    # Labels are not used for signal extraction.
    _, _, test_loader, classes = (
        get_cifar10_train_val_test_loaders(seed=42)
    )

    # Load the trained ResNet-18 checkpoint.
    model = create_resnet18(num_classes=len(classes))

    checkpoint = torch.load(
        "checkpoints/best_resnet18.pth",
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    all_logits = []

    # Label-free prediction collection.
    with torch.no_grad():

        for images, _ in test_loader:

            images = images.to(
                device,
                non_blocking=True
            )

            logits = model(images)

            all_logits.append(logits.cpu())

    all_logits = torch.cat(all_logits, dim=0)

    # Extract monitoring signals using logits only.
    signals = extract_prediction_signals(all_logits)

    # Construct clean test reference profile.
    profile = {
        "experiment_id": "LF-004",
        "experiment_name": "matched_clean_test_reference",
        "dataset": "CIFAR-10",
        "split": "official_test",
        "num_samples": len(all_logits),
        "num_classes": len(classes),
        "classes": classes,
        "model": "ResNet-18",
        "checkpoint_epoch": checkpoint["epoch"],
        "signals": signals
    }

    # Save the reference profile.
    output_path = Path(
        "experiments/clean_test_reference_profile.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_path, "w") as file:
        json.dump(profile, file, indent=4)

    # Display results.
    print("\n===== Clean Test Reference Profile =====")
    print("Samples:", profile["num_samples"])
    print("Checkpoint epoch:", profile["checkpoint_epoch"])
    print("Mean confidence:", signals["mean_confidence"])
    print("Mean entropy:", signals["mean_entropy"])
    print("Normalized entropy:", signals["normalized_entropy"])

    print(
        "Predicted class distribution:",
        signals["predicted_class_distribution"]
    )

    print("\nSaved to:", output_path)


if __name__ == "__main__":
    build_clean_test_reference()
