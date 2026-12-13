
import json
from pathlib import Path

import torch

from models.resnet import create_resnet18
from data.dataset import get_cifar10_train_val_test_loaders
from proxies.signals import extract_prediction_signals


def build_reference_profile():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Evaluation device:", device)

    # Load the reproducible CIFAR-10 validation split.
    _, val_loader, _, classes = (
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

    # Generate predictions without using validation labels.
    with torch.no_grad():

        for images, _ in val_loader:

            images = images.to(device)

            logits = model(images)

            all_logits.append(logits.cpu())

    all_logits = torch.cat(all_logits, dim=0)

    # Extract label-free prediction statistics.
    signals = extract_prediction_signals(all_logits)

    # Construct the reference profile.
    profile = {
        "experiment_id": "LF-002",
        "experiment_name": "clean_reference_profile",
        "dataset": "CIFAR-10",
        "split": "validation",
        "num_samples": len(all_logits),
        "num_classes": len(classes),
        "classes": classes,
        "model": "ResNet-18",
        "checkpoint_epoch": checkpoint["epoch"],
        "signals": signals
    }

    # Save the reference profile.
    output_path = Path("experiments/clean_reference_profile.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as file:
        json.dump(profile, file, indent=4)

    print("\n===== Clean Reference Profile =====")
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
    build_reference_profile()
