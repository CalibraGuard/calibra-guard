
import torch

from torch.utils.data import DataLoader
from models.resnet import create_resnet18
from data.dataset import get_cifar10_train_val_test_loaders

from calibration.metrics import (
    expected_calibration_error,
    negative_log_likelihood,
    brier_score,
    classification_accuracy
)


def evaluate_calibration():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Evaluation device:", device)

    # Load the official test dataset.
    _, _, test_loader, classes = (
        get_cifar10_train_val_test_loaders()
    )

    # Load the trained model.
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
    all_labels = []

    # Collect predictions without updating model weights.
    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)

            all_logits.append(logits)
            all_labels.append(labels)

    all_logits = torch.cat(all_logits, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    # Calculate calibration and classification metrics.
    accuracy = classification_accuracy(
        all_logits, all_labels
    )

    ece = expected_calibration_error(
        all_logits, all_labels
    )

    nll = negative_log_likelihood(
        all_logits, all_labels
    )

    brier = brier_score(
        all_logits, all_labels
    )

    print("\n===== CIFAR-10 Baseline Evaluation =====")
    print(f"Test samples: {len(all_labels)}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"ECE: {ece:.4f}")
    print(f"NLL: {nll:.4f}")
    print(f"Brier Score: {brier:.4f}")


if __name__ == "__main__":
    evaluate_calibration()
