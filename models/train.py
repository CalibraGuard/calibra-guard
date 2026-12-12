
import os
import random
import yaml
import numpy as np
import torch
import torch.nn as nn

from torch.optim import SGD
from torch.optim.lr_scheduler import MultiStepLR

from models.resnet import create_resnet18
from data.dataset import get_cifar10_train_val_test_loaders


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, 100.0 * correct / total


def train_model(config_path="configs/model.yaml"):
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    training_config = config["training"]
    runtime_config = config["runtime"]

    # Set random seeds for reproducibility.
    set_seed(runtime_config["seed"])

    # Select training device.
    requested_device = runtime_config["device"]

    if requested_device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(requested_device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    print(f"Training device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Load training, validation, and official test datasets.
    train_loader, val_loader, test_loader, classes = (
        get_cifar10_train_val_test_loaders(
            seed=runtime_config["seed"]
        )
    )

    print(f"Training images: {len(train_loader.dataset)}")
    print(f"Validation images: {len(val_loader.dataset)}")
    print(f"Official test images: {len(test_loader.dataset)}")

    # Initialize ResNet-18.
    model = create_resnet18(
        num_classes=config["model"]["num_classes"]
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = SGD(
        model.parameters(),
        lr=training_config["learning_rate"],
        momentum=training_config["momentum"],
        weight_decay=training_config["weight_decay"]
    )

    scheduler = MultiStepLR(
        optimizer,
        milestones=config["scheduler"]["milestones"],
        gamma=config["scheduler"]["gamma"]
    )

    checkpoint_dir = runtime_config["checkpoint_dir"]
    os.makedirs(checkpoint_dir, exist_ok=True)

    best_accuracy = 0.0

    # Training loop.
    for epoch in range(training_config["epochs"]):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        # Validation is used for checkpoint selection.
        val_loss, val_accuracy = evaluate(
            model,
            val_loader,
            criterion,
            device
        )

        scheduler.step()

        print(
            f"Epoch [{epoch + 1}/{training_config['epochs']}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_accuracy:.2f}% "
            f"Val Loss: {val_loss:.4f} "
            f"Val Acc: {val_accuracy:.2f}%"
        )

        # Save the best model based on validation accuracy.
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_accuracy": best_accuracy,
                    "classes": classes
                },
                os.path.join(
                    checkpoint_dir,
                    "best_resnet18.pth"
                )
            )

            print("Best validation checkpoint saved.")

    print(
        f"\nBest validation accuracy: {best_accuracy:.2f}%"
    )

    return model


if __name__ == "__main__":
    train_model()
