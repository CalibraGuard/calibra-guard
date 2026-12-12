
import yaml
from pathlib import Path
from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader


from data.transforms import (
    get_train_transforms,
    get_test_transforms
)


def load_dataset_config(config_path="configs/dataset.yaml"):
    """Load dataset settings from YAML."""
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    return config["dataset"]


def get_cifar10_loaders(config_path="configs/dataset.yaml"):
    """Download CIFAR-10 and create train/test DataLoaders."""

    config = load_dataset_config(config_path)

    root = config["root"]
    batch_size = config["batch_size"]
    num_workers = config["num_workers"]
    pin_memory = config["pin_memory"]

    mean = config["normalization"]["mean"]
    std = config["normalization"]["std"]

    train_transform = get_train_transforms(mean, std)
    test_transform = get_test_transforms(mean, std)

    train_dataset = CIFAR10(
        root=root,
        train=True,
        download=config["download"],
        transform=train_transform
    )

    test_dataset = CIFAR10(
        root=root,
        train=False,
        download=config["download"],
        transform=test_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=config["train"]["shuffle"],
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=config["test"]["shuffle"],
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    return train_loader, test_loader, train_dataset.classes


