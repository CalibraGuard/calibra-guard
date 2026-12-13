
import numpy as np
import torch

from pathlib import Path
from torch.utils.data import Dataset


class CIFAR10CorruptionDataset(Dataset):

    def __init__(
        self,
        corruption="gaussian_noise",
        severity=1,
        root="data/CIFAR-10-C"
    ):

        if not 1 <= severity <= 5:
            raise ValueError("Severity must be between 1 and 5.")

        self.root = Path(root)

        corruption_path = self.root / f"{corruption}.npy"
        labels_path = self.root / "labels.npy"

        if not corruption_path.exists():
            raise FileNotFoundError(corruption_path)

        if not labels_path.exists():
            raise FileNotFoundError(labels_path)

        # Load the selected corruption.
        images = np.load(corruption_path)

        # Load corresponding labels.
        labels = np.load(labels_path)

        # Each severity level contains 10,000 images.
        start = (severity - 1) * 10000
        end = severity * 10000

        self.images = images[start:end]
        self.labels = labels[start:end]

        if len(self.images) != 10000:
            raise ValueError("Unexpected number of images.")

        if len(self.labels) != 10000:
            raise ValueError("Unexpected number of labels.")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image = self.images[index]
        label = int(self.labels[index])

        # Convert HWC image to CHW tensor.
        image = torch.from_numpy(
            image.copy()
        ).permute(2, 0, 1).float() / 255.0

        # Normalize using CIFAR-10 training statistics.
        mean = torch.tensor(
            [0.4914, 0.4822, 0.4465]
        ).view(3, 1, 1)

        std = torch.tensor(
            [0.2470, 0.2435, 0.2616]
        ).view(3, 1, 1)

        image = (image - mean) / std

        return image, label
