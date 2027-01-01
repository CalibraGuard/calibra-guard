
from collections.abc import Iterator

import torch
from torch.utils.data import DataLoader

from ingestion.base import IngestionSource
from ingestion.dataset_replay import load_cifar10_replay_dataset
from data.dataset import load_dataset_config


class DatasetReplaySource(IngestionSource):
    """
    Label-free dataset source for deterministic replay.

    Yields image batches without exposing ground-truth labels.
    """

    def __init__(
        self,
        config_path="configs/dataset.yaml",
        batch_size=None,
        num_workers=None,
        pin_memory=None,
    ):
        config = load_dataset_config(config_path)

        self.batch_size = (
            batch_size if batch_size is not None
            else config["batch_size"]
        )

        self.num_workers = (
            num_workers if num_workers is not None
            else config["num_workers"]
        )

        self.pin_memory = (
            pin_memory if pin_memory is not None
            else config["pin_memory"]
        )

        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative.")

        self.config_path = config_path

    def __iter__(self) -> Iterator[torch.Tensor]:
        dataset = load_cifar10_replay_dataset(
            self.config_path
        )

        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

        for images, _ in loader:
            yield images
