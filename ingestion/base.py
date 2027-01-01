from abc import ABC, abstractmethod
from collections.abc import Iterator

import torch


class IngestionSource(ABC):
    """
    Base interface for label-free image ingestion sources.

    Sources yield image batches only.
    Ground-truth labels must not enter the production
    monitoring pipeline.
    """

    @abstractmethod
    def __iter__(self) -> Iterator[torch.Tensor]:
        """
        Yield image batches in their intended processing order.
        """
        raise NotImplementedError