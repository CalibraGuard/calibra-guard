
from collections import deque
from threading import Condition
from time import monotonic
from typing import Optional

import torch


class ImageQueueError(Exception):
    """Base exception for image queue errors."""


class ImageQueueFullError(ImageQueueError):
    """Raised when an image cannot be added because the queue is full."""


class ImageQueueClosedError(ImageQueueError):
    """Raised when an image is submitted after the queue has closed."""


class BoundedImageQueue:
    """
    Thread-safe bounded FIFO queue for preprocessed image tensors.

    Queue capacity is measured in individual images.

    Closing the queue:
        - Rejects future submissions.
        - Preserves images already accepted.
        - Allows consumers to drain pending images.
        - Wakes blocked consumers.
        - Makes get() return None after the queue is closed and empty.
    """

    EXPECTED_SHAPE = (3, 32, 32)

    def __init__(self, maxsize: int = 256):
        if isinstance(maxsize, bool) or not isinstance(maxsize, int):
            raise ValueError("maxsize must be a positive integer.")

        if maxsize <= 0:
            raise ValueError("maxsize must be a positive integer.")

        self._maxsize = maxsize
        self._items = deque()
        self._condition = Condition()
        self._closed = False

    @property
    def maxsize(self) -> int:
        return self._maxsize

    @property
    def qsize(self) -> int:
        with self._condition:
            return len(self._items)

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    def put(self, image: torch.Tensor) -> None:
        """
        Add one image without blocking.

        Raises:
            ValueError: If the image is not a valid preprocessed tensor.
            ImageQueueFullError: If the queue has reached capacity.
            ImageQueueClosedError: If the queue is closed.
        """

        self._validate_image(image)

        # Copy the tensor so callers cannot mutate queued data after submission.
        stored_image = image.detach().clone()

        with self._condition:
            if self._closed:
                raise ImageQueueClosedError("Image queue is closed.")

            if len(self._items) >= self._maxsize:
                raise ImageQueueFullError("Image queue is full.")

            self._items.append(stored_image)
            self._condition.notify()

    def get(self, timeout: Optional[float] = None) -> Optional[torch.Tensor]:
        """
        Retrieve the oldest image.

        Args:
            timeout:
                None blocks until an image is available or the queue closes.
                A non-negative number specifies the maximum wait in seconds.
                Zero performs a non-blocking read.

        Returns:
            The oldest queued image, or None when the queue is closed and empty.

        Raises:
            ValueError: If timeout is negative or invalid.
            TimeoutError: If no image becomes available before timeout.
        """

        if timeout is not None:
            if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
                raise ValueError("timeout must be a non-negative number or None.")

            if timeout < 0:
                raise ValueError("timeout must be a non-negative number or None.")

            deadline = monotonic() + timeout

        with self._condition:
            while not self._items:
                if self._closed:
                    return None

                if timeout == 0:
                    raise TimeoutError("Image queue is empty.")

                if timeout is None:
                    self._condition.wait()
                    continue

                remaining = deadline - monotonic()

                if remaining <= 0:
                    raise TimeoutError("Timed out waiting for an image.")

                self._condition.wait(remaining)

            return self._items.popleft()

    def close(self) -> None:
        """
        Close the queue and wake all waiting consumers.

        Existing images remain available for draining.
        Repeated calls are safe.
        """

        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def _validate_image(self, image: torch.Tensor) -> None:
        if not isinstance(image, torch.Tensor):
            raise ValueError("Queued image must be a PyTorch tensor.")

        if tuple(image.shape) != self.EXPECTED_SHAPE:
            raise ValueError(
                f"Invalid image shape. Expected {self.EXPECTED_SHAPE}, "
                f"received {tuple(image.shape)}."
            )

        if not torch.is_floating_point(image):
            raise ValueError("Queued image must contain floating-point values.")

        if not torch.isfinite(image).all():
            raise ValueError("Queued image contains non-finite values.")
