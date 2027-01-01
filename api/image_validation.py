
from io import BytesIO
from typing import Callable

import torch
from PIL import Image, UnidentifiedImageError


class ImageValidationError(ValueError):
    """Raised when an uploaded image violates the API input contract."""


ALLOWED_FORMATS = {"JPEG", "PNG"}
EXPECTED_SIZE = (32, 32)
EXPECTED_MODE = "RGB"


def preprocess_image(
    image_bytes: bytes,
    transform: Callable,
) -> torch.Tensor:
    """
    Validate and preprocess one uploaded CIFAR-10-compatible image.

    Accepted input:
        - JPEG or PNG
        - Exactly 32x32 pixels
        - RGB colour mode

    Returns:
        A normalized tensor with shape (3, 32, 32).

    This function does not resize images or convert colour modes.
    """

    if not isinstance(image_bytes, bytes):
        raise ImageValidationError("Image data must be provided as bytes.")

    if not image_bytes:
        raise ImageValidationError("Uploaded image is empty.")

    if transform is None or not callable(transform):
        raise ValueError("A valid preprocessing transform is required.")

    try:
        with Image.open(BytesIO(image_bytes)) as image:
            image_format = image.format

            if image_format not in ALLOWED_FORMATS:
                raise ImageValidationError(
                    "Unsupported image format. Only JPEG and PNG are accepted."
                )

            if image.size != EXPECTED_SIZE:
                raise ImageValidationError(
                    f"Invalid image dimensions. Expected 32x32, "
                    f"received {image.width}x{image.height}."
                )

            if image.mode != EXPECTED_MODE:
                raise ImageValidationError(
                    f"Invalid image colour mode. Expected RGB, "
                    f"received {image.mode}."
                )

            image.load()
            tensor = transform(image.copy())

    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError(
            "The uploaded file is not a valid readable image."
        ) from exc

    if not isinstance(tensor, torch.Tensor):
        raise ImageValidationError(
            "The preprocessing transform must return a PyTorch tensor."
        )

    if tensor.shape != (3, 32, 32):
        raise ImageValidationError(
            "Preprocessing produced an unexpected tensor shape. "
            f"Expected (3, 32, 32), received {tuple(tensor.shape)}."
        )

    if not torch.is_floating_point(tensor):
        raise ImageValidationError(
            "Preprocessing must produce a floating-point tensor."
        )

    if not torch.isfinite(tensor).all():
        raise ImageValidationError(
            "Preprocessing produced non-finite tensor values."
        )

    return tensor
