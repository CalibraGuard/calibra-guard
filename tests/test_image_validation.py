
from io import BytesIO

import pytest
import torch
from PIL import Image
from torchvision import transforms

from api.image_validation import (
    ImageValidationError,
    preprocess_image,
)


def create_image_bytes(
    size=(32, 32),
    mode="RGB",
    image_format="PNG",
):
    image = Image.new(mode, size, color=0)

    buffer = BytesIO()
    image.save(buffer, format=image_format)

    return buffer.getvalue()


@pytest.fixture
def image_transform():
    return transforms.ToTensor()


def test_valid_png_is_preprocessed(image_transform):
    image_bytes = create_image_bytes(image_format="PNG")

    result = preprocess_image(image_bytes, image_transform)

    assert isinstance(result, torch.Tensor)
    assert result.shape == (3, 32, 32)
    assert torch.is_floating_point(result)
    assert torch.isfinite(result).all()


def test_valid_jpeg_is_preprocessed(image_transform):
    image_bytes = create_image_bytes(image_format="JPEG")

    result = preprocess_image(image_bytes, image_transform)

    assert result.shape == (3, 32, 32)


def test_empty_image_is_rejected(image_transform):
    with pytest.raises(ImageValidationError, match="empty"):
        preprocess_image(b"", image_transform)


def test_corrupt_image_is_rejected(image_transform):
    with pytest.raises(ImageValidationError):
        preprocess_image(b"not-an-image", image_transform)


def test_unsupported_format_is_rejected(image_transform):
    image_bytes = create_image_bytes(image_format="GIF")

    with pytest.raises(ImageValidationError, match="Unsupported image format"):
        preprocess_image(image_bytes, image_transform)


def test_wrong_dimensions_are_rejected(image_transform):
    image_bytes = create_image_bytes(size=(64, 64))

    with pytest.raises(ImageValidationError, match="dimensions"):
        preprocess_image(image_bytes, image_transform)


@pytest.mark.parametrize("mode", ["L", "RGBA"])
def test_non_rgb_images_are_rejected(image_transform, mode):
    image_bytes = create_image_bytes(mode=mode)

    with pytest.raises(ImageValidationError, match="colour mode"):
        preprocess_image(image_bytes, image_transform)


def test_non_tensor_transform_output_is_rejected():
    image_bytes = create_image_bytes()

    with pytest.raises(ImageValidationError, match="PyTorch tensor"):
        preprocess_image(image_bytes, lambda image: [1, 2, 3])


def test_wrong_tensor_shape_is_rejected():
    image_bytes = create_image_bytes()

    with pytest.raises(ImageValidationError, match="unexpected tensor shape"):
        preprocess_image(
            image_bytes,
            lambda image: torch.zeros((3, 64, 64)),
        )


def test_non_finite_tensor_is_rejected():
    image_bytes = create_image_bytes()

    with pytest.raises(ImageValidationError, match="non-finite"):
        preprocess_image(
            image_bytes,
            lambda image: torch.full((3, 32, 32), float("nan")),
        )


def test_transform_must_be_callable():
    image_bytes = create_image_bytes()

    with pytest.raises(ValueError, match="transform"):
        preprocess_image(image_bytes, None)
