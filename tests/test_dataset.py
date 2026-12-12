
import torch
from data.dataset import get_cifar10_loaders


def test_cifar10_dataset_loading():
    train_loader, test_loader, classes = get_cifar10_loaders()

    assert len(train_loader.dataset) == 50000
    assert len(test_loader.dataset) == 10000
    assert len(classes) == 10

    images, labels = next(iter(train_loader))

    assert images.shape == (64, 3, 32, 32)
    assert labels.shape == (64,)

    assert images.dtype.is_floating_point
    assert labels.dtype == torch.long
