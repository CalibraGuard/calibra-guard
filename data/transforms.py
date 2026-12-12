
from torchvision import transforms


def get_train_transforms(mean, std):
    """
    Transformations applied to CIFAR-10 training images.
    """

    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])


def get_test_transforms(mean, std):
    """
    Deterministic transformations for test images.
    """

    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
