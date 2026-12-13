
from data.corruption_dataset import CIFAR10CorruptionDataset


def test_corruption_dataset():
    dataset = CIFAR10CorruptionDataset(
        corruption="gaussian_noise",
        severity=1
    )

    image, label = dataset[0]

    assert len(dataset) == 10000
    assert image.shape == (3, 32, 32)
    assert image.dtype.is_floating_point
    assert 0 <= label <= 9

    print("Corruption dataset test passed.")
    print("Dataset size:", len(dataset))
    print("Image shape:", image.shape)
    print("Label:", label)


if __name__ == "__main__":
    test_corruption_dataset()
