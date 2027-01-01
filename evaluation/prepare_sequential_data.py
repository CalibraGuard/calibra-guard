
import hashlib
import json
from pathlib import Path

import torch
import yaml
from torchvision.datasets import CIFAR10

from data.transforms import get_test_transforms


def calculate_sha256(file_path):
    """Calculate the SHA-256 identity of a checkpoint."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def create_windows(indices, window_size):
    """
    Divide an ordered sequence of sample indices into
    non-overlapping windows.
    """

    if len(indices) % window_size != 0:
        raise ValueError(
            "Partition size must be divisible by window size."
        )

    return [
        indices[i:i + window_size]
        for i in range(0, len(indices), window_size)
    ]


def verify_partitions(partitions, total_samples, window_size):
    """Verify partition disjointness, coverage and window integrity."""

    expected_indices = set(range(total_samples))

    partition_sets = {
        name: set(indices)
        for name, indices in partitions.items()
    }

    # Check that no two partitions share an index.
    names = list(partition_sets.keys())

    for i in range(len(names)):
        for j in range(i + 1, len(names)):

            overlap = (
                partition_sets[names[i]]
                & partition_sets[names[j]]
            )

            if overlap:
                raise ValueError(
                    f"Partition overlap detected: "
                    f"{names[i]} and {names[j]}"
                )

    # Check complete coverage of the official test set.
    combined_indices = set().union(*partition_sets.values())

    if combined_indices != expected_indices:
        raise ValueError(
            "Partitions do not cover all original sample indices."
        )

    # Check that every sample appears exactly once.
    total_partition_samples = sum(
        len(indices) for indices in partitions.values()
    )

    if total_partition_samples != total_samples:
        raise ValueError(
            "Partition sample count does not match dataset size."
        )

    # Check partition sizes and window integrity.
    window_summary = {}

    for name, indices in partitions.items():

        if len(indices) % window_size != 0:
            raise ValueError(
                f"{name} is not divisible by window size."
            )

        windows = create_windows(indices, window_size)

        flattened = [
            index
            for window in windows
            for index in window
        ]

        if flattened != indices:
            raise ValueError(
                f"Window integrity verification failed: {name}"
            )

        if any(len(window) != window_size for window in windows):
            raise ValueError(
                f"Invalid window size detected: {name}"
            )

        window_summary[name] = {
            "num_samples": len(indices),
            "num_windows": len(windows),
            "window_size": window_size
        }

    return window_summary


def prepare_sequential_data():

    # --------------------------------------------------
    # 1. Experiment configuration
    # --------------------------------------------------

    experiment_id = "LF-007"
    random_seed = 42
    window_size = 100

    total_samples = 10000

    partition_sizes = {
        "score_fitting": 2500,
        "conformal_calibration": 2500,
        "clean_monitoring": 5000
    }

    output_path = Path(
        "experiments/lf007_data_split.json"
    )

    checkpoint_path = Path(
        "checkpoints/best_resnet18.pth"
    )

    # Never overwrite an existing experiment result.
    if output_path.exists():
        raise FileExistsError(
            f"Output already exists: {output_path}\n"
            "Preserving the existing experiment file. "
            "Choose a new output filename if a new run is required."
        )

    # --------------------------------------------------
    # 2. Load existing dataset configuration
    # --------------------------------------------------

    config_path = Path("configs/dataset.yaml")

    with open(config_path, "r") as file:
        config = yaml.safe_load(file)["dataset"]

    mean = config["normalization"]["mean"]
    std = config["normalization"]["std"]

    test_transform = get_test_transforms(mean, std)

    # --------------------------------------------------
    # 3. Load official CIFAR-10 test dataset directly
    # --------------------------------------------------

    print("Loading official CIFAR-10 test dataset...")

    test_dataset = CIFAR10(
        root=config["root"],
        train=False,
        download=config["download"],
        transform=test_transform
    )

    if len(test_dataset) != total_samples:
        raise ValueError(
            f"Expected {total_samples} test samples, "
            f"found {len(test_dataset)}."
        )

    print("Dataset samples:", len(test_dataset))
    print("Number of classes:", len(test_dataset.classes))

    # --------------------------------------------------
    # 4. Generate deterministic partition indices
    # --------------------------------------------------

    print("\nGenerating deterministic data partitions...")

    generator = torch.Generator().manual_seed(random_seed)

    permutation = torch.randperm(
        total_samples,
        generator=generator
    ).tolist()

    score_end = partition_sizes["score_fitting"]

    calibration_end = (
        score_end
        + partition_sizes["conformal_calibration"]
    )

    partitions = {
        "score_fitting": permutation[:score_end],

        "conformal_calibration": permutation[
            score_end:calibration_end
        ],

        "clean_monitoring": permutation[calibration_end:]
    }

    # --------------------------------------------------
    # 5. Create non-overlapping windows
    # --------------------------------------------------

    windows = {
        name: create_windows(indices, window_size)
        for name, indices in partitions.items()
    }

    # --------------------------------------------------
    # 6. Verify partition integrity
    # --------------------------------------------------

    print("\nVerifying partitions...")

    window_summary = verify_partitions(
        partitions=partitions,
        total_samples=total_samples,
        window_size=window_size
    )

    for name, summary in window_summary.items():
        print(
            f"{name}: "
            f"{summary['num_samples']} samples, "
            f"{summary['num_windows']} windows"
        )

    print("\nPartition disjointness: PASSED")
    print("Complete index coverage: PASSED")
    print("Window integrity: PASSED")

    # --------------------------------------------------
    # 7. Verify checkpoint identity
    # --------------------------------------------------

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint_hash = calculate_sha256(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    checkpoint_epoch = checkpoint.get("epoch")

    del checkpoint

    # --------------------------------------------------
    # 8. Construct experiment metadata
    # --------------------------------------------------

    metadata = {
        "experiment_id": experiment_id,

        "experiment_name": (
            "sequential_drift_detection_data_preparation"
        ),

        "dataset": {
            "name": "CIFAR-10",
            "split": "official_test",
            "total_samples": total_samples,
            "num_classes": len(test_dataset.classes),
            "classes": test_dataset.classes
        },

        "model": {
            "architecture": "ResNet-18",
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_epoch": checkpoint_epoch,
            "checkpoint_sha256": checkpoint_hash
        },

        "random_seed": random_seed,

        "window_size": window_size,

        "partition_summary": window_summary,

        "partitions": partitions,

        "windows": windows,

        "preprocessing": {
            "transform": [
                "ToTensor",
                "Normalize"
            ],
            "normalization_mean": mean,
            "normalization_std": std,
            "deterministic": True
        },

        "verification": {
            "partitions_disjoint": True,
            "complete_coverage": True,
            "no_duplicate_indices": True,
            "window_integrity": True
        },

        "methodological_notes": [
            "No target labels are used in partition construction.",
            "No image arrays or target labels are saved.",
            "Original CIFAR-10 test indices are preserved.",
            "The same indices can be applied to corresponding CIFAR-10-C severity blocks.",
            "The score-fitting, conformal calibration and clean monitoring partitions are disjoint.",
            "All partitions originate from the same official CIFAR-10 test dataset."
        ]
    }

    # --------------------------------------------------
    # 9. Save experiment metadata
    # --------------------------------------------------

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_path, "x", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    # --------------------------------------------------
    # 10. Display final results
    # --------------------------------------------------

    print("\n========== LF-007 DATA PREPARATION ==========")

    print("Experiment:", experiment_id)
    print("Random seed:", random_seed)
    print("Window size:", window_size)
    print("Total samples:", total_samples)

    print("\nPartition summary:")

    for name, summary in window_summary.items():
        print(
            f"{name}: "
            f"{summary['num_samples']} samples | "
            f"{summary['num_windows']} windows"
        )

    print("\nCheckpoint epoch:", checkpoint_epoch)
    print("Checkpoint SHA-256:", checkpoint_hash)

    print("\nAll verification checks passed.")
    print("Saved experiment metadata to:", output_path)


if __name__ == "__main__":
    prepare_sequential_data()
