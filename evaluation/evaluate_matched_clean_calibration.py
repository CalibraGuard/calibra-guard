import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from models.resnet import create_resnet18
from data.dataset import get_cifar10_train_val_test_loaders

from calibration.metrics import (
    expected_calibration_error,
    negative_log_likelihood,
    brier_score,
    classification_accuracy,
)


SPLIT_PATH = Path("experiments/lf007_data_split.json")
CHECKPOINT_PATH = Path("checkpoints/best_resnet18.pth")
OUTPUT_PATH = Path(
    "experiments/matched_clean_calibration_results.json"
)

BATCH_SIZE = 64
WINDOW_SIZE = 100
EXPECTED_WINDOWS = 50
EXPECTED_SAMPLES = 5000


def calculate_sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def main():

    # --------------------------------------------------
    # 1. Validate input files and output path
    # --------------------------------------------------

    for path in (SPLIT_PATH, CHECKPOINT_PATH):
        if not path.exists():
            raise FileNotFoundError(path)

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"{OUTPUT_PATH} already exists. "
            "Refusing to overwrite an experiment result."
        )

    # --------------------------------------------------
    # 2. Load exact clean-monitoring indices
    # --------------------------------------------------

    with open(SPLIT_PATH, encoding="utf-8") as file:
        split = json.load(file)

    monitoring_windows = split["windows"]["clean_monitoring"]

    if len(monitoring_windows) != EXPECTED_WINDOWS:
        raise ValueError(
            f"Expected {EXPECTED_WINDOWS} windows, "
            f"found {len(monitoring_windows)}."
        )

    if any(
        len(window) != WINDOW_SIZE
        for window in monitoring_windows
    ):
        raise ValueError(
            "Every monitoring window must contain 100 indices."
        )

    monitoring_indices = [
        index
        for window in monitoring_windows
        for index in window
    ]

    if len(monitoring_indices) != EXPECTED_SAMPLES:
        raise ValueError(
            f"Expected {EXPECTED_SAMPLES} indices, "
            f"found {len(monitoring_indices)}."
        )

    if len(set(monitoring_indices)) != EXPECTED_SAMPLES:
        raise ValueError("Duplicate monitoring indices found.")

    if min(monitoring_indices) < 0 or max(monitoring_indices) >= 10000:
        raise ValueError(
            "Monitoring index outside CIFAR-10 test dataset."
        )

    print("Monitoring samples:", len(monitoring_indices))
    print("Monitoring windows:", len(monitoring_windows))

    # --------------------------------------------------
    # 3. Load official CIFAR-10 test dataset
    # --------------------------------------------------

    _, _, test_loader, classes = (
        get_cifar10_train_val_test_loaders()
    )

    test_dataset = test_loader.dataset

    if len(test_dataset) != 10000:
        raise ValueError(
            f"Expected 10000 official test samples, "
            f"found {len(test_dataset)}."
        )

    matched_dataset = Subset(
        test_dataset,
        monitoring_indices,
    )

    evaluation_loader = DataLoader(
        matched_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    # --------------------------------------------------
    # 4. Load the same ResNet-18 checkpoint
    # --------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Evaluation device:", device)

    checkpoint_hash = calculate_sha256(CHECKPOINT_PATH)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    model = create_resnet18(num_classes=len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Checkpoint SHA256:", checkpoint_hash)

    # --------------------------------------------------
    # 5. Collect predictions on matched clean samples
    # --------------------------------------------------

    all_logits = []
    all_labels = []

    with torch.no_grad():

        for images, labels in evaluation_loader:

            images = images.to(
                device,
                non_blocking=True,
            )

            logits = model(images)

            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())

    all_logits = torch.cat(all_logits, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    if len(all_labels) != EXPECTED_SAMPLES:
        raise ValueError(
            f"Expected {EXPECTED_SAMPLES} labels, "
            f"received {len(all_labels)}."
        )

    # --------------------------------------------------
    # 6. Calculate matched clean calibration metrics
    # --------------------------------------------------

    accuracy = classification_accuracy(
        all_logits,
        all_labels,
    )

    ece = expected_calibration_error(
        all_logits,
        all_labels,
    )

    nll = negative_log_likelihood(
        all_logits,
        all_labels,
    )

    brier = brier_score(
        all_logits,
        all_labels,
    )

    result = {
        "condition": "clean",
        "num_samples": len(all_labels),
        "accuracy": accuracy,
        "ece": ece,
        "nll": nll,
        "brier_score": brier,
    }

    # --------------------------------------------------
    # 7. Construct experiment record
    # --------------------------------------------------

    output = {
        "experiment_id": "LF-007",
        "experiment_name": (
            "matched_sample_clean_calibration_evaluation"
        ),
        "stage": "matched_label_based_clean_evaluation",
        "dataset": "CIFAR-10",
        "model": "CIFAR-10 ResNet-18",

        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_sha256": checkpoint_hash,

        "device": str(device),

        "partition": "clean_monitoring",
        "partition_source": str(SPLIT_PATH),

        "num_samples": len(monitoring_indices),
        "num_windows": len(monitoring_windows),
        "window_size": WINDOW_SIZE,

        "sample_indices": monitoring_indices,
        "sample_indices_sha256": hashlib.sha256(
            json.dumps(
                monitoring_indices,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),

        "metric_definitions": {
            "accuracy": "Classification accuracy, percentage.",
            "ece": (
                "15-bin top-label Expected Calibration Error, "
                "using calibration.metrics.expected_calibration_error."
            ),
            "nll": (
                "Multiclass cross-entropy, "
                "using calibration.metrics.negative_log_likelihood."
            ),
            "brier_score": (
                "Mean multiclass squared probability error, "
                "using calibration.metrics.brier_score."
            ),
        },

        "labels_used_for_monitoring": False,
        "labels_used_for_offline_evaluation": True,

        "result": result,

        "methodological_notes": [
            "Only the clean-monitoring partition indices were evaluated.",
            "The exact same 5000 indices are used in the matched corruption evaluation.",
            "The official CIFAR-10 test transform was reused.",
            "Labels were used only for offline calibration and accuracy metrics.",
            "Metrics were calculated over all 5000 samples together.",
            "The label-free monitoring procedure was not modified.",
            "Metric implementations were reused from calibration.metrics.",
        ],
    }

    # --------------------------------------------------
    # 8. Save without overwriting
    # --------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        OUTPUT_PATH,
        "x",
        encoding="utf-8",
    ) as file:
        json.dump(output, file, indent=4)

    print("\n" + "=" * 60)
    print("Matched clean evaluation completed.")
    print("Samples:", len(all_labels))
    print(f"Accuracy: {accuracy:.4f}%")
    print(f"ECE: {ece:.6f}")
    print(f"NLL: {nll:.6f}")
    print(f"Brier Score: {brier:.6f}")
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()