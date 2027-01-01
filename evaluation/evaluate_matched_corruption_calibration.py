
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from models.resnet import create_resnet18
from data.corruption_dataset import CIFAR10CorruptionDataset

from calibration.metrics import (
    expected_calibration_error,
    negative_log_likelihood,
    brier_score,
    classification_accuracy,
)


SPLIT_PATH = Path("experiments/lf007_data_split.json")
CHECKPOINT_PATH = Path("checkpoints/best_resnet18.pth")
OUTPUT_PATH = Path(
    "experiments/matched_corruption_calibration_results.json"
)

CORRUPTIONS = [
    "gaussian_noise",
    "motion_blur",
    "fog",
    "brightness",
    "contrast",
]

SEVERITIES = [1, 2, 3, 4, 5]
BATCH_SIZE = 64
WINDOW_SIZE = 100
EXPECTED_WINDOWS = 50


def calculate_sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def evaluate_condition(model, corruption, severity, indices, device):
    dataset = CIFAR10CorruptionDataset(
        corruption=corruption,
        severity=severity,
    )

    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    all_logits = []
    all_labels = []

    model.eval()

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(
                device,
                non_blocking=True,
            )

            logits = model(images)

            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())

    all_logits = torch.cat(all_logits, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    if len(all_labels) != len(indices):
        raise ValueError(
            f"Expected {len(indices)} labels, "
            f"received {len(all_labels)}."
        )

    return {
        "corruption": corruption,
        "severity": severity,
        "num_samples": len(indices),
        "accuracy": classification_accuracy(
            all_logits,
            all_labels,
        ),
        "ece": expected_calibration_error(
            all_logits,
            all_labels,
        ),
        "nll": negative_log_likelihood(
            all_logits,
            all_labels,
        ),
        "brier_score": brier_score(
            all_logits,
            all_labels,
        ),
    }, all_labels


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
    # 2. Load the exact clean-monitoring indices
    # --------------------------------------------------

    with open(SPLIT_PATH, encoding="utf-8") as file:
        split = json.load(file)

    monitoring_windows = split["windows"]["clean_monitoring"]

    if len(monitoring_windows) != EXPECTED_WINDOWS:
        raise ValueError(
            f"Expected {EXPECTED_WINDOWS} monitoring windows, "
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

    if len(monitoring_indices) != 5000:
        raise ValueError("Expected exactly 5000 monitoring indices.")

    if len(set(monitoring_indices)) != len(monitoring_indices):
        raise ValueError("Duplicate monitoring indices found.")

    if min(monitoring_indices) < 0 or max(monitoring_indices) >= 10000:
        raise ValueError("Monitoring index outside CIFAR-10-C severity block.")

    print("Monitoring samples:", len(monitoring_indices))
    print("Monitoring windows:", len(monitoring_windows))

    # --------------------------------------------------
    # 3. Load the same ResNet-18 checkpoint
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

    model = create_resnet18(num_classes=10)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Checkpoint SHA256:", checkpoint_hash)

    # --------------------------------------------------
    # 4. Evaluate all matched corruption conditions
    # --------------------------------------------------

    all_results = []
    reference_labels = None

    total_conditions = len(CORRUPTIONS) * len(SEVERITIES)
    completed = 0

    for corruption in CORRUPTIONS:
        for severity in SEVERITIES:

            completed += 1

            print(
                f"\n[{completed}/{total_conditions}] "
                f"{corruption}, severity {severity}"
            )

            result, labels = evaluate_condition(
                model=model,
                corruption=corruption,
                severity=severity,
                indices=monitoring_indices,
                device=device,
            )

            # Confirm label ordering is identical across conditions.
            if reference_labels is None:
                reference_labels = labels.clone()
            elif not torch.equal(reference_labels, labels):
                raise ValueError(
                    "Label ordering differs across corruption conditions."
                )

            all_results.append(result)

            print(
                f"Accuracy: {result['accuracy']:.4f}% | "
                f"ECE: {result['ece']:.6f} | "
                f"NLL: {result['nll']:.6f} | "
                f"Brier: {result['brier_score']:.6f}"
            )

    # --------------------------------------------------
    # 5. Construct experiment record
    # --------------------------------------------------

    output = {
        "experiment_id": "LF-007",
        "experiment_name": (
            "matched_sample_corruption_calibration_evaluation"
        ),
        "stage": "matched_label_based_calibration_evaluation",
        "dataset": "CIFAR-10-C",
        "model": "CIFAR-10 ResNet-18",
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_sha256": checkpoint_hash,
        "device": str(device),

        "partition": "clean_monitoring",
        "partition_source": str(SPLIT_PATH),
        "num_samples_per_condition": len(monitoring_indices),
        "num_windows": len(monitoring_windows),
        "window_size": WINDOW_SIZE,

        "corruptions": CORRUPTIONS,
        "severities": SEVERITIES,
        "num_conditions": len(all_results),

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
        "same_sample_indices_across_conditions": True,
        "label_order_consistent_across_conditions": True,

        "results": all_results,

        "methodological_notes": [
            "Only the clean-monitoring partition indices were evaluated.",
            "The same 5000 indices were used for every corruption and severity.",
            "Labels were used only for offline calibration and accuracy metrics.",
            "The label-free monitoring procedure was not modified.",
            "Metric implementations were reused from calibration.metrics.",
            "These metrics are directly matched to the monitoring sample population.",
        ],
    }

    # --------------------------------------------------
    # 6. Save without overwriting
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

    print("\n" + "=" * 70)
    print("Matched-sample evaluation completed.")
    print("Conditions:", len(all_results))
    print("Samples per condition:", len(monitoring_indices))
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
