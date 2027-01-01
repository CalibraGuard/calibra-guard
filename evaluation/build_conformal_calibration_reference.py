
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10

from data.dataset import load_dataset_config
from data.transforms import get_test_transforms
from models.resnet import create_resnet18
from proxies.signals import (
    extract_prediction_signals,
    total_variation_distance,
)
from evaluation.build_sequential_drift_reference import (
    calculate_directional_scores,
)


SPLIT_PATH = Path("experiments/lf007_data_split.json")
REFERENCE_PATH = Path("experiments/sequential_drift_reference.json")
CHECKPOINT_PATH = Path("checkpoints/best_resnet18.pth")

OUTPUT_PATH = Path(
    "experiments/conformal_calibration_reference.json"
)

EXPECTED_WINDOW_SIZE = 100
EXPECTED_WINDOWS = 25
EXPECTED_CLASSES = 10


def calculate_sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def build_conformal_calibration_reference():

    # --------------------------------------------------
    # 1. Validate files and output path
    # --------------------------------------------------

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"{OUTPUT_PATH} already exists. "
            "Refusing to overwrite an experiment result."
        )

    split = load_json(SPLIT_PATH)
    reference = load_json(REFERENCE_PATH)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Missing checkpoint: {CHECKPOINT_PATH}"
        )

    # --------------------------------------------------
    # 2. Verify experiment and checkpoint provenance
    # --------------------------------------------------

    if split["experiment_id"] != "LF-007":
        raise ValueError("Unexpected experiment ID in split.")

    if reference["experiment_id"] != "LF-007":
        raise ValueError("Unexpected experiment ID in reference.")

    checkpoint_sha256 = calculate_sha256(CHECKPOINT_PATH)

    expected_split_hash = split["model"]["checkpoint_sha256"]
    expected_reference_hash = reference["checkpoint_sha256"]

    if checkpoint_sha256 != expected_split_hash:
        raise ValueError(
            "Checkpoint SHA256 does not match the data split record."
        )

    if checkpoint_sha256 != expected_reference_hash:
        raise ValueError(
            "Checkpoint SHA256 does not match the frozen reference."
        )

    # --------------------------------------------------
    # 3. Load conformal-calibration windows
    # --------------------------------------------------

    calibration_windows = split["windows"]["conformal_calibration"]

    if len(calibration_windows) != EXPECTED_WINDOWS:
        raise ValueError(
            f"Expected {EXPECTED_WINDOWS} calibration windows, "
            f"found {len(calibration_windows)}."
        )

    if any(
        len(window) != EXPECTED_WINDOW_SIZE
        for window in calibration_windows
    ):
        raise ValueError(
            "Every calibration window must contain 100 samples."
        )

    calibration_indices = [
        index
        for window in calibration_windows
        for index in window
    ]

    if len(calibration_indices) != len(set(calibration_indices)):
        raise ValueError(
            "Duplicate sample indices found in calibration windows."
        )

    # Ensure calibration samples are separate from score-fitting data.
    score_indices = {
        index
        for window in split["windows"]["score_fitting"]
        for index in window
    }

    if score_indices.intersection(calibration_indices):
        raise ValueError(
            "Calibration and score-fitting partitions overlap."
        )

    # --------------------------------------------------
    # 4. Load frozen Stage 2 statistics
    # --------------------------------------------------

    statistics = reference["reference_statistics"]

    pooled_distribution = reference[
        "pooled_predicted_class_distribution"
    ]

    if len(pooled_distribution) != EXPECTED_CLASSES:
        raise ValueError(
            "Unexpected number of classes in pooled distribution."
        )

    if abs(sum(pooled_distribution) - 1.0) > 1e-6:
        raise ValueError(
            "Pooled predicted-class distribution does not sum to 1."
        )

    required_signals = (
        "mean_confidence",
        "normalized_entropy",
        "tvd",
    )

    for signal_name in required_signals:
        if signal_name not in statistics:
            raise ValueError(
                f"Missing frozen statistic: {signal_name}"
            )

        if statistics[signal_name]["robust_scale"] <= 0:
            raise ValueError(
                f"Invalid robust scale for {signal_name}."
            )

    # --------------------------------------------------
    # 5. Load CIFAR-10 test dataset
    # --------------------------------------------------

    config = load_dataset_config()

    transform = get_test_transforms(
        config["normalization"]["mean"],
        config["normalization"]["std"],
    )

    dataset = CIFAR10(
        root=config["root"],
        train=False,
        download=config["download"],
        transform=transform,
    )

    if max(calibration_indices) >= len(dataset):
        raise ValueError(
            "A calibration index exceeds dataset size."
        )

    # --------------------------------------------------
    # 6. Load the same trained model
    # --------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Evaluation device:", device)

    model = create_resnet18(num_classes=EXPECTED_CLASSES)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    if checkpoint["epoch"] != reference["checkpoint_epoch"]:
        raise ValueError(
            "Checkpoint epoch does not match frozen reference."
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    # --------------------------------------------------
    # 7. Extract calibration-window signals
    # --------------------------------------------------

    window_signals = []

    with torch.no_grad():

        for window_number, indices in enumerate(
            calibration_windows,
            start=1,
        ):

            loader = DataLoader(
                Subset(dataset, indices),
                batch_size=config["batch_size"],
                shuffle=False,
                num_workers=config["num_workers"],
                pin_memory=config["pin_memory"],
            )

            window_logits = []

            for images, _ in loader:
                images = images.to(
                    device,
                    non_blocking=True,
                )

                logits = model(images)
                window_logits.append(logits.cpu())

            window_logits = torch.cat(
                window_logits,
                dim=0,
            )

            expected_shape = (
                EXPECTED_WINDOW_SIZE,
                EXPECTED_CLASSES,
            )

            if tuple(window_logits.shape) != expected_shape:
                raise ValueError(
                    f"Unexpected logits shape in window "
                    f"{window_number}: {tuple(window_logits.shape)}"
                )

            signals = extract_prediction_signals(window_logits)

            tvd = total_variation_distance(
                pooled_distribution,
                signals["predicted_class_distribution"],
            )

            window_signals.append({
                "window_id": window_number - 1,
                "num_samples": EXPECTED_WINDOW_SIZE,
                "sample_indices": indices,
                "mean_confidence": signals["mean_confidence"],
                "mean_entropy": signals["mean_entropy"],
                "normalized_entropy": signals["normalized_entropy"],
                "predicted_class_distribution":
                    signals["predicted_class_distribution"],
                "tvd": tvd,
            })

            print(
                f"Processed calibration window "
                f"{window_number}/{EXPECTED_WINDOWS}"
            )

    # --------------------------------------------------
    # 8. Apply frozen directional scoring
    # --------------------------------------------------

    scored_windows = calculate_directional_scores(
        window_signals,
        statistics,
    )

    scores = [
        window["combined_score"]
        for window in scored_windows
    ]

    if len(scores) != EXPECTED_WINDOWS:
        raise ValueError("Incorrect number of calibration scores.")

    if not all(
        torch.isfinite(torch.tensor(score)).item()
        and score >= 0
        for score in scores
    ):
        raise ValueError(
            "Calibration scores contain invalid values."
        )

    # --------------------------------------------------
    # 9. Construct experiment record
    # --------------------------------------------------

    result = {
        "experiment_id": "LF-007",
        "experiment_name":
            "conformal_calibration_reference_score_construction",
        "stage": "conformal_calibration",

        "dataset": "CIFAR-10",
        "partition": "conformal_calibration",

        "num_samples": len(calibration_indices),
        "num_windows": len(calibration_windows),
        "window_size": EXPECTED_WINDOW_SIZE,

        "model": "CIFAR-10 ResNet-18",
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_sha256": checkpoint_sha256,

        "reference_file": str(REFERENCE_PATH),
        "reference_statistics_reused": True,
        "reference_statistics_refitted": False,
        "pooled_distribution_reused": True,

        "device": str(device),
        "labels_used_for_monitoring": False,

        "method": {
            "scoring":
                "Frozen Stage 2 directional scoring function.",
            "combined_score":
                "Maximum of confidence, entropy and TVD directional deviations.",
            "calibration_role":
                "Initial score set for sequential conformal calibration.",
        },

        "window_signals": window_signals,
        "scored_windows": scored_windows,

        "calibration_scores": scores,

        "methodological_notes": [
            "Only the conformal-calibration partition was used.",
            "Score-fitting statistics were loaded from the frozen Stage 2 reference.",
            "No reference statistics were refitted.",
            "The Stage 2 pooled predicted-class distribution was reused unchanged.",
            "Target labels were not used for prediction signal extraction or scoring.",
            "Scores measure observable prediction behaviour, not calibration error.",
            "Conformal validity requires appropriate exchangeability assumptions.",
            "This output is an initial calibration-score set, not a false-alarm guarantee."
        ],
    }

    # --------------------------------------------------
    # 10. Save without overwriting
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
        json.dump(
            result,
            file,
            indent=4,
        )

    # --------------------------------------------------
    # 11. Display summary
    # --------------------------------------------------

    print("\n===== Conformal Calibration Reference =====")
    print("Samples:", len(calibration_indices))
    print("Windows:", len(scored_windows))
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Minimum score:", min(scores))
    print("Maximum score:", max(scores))
    print("Average score:", sum(scores) / len(scores))
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    build_conformal_calibration_reference()
