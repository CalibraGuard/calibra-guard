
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
    calculate_sha256,
)

from evaluation.run_sequential_conformal_monitor import (
    run_sequential_scores,
)


SPLIT_PATH = Path("experiments/lf007_data_split.json")
REFERENCE_PATH = Path("experiments/sequential_drift_reference.json")
CALIBRATION_PATH = Path(
    "experiments/conformal_calibration_reference.json"
)
CHECKPOINT_PATH = Path("checkpoints/best_resnet18.pth")

OUTPUT_PATH = Path(
    "experiments/clean_monitoring_sequential_results.json"
)

EXPECTED_WINDOW_SIZE = 100
EXPECTED_MONITORING_WINDOWS = 50
EXPECTED_CALIBRATION_WINDOWS = 25

RANDOM_SEED = 42
EPSILON = 0.5
ALPHA = 0.05


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def validate_inputs(split, reference, calibration):
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"{OUTPUT_PATH} already exists. "
            "Refusing to overwrite experiment results."
        )

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Missing checkpoint: {CHECKPOINT_PATH}"
        )

    current_hash = calculate_sha256(CHECKPOINT_PATH)

    if current_hash != reference["checkpoint_sha256"]:
        raise ValueError(
            "Checkpoint hash does not match sequential drift reference."
        )

    if current_hash != calibration["checkpoint_sha256"]:
        raise ValueError(
            "Checkpoint hash does not match calibration reference."
        )

    if reference["checkpoint_sha256"] != calibration["checkpoint_sha256"]:
        raise ValueError(
            "Reference and calibration checkpoint hashes differ."
        )

    clean_windows = split["windows"]["clean_monitoring"]
    score_windows = split["windows"]["score_fitting"]
    calibration_windows = split["windows"]["conformal_calibration"]

    if len(clean_windows) != EXPECTED_MONITORING_WINDOWS:
        raise ValueError(
            f"Expected {EXPECTED_MONITORING_WINDOWS} clean windows, "
            f"found {len(clean_windows)}."
        )

    if len(calibration_windows) != EXPECTED_CALIBRATION_WINDOWS:
        raise ValueError(
            f"Expected {EXPECTED_CALIBRATION_WINDOWS} calibration windows, "
            f"found {len(calibration_windows)}."
        )

    all_windows = {
        "score_fitting": score_windows,
        "conformal_calibration": calibration_windows,
        "clean_monitoring": clean_windows,
    }

    partition_indices = {}

    for partition_name, windows in all_windows.items():

        if any(
            len(window) != EXPECTED_WINDOW_SIZE
            for window in windows
        ):
            raise ValueError(
                f"Invalid window size in {partition_name}."
            )

        indices = [
            index
            for window in windows
            for index in window
        ]

        if len(indices) != len(set(indices)):
            raise ValueError(
                f"Duplicate indices found in {partition_name}."
            )

        partition_indices[partition_name] = set(indices)

    partition_names = list(partition_indices)

    for i, first_name in enumerate(partition_names):
        for second_name in partition_names[i + 1:]:

            if (
                partition_indices[first_name]
                & partition_indices[second_name]
            ):
                raise ValueError(
                    f"Partition overlap: {first_name} and {second_name}."
                )

    if len(calibration["calibration_scores"]) != EXPECTED_CALIBRATION_WINDOWS:
        raise ValueError(
            "Unexpected number of conformal calibration scores."
        )

    if calibration["reference_statistics_reused"] is not True:
        raise ValueError(
            "Calibration reference did not reuse frozen reference statistics."
        )

    if calibration["reference_statistics_refitted"] is not False:
        raise ValueError(
            "Calibration reference indicates that statistics were refitted."
        )

    if calibration["pooled_distribution_reused"] is not True:
        raise ValueError(
            "Calibration reference did not reuse the pooled distribution."
        )

    return clean_windows, partition_indices


def main():

    print("=" * 65)
    print("CLEAN SEQUENTIAL MONITORING")
    print("=" * 65)

    # --------------------------------------------------
    # 1. Load experiment references
    # --------------------------------------------------

    split = load_json(SPLIT_PATH)
    reference = load_json(REFERENCE_PATH)
    calibration = load_json(CALIBRATION_PATH)

    clean_windows, partition_indices = validate_inputs(
        split,
        reference,
        calibration,
    )

    print("Input validation passed.")
    print("Checkpoint SHA-256:", reference["checkpoint_sha256"])
    print("Clean monitoring windows:", len(clean_windows))
    print(
        "Calibration scores:",
        len(calibration["calibration_scores"])
    )

    # --------------------------------------------------
    # 2. Load CIFAR-10 test dataset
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

    clean_indices = [
        index
        for window in clean_windows
        for index in window
    ]

    if max(clean_indices) >= len(dataset):
        raise ValueError(
            "Clean-monitoring index exceeds dataset size."
        )

    # --------------------------------------------------
    # 3. Load the frozen model checkpoint
    # --------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Evaluation device:", device)

    model = create_resnet18(num_classes=10)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    if checkpoint["epoch"] != reference["checkpoint_epoch"]:
        raise ValueError(
            "Checkpoint epoch does not match the reference."
        )

    # --------------------------------------------------
    # 4. Extract prediction signals
    # --------------------------------------------------

    window_signals = []

    with torch.no_grad():

        for window_number, indices in enumerate(
            clean_windows,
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

            if window_logits.shape != (
                EXPECTED_WINDOW_SIZE,
                10,
            ):
                raise ValueError(
                    f"Unexpected logits shape in window "
                    f"{window_number}: {tuple(window_logits.shape)}"
                )

            signals = extract_prediction_signals(window_logits)

            # Reuse the frozen Stage 2 distribution.
            tvd = total_variation_distance(
                reference["pooled_predicted_class_distribution"],
                signals["predicted_class_distribution"],
            )

            window_signals.append({
                "window_id": window_number - 1,
                "num_samples": EXPECTED_WINDOW_SIZE,
                "mean_confidence": signals["mean_confidence"],
                "mean_entropy": signals["mean_entropy"],
                "normalized_entropy": signals["normalized_entropy"],
                "predicted_class_distribution":
                    signals["predicted_class_distribution"],
                "tvd": tvd,
            })

            print(
                f"Processed clean window "
                f"{window_number}/{EXPECTED_MONITORING_WINDOWS}"
            )

    # --------------------------------------------------
    # 5. Calculate scores using frozen Stage 2 statistics
    # --------------------------------------------------

    scored_windows = calculate_directional_scores(
        window_signals,
        reference["reference_statistics"],
    )

    monitoring_scores = [
        window["combined_score"]
        for window in scored_windows
    ]

    # --------------------------------------------------
    # 6. Apply sequential conformal monitoring
    # --------------------------------------------------

    sequential_result = run_sequential_scores(
        calibration_scores=calibration["calibration_scores"],
        monitoring_scores=monitoring_scores,
        random_seed=RANDOM_SEED,
        epsilon=EPSILON,
        alpha=ALPHA,
    )

    # --------------------------------------------------
    # 7. Construct experiment record
    # --------------------------------------------------

    result = {
        "experiment_id": "LF-007",
        "experiment_name":
            "clean_sequential_conformal_monitoring",

        "stage": "clean_monitoring",

        "dataset": "CIFAR-10",
        "partition": "clean_monitoring",

        "num_samples": len(clean_indices),
        "num_windows": len(clean_windows),
        "window_size": EXPECTED_WINDOW_SIZE,

        "model": "CIFAR-10 ResNet-18",
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_sha256": reference["checkpoint_sha256"],

        "device": str(device),

        "labels_used_for_monitoring": False,

        "reference_file": str(REFERENCE_PATH),
        "calibration_file": str(CALIBRATION_PATH),

        "reference_statistics_reused": True,
        "reference_statistics_refitted": False,
        "pooled_distribution_reused": True,

        "method": {
            "monitoring_score":
                "Maximum of normalized directional confidence, entropy and TVD deviations",

            "conformal_p_value":
                "Randomized upper-tail sequential rank against calibration and previous monitoring scores",

            "randomization":
                "53-bit pseudo-random midpoint construction",

            "random_seed": RANDOM_SEED,
            "epsilon": EPSILON,
            "alpha": ALPHA,
            "alarm_threshold": 1.0 / ALPHA,
        },

        "window_signals": window_signals,
        "scored_windows": scored_windows,

        "calibration_scores": calibration["calibration_scores"],

        "sequential_monitoring": sequential_result,

        "methodological_notes": [
            "Only the clean-monitoring partition was evaluated.",
            "The Stage 2 reference statistics were reused without refitting.",
            "The Stage 2 pooled predicted-class distribution was reused.",
            "The conformal calibration scores were loaded from Stage 3.",
            "Monitoring signals and alarms were calculated without target labels.",
            "The same checkpoint was verified using SHA-256.",
            "The sequential alarm threshold is 1/alpha.",
            "The statistical false-alarm guarantee depends on the required exchangeability and sequential validity assumptions.",
        ],
    }

    # --------------------------------------------------
    # 8. Save without overwriting existing results
    # --------------------------------------------------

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
    # 9. Print summary
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("CLEAN MONITORING SUMMARY")
    print("=" * 65)

    print("Samples:", result["num_samples"])
    print("Windows:", result["num_windows"])
    print("Calibration scores:", len(calibration["calibration_scores"]))
    print("Alarm threshold:", sequential_result["threshold"])
    print("First alarm window:", sequential_result["first_alarm_window"])
    print("Final martingale:", sequential_result["final_martingale"])

    alarm_count = sum(
        item["alarm"]
        for item in sequential_result["results"]
    )

    print("Windows with alarm:", alarm_count)

    print("\nSaved experiment:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
