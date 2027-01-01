
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from data.corruption_dataset import CIFAR10CorruptionDataset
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
    "experiments/corruption_sequential_monitoring_results.json"
)

CORRUPTIONS = [
    "gaussian_noise",
    "motion_blur",
    "fog",
    "brightness",
    "contrast",
]

SEVERITIES = [1, 2, 3, 4, 5]

EXPECTED_WINDOW_SIZE = 100
EXPECTED_MONITORING_WINDOWS = 50
EXPECTED_CALIBRATION_WINDOWS = 25

BATCH_SIZE = 64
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
            "Checkpoint hash does not match sequential reference."
        )

    if current_hash != calibration["checkpoint_sha256"]:
        raise ValueError(
            "Checkpoint hash does not match calibration reference."
        )

    if reference["checkpoint_sha256"] != calibration["checkpoint_sha256"]:
        raise ValueError(
            "Reference and calibration checkpoint hashes differ."
        )

    if calibration["reference_statistics_reused"] is not True:
        raise ValueError(
            "Calibration reference did not reuse frozen statistics."
        )

    if calibration["reference_statistics_refitted"] is not False:
        raise ValueError(
            "Calibration reference indicates statistics were refitted."
        )

    if calibration["pooled_distribution_reused"] is not True:
        raise ValueError(
            "Calibration reference did not reuse pooled distribution."
        )

    monitoring_windows = split["windows"]["clean_monitoring"]
    score_windows = split["windows"]["score_fitting"]
    calibration_windows = split["windows"]["conformal_calibration"]

    if len(monitoring_windows) != EXPECTED_MONITORING_WINDOWS:
        raise ValueError("Unexpected clean-monitoring window count.")

    if len(calibration["calibration_scores"]) != EXPECTED_CALIBRATION_WINDOWS:
        raise ValueError("Unexpected calibration score count.")

    partitions = {
        "score_fitting": score_windows,
        "conformal_calibration": calibration_windows,
        "clean_monitoring": monitoring_windows,
    }

    partition_sets = {}

    for name, windows in partitions.items():

        if any(
            len(window) != EXPECTED_WINDOW_SIZE
            for window in windows
        ):
            raise ValueError(
                f"Invalid window size in {name}."
            )

        indices = [
            index
            for window in windows
            for index in window
        ]

        if len(indices) != len(set(indices)):
            raise ValueError(
                f"Duplicate indices found in {name}."
            )

        partition_sets[name] = set(indices)

    names = list(partition_sets)

    for i, first in enumerate(names):
        for second in names[i + 1:]:

            if partition_sets[first] & partition_sets[second]:
                raise ValueError(
                    f"Partition overlap: {first} and {second}."
                )

    return monitoring_windows


def evaluate_condition(
    model,
    corruption,
    severity,
    monitoring_windows,
    reference,
    calibration_scores,
    device,
    config,
):

    dataset = CIFAR10CorruptionDataset(
        corruption=corruption,
        severity=severity,
    )

    window_signals = []

    with torch.no_grad():

        for window_number, indices in enumerate(
            monitoring_windows,
            start=1,
        ):

            loader = DataLoader(
                Subset(dataset, indices),
                batch_size=BATCH_SIZE,
                shuffle=False,
                num_workers=0,
                pin_memory=(device.type == "cuda"),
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
                    f"Unexpected logits shape for "
                    f"{corruption}, severity {severity}, "
                    f"window {window_number}: "
                    f"{tuple(window_logits.shape)}"
                )

            signals = extract_prediction_signals(window_logits)

            # Use the original frozen Stage 2 distribution.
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

    # Reuse Stage 2 statistics without refitting.
    scored_windows = calculate_directional_scores(
        window_signals,
        reference["reference_statistics"],
    )

    monitoring_scores = [
        window["combined_score"]
        for window in scored_windows
    ]

    # Each condition starts an independent martingale at M0 = 1.
    sequential_result = run_sequential_scores(
        calibration_scores=calibration_scores,
        monitoring_scores=monitoring_scores,
        random_seed=RANDOM_SEED,
        epsilon=EPSILON,
        alpha=ALPHA,
    )

    alarm_count = sum(
        item["alarm"]
        for item in sequential_result["results"]
    )

    return {
        "corruption": corruption,
        "severity": severity,

        "num_samples": len(monitoring_windows) * EXPECTED_WINDOW_SIZE,
        "num_windows": len(monitoring_windows),

        "window_signals": window_signals,
        "scored_windows": scored_windows,

        "sequential_monitoring": sequential_result,

        "summary": {
            "minimum_monitoring_score": min(monitoring_scores),
            "maximum_monitoring_score": max(monitoring_scores),
            "mean_monitoring_score": (
                sum(monitoring_scores) / len(monitoring_scores)
            ),

            "first_alarm_window":
                sequential_result["first_alarm_window"],

            "alarm_count": alarm_count,

            "maximum_martingale": max(
                item["martingale"]
                for item in sequential_result["results"]
            ),

            "final_martingale":
                sequential_result["final_martingale"],

            "alarm_threshold": sequential_result["threshold"],
        },
    }


def main():

    print("=" * 70)
    print("CIFAR-10-C SEQUENTIAL CORRUPTION MONITORING")
    print("=" * 70)

    # --------------------------------------------------
    # 1. Load and validate experiment references
    # --------------------------------------------------

    split = load_json(SPLIT_PATH)
    reference = load_json(REFERENCE_PATH)
    calibration = load_json(CALIBRATION_PATH)

    monitoring_windows = validate_inputs(
        split,
        reference,
        calibration,
    )

    calibration_scores = calibration["calibration_scores"]

    print("Input validation passed.")
    print("Monitoring windows:", len(monitoring_windows))
    print("Calibration scores:", len(calibration_scores))
    print("Checkpoint SHA-256:", reference["checkpoint_sha256"])

    # --------------------------------------------------
    # 2. Load the trained model
    # --------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Evaluation device:", device)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    model = create_resnet18(num_classes=10)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    if checkpoint["epoch"] != reference["checkpoint_epoch"]:
        raise ValueError(
            "Checkpoint epoch does not match reference."
        )

    # --------------------------------------------------
    # 3. Evaluate all corruption conditions
    # --------------------------------------------------

    all_results = []

    total_conditions = len(CORRUPTIONS) * len(SEVERITIES)
    condition_number = 0

    for corruption in CORRUPTIONS:

        print("\n" + "=" * 70)
        print("Corruption:", corruption)
        print("=" * 70)

        for severity in SEVERITIES:

            condition_number += 1

            print(
                f"\nCondition {condition_number}/{total_conditions}: "
                f"{corruption}, severity {severity}"
            )

            condition_result = evaluate_condition(
                model=model,
                corruption=corruption,
                severity=severity,
                monitoring_windows=monitoring_windows,
                reference=reference,
                calibration_scores=calibration_scores,
                device=device,
                config=None,
            )

            all_results.append(condition_result)

            summary = condition_result["summary"]

            print(
                f"Maximum score: "
                f"{summary['maximum_monitoring_score']:.4f}"
            )

            print(
                f"Maximum martingale: "
                f"{summary['maximum_martingale']:.6f}"
            )

            print(
                f"Final martingale: "
                f"{summary['final_martingale']:.6f}"
            )

            print(
                f"First alarm window: "
                f"{summary['first_alarm_window']}"
            )

            print(
                f"Alarm count: "
                f"{summary['alarm_count']}"
            )

    # --------------------------------------------------
    # 4. Construct experiment record
    # --------------------------------------------------

    result = {
        "experiment_id": "LF-007",

        "experiment_name":
            "cifar10c_sequential_corruption_monitoring",

        "stage": "corruption_monitoring",

        "dataset": "CIFAR-10-C",

        "model": "CIFAR-10 ResNet-18",

        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_sha256": reference["checkpoint_sha256"],

        "device": str(device),

        "num_corruption_conditions": total_conditions,
        "corruptions": CORRUPTIONS,
        "severities": SEVERITIES,

        "num_windows_per_condition": EXPECTED_MONITORING_WINDOWS,
        "window_size": EXPECTED_WINDOW_SIZE,

        "calibration_scores": calibration_scores,

        "reference_file": str(REFERENCE_PATH),
        "calibration_file": str(CALIBRATION_PATH),

        "reference_statistics_reused": True,
        "reference_statistics_refitted": False,
        "pooled_distribution_reused": True,

        "labels_used_for_monitoring": False,

        "method": {
            "monitoring_score":
                "Maximum normalized directional deviation in confidence, normalized entropy and TVD",

            "conformal_p_value":
                "Randomized upper-tail sequential rank against calibration and previous monitoring scores",

            "random_seed": RANDOM_SEED,
            "epsilon": EPSILON,
            "alpha": ALPHA,
            "alarm_threshold": 1.0 / ALPHA,

            "independent_martingale_per_condition": True,
            "initial_martingale_per_condition": 1.0,
        },

        "results": all_results,

        "methodological_notes": [
            "The same clean-monitoring sample indices were used across all corruption conditions.",
            "Severity blocks were verified to preserve original CIFAR-10 test-label ordering.",
            "The Stage 2 reference statistics were reused without refitting.",
            "The Stage 2 pooled predicted-class distribution was reused.",
            "The Stage 3 conformal calibration scores were reused.",
            "Each corruption and severity condition used an independent sequential monitoring run.",
            "Monitoring signals, conformal p-values and alarms were calculated without target labels.",
            "No calibration deterioration is inferred solely from an observable prediction-behaviour alarm.",
            "False-alarm guarantees remain conditional on the required sequential exchangeability assumptions.",
        ],
    }

    # --------------------------------------------------
    # 5. Save without overwriting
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
    # 6. Print overall summary
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("CORRUPTION MONITORING SUMMARY")
    print("=" * 70)

    total_alarms = sum(
        item["summary"]["alarm_count"]
        for item in all_results
    )

    detected_conditions = sum(
        item["summary"]["first_alarm_window"] is not None
        for item in all_results
    )

    print("Conditions evaluated:", len(all_results))
    print("Expected conditions:", total_conditions)
    print("Total monitoring windows:", len(all_results) * EXPECTED_MONITORING_WINDOWS)
    print("Conditions with alarms:", detected_conditions)
    print("Total alarm windows:", total_alarms)

    print("\nSaved experiment:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
