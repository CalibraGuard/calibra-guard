import hashlib
import json
from pathlib import Path

import numpy as np


CLEAN_PATH = Path(
    "experiments/matched_clean_calibration_results.json"
)
CORRUPTION_PATH = Path(
    "experiments/matched_corruption_calibration_results.json"
)
MONITOR_PATH = Path(
    "experiments/corruption_sequential_monitoring_results.json"
)
OUTPUT_PATH = Path(
    "experiments/matched_clean_corruption_delta_analysis_corrected.json"
)

METRICS = ["ece", "nll", "brier_score", "accuracy"]

SIGNAL_FIELDS = [
    "mean_monitoring_score",
    "maximum_monitoring_score",
    "maximum_martingale",
    "final_martingale",
]


def average_ranks(values):
    """Calculate average ranks, including tied observations."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    ranks = np.empty(len(values), dtype=float)

    i = 0
    while i < len(values):
        j = i + 1

        while j < len(values) and values[order[j]] == values[order[i]]:
            j += 1

        average_rank = ((i + 1) + j) / 2.0
        ranks[order[i:j]] = average_rank
        i = j

    return ranks


def correlation(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return {"pearson": None, "spearman": None}

    pearson = float(np.corrcoef(x, y)[0, 1])

    rank_x = average_ranks(x)
    rank_y = average_ranks(y)

    spearman = float(np.corrcoef(rank_x, rank_y)[0, 1])

    return {
        "pearson": pearson,
        "spearman": spearman,
    }

def calculate_indices_hash(indices):
    return hashlib.sha256(
        json.dumps(
            indices,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def main():

    # --------------------------------------------------
    # 1. Validate inputs
    # --------------------------------------------------

    for path in (CLEAN_PATH, CORRUPTION_PATH, MONITOR_PATH):
        if not path.exists():
            raise FileNotFoundError(path)

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"{OUTPUT_PATH} already exists. "
            "Refusing to overwrite."
        )

    with open(CLEAN_PATH, encoding="utf-8") as file:
        clean_data = json.load(file)

    with open(CORRUPTION_PATH, encoding="utf-8") as file:
        corruption_data = json.load(file)

    with open(MONITOR_PATH, encoding="utf-8") as file:
        monitor_data = json.load(file)

    # --------------------------------------------------
    # 2. Verify matched experimental populations
    # --------------------------------------------------

    clean_indices = clean_data["sample_indices"]
    corruption_indices = corruption_data["sample_indices"]

    if clean_indices != corruption_indices:
        raise ValueError(
            "Clean and corruption sample indices differ."
        )

    if len(clean_indices) != 5000:
        raise ValueError("Expected exactly 5000 matched samples.")

    clean_index_hash = calculate_indices_hash(clean_indices)

    if clean_index_hash != clean_data["sample_indices_sha256"]:
        raise ValueError("Clean sample-index hash mismatch.")

    if clean_index_hash != corruption_data["sample_indices_sha256"]:
        raise ValueError("Corruption sample-index hash mismatch.")

    if (
        clean_data["checkpoint_sha256"]
        != corruption_data["checkpoint_sha256"]
    ):
        raise ValueError("Checkpoint hashes differ.")

    if not (
        clean_data["labels_used_for_monitoring"] is False
        and corruption_data["labels_used_for_monitoring"] is False
    ):
        raise ValueError("Unexpected label use in monitoring metadata.")

    if not (
        clean_data["labels_used_for_offline_evaluation"] is True
        and corruption_data["labels_used_for_offline_evaluation"] is True
    ):
        raise ValueError("Offline label-evaluation metadata mismatch.")

    clean = clean_data["result"]

    # --------------------------------------------------
    # 3. Build condition lookups
    # --------------------------------------------------

    monitor_lookup = {
        (row["corruption"], row["severity"]): row
        for row in monitor_data["results"]
    }

    calibration_lookup = {
        (row["corruption"], row["severity"]): row
        for row in corruption_data["results"]
    }

    if set(monitor_lookup) != set(calibration_lookup):
        raise ValueError(
            "Monitoring and calibration condition sets differ."
        )

    if len(calibration_lookup) != 25:
        raise ValueError("Expected exactly 25 corruption conditions.")

    # --------------------------------------------------
    # 4. Calculate clean-relative metric changes
    # --------------------------------------------------

    records = []

    for key in sorted(calibration_lookup):

        calibrated = calibration_lookup[key]
        monitored = monitor_lookup[key]
        summary = monitored["summary"]

        delta_ece = calibrated["ece"] - clean["ece"]
        delta_nll = calibrated["nll"] - clean["nll"]
        delta_brier = calibrated["brier_score"] - clean["brier_score"]

        accuracy_drop = clean["accuracy"] - calibrated["accuracy"]

        alarm_detected = (
            summary["first_alarm_window"] is not None
        )

        records.append({
            "corruption": key[0],
            "severity": key[1],

            "clean_metrics": {
                metric: clean[metric]
                for metric in METRICS
            },

            "corrupted_metrics": {
                metric: calibrated[metric]
                for metric in METRICS
            },

            "metric_changes": {
                "delta_ece": delta_ece,
                "delta_nll": delta_nll,
                "delta_brier_score": delta_brier,
                "accuracy_drop_percentage_points": accuracy_drop,
            },

            "calibration_deterioration": {
                "ece_worsened": delta_ece > 0,
                "nll_worsened": delta_nll > 0,
                "brier_worsened": delta_brier > 0,
                "all_three_worsened": (
                    delta_ece > 0
                    and delta_nll > 0
                    and delta_brier > 0
                ),
            },

            "accuracy_deteriorated": accuracy_drop > 0,

            "monitoring": {
                "mean_monitoring_score":
                    summary["mean_monitoring_score"],

                "maximum_monitoring_score":
                    summary["maximum_monitoring_score"],

                "maximum_martingale":
                    summary["maximum_martingale"],

                "final_martingale":
                    summary["final_martingale"],

                "first_alarm_window":
                    summary["first_alarm_window"],

                "alarm_detected": alarm_detected,
            },
        })

    # --------------------------------------------------
    # 5. Correlate monitoring with metric changes
    # --------------------------------------------------

    delta_fields = [
        "delta_ece",
        "delta_nll",
        "delta_brier_score",
        "accuracy_drop_percentage_points",
    ]

    correlations = {}

    for signal in SIGNAL_FIELDS:

        correlations[signal] = {}

        for delta_field in delta_fields:

            correlations[signal][delta_field] = correlation(
                [
                    row["monitoring"][signal]
                    for row in records
                ],
                [
                    row["metric_changes"][delta_field]
                    for row in records
                ],
            )

    # --------------------------------------------------
    # 6. Summarize detection against metric deterioration
    # --------------------------------------------------

    detected = [
        row for row in records
        if row["monitoring"]["alarm_detected"]
    ]

    not_detected = [
        row for row in records
        if not row["monitoring"]["alarm_detected"]
    ]

    all_calibration_worsened = [
        row for row in records
        if row["calibration_deterioration"]["all_three_worsened"]
    ]

    summary = {
        "total_conditions": len(records),
        "detected_conditions": len(detected),
        "non_detected_conditions": len(not_detected),

        "conditions_with_all_three_calibration_metrics_worsened":
            len(all_calibration_worsened),

        "detected_and_all_three_worsened": sum(
            row["monitoring"]["alarm_detected"]
            and row["calibration_deterioration"]["all_three_worsened"]
            for row in records
        ),

        "detected_but_not_all_three_worsened": sum(
            row["monitoring"]["alarm_detected"]
            and not row["calibration_deterioration"]["all_three_worsened"]
            for row in records
        ),

        "not_detected_but_all_three_worsened": sum(
            not row["monitoring"]["alarm_detected"]
            and row["calibration_deterioration"]["all_three_worsened"]
            for row in records
        ),

        "mean_metric_changes": {
            field: float(np.mean([
                row["metric_changes"][field]
                for row in records
            ]))
            for field in delta_fields
        },
    }

    # --------------------------------------------------
    # 7. Save experiment record
    # --------------------------------------------------

    output = {
        "experiment_id": "LF-007",

        "experiment_name": (
            "matched_clean_corruption_metric_delta_analysis"
        ),

        "stage": "matched_clean_relative_statistical_analysis",

        "clean_source": str(CLEAN_PATH),
        "corruption_source": str(CORRUPTION_PATH),
        "monitoring_source": str(MONITOR_PATH),

        "num_conditions": len(records),
        "num_samples_per_condition": len(clean_indices),

        "checkpoint_sha256": clean_data["checkpoint_sha256"],
        "sample_indices_sha256": clean_index_hash,

        "clean_reference_metrics": {
            metric: clean[metric]
            for metric in METRICS
        },

        "delta_definitions": {
            "delta_ece": "Corrupted ECE minus clean ECE.",
            "delta_nll": "Corrupted NLL minus clean NLL.",
            "delta_brier_score": (
                "Corrupted Brier Score minus clean Brier Score."
            ),
            "accuracy_drop_percentage_points": (
                "Clean accuracy minus corrupted accuracy, "
                "expressed in percentage points."
            ),
        },

        "pooled_delta_correlations": correlations,
        "detection_vs_deterioration_summary": summary,
        "condition_records": records,

        "methodological_notes": [
            "All clean and corrupted evaluations use identical sample indices.",
            "All evaluations use the same model checkpoint.",
            "Monitoring scores and alarms were generated without labels.",
            "Calibration metrics were calculated using labels offline.",
            "Positive ECE, NLL and Brier changes indicate metric deterioration.",
            "Positive accuracy drop indicates lower classification accuracy.",
            "Alarm detection does not by itself prove calibration deterioration.",
            "Condition-level correlations are descriptive, not causal.",
            "The 25 conditions share samples and are not independent datasets.",
            "No statistical significance or universal detection guarantee is claimed.",
        ],
    }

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

    # --------------------------------------------------
    # 8. Display results
    # --------------------------------------------------

    print("\n===== MATCHED CLEAN-RELATIVE DELTAS =====")

    print(
        f"{'Corruption':<18} {'Sev':>3} "
        f"{'dECE':>10} {'dNLL':>10} "
        f"{'dBrier':>10} {'Acc Drop':>10} {'Alarm':>8}"
    )

    for row in records:

        delta = row["metric_changes"]
        monitor = row["monitoring"]

        print(
            f"{row['corruption']:<18} "
            f"{row['severity']:>3} "
            f"{delta['delta_ece']:>10.5f} "
            f"{delta['delta_nll']:>10.5f} "
            f"{delta['delta_brier_score']:>10.5f} "
            f"{delta['accuracy_drop_percentage_points']:>10.4f} "
            f"{str(monitor['alarm_detected']):>8}"
        )

    print("\n===== DETECTION VS DETERIORATION =====")
    print(json.dumps(summary, indent=4))

    print("\n===== MONITORING / DELTA CORRELATIONS =====")
    print(json.dumps(correlations, indent=4))

    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()