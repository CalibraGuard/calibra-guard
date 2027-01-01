
import json
import math
from pathlib import Path

import numpy as np


MONITOR_PATH = Path(
    "experiments/corruption_sequential_monitoring_results.json"
)
CALIBRATION_PATH = Path(
    "experiments/matched_corruption_calibration_results.json"
)
OUTPUT_PATH = Path(
    "experiments/matched_monitoring_calibration_analysis.json"
)

METRICS = ["ece", "nll", "brier_score", "accuracy"]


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
    """Return Pearson and Spearman correlations."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) < 3:
        return {
            "pearson": None,
            "spearman": None,
        }

    if np.std(x) == 0 or np.std(y) == 0:
        return {
            "pearson": None,
            "spearman": None,
        }

    pearson = float(np.corrcoef(x, y)[0, 1])

    rank_x = average_ranks(x)
    rank_y = average_ranks(y)

    spearman = float(np.corrcoef(rank_x, rank_y)[0, 1])

    return {
        "pearson": pearson,
        "spearman": spearman,
    }


def main():
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"{OUTPUT_PATH} already exists. "
            "Refusing to overwrite."
        )

    with open(MONITOR_PATH, encoding="utf-8") as f:
        monitoring = json.load(f)

    with open(CALIBRATION_PATH, encoding="utf-8") as f:
        calibration = json.load(f)

    monitor_lookup = {}

    for condition in monitoring["results"]:
        key = (
            condition["corruption"],
            condition["severity"],
        )

        monitor_lookup[key] = condition

    calibration_lookup = {}

    for row in calibration["results"]:
        key = (
            row["corruption"],
            row["severity"],
        )

        calibration_lookup[key] = row

    if set(monitor_lookup) != set(calibration_lookup):
        raise ValueError(
            "Monitoring and calibration condition sets differ."
        )

    condition_records = []

    for key in sorted(monitor_lookup):
        monitor = monitor_lookup[key]
        calibrated = calibration_lookup[key]

        summary = monitor["summary"]

        condition_records.append({
            "corruption": key[0],
            "severity": key[1],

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

            "alarm_detected":
                summary["first_alarm_window"] is not None,

            "ece": calibrated["ece"],
            "nll": calibrated["nll"],
            "brier_score": calibrated["brier_score"],
            "accuracy": calibrated["accuracy"],
        })

    # --------------------------------------------------
    # 1. Pooled condition-level correlations
    # --------------------------------------------------

    correlation_results = {}

    signal_fields = [
        "mean_monitoring_score",
        "maximum_monitoring_score",
        "maximum_martingale",
        "final_martingale",
    ]

    for signal in signal_fields:
        correlation_results[signal] = {}

        for metric in METRICS:
            correlation_results[signal][metric] = correlation(
                [row[signal] for row in condition_records],
                [row[metric] for row in condition_records],
            )

    # --------------------------------------------------
    # 2. Per-corruption severity trends
    # --------------------------------------------------

    corruption_trends = {}

    corruptions = sorted({
        row["corruption"]
        for row in condition_records
    })

    for corruption in corruptions:
        rows = sorted(
            [
                row for row in condition_records
                if row["corruption"] == corruption
            ],
            key=lambda row: row["severity"],
        )

        corruption_trends[corruption] = {
            "num_severity_levels": len(rows),
            "severity_correlations": {},
        }

        for field in [
            "mean_monitoring_score",
            *METRICS,
        ]:
            corruption_trends[corruption][
                "severity_correlations"
            ][field] = correlation(
                [row["severity"] for row in rows],
                [row[field] for row in rows],
            )

    # --------------------------------------------------
    # 3. Detection and non-detection summaries
    # --------------------------------------------------

    detected = [
        row for row in condition_records
        if row["alarm_detected"]
    ]

    not_detected = [
        row for row in condition_records
        if not row["alarm_detected"]
    ]

    detection_summary = {
        "total_conditions": len(condition_records),
        "detected_conditions": len(detected),
        "non_detected_conditions": len(not_detected),
        "detection_rate": (
            len(detected) / len(condition_records)
        ),
        "detected_condition_metrics": {},
        "non_detected_condition_metrics": {},
    }

    for metric in METRICS:
        detection_summary["detected_condition_metrics"][metric] = (
            float(np.mean([row[metric] for row in detected]))
            if detected else None
        )

        detection_summary["non_detected_condition_metrics"][metric] = (
            float(np.mean([row[metric] for row in not_detected]))
            if not_detected else None
        )

    # --------------------------------------------------
    # 4. Save analysis
    # --------------------------------------------------

    output = {
        "experiment_id": "LF-007",
        "experiment_name": (
            "matched_monitoring_and_calibration_statistical_analysis"
        ),
        "stage": "statistical_analysis",

        "num_conditions": len(condition_records),

        "monitoring_source": str(MONITOR_PATH),
        "calibration_source": str(CALIBRATION_PATH),

        "analysis_unit": (
            "One corruption-severity condition, "
            "with 5000 matched samples."
        ),

        "correlation_interpretation": (
            "Descriptive condition-level correlations. "
            "Conditions share underlying samples and are not "
            "independent experimental datasets."
        ),

        "pooled_correlations": correlation_results,
        "per_corruption_severity_trends": corruption_trends,
        "detection_summary": detection_summary,
        "condition_records": condition_records,

        "methodological_notes": [
            "Monitoring and calibration metrics use identical sample indices.",
            "Monitoring scores and alarms were produced without labels.",
            "Calibration metrics use labels only for offline evaluation.",
            "Correlation does not establish causation.",
            "Pooled correlations may be influenced by corruption type and severity.",
            "Per-corruption severity correlations use only five observations each.",
            "No independent-sample confidence intervals or significance claims are made.",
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
    ) as f:
        json.dump(output, f, indent=4)

    # --------------------------------------------------
    # 5. Display results
    # --------------------------------------------------

    print("\n===== POOLED CORRELATIONS =====")

    for signal, metrics in correlation_results.items():
        print(f"\n{signal}")

        for metric, values in metrics.items():
            print(
                f"  {metric:<12} "
                f"Pearson={values['pearson']} | "
                f"Spearman={values['spearman']}"
            )

    print("\n===== DETECTION SUMMARY =====")
    print(json.dumps(detection_summary, indent=4))

    print("\n===== PER-CORRUPTION SEVERITY TRENDS =====")

    for corruption, data in corruption_trends.items():
        print(f"\n{corruption}")

        for field, values in data["severity_correlations"].items():
            print(
                f"  {field:<24} "
                f"Pearson={values['pearson']} | "
                f"Spearman={values['spearman']}"
            )

    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
