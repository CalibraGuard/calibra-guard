
import json
import math
from pathlib import Path

import numpy as np

from evaluation.run_sequential_conformal_monitor import (
    run_sequential_scores,
)


OUTPUT_PATH = Path(
    "experiments/sequential_null_simulation_results.json"
)

NUM_TRIALS = 10000
CALIBRATION_WINDOWS = 25
MONITORING_WINDOWS = 50

ALPHA = 0.05
EPSILON = 0.5
BASE_SEED = 20270101

SCENARIOS = [
    "continuous",
    "discrete",
    "constant",
]


def wilson_interval(successes, trials, z=1.96):
    """Calculate a 95% Wilson interval for a binomial proportion."""

    proportion = successes / trials
    denominator = 1 + (z ** 2 / trials)

    center = (
        proportion + z ** 2 / (2 * trials)
    ) / denominator

    margin = (
        z
        * math.sqrt(
            proportion * (1 - proportion) / trials
            + z ** 2 / (4 * trials ** 2)
        )
        / denominator
    )

    return {
        "lower": center - margin,
        "upper": center + margin,
    }


def generate_scores(scenario, rng):
    """Generate exchangeable non-negative null scores."""

    total = CALIBRATION_WINDOWS + MONITORING_WINDOWS

    if scenario == "continuous":
        scores = rng.exponential(
            scale=1.0,
            size=total,
        )

    elif scenario == "discrete":
        scores = rng.integers(
            low=0,
            high=6,
            size=total,
        ).astype(float)

    elif scenario == "constant":
        scores = np.zeros(total, dtype=float)

    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    return scores.tolist()


def run_scenario(scenario, rng):

    alarm_count = 0
    first_alarm_windows = []

    final_martingales = []
    maximum_martingales = []

    all_p_values = []
    per_window_p_values = [
        [] for _ in range(MONITORING_WINDOWS)
    ]

    for trial in range(NUM_TRIALS):

        scores = generate_scores(scenario, rng)

        calibration_scores = scores[:CALIBRATION_WINDOWS]
        monitoring_scores = scores[CALIBRATION_WINDOWS:]

        random_seed = int(
            rng.integers(0, 2 ** 32 - 1)
        )

        result = run_sequential_scores(
            calibration_scores=calibration_scores,
            monitoring_scores=monitoring_scores,
            random_seed=random_seed,
            epsilon=EPSILON,
            alpha=ALPHA,
        )

        trial_alarm = (
            result["first_alarm_window"] is not None
        )

        if trial_alarm:
            alarm_count += 1
            first_alarm_windows.append(
                result["first_alarm_window"]
            )

        trial_martingales = [
            item["martingale"]
            for item in result["results"]
        ]

        trial_p_values = [
            item["p_value"]
            for item in result["results"]
        ]

        final_martingales.append(
            result["final_martingale"]
        )

        maximum_martingales.append(
            max(trial_martingales)
        )

        all_p_values.extend(trial_p_values)

        for window_id, p_value in enumerate(trial_p_values):
            per_window_p_values[window_id].append(p_value)

    alarm_rate = alarm_count / NUM_TRIALS

    p_values_array = np.asarray(
        all_p_values,
        dtype=float,
    )

    final_array = np.asarray(
        final_martingales,
        dtype=float,
    )

    maximum_array = np.asarray(
        maximum_martingales,
        dtype=float,
    )

    if not np.all(np.isfinite(final_array)):
        raise ValueError(
            f"Non-finite final martingale in {scenario}."
        )

    if not np.all(np.isfinite(maximum_array)):
        raise ValueError(
            f"Non-finite maximum martingale in {scenario}."
        )

    if not np.all(np.isfinite(p_values_array)):
        raise ValueError(
            f"Non-finite p-values in {scenario}."
        )

    return {
        "scenario": scenario,

        "num_trials": NUM_TRIALS,
        "calibration_windows_per_trial": CALIBRATION_WINDOWS,
        "monitoring_windows_per_trial": MONITORING_WINDOWS,

        "threshold": 1.0 / ALPHA,

        "alarm_count": alarm_count,
        "empirical_alarm_rate": alarm_rate,

        "alarm_rate_wilson_95_percent_interval": (
            wilson_interval(alarm_count, NUM_TRIALS)
        ),

        "first_alarm_window_distribution": {
            str(window): first_alarm_windows.count(window)
            for window in sorted(set(first_alarm_windows))
        },

        "final_martingale": {
            "mean": float(np.mean(final_array)),
            "median": float(np.median(final_array)),
            "minimum": float(np.min(final_array)),
            "maximum": float(np.max(final_array)),
            "quantiles": {
                "50_percent": float(np.quantile(final_array, 0.50)),
                "90_percent": float(np.quantile(final_array, 0.90)),
                "95_percent": float(np.quantile(final_array, 0.95)),
                "99_percent": float(np.quantile(final_array, 0.99)),
            },
        },

        "maximum_martingale": {
            "mean": float(np.mean(maximum_array)),
            "median": float(np.median(maximum_array)),
            "quantiles": {
                "90_percent": float(np.quantile(maximum_array, 0.90)),
                "95_percent": float(np.quantile(maximum_array, 0.95)),
                "99_percent": float(np.quantile(maximum_array, 0.99)),
            },
        },

        "p_value_diagnostics": {
            "count": len(p_values_array),
            "mean": float(np.mean(p_values_array)),
            "median": float(np.median(p_values_array)),
            "quantiles": {
                "10_percent": float(np.quantile(p_values_array, 0.10)),
                "25_percent": float(np.quantile(p_values_array, 0.25)),
                "50_percent": float(np.quantile(p_values_array, 0.50)),
                "75_percent": float(np.quantile(p_values_array, 0.75)),
                "90_percent": float(np.quantile(p_values_array, 0.90)),
            },
        },

        "per_window_p_value_means": [
            float(np.mean(values))
            for values in per_window_p_values
        ],
    }


def main():

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"{OUTPUT_PATH} already exists. "
            "Refusing to overwrite."
        )

    rng = np.random.default_rng(BASE_SEED)

    results = []

    for scenario in SCENARIOS:

        print("\n" + "=" * 65)
        print("Running scenario:", scenario)
        print("=" * 65)

        result = run_scenario(scenario, rng)

        results.append(result)

        print("Trials:", result["num_trials"])
        print("Alarms:", result["alarm_count"])
        print(
            "Empirical alarm rate:",
            f"{result['empirical_alarm_rate']:.4%}",
        )
        print(
            "95% Wilson interval:",
            result["alarm_rate_wilson_95_percent_interval"],
        )
        print(
            "Mean final martingale:",
            result["final_martingale"]["mean"],
        )
        print(
            "Mean p-value:",
            result["p_value_diagnostics"]["mean"],
        )

    output = {
        "experiment_id": "LF-007",

        "experiment_name": (
            "sequential_conformal_null_simulation"
        ),

        "stage": "sequential_validity_empirical_diagnostic",

        "configuration": {
            "num_trials_per_scenario": NUM_TRIALS,
            "calibration_windows": CALIBRATION_WINDOWS,
            "monitoring_windows": MONITORING_WINDOWS,
            "alpha": ALPHA,
            "epsilon": EPSILON,
            "alarm_threshold": 1.0 / ALPHA,
            "base_seed": BASE_SEED,
        },

        "null_hypothesis": (
            "Calibration and monitoring window scores "
            "are generated exchangeably from the same distribution."
        ),

        "scenarios": results,

        "methodological_notes": [
            "Every trial independently generates calibration and monitoring scores.",
            "All scores within a trial are generated from the same scenario distribution.",
            "The continuous scenario uses exponential scores.",
            "The discrete scenario introduces frequent tied scores.",
            "The constant scenario tests the extreme all-tied case.",
            "Each trial uses a separate pseudorandom tie-breaking seed.",
            "The empirical alarm rate is compared with alpha=0.05.",
            "Wilson intervals quantify Monte Carlo uncertainty.",
            "These simulations are empirical diagnostics, not a mathematical proof.",
            "Simulation results do not establish validity under arbitrary temporal dependence or distribution shift.",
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

    print("\n" + "=" * 65)
    print("NULL SIMULATION COMPLETED")
    print("Scenarios:", len(results))
    print("Trials per scenario:", NUM_TRIALS)
    print("Total trials:", NUM_TRIALS * len(results))
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
