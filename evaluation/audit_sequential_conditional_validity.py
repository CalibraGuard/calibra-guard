import json
import math
from pathlib import Path

import numpy as np

from evaluation.run_sequential_conformal_monitor import (
    run_sequential_scores,
)


OUTPUT_PATH = Path(
    "experiments/sequential_conditional_validity_diagnostic.json"
)

NUM_TRIALS = 2000
CALIBRATION_WINDOWS = 25
MONITORING_WINDOWS = 20

EPSILON = 0.5
ALPHA = 0.05
BASE_SEED = 20270103

SCENARIOS = [
    "continuous",
    "discrete",
    "constant",
]

# Numerical integration resolution for the continuous distribution.
CONTINUOUS_GRID_SIZE = 1024


def candidate_distribution(scenario):
    """
    Return candidate score values and their probabilities.

    Continuous scores use midpoint quantiles of Exp(1).
    Discrete and constant distributions are evaluated exactly.
    """

    if scenario == "continuous":
        quantiles = (
            np.arange(CONTINUOUS_GRID_SIZE) + 0.5
        ) / CONTINUOUS_GRID_SIZE

        values = -np.log1p(-quantiles)

        probabilities = np.full(
            CONTINUOUS_GRID_SIZE,
            1.0 / CONTINUOUS_GRID_SIZE,
        )

        return values, probabilities

    if scenario == "discrete":
        return (
            np.arange(6, dtype=float),
            np.full(6, 1.0 / 6.0),
        )

    if scenario == "constant":
        return (
            np.array([0.0]),
            np.array([1.0]),
        )

    raise ValueError(f"Unknown scenario: {scenario}")


def generate_scores(scenario, rng):
    total = CALIBRATION_WINDOWS + MONITORING_WINDOWS

    if scenario == "continuous":
        return rng.exponential(
            scale=1.0,
            size=total,
        )

    if scenario == "discrete":
        return rng.integers(
            low=0,
            high=6,
            size=total,
        ).astype(float)

    if scenario == "constant":
        return np.zeros(total, dtype=float)

    raise ValueError(f"Unknown scenario: {scenario}")


def conditional_expectations(
    previous_scores,
    candidate_values,
    candidate_probabilities,
):
    """
    Calculate conditional expectations given the previous
    raw-score history.

    The current score is drawn from the scenario's null
    distribution.

    The expectation over the tie randomizer U is calculated
    analytically, rather than by Monte Carlo sampling.
    """

    previous = np.asarray(
        previous_scores,
        dtype=float,
    )

    candidates = np.asarray(
        candidate_values,
        dtype=float,
    )

    probabilities = np.asarray(
        candidate_probabilities,
        dtype=float,
    )

    denominator = len(previous) + 1

    greater = np.sum(
        previous[:, None] > candidates[None, :],
        axis=0,
    )

    equal = np.sum(
        previous[:, None] == candidates[None, :],
        axis=0,
    )

    lower = greater / denominator

    upper = (
        greater + equal + 1
    ) / denominator

    # E[p | previous scores, current score]
    expected_p_by_candidate = (
        lower + upper
    ) / 2.0

    # E[epsilon * p^(epsilon-1) | previous scores,
    # current score], integrating over ideal U ~ Uniform(0,1).
    expected_e_by_candidate = (
        upper ** EPSILON - lower ** EPSILON
    ) / (upper - lower)

    expected_p = float(
        np.sum(
            probabilities * expected_p_by_candidate
        )
    )

    expected_e = float(
        np.sum(
            probabilities * expected_e_by_candidate
        )
    )

    return expected_p, expected_e


def summarize(values):
    array = np.asarray(values, dtype=float)

    return {
        "count": int(array.size),
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
        "quantiles": {
            "05_percent": float(np.quantile(array, 0.05)),
            "25_percent": float(np.quantile(array, 0.25)),
            "75_percent": float(np.quantile(array, 0.75)),
            "95_percent": float(np.quantile(array, 0.95)),
        },
    }


def run_scenario(scenario, rng):

    candidate_values, candidate_probabilities = (
        candidate_distribution(scenario)
    )

    conditional_p_values = []
    conditional_e_factors = []

    realized_p_values = []
    realized_e_factors = []

    conditional_e_by_position = []

    # Previous randomized p-value bins for an additional
    # empirical diagnostic.
    p_bins = np.linspace(0.0, 1.0, 6)

    previous_p_bin_evidence = [
        [] for _ in range(5)
    ]

    previous_p_bin_current_p = [
        [] for _ in range(5)
    ]

    for trial in range(NUM_TRIALS):

        scores = generate_scores(
            scenario,
            rng,
        )

        calibration = scores[:CALIBRATION_WINDOWS]

        monitoring = scores[CALIBRATION_WINDOWS:]

        # Exact/numerical conditional expectation given raw history.
        for position in range(MONITORING_WINDOWS):

            previous_scores = np.concatenate(
                [
                    calibration,
                    monitoring[:position],
                ]
            )

            expected_p, expected_e = conditional_expectations(
                previous_scores=previous_scores,
                candidate_values=candidate_values,
                candidate_probabilities=candidate_probabilities,
            )

            conditional_p_values.append(expected_p)
            conditional_e_factors.append(expected_e)

            conditional_e_by_position.append(
                (position, expected_e)
            )

        # Actual implementation with independent trial seed.
        monitor_result = run_sequential_scores(
            calibration_scores=calibration.tolist(),
            monitoring_scores=monitoring.tolist(),
            random_seed=BASE_SEED + trial + 1,
            epsilon=EPSILON,
            alpha=ALPHA,
        )

        trial_p_values = [
            item["p_value"]
            for item in monitor_result["results"]
        ]

        trial_e_factors = [
            item["evidence_factor"]
            for item in monitor_result["results"]
        ]

        realized_p_values.extend(trial_p_values)
        realized_e_factors.extend(trial_e_factors)

        # Condition current evidence on the previous p-value.
        for position in range(1, MONITORING_WINDOWS):

            previous_p = trial_p_values[position - 1]
            current_p = trial_p_values[position]
            current_e = trial_e_factors[position]

            bin_id = min(
                int(previous_p * 5),
                4,
            )

            previous_p_bin_evidence[bin_id].append(
                current_e
            )

            previous_p_bin_current_p[bin_id].append(
                current_p
            )

    # Summaries by monitoring position.
    position_summaries = []

    for position in range(MONITORING_WINDOWS):

        values = [
            value
            for index, value in conditional_e_by_position
            if index == position
        ]

        position_summaries.append({
            "window_id": position,
            "conditional_expected_e_factor": summarize(values),
        })

    p_history_conditioning = []

    for bin_id in range(5):

        p_history_conditioning.append({
            "previous_p_value_interval": [
                float(p_bins[bin_id]),
                float(p_bins[bin_id + 1]),
            ],
            "count": len(previous_p_bin_evidence[bin_id]),
            "mean_current_p_value": (
                float(np.mean(previous_p_bin_current_p[bin_id]))
                if previous_p_bin_current_p[bin_id]
                else None
            ),
            "mean_current_e_factor": (
                float(np.mean(previous_p_bin_evidence[bin_id]))
                if previous_p_bin_evidence[bin_id]
                else None
            ),
        })

    return {
        "scenario": scenario,

        "configuration": {
            "trials": NUM_TRIALS,
            "calibration_windows": CALIBRATION_WINDOWS,
            "monitoring_windows": MONITORING_WINDOWS,
            "epsilon": EPSILON,
            "alpha": ALPHA,
            "candidate_grid_size": (
                CONTINUOUS_GRID_SIZE
                if scenario == "continuous"
                else len(candidate_values)
            ),
        },

        "conditional_on_previous_raw_scores": {
            "expected_p_value": summarize(
                conditional_p_values
            ),
            "expected_e_factor": summarize(
                conditional_e_factors
            ),
            "per_window": position_summaries,
        },

        "realized_sequential_values": {
            "p_values": summarize(realized_p_values),
            "e_factors": summarize(realized_e_factors),
        },

        "conditioning_on_previous_p_value_bins": (
            p_history_conditioning
        ),

        "interpretation_note": (
            "Conditional raw-score expectations use the known "
            "null score distribution and analytically integrate "
            "the ideal continuous tie randomizer. The continuous "
            "scenario uses numerical quantile integration. "
            "Previous-p-value bins are empirical diagnostics, "
            "not a proof of conditional independence."
        ),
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
        print("Scenario:", scenario)
        print("=" * 65)

        result = run_scenario(
            scenario,
            rng,
        )

        results.append(result)

        raw_e = result[
            "conditional_on_previous_raw_scores"
        ]["expected_e_factor"]

        raw_p = result[
            "conditional_on_previous_raw_scores"
        ]["expected_p_value"]

        print(
            "Mean conditional p-value given raw history:",
            raw_p["mean"],
        )

        print(
            "Mean conditional e-factor given raw history:",
            raw_e["mean"],
        )

        print(
            "Conditional e-factor range:",
            raw_e["minimum"],
            "to",
            raw_e["maximum"],
        )

        print(
            "Mean realized p-value:",
            result["realized_sequential_values"][
                "p_values"
            ]["mean"],
        )

        print(
            "Mean realized e-factor:",
            result["realized_sequential_values"][
                "e_factors"
            ]["mean"],
        )

    output = {
        "experiment_id": "LF-007",
        "experiment_name": (
            "sequential_conditional_validity_diagnostic"
        ),

        "base_seed": BASE_SEED,

        "null_hypothesis": (
            "Calibration and monitoring scores are exchangeable "
            "under the same score-generating distribution."
        ),

        "primary_question": (
            "Does the conditional expected e-factor equal one "
            "given the previous raw-score history?"
        ),

        "results": results,

        "limitations": [
            "Monte Carlo histories are sampled from the specified null distributions.",
            "Continuous conditional expectations use numerical quantile integration.",
            "The tie randomizer is integrated as an ideal continuous uniform variable for conditional expectation calculations.",
            "The production implementation uses finite-resolution pseudorandom tie-breaking.",
            "Previous-p-value binning is descriptive and does not establish independence.",
            "This experiment does not by itself prove or disprove validity under every possible filtration.",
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
        json.dump(
            output,
            file,
            indent=4,
        )

    print("\n" + "=" * 65)
    print("CONDITIONAL VALIDITY DIAGNOSTIC COMPLETED")
    print("Trials per scenario:", NUM_TRIALS)
    print("Scenarios:", len(SCENARIOS))
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
