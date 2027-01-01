import random

import numpy as np
import pytest

from evaluation.run_sequential_conformal_monitor import (
    run_sequential_scores,
)


NUM_TRIALS = 2000
CALIBRATION_WINDOWS = 25
MONITORING_WINDOWS = 20

BASE_SEED = 20270102


def generate_exchangeable_scores(scenario, rng):
    total = CALIBRATION_WINDOWS + MONITORING_WINDOWS

    if scenario == "continuous":
        return [
            rng.expovariate(1.0)
            for _ in range(total)
        ]

    if scenario == "discrete":
        return [
            float(rng.randint(0, 5))
            for _ in range(total)
        ]

    if scenario == "constant":
        return [0.0] * total

    raise ValueError(f"Unknown scenario: {scenario}")


@pytest.mark.parametrize(
    "scenario",
    ["continuous", "discrete", "constant"],
)
def test_sequential_randomized_insertion_ranks(
    scenario,
):
    """
    Empirically examine randomized insertion-rank behaviour
    under exchangeable score sequences.

    This is a statistical diagnostic, not a mathematical proof.
    """

    score_rng = random.Random(BASE_SEED)

    p_value_matrix = np.empty(
        (NUM_TRIALS, MONITORING_WINDOWS),
        dtype=float,
    )

    for trial in range(NUM_TRIALS):

        scores = generate_exchangeable_scores(
            scenario,
            score_rng,
        )

        calibration_scores = scores[:CALIBRATION_WINDOWS]
        monitoring_scores = scores[CALIBRATION_WINDOWS:]

        result = run_sequential_scores(
            calibration_scores=calibration_scores,
            monitoring_scores=monitoring_scores,
            random_seed=BASE_SEED + trial + 1,
            epsilon=0.5,
            alpha=0.05,
        )

        p_value_matrix[trial] = [
            item["p_value"]
            for item in result["results"]
        ]

    assert np.all(np.isfinite(p_value_matrix))
    assert np.all(p_value_matrix > 0.0)
    assert np.all(p_value_matrix <= 1.0)

    # Each sequential position should have a mean near 0.5.
    per_position_means = np.mean(
        p_value_matrix,
        axis=0,
    )

    assert np.all(
        np.abs(per_position_means - 0.5) < 0.04
    )

    # Examine adjacent-position dependence across independent trials.
    adjacent_correlations = []

    for position in range(MONITORING_WINDOWS - 1):

        first = p_value_matrix[:, position]
        second = p_value_matrix[:, position + 1]

        correlation = np.corrcoef(first, second)[0, 1]

        adjacent_correlations.append(correlation)

    assert np.all(np.isfinite(adjacent_correlations))

    assert np.all(
        np.abs(adjacent_correlations) < 0.10
    )

    # Overall randomized p-value mean.
    overall_mean = float(np.mean(p_value_matrix))

    assert abs(overall_mean - 0.5) < 0.02
