
import math
import pytest

from evaluation.run_sequential_conformal_monitor import (
    randomized_conformal_p_value,
    update_power_martingale,
    run_sequential_scores,
)


def test_randomized_conformal_p_value_without_ties():
    result = randomized_conformal_p_value(
        calibration_scores=[1.0, 2.0, 3.0],
        previous_monitoring_scores=[],
        current_score=2.5,
        uniform_value=0.5,
    )

    assert result["greater_count"] == 1
    assert result["equal_count"] == 0
    assert result["denominator"] == 4
    assert result["p_value"] == pytest.approx(0.375)


def test_randomized_conformal_p_value_with_ties():
    result = randomized_conformal_p_value(
        calibration_scores=[0.0, 0.0, 1.0],
        previous_monitoring_scores=[],
        current_score=0.0,
        uniform_value=0.5,
    )

    assert result["greater_count"] == 1
    assert result["equal_count"] == 2
    assert result["denominator"] == 4
    assert result["p_value"] == pytest.approx(0.625)


def test_previous_monitoring_scores_are_included():
    result = randomized_conformal_p_value(
        calibration_scores=[1.0, 2.0],
        previous_monitoring_scores=[3.0, 0.5],
        current_score=1.5,
        uniform_value=0.5,
    )

    assert result["greater_count"] == 2
    assert result["equal_count"] == 0
    assert result["denominator"] == 5
    assert result["p_value"] == pytest.approx(0.5)


def test_randomized_p_value_bounds():
    low = randomized_conformal_p_value(
        calibration_scores=[0.0, 1.0, 2.0],
        previous_monitoring_scores=[],
        current_score=1.0,
        uniform_value=0.25,
    )

    high = randomized_conformal_p_value(
        calibration_scores=[0.0, 1.0, 2.0],
        previous_monitoring_scores=[],
        current_score=1.0,
        uniform_value=0.75,
    )

    assert 0.0 < low["p_value"] <= 1.0
    assert 0.0 < high["p_value"] <= 1.0
    assert low["p_value"] < high["p_value"]

def test_power_martingale_update():
    result = update_power_martingale(
        previous_martingale=1.0,
        p_value=0.25,
        epsilon=0.5,
    )

    assert result["evidence_factor"] == pytest.approx(1.0)
    assert result["martingale"] == pytest.approx(1.0)


def test_power_martingale_increases_for_small_p_value():
    result = update_power_martingale(
        previous_martingale=1.0,
        p_value=0.01,
        epsilon=0.5,
    )

    assert result["evidence_factor"] > 1.0
    assert result["martingale"] > 1.0


def test_sequential_monitor_is_reproducible():
    calibration_scores = [0.0, 0.2, 0.4, 0.6]
    monitoring_scores = [0.1, 0.5, 0.3, 0.8]

    first = run_sequential_scores(
        calibration_scores,
        monitoring_scores,
        random_seed=42,
    )

    second = run_sequential_scores(
        calibration_scores,
        monitoring_scores,
        random_seed=42,
    )

    assert first == second


def test_sequential_denominators_increase():
    result = run_sequential_scores(
        calibration_scores=[0.1, 0.2, 0.3],
        monitoring_scores=[0.15, 0.25, 0.35],
    )

    denominators = [
        item["denominator"]
        for item in result["results"]
    ]

    assert denominators == [4, 5, 6]


def test_alarm_threshold_detection():
    result = run_sequential_scores(
        calibration_scores=[0.0] * 2000,
        monitoring_scores=[100.0],
        random_seed=42,
    )

    assert result["threshold"] == pytest.approx(20.0)
    assert result["first_alarm_window"] == 0
    assert result["results"][0]["alarm"] is True


@pytest.mark.parametrize("uniform_value", [0.0, 1.0, -0.1, 1.1])
def test_invalid_uniform_value_is_rejected(uniform_value):
    with pytest.raises(ValueError):
        randomized_conformal_p_value(
            calibration_scores=[0.1, 0.2],
            previous_monitoring_scores=[],
            current_score=0.15,
            uniform_value=uniform_value,
        )


def test_invalid_p_value_is_rejected():
    with pytest.raises(ValueError):
        update_power_martingale(
            previous_martingale=1.0,
            p_value=0.0,
        )

def test_generated_uniform_values_are_strictly_between_zero_and_one():
    result = run_sequential_scores(
        calibration_scores=[0.1, 0.2, 0.3],
        monitoring_scores=[0.15, 0.25, 0.35],
        random_seed=42,
    )

    for item in result["results"]:
        assert 0.0 < item["uniform_random_value"] < 1.0
        assert 0.0 < item["p_value"] <= 1.0

@pytest.mark.parametrize(
    "uniform_value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_non_finite_uniform_value_is_rejected(uniform_value):
    with pytest.raises(ValueError):
        randomized_conformal_p_value(
            calibration_scores=[0.1, 0.2],
            previous_monitoring_scores=[],
            current_score=0.15,
            uniform_value=uniform_value,
        )


@pytest.mark.parametrize(
    "previous_martingale",
    [0.0, -1.0, float("nan"), float("inf"), float("-inf")],
)
def test_invalid_previous_martingale_is_rejected(previous_martingale):
    with pytest.raises(ValueError):
        update_power_martingale(
            previous_martingale=previous_martingale,
            p_value=0.5,
        )


@pytest.mark.parametrize(
    "p_value",
    [0.0, -0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_p_values_are_rejected(p_value):
    with pytest.raises(ValueError):
        update_power_martingale(
            previous_martingale=1.0,
            p_value=p_value,
        )


@pytest.mark.parametrize(
    "epsilon",
    [0.0, 1.0, -0.1, float("nan"), float("inf")],
)
def test_invalid_epsilon_is_rejected(epsilon):
    with pytest.raises(ValueError):
        update_power_martingale(
            previous_martingale=1.0,
            p_value=0.5,
            epsilon=epsilon,
        )


@pytest.mark.parametrize(
    "alpha",
    [0.0, 1.0, -0.1, float("nan"), float("inf")],
)
def test_invalid_alpha_is_rejected(alpha):
    with pytest.raises(ValueError):
        run_sequential_scores(
            calibration_scores=[0.1, 0.2],
            monitoring_scores=[0.15],
            alpha=alpha,
        )


def test_empty_calibration_scores_are_rejected():
    with pytest.raises(ValueError):
        run_sequential_scores(
            calibration_scores=[],
            monitoring_scores=[0.15],
        )