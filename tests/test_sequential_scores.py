
import pytest

from evaluation.build_sequential_drift_reference import (
    calculate_robust_statistics,
    calculate_directional_scores,
)


def test_robust_statistics():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]

    result = calculate_robust_statistics(values)

    assert result["median"] == pytest.approx(3.0)
    assert result["mad"] == pytest.approx(1.0)
    assert result["robust_scale"] == pytest.approx(1.4826)
    assert result["scale_floor_applied"] is False


def test_zero_mad_uses_scale_floor():
    values = [2.0, 2.0, 2.0, 2.0, 2.0]

    result = calculate_robust_statistics(
        values,
        scale_floor=1e-6
    )

    assert result["median"] == pytest.approx(2.0)
    assert result["mad"] == pytest.approx(0.0)
    assert result["robust_scale"] == pytest.approx(1e-6)
    assert result["scale_floor_applied"] is True


def test_directional_scores():
    statistics = {
        "mean_confidence": {
            "median": 0.8,
            "robust_scale": 0.1,
        },
        "normalized_entropy": {
            "median": 0.4,
            "robust_scale": 0.1,
        },
        "tvd": {
            "median": 0.2,
            "robust_scale": 0.1,
        },
    }

    windows = [
        {
            "mean_confidence": 0.6,
            "normalized_entropy": 0.6,
            "tvd": 0.4,
        }
    ]

    results = calculate_directional_scores(
        windows,
        statistics
    )

    assert len(results) == 1

    result = results[0]

    assert result["confidence_deviation"] == pytest.approx(2.0)
    assert result["entropy_deviation"] == pytest.approx(2.0)
    assert result["tvd_deviation"] == pytest.approx(2.0)
    assert result["combined_score"] == pytest.approx(2.0)


def test_improvements_in_expected_direction_do_not_increase_score():
    statistics = {
        "mean_confidence": {"median": 0.8, "robust_scale": 0.1},
        "normalized_entropy": {"median": 0.4, "robust_scale": 0.1},
        "tvd": {"median": 0.2, "robust_scale": 0.1},
    }

    windows = [
        {
            "mean_confidence": 0.9,
            "normalized_entropy": 0.3,
            "tvd": 0.1,
        }
    ]

    result = calculate_directional_scores(
        windows,
        statistics
    )[0]

    assert result["confidence_deviation"] == 0.0
    assert result["entropy_deviation"] == 0.0
    assert result["tvd_deviation"] == 0.0
    assert result["combined_score"] == 0.0


def test_combined_score_is_maximum_directional_deviation():
    statistics = {
        "mean_confidence": {"median": 0.8, "robust_scale": 0.1},
        "normalized_entropy": {"median": 0.4, "robust_scale": 0.1},
        "tvd": {"median": 0.2, "robust_scale": 0.1},
    }

    windows = [
        {
            "mean_confidence": 0.7,
            "normalized_entropy": 0.8,
            "tvd": 0.3,
        }
    ]

    result = calculate_directional_scores(
        windows,
        statistics
    )[0]

    assert result["combined_score"] == pytest.approx(4.0)
