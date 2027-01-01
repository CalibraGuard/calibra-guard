
import math
import random


def randomized_conformal_p_value(
    calibration_scores,
    previous_monitoring_scores,
    current_score,
    uniform_value,
):
    """
    Calculate a randomized conformal p-value.

    Scores greater than the current score contribute 1.
    Tied scores contribute the randomized tie term.
    """

    if not calibration_scores:
        raise ValueError("Calibration scores cannot be empty.")

    if not math.isfinite(current_score) or current_score < 0:
        raise ValueError("Current score must be finite and non-negative.")

    if not math.isfinite(uniform_value) or not 0.0 < uniform_value < 1.0:
        raise ValueError(
            "Uniform value must be finite and strictly between 0 and 1."
        )

    previous_scores = (
        list(calibration_scores)
        + list(previous_monitoring_scores)
    )

    if not all(
        math.isfinite(score) and score >= 0
        for score in previous_scores
    ):
        raise ValueError("Previous scores must be finite and non-negative.")

    greater_count = sum(
        score > current_score
        for score in previous_scores
    )

    equal_count = sum(
        score == current_score
        for score in previous_scores
    )

    denominator = len(previous_scores) + 1

    p_value = (
        greater_count
        + uniform_value * (equal_count + 1)
    ) / denominator

    return {
        "p_value": p_value,
        "greater_count": greater_count,
        "equal_count": equal_count,
        "denominator": denominator,
    }


def update_power_martingale(
    previous_martingale,
    p_value,
    epsilon=0.5,
):
    """
    Update the power martingale using a conformal p-value.
    """

    if (
        not math.isfinite(previous_martingale)
        or previous_martingale <= 0
    ):
        raise ValueError("Previous martingale must be finite and positive.")

    if not math.isfinite(p_value) or not 0.0 < p_value <= 1.0:
        raise ValueError("P-value must be finite and in (0, 1].")

    if not math.isfinite(epsilon) or not 0.0 < epsilon < 1.0:
        raise ValueError("Epsilon must be finite and between 0 and 1.")

    evidence_factor = epsilon * p_value ** (epsilon - 1.0)
    martingale = previous_martingale * evidence_factor

    return {
        "evidence_factor": evidence_factor,
        "martingale": martingale,
    }


def run_sequential_scores(
    calibration_scores,
    monitoring_scores,
    random_seed=42,
    epsilon=0.5,
    alpha=0.05,
):
    """
    Apply randomized conformal calibration and power martingale
    to an ordered sequence of monitoring scores.
    """

    if not calibration_scores:
        raise ValueError("Calibration scores cannot be empty.")

    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("Alpha must be finite and between 0 and 1.")

    rng = random.Random(random_seed)

    previous_monitoring_scores = []
    martingale = 1.0
    threshold = 1.0 / alpha

    results = []

    for window_id, current_score in enumerate(monitoring_scores):
        uniform_bits = rng.getrandbits(53)
        uniform_value = (uniform_bits + 0.5) / (2 ** 53)

        conformal_result = randomized_conformal_p_value(
            calibration_scores=calibration_scores,
            previous_monitoring_scores=previous_monitoring_scores,
            current_score=current_score,
            uniform_value=uniform_value,
        )

        martingale_result = update_power_martingale(
            previous_martingale=martingale,
            p_value=conformal_result["p_value"],
            epsilon=epsilon,
        )

        martingale = martingale_result["martingale"]

        results.append({
            "window_id": window_id,
            "monitoring_score": current_score,
            "uniform_random_value": uniform_value,
            "greater_count": conformal_result["greater_count"],
            "equal_count": conformal_result["equal_count"],
            "denominator": conformal_result["denominator"],
            "p_value": conformal_result["p_value"],
            "evidence_factor": martingale_result["evidence_factor"],
            "martingale": martingale,
            "alarm": martingale >= threshold,
        })

        previous_monitoring_scores.append(current_score)

    return {
        "results": results,
        "threshold": threshold,
        "first_alarm_window": next(
            (
                item["window_id"]
                for item in results
                if item["alarm"]
            ),
            None,
        ),
        "final_martingale": martingale,
    }
