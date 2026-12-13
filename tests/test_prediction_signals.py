
import torch

from proxies.signals import (
    extract_prediction_signals,
    total_variation_distance
)


# Test 1: Existing prediction signal test
def test_prediction_signals():

    logits = torch.tensor([
        [5.0, 1.0, 0.5],
        [0.5, 4.0, 1.0],
        [1.0, 0.5, 5.0],
        [4.0, 1.0, 0.5]
    ])

    results = extract_prediction_signals(logits)

    assert 0 <= results["mean_confidence"] <= 1
    assert results["mean_entropy"] >= 0
    assert 0 <= results["normalized_entropy"] <= 1

    distribution = results["predicted_class_distribution"]

    assert len(distribution) == 3
    assert abs(sum(distribution) - 1.0) < 1e-6

    print("Prediction signal tests passed.")
    print("Mean confidence:", results["mean_confidence"])
    print("Mean entropy:", results["mean_entropy"])
    print("Normalized entropy:", results["normalized_entropy"])
    print("Class distribution:", distribution)


# Test 2: Identical distributions should produce TVD = 0
def test_tvd_identical_distributions():

    reference = [0.5, 0.3, 0.2]
    current = [0.5, 0.3, 0.2]

    tvd = total_variation_distance(reference, current)

    assert abs(tvd - 0.0) < 1e-6

    print("TVD identical distribution test passed.")


# Test 3: Completely different distributions should produce TVD = 1
def test_tvd_completely_different_distributions():

    reference = [1.0, 0.0]
    current = [0.0, 1.0]

    tvd = total_variation_distance(reference, current)

    assert abs(tvd - 1.0) < 1e-6

    print("TVD completely different distribution test passed.")


# Test 4: Partially different distributions should produce TVD = 0.25
def test_tvd_partially_different_distributions():

    reference = [0.5, 0.5]
    current = [0.25, 0.75]

    tvd = total_variation_distance(reference, current)

    assert abs(tvd - 0.25) < 1e-6

    print("TVD partial distribution test passed.")


# Test 5: Different distribution lengths should raise ValueError
def test_tvd_different_lengths():

    reference = [0.5, 0.5]
    current = [0.3, 0.3, 0.4]

    try:
        total_variation_distance(reference, current)
    except ValueError:
        print("TVD different lengths test passed.")
        return

    raise AssertionError("Expected ValueError for different lengths.")


# Test 6: Negative probabilities should raise ValueError
def test_tvd_negative_values():

    reference = [0.5, 0.5]
    current = [-0.2, 1.2]

    try:
        total_variation_distance(reference, current)
    except ValueError:
        print("TVD negative values test passed.")
        return

    raise AssertionError("Expected ValueError for negative values.")


# Test 7: Invalid probability sums should raise ValueError
def test_tvd_invalid_probability_sums():

    reference = [0.4, 0.4]
    current = [0.5, 0.5]

    try:
        total_variation_distance(reference, current)
    except ValueError:
        print("TVD invalid probability sum test passed.")
        return

    raise AssertionError("Expected ValueError for invalid probability sums.")


# Test 8: Non-finite values should raise ValueError
def test_tvd_non_finite_values():

    reference = [0.5, 0.5]
    current = [float("nan"), 0.5]

    try:
        total_variation_distance(reference, current)
    except ValueError:
        print("TVD non-finite values test passed.")
        return

    raise AssertionError("Expected ValueError for non-finite values.")


if __name__ == "__main__":

    test_prediction_signals()

    test_tvd_identical_distributions()
    test_tvd_completely_different_distributions()
    test_tvd_partially_different_distributions()
    test_tvd_different_lengths()
    test_tvd_negative_values()
    test_tvd_invalid_probability_sums()
    test_tvd_non_finite_values()

    print("\nAll prediction signal and TVD tests passed!")
