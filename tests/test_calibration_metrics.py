
import torch

from calibration.metrics import (
    expected_calibration_error,
    negative_log_likelihood,
    brier_score,
    classification_accuracy
)


def test_calibration_metrics():
    # Synthetic logits for 4 samples and 3 classes.
    logits = torch.tensor([
        [5.0, 1.0, 0.2],
        [0.5, 4.0, 0.1],
        [0.2, 0.3, 5.0],
        [3.0, 1.0, 0.5]
    ])

    labels = torch.tensor([0, 1, 2, 0])

    ece = expected_calibration_error(logits, labels)
    nll = negative_log_likelihood(logits, labels)
    brier = brier_score(logits, labels)
    accuracy = classification_accuracy(logits, labels)

    assert 0.0 <= ece <= 1.0
    assert nll >= 0.0
    assert 0.0 <= brier <= 2.0
    assert accuracy == 100.0


if __name__ == "__main__":
    test_calibration_metrics()
    print("All calibration metric tests passed.")
