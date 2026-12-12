
import torch
import torch.nn.functional as F


def expected_calibration_error(logits, labels, n_bins=15):
    """
    Calculate Expected Calibration Error (ECE)
    using top-label confidence.
    """

    probabilities = torch.softmax(logits, dim=1)

    confidences, predictions = probabilities.max(dim=1)
    accuracies = predictions.eq(labels)

    bin_boundaries = torch.linspace(
        0, 1, n_bins + 1, device=logits.device
    )

    ece = torch.zeros(1, device=logits.device)

    for i in range(n_bins):
        lower = bin_boundaries[i]
        upper = bin_boundaries[i + 1]

        if i == 0:
            in_bin = (confidences >= lower) & (confidences <= upper)
        else:
            in_bin = (confidences > lower) & (confidences <= upper)

        if in_bin.any():
            bin_accuracy = accuracies[in_bin].float().mean()
            bin_confidence = confidences[in_bin].mean()

            bin_weight = in_bin.float().mean()

            ece += bin_weight * torch.abs(
                bin_accuracy - bin_confidence
            )

    return ece.item()


def negative_log_likelihood(logits, labels):
    """Calculate multiclass Negative Log-Likelihood."""

    return F.cross_entropy(logits, labels).item()


def brier_score(logits, labels):
    """Calculate multiclass Brier Score."""

    probabilities = torch.softmax(logits, dim=1)

    targets = F.one_hot(
        labels,
        num_classes=logits.size(1)
    ).float()

    return torch.mean(
        torch.sum((probabilities - targets) ** 2, dim=1)
    ).item()


def classification_accuracy(logits, labels):
    """Calculate classification accuracy."""

    predictions = logits.argmax(dim=1)

    return (
        predictions.eq(labels).float().mean().item() * 100
    )
