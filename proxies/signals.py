
import torch
import torch.nn.functional as F


def extract_prediction_signals(logits):
    """
    Extract label-free monitoring signals from model logits.

    Args:
        logits: Tensor of shape (N, K).

    Returns:
        Dictionary containing:
        - mean_confidence
        - mean_entropy
        - normalized_entropy
        - predicted_class_distribution
    """

    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a PyTorch tensor.")

    if logits.ndim != 2:
        raise ValueError("logits must have shape (N, K).")

    if logits.shape[0] == 0 or logits.shape[1] < 2:
        raise ValueError("Logits must contain samples and at least 2 classes.")

    if not torch.isfinite(logits).all():
        raise ValueError("Logits must contain only finite values.")

    # Convert logits into probabilities.
    probabilities = F.softmax(logits, dim=1)

    # Signal 1: Mean maximum prediction confidence.
    confidence = probabilities.max(dim=1).values
    mean_confidence = confidence.mean()

    # Signal 2: Mean predictive entropy.
    entropy_per_sample = -(
        probabilities * torch.log(probabilities.clamp_min(1e-12))
    ).sum(dim=1)

    mean_entropy = entropy_per_sample.mean()

    # Normalize entropy to the range [0, 1].
    num_classes = logits.shape[1]
    normalized_entropy = mean_entropy / torch.log(
        torch.tensor(float(num_classes), device=logits.device)
    )

    # Signal 3: Predicted-class distribution.
    predicted_classes = probabilities.argmax(dim=1)

    class_counts = torch.bincount(
        predicted_classes,
        minlength=num_classes
    )

    predicted_distribution = class_counts.float() / logits.shape[0]

    return {
        "mean_confidence": mean_confidence.item(),
        "mean_entropy": mean_entropy.item(),
        "normalized_entropy": normalized_entropy.item(),
        "predicted_class_distribution": predicted_distribution.cpu().tolist()
    }

def total_variation_distance(reference_distribution, current_distribution):

    reference = torch.as_tensor(
        reference_distribution,
        dtype=torch.float64
    )

    current = torch.as_tensor(
        current_distribution,
        dtype=torch.float64
    )

    if reference.ndim != 1 or current.ndim != 1:
        raise ValueError("Distributions must be one-dimensional.")

    if reference.numel() == 0 or reference.shape != current.shape:
        raise ValueError("Distributions must have the same non-zero length.")

    if not torch.isfinite(reference).all() or not torch.isfinite(current).all():
        raise ValueError("Distributions must contain finite values.")

    if (reference < 0).any() or (current < 0).any():
        raise ValueError("Distribution values cannot be negative.")

    if not torch.isclose(
        reference.sum(),
        torch.tensor(1.0, dtype=torch.float64),
        atol=1e-6,
        rtol=0
    ):
        raise ValueError("Reference distribution must sum to 1.")

    if not torch.isclose(
        current.sum(),
        torch.tensor(1.0, dtype=torch.float64),
        atol=1e-6,
        rtol=0
    ):
        raise ValueError("Current distribution must sum to 1.")

    tvd = 0.5 * torch.abs(reference - current).sum()

    return tvd.item()