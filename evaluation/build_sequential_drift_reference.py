
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10

from data.dataset import load_dataset_config
from data.transforms import get_test_transforms
from models.resnet import create_resnet18
from proxies.signals import (
    extract_prediction_signals,
    total_variation_distance,
)


SPLIT_PATH = Path("experiments/lf007_data_split.json")
CHECKPOINT_PATH = Path("checkpoints/best_resnet18.pth")

OUTPUT_PATH = Path(
    "experiments/sequential_drift_reference.json"
)

SCALE_FLOOR = 1e-6
EXPECTED_WINDOW_SIZE = 100
EXPECTED_SCORE_WINDOWS = 25


def calculate_robust_statistics(values, scale_floor=SCALE_FLOOR):
    """
    Calculate median, MAD and normal-consistent robust scale.

    Robust scale = 1.4826 * MAD

    A numerical floor is applied when the raw robust scale
    is smaller than scale_floor.
    """

    values = torch.as_tensor(
        values,
        dtype=torch.float64
    )

    if values.ndim != 1 or values.numel() == 0:
        raise ValueError(
            "values must be a non-empty 1D sequence"
        )

    if not torch.isfinite(values).all():
        raise ValueError(
            "values must contain only finite numbers"
        )

    if scale_floor <= 0:
        raise ValueError(
            "scale_floor must be positive"
        )

    median = torch.quantile(values, 0.5)

    mad = torch.quantile(
        torch.abs(values - median),
        0.5
    )

    raw_scale = 1.4826 * mad

    scale_was_floored = (
        raw_scale.item() < scale_floor
    )

    robust_scale = max(
        raw_scale.item(),
        scale_floor
    )

    return {
        "median": median.item(),
        "mad": mad.item(),
        "raw_robust_scale": raw_scale.item(),
        "robust_scale": robust_scale,
        "scale_floor": scale_floor,
        "scale_floor_applied": scale_was_floored,
    }


def calculate_directional_scores(
    window_signals,
    statistics
):
    """
    Calculate directional deviations and combined scores.

    Confidence decreases are treated as positive deviations.
    Entropy and TVD increases are treated as positive deviations.
    """

    results = []

    for window_id, signals in enumerate(window_signals):

        confidence_score = max(
            0.0,
            (
                statistics["mean_confidence"]["median"]
                - signals["mean_confidence"]
            )
            / statistics["mean_confidence"]["robust_scale"]
        )

        entropy_score = max(
            0.0,
            (
                signals["normalized_entropy"]
                - statistics["normalized_entropy"]["median"]
            )
            / statistics["normalized_entropy"]["robust_scale"]
        )

        tvd_score = max(
            0.0,
            (
                signals["tvd"]
                - statistics["tvd"]["median"]
            )
            / statistics["tvd"]["robust_scale"]
        )

        combined_score = max(
            confidence_score,
            entropy_score,
            tvd_score
        )

        results.append({
            "window_id": window_id,
            "mean_confidence": signals["mean_confidence"],
            "normalized_entropy": signals["normalized_entropy"],
            "tvd": signals["tvd"],
            "confidence_deviation": confidence_score,
            "entropy_deviation": entropy_score,
            "tvd_deviation": tvd_score,
            "combined_score": combined_score,
        })

    return results


def calculate_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def build_sequential_drift_reference():

    # --------------------------------------------------
    # 1. Validate input files
    # --------------------------------------------------

    if not SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"Missing split file: {SPLIT_PATH}"
        )

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Missing checkpoint: {CHECKPOINT_PATH}"
        )

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"{OUTPUT_PATH} already exists. "
            "Refusing to overwrite an experiment result."
        )

    # --------------------------------------------------
    # 2. Load saved data split
    # --------------------------------------------------

    with open(
        SPLIT_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        split = json.load(file)

    score_windows = split["windows"]["score_fitting"]

    if len(score_windows) != EXPECTED_SCORE_WINDOWS:
        raise ValueError(
            f"Expected {EXPECTED_SCORE_WINDOWS} windows, "
            f"found {len(score_windows)}"
        )

    if any(
        len(window) != EXPECTED_WINDOW_SIZE
        for window in score_windows
    ):
        raise ValueError(
            "Every score-fitting window must contain 100 indices"
        )

    score_indices = [
        index
        for window in score_windows
        for index in window
    ]

    if len(score_indices) != len(set(score_indices)):
        raise ValueError(
            "Duplicate indices found in score-fitting windows"
        )

    # --------------------------------------------------
    # 3. Load CIFAR-10 test dataset
    # --------------------------------------------------

    config = load_dataset_config()

    transform = get_test_transforms(
        config["normalization"]["mean"],
        config["normalization"]["std"]
    )

    dataset = CIFAR10(
        root=config["root"],
        train=False,
        download=config["download"],
        transform=transform
    )

    if max(score_indices) >= len(dataset):
        raise ValueError(
            "A score-fitting index exceeds dataset size"
        )

    # --------------------------------------------------
    # 4. Load trained model
    # --------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Evaluation device:", device)

    model = create_resnet18(num_classes=10)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    # --------------------------------------------------
    # 5. Extract logits for each score-fitting window
    # --------------------------------------------------

    all_window_logits = []

    with torch.no_grad():

        for window_number, indices in enumerate(
            score_windows,
            start=1
        ):

            loader = DataLoader(
                Subset(dataset, indices),
                batch_size=config["batch_size"],
                shuffle=False,
                num_workers=config["num_workers"],
                pin_memory=config["pin_memory"]
            )

            window_logits = []

            for images, _ in loader:

                images = images.to(
                    device,
                    non_blocking=True
                )

                logits = model(images)

                window_logits.append(
                    logits.cpu()
                )

            window_logits = torch.cat(
                window_logits,
                dim=0
            )

            if window_logits.shape != (
                EXPECTED_WINDOW_SIZE,
                10
            ):
                raise ValueError(
                    f"Unexpected logits shape in window "
                    f"{window_number}: {tuple(window_logits.shape)}"
                )

            all_window_logits.append(window_logits)

            print(
                f"Processed window "
                f"{window_number}/{EXPECTED_SCORE_WINDOWS}"
            )

    # --------------------------------------------------
    # 6. Calculate pooled predicted-class distribution
    # --------------------------------------------------

    all_logits = torch.cat(
        all_window_logits,
        dim=0
    )

    pooled_predictions = all_logits.argmax(dim=1)

    pooled_counts = torch.bincount(
        pooled_predictions,
        minlength=10
    ).to(torch.float64)

    pooled_distribution = (
        pooled_counts / pooled_predictions.numel()
    ).tolist()

    # --------------------------------------------------
    # 7. Calculate window-level signals
    # --------------------------------------------------

    window_signals = []

    for window_id, logits in enumerate(
        all_window_logits
    ):

        signals = extract_prediction_signals(logits)

        tvd = total_variation_distance(
            pooled_distribution,
            signals["predicted_class_distribution"]
        )

        window_signals.append({
            "window_id": window_id,
            "num_samples": EXPECTED_WINDOW_SIZE,
            "mean_confidence": signals["mean_confidence"],
            "mean_entropy": signals["mean_entropy"],
            "normalized_entropy": signals["normalized_entropy"],
            "predicted_class_distribution":
                signals["predicted_class_distribution"],
            "tvd": tvd,
        })

    # --------------------------------------------------
    # 8. Calculate reference statistics
    # --------------------------------------------------

    statistics = {}

    for signal_name in (
        "mean_confidence",
        "normalized_entropy",
        "tvd"
    ):

        values = [
            window[signal_name]
            for window in window_signals
        ]

        statistics[signal_name] = (
            calculate_robust_statistics(values)
        )

    # --------------------------------------------------
    # 9. Calculate directional window scores
    # --------------------------------------------------

    scored_windows = calculate_directional_scores(
        window_signals,
        statistics
    )

    # --------------------------------------------------
    # 10. Construct experiment record
    # --------------------------------------------------

    result = {
        "experiment_id": "LF-007",
        "experiment_name":
            "sequential_drift_reference_score_construction",
        "stage": "score_fitting",

        "dataset": "CIFAR-10",
        "partition": "score_fitting",

        "num_samples": len(score_indices),
        "num_windows": len(score_windows),
        "window_size": EXPECTED_WINDOW_SIZE,

        "model": "CIFAR-10 ResNet-18",
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_sha256": calculate_sha256(
            CHECKPOINT_PATH
        ),

        "device": str(device),
        "labels_used_for_monitoring": False,

        "method": {
            "pooled_distribution":
                "Predicted-class distribution across all score-fitting samples",

            "tvd_definition":
                "0.5 * sum(abs(window_distribution - pooled_distribution))",

            "robust_scale":
                "1.4826 * MAD",

            "scale_floor": SCALE_FLOOR,

            "scale_floor_policy":
                "Use scale_floor when raw robust scale is smaller.",

            "combined_score":
                "Maximum of confidence, entropy and TVD directional deviations.",
        },

        "pooled_predicted_class_distribution":
            pooled_distribution,

        "reference_statistics": statistics,

        "window_signals": window_signals,

        "scored_windows": scored_windows,

        "methodological_notes": [
            "Only the score-fitting partition was used.",
            "Conformal calibration and clean monitoring partitions were not used.",
            "Target labels were not used for prediction signal extraction.",
            "The pooled predicted-class distribution includes each window's own predictions.",
            "Window TVD values therefore have a self-inclusion effect.",
            "The combined score measures observable prediction behaviour, not calibration error.",
            "MAD scale floors are numerical safeguards, not statistical guarantees."
        ]
    }

    # --------------------------------------------------
    # 11. Save experiment output without overwriting
    # --------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "x",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4
        )

    # --------------------------------------------------
    # 12. Display summary
    # --------------------------------------------------

    print("\n===== Sequential Drift Reference =====")

    print("Samples:", len(score_indices))
    print("Windows:", len(scored_windows))
    print("Checkpoint epoch:", checkpoint["epoch"])

    for name, values in statistics.items():

        print(
            f"\n{name}:"
            f"\n  Median: {values['median']:.8f}"
            f"\n  MAD: {values['mad']:.8f}"
            f"\n  Robust scale: {values['robust_scale']:.8f}"
            f"\n  Scale floor applied: "
            f"{values['scale_floor_applied']}"
        )

    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    build_sequential_drift_reference()
