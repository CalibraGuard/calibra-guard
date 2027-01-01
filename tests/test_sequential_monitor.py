import hashlib
import json

import pytest

from monitoring.sequential_monitor import SequentialMonitor


def create_monitor_files(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)

    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.write_bytes(b"test-checkpoint")

    digest = hashlib.sha256(
        checkpoint.read_bytes()
    ).hexdigest()

    statistics = {
        "mean_confidence": {
            "median": 0.95,
            "robust_scale": 0.02,
        },
        "normalized_entropy": {
            "median": 0.05,
            "robust_scale": 0.02,
        },
        "tvd": {
            "median": 0.10,
            "robust_scale": 0.03,
        },
    }

    reference_path = tmp_path / "reference.json"
    calibration_path = tmp_path / "calibration.json"

    reference = {
        "experiment_id": "LF-007",
        "stage": "score_fitting",
        "dataset": "CIFAR-10",
        "window_size": 100,
        "checkpoint_epoch": 29,
        "checkpoint_sha256": digest,
        "labels_used_for_monitoring": False,
        "reference_statistics": statistics,
        "pooled_predicted_class_distribution": [0.1] * 10,
    }

    calibration = {
        "experiment_id": "LF-007",
        "partition": "conformal_calibration",
        "dataset": "CIFAR-10",
        "window_size": 100,
        "checkpoint_epoch": 29,
        "checkpoint_sha256": digest,
        "reference_file": str(reference_path),
        "reference_statistics_reused": True,
        "reference_statistics_refitted": False,
        "pooled_distribution_reused": True,
        "labels_used_for_monitoring": False,
        "calibration_scores": [0.5] * 25,
    }

    reference_path.write_text(
        json.dumps(reference),
        encoding="utf-8"
    )

    calibration_path.write_text(
        json.dumps(calibration),
        encoding="utf-8"
    )

    return reference_path, calibration_path, checkpoint


def create_monitor(tmp_path, **kwargs):
    reference, calibration, checkpoint = create_monitor_files(tmp_path)

    return SequentialMonitor(
        reference_path=reference,
        calibration_path=calibration,
        checkpoint_path=checkpoint,
        **kwargs,
    )


def create_window(index, confidence=0.95, entropy=0.05):
    return {
        "window_index": index,
        "sample_count": 100,
        "prediction_signals": {
            "mean_confidence": confidence,
            "normalized_entropy": entropy,
            "predicted_class_distribution": [0.1] * 10,
        },
    }


def test_monitor_loads_valid_references(tmp_path):
    monitor = create_monitor(tmp_path)

    assert monitor.next_window_index == 0
    assert monitor.martingale == 1.0
    assert len(monitor.calibration_scores) == 25


def test_monitor_calculates_tvd_and_score(tmp_path):
    monitor = create_monitor(tmp_path)

    result = monitor.process_window(create_window(0))

    assert result["tvd"] == pytest.approx(0.0)
    assert result["combined_score"] == pytest.approx(0.0)


def test_monitor_preserves_sequential_state(tmp_path):
    monitor = create_monitor(tmp_path)

    first = monitor.process_window(create_window(0))
    second = monitor.process_window(create_window(1))

    assert first["denominator"] == 26
    assert second["denominator"] == 27
    assert monitor.next_window_index == 2
    assert len(monitor.previous_monitoring_scores) == 2


def test_monitor_is_reproducible(tmp_path):
    first_monitor = create_monitor(tmp_path / "first")
    second_monitor = create_monitor(tmp_path / "second")

    first_result = first_monitor.process_window(create_window(0))
    second_result = second_monitor.process_window(create_window(0))

    assert first_result == second_result


def test_monitor_rejects_out_of_order_windows(tmp_path):
    monitor = create_monitor(tmp_path)

    with pytest.raises(ValueError, match="Expected window index"):
        monitor.process_window(create_window(1))


def test_monitor_rejects_incomplete_windows(tmp_path):
    monitor = create_monitor(tmp_path)

    window = create_window(0)
    window["sample_count"] = 50

    with pytest.raises(ValueError, match="100-sample"):
        monitor.process_window(window)


def test_monitor_rejects_labels(tmp_path):
    monitor = create_monitor(tmp_path)

    window = create_window(0)
    window["labels"] = [0] * 100

    with pytest.raises(ValueError, match="Ground-truth"):
        monitor.process_window(window)


def test_monitor_rejects_checkpoint_mismatch(tmp_path):
    reference, calibration, checkpoint = create_monitor_files(tmp_path)

    checkpoint.write_bytes(b"different-checkpoint")

    with pytest.raises(ValueError, match="checkpoint"):
        SequentialMonitor(
            reference_path=reference,
            calibration_path=calibration,
            checkpoint_path=checkpoint,
        )


def test_monitor_rejects_invalid_epsilon(tmp_path):
    with pytest.raises(ValueError, match="epsilon"):
        create_monitor(tmp_path, epsilon=1.0)


def test_monitor_summary(tmp_path):
    monitor = create_monitor(tmp_path)

    monitor.process_window(create_window(0))
    summary = monitor.get_summary()

    assert summary["processed_windows"] == 1
    assert summary["processed_samples"] == 100
    assert summary["first_alarm_window"] is None
    assert len(summary["results"]) == 1

@pytest.mark.parametrize("invalid_index", [-1, True, 0.5, "0"])
def test_monitor_rejects_invalid_window_index(tmp_path, invalid_index):
    monitor = create_monitor(tmp_path)

    window = create_window(0)
    window["window_index"] = invalid_index

    with pytest.raises(ValueError, match="non-negative integer"):
        monitor.process_window(window)


@pytest.mark.parametrize(
    "signal_name, invalid_value",
    [
        ("mean_confidence", -0.01),
        ("mean_confidence", 1.01),
        ("normalized_entropy", -0.01),
        ("normalized_entropy", 1.01),
        ("mean_confidence", True),
        ("normalized_entropy", float("nan")),
    ],
)
def test_monitor_rejects_invalid_prediction_signals(
    tmp_path, signal_name, invalid_value
):
    monitor = create_monitor(tmp_path)

    window = create_window(0)
    window["prediction_signals"][signal_name] = invalid_value

    with pytest.raises(ValueError, match="Invalid prediction signal"):
        monitor.process_window(window)


@pytest.mark.parametrize(
    "distribution",
    [
        [0.1] * 9,
        [0.2] * 10,
        [-0.1] + [0.11] * 9,
        [float("nan")] + [0.1] * 9,
        [True] + [0.1] * 9,
    ],
)
def test_monitor_rejects_invalid_reference_distribution(
    tmp_path, distribution
):
    reference, calibration, checkpoint = create_monitor_files(tmp_path)

    reference_data = json.loads(reference.read_text(encoding="utf-8"))
    reference_data["pooled_predicted_class_distribution"] = distribution

    reference.write_text(
        json.dumps(reference_data),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        SequentialMonitor(
            reference_path=reference,
            calibration_path=calibration,
            checkpoint_path=checkpoint,
        )