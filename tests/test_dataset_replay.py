import pytest
import torch
from torch.utils.data import TensorDataset

from ingestion.dataset_replay import replay_dataset


class DummyModel(torch.nn.Module):
    def forward(self, inputs):
        values = inputs[:, 0]
        return torch.stack([values, -values], dim=1)


def create_dataset(sample_count):
    inputs = torch.arange(
        1, sample_count + 1, dtype=torch.float32
    ).unsqueeze(1)

    labels = torch.zeros(sample_count, dtype=torch.long)

    return TensorDataset(inputs, labels)


def test_replay_creates_correct_window_sizes():
    dataset = create_dataset(5)

    windows = list(
        replay_dataset(
            dataset,
            DummyModel(),
            torch.device("cpu"),
            window_size=2,
            batch_size=3
        )
    )

    assert [window["sample_count"] for window in windows] == [2, 2, 1]


def test_replay_preserves_sample_order():
    dataset = create_dataset(5)

    windows = list(
        replay_dataset(
            dataset,
            DummyModel(),
            torch.device("cpu"),
            window_size=2,
            batch_size=3
        )
    )

    observed = torch.cat([
        window["logits"][:, 0] for window in windows
    ])

    assert torch.equal(
        observed,
        torch.tensor([1., 2., 3., 4., 5.])
    )


def test_replay_assigns_sequential_window_indices():
    dataset = create_dataset(5)

    windows = list(
        replay_dataset(
            dataset,
            DummyModel(),
            torch.device("cpu"),
            window_size=2
        )
    )

    assert [window["window_index"] for window in windows] == [0, 1, 2]


def test_replay_does_not_expose_labels():
    dataset = create_dataset(5)

    windows = list(
        replay_dataset(
            dataset,
            DummyModel(),
            torch.device("cpu"),
            window_size=2
        )
    )

    for window in windows:
        assert "labels" not in window
        assert "targets" not in window


def test_replay_extracts_prediction_signals():
    dataset = create_dataset(4)

    windows = list(
        replay_dataset(
            dataset,
            DummyModel(),
            torch.device("cpu"),
            window_size=2
        )
    )

    expected_keys = {
        "mean_confidence",
        "mean_entropy",
        "normalized_entropy",
        "predicted_class_distribution"
    }

    for window in windows:
        assert set(window["prediction_signals"].keys()) == expected_keys


def test_replay_rejects_invalid_window_size():
    dataset = create_dataset(5)

    with pytest.raises(ValueError, match="window_size"):
        list(
            replay_dataset(
                dataset,
                DummyModel(),
                torch.device("cpu"),
                window_size=0
            )
        )


def test_replay_rejects_empty_dataset():
    dataset = create_dataset(0)

    with pytest.raises(ValueError, match="empty"):
        list(
            replay_dataset(
                dataset,
                DummyModel(),
                torch.device("cpu")
            )
        )
