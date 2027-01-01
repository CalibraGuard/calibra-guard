
import pytest
import torch

from ingestion.streaming import StreamingInference


class DummyModel(torch.nn.Module):
    def forward(self, inputs):
        values = inputs[:, 0]

        return torch.stack(
            [values, -values],
            dim=1,
        )


class FailingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fail = False

    def forward(self, inputs):
        if self.fail:
            raise RuntimeError("Simulated inference failure.")

        values = inputs[:, 0]

        return torch.stack(
            [values, -values],
            dim=1,
        )


def create_model():
    return DummyModel()


def create_images(sample_count, start=1):
    return torch.arange(
        start,
        start + sample_count,
        dtype=torch.float32,
    ).unsqueeze(1)


def create_stream(window_size=100):
    return StreamingInference(
        model=create_model(),
        device="cpu",
        window_size=window_size,
    )


def test_exact_window_emission():
    stream = create_stream()

    windows = stream.process_batch(create_images(100))

    assert len(windows) == 1
    assert windows[0]["window_index"] == 0
    assert windows[0]["sample_count"] == 100
    assert windows[0]["logits"].shape == (100, 2)
    assert stream.pending_samples == 0


def test_partial_batch_is_buffered():
    stream = create_stream()

    windows = stream.process_batch(create_images(64))

    assert windows == []
    assert stream.pending_samples == 64
    assert stream.next_window_index == 0


def test_multiple_complete_windows_and_partial_buffer():
    stream = create_stream()

    windows = stream.process_batch(create_images(250))

    assert len(windows) == 2
    assert [w["window_index"] for w in windows] == [0, 1]
    assert [w["sample_count"] for w in windows] == [100, 100]
    assert stream.pending_samples == 50
    assert stream.next_window_index == 2


def test_pending_samples_complete_next_window():
    stream = create_stream()

    first_windows = stream.process_batch(create_images(250))

    second_windows = stream.process_batch(
        create_images(50, start=251)
    )

    assert len(first_windows) == 2
    assert len(second_windows) == 1
    assert second_windows[0]["window_index"] == 2
    assert second_windows[0]["sample_count"] == 100
    assert stream.pending_samples == 0
    assert stream.next_window_index == 3


def test_window_boundaries_are_independent_of_batch_sizes():
    first_stream = create_stream()
    second_stream = create_stream()

    first_windows = []

    for start in range(1, 251, 25):
        first_windows.extend(
            first_stream.process_batch(
                create_images(25, start=start)
            )
        )

    second_windows = second_stream.process_batch(
        create_images(250)
    )

    assert len(first_windows) == len(second_windows) == 2

    for first, second in zip(first_windows, second_windows):
        assert torch.equal(first["logits"], second["logits"])


def test_sample_order_is_preserved():
    stream = create_stream()

    windows = stream.process_batch(create_images(200))

    observed = torch.cat(
        [window["logits"][:, 0] for window in windows]
    )

    expected = torch.arange(1, 201, dtype=torch.float32)

    assert torch.equal(observed, expected)


def test_prediction_signals_are_extracted():
    stream = create_stream()

    windows = stream.process_batch(create_images(100))

    expected_keys = {
        "mean_confidence",
        "mean_entropy",
        "normalized_entropy",
        "predicted_class_distribution",
    }

    assert set(windows[0]["prediction_signals"]) == expected_keys


def test_ground_truth_labels_are_not_exposed():
    stream = create_stream()

    windows = stream.process_batch(create_images(100))

    assert "labels" not in windows[0]
    assert "targets" not in windows[0]


def test_window_indices_remain_sequential():
    stream = create_stream()

    first = stream.process_batch(create_images(200))
    second = stream.process_batch(create_images(100, start=201))

    all_windows = first + second

    assert [
        window["window_index"] for window in all_windows
    ] == [0, 1, 2]


def test_discard_pending_samples():
    stream = create_stream()

    stream.process_batch(create_images(75))

    discarded = stream.discard_pending()

    assert discarded == 75
    assert stream.pending_samples == 0
    assert stream.next_window_index == 0


def test_state_reports_buffer_information():
    stream = create_stream()

    stream.process_batch(create_images(40))

    state = stream.get_state()

    assert state == {
        "window_size": 100,
        "next_window_index": 0,
        "pending_samples": 40,
        "pending_capacity": 60,
    }


def test_empty_batch_is_rejected():
    stream = create_stream()

    with pytest.raises(ValueError, match="empty"):
        stream.process_batch(
            torch.empty((0, 1), dtype=torch.float32)
        )


def test_non_tensor_input_is_rejected():
    stream = create_stream()

    with pytest.raises(TypeError, match="tensor"):
        stream.process_batch([1, 2, 3])


def test_integer_input_is_rejected():
    stream = create_stream()

    with pytest.raises(TypeError, match="floating-point"):
        stream.process_batch(
            torch.ones((10, 1), dtype=torch.int64)
        )


def test_non_finite_input_is_rejected():
    stream = create_stream()

    images = create_images(10)
    images[0, 0] = float("nan")

    with pytest.raises(ValueError, match="finite"):
        stream.process_batch(images)


def test_invalid_window_size_is_rejected():
    with pytest.raises(ValueError, match="window_size"):
        StreamingInference(
            model=create_model(),
            device="cpu",
            window_size=0,
        )


def test_boolean_window_size_is_rejected():
    with pytest.raises(TypeError, match="window_size"):
        StreamingInference(
            model=create_model(),
            device="cpu",
            window_size=True,
        )


def test_invalid_model_output_shape_is_rejected():
    class InvalidModel(torch.nn.Module):
        def forward(self, inputs):
            return torch.ones((inputs.shape[0], 2, 2))

    stream = StreamingInference(
        model=InvalidModel(),
        device="cpu",
        window_size=100,
    )

    with pytest.raises(ValueError, match="shape"):
        stream.process_batch(create_images(10))


def test_non_finite_model_output_is_rejected():
    class InvalidModel(torch.nn.Module):
        def forward(self, inputs):
            output = torch.ones((inputs.shape[0], 2))
            output[0, 0] = float("nan")
            return output

    stream = StreamingInference(
        model=InvalidModel(),
        device="cpu",
        window_size=100,
    )

    with pytest.raises(ValueError, match="finite"):
        stream.process_batch(create_images(10))


def test_model_output_sample_count_must_match_input():
    class InvalidModel(torch.nn.Module):
        def forward(self, inputs):
            return torch.ones((inputs.shape[0] - 1, 2))

    stream = StreamingInference(
        model=InvalidModel(),
        device="cpu",
        window_size=100,
    )

    with pytest.raises(ValueError, match="sample count"):
        stream.process_batch(create_images(10))


# ---------------------------------------------------------
# Failure recovery and buffer integrity tests
# ---------------------------------------------------------


def test_buffer_is_preserved_after_invalid_input():
    stream = create_stream()

    stream.process_batch(create_images(64))

    invalid_images = torch.ones(
        (10, 1),
        dtype=torch.int64,
    )

    with pytest.raises(TypeError, match="floating-point"):
        stream.process_batch(invalid_images)

    assert stream.pending_samples == 64
    assert stream.next_window_index == 0

    expected = create_images(64)

    observed = torch.cat(stream.pending_logits, dim=0)

    assert torch.equal(observed[:, 0], expected[:, 0])


def test_buffer_is_preserved_after_inference_failure():
    model = FailingModel()

    stream = StreamingInference(
        model=model,
        device="cpu",
        window_size=100,
    )

    stream.process_batch(create_images(64))

    model.fail = True

    with pytest.raises(
        RuntimeError,
        match="Simulated inference failure",
    ):
        stream.process_batch(create_images(36, start=65))

    assert stream.pending_samples == 64
    assert stream.next_window_index == 0

    observed = torch.cat(stream.pending_logits, dim=0)

    expected = create_images(64)

    assert torch.equal(observed[:, 0], expected[:, 0])


def test_stream_recovers_after_inference_failure():
    model = FailingModel()

    stream = StreamingInference(
        model=model,
        device="cpu",
        window_size=100,
    )

    stream.process_batch(create_images(64))

    model.fail = True

    with pytest.raises(RuntimeError, match="Simulated inference failure"):
        stream.process_batch(create_images(36, start=65))

    model.fail = False

    windows = stream.process_batch(
        create_images(36, start=65)
    )

    assert len(windows) == 1
    assert windows[0]["window_index"] == 0
    assert windows[0]["sample_count"] == 100

    assert stream.pending_samples == 0
    assert stream.next_window_index == 1


def test_recovery_preserves_sequential_window_indices():
    model = FailingModel()

    stream = StreamingInference(
        model=model,
        device="cpu",
        window_size=100,
    )

    first_windows = stream.process_batch(
        create_images(100)
    )

    stream.process_batch(
        create_images(64, start=101)
    )

    model.fail = True

    with pytest.raises(RuntimeError):
        stream.process_batch(
            create_images(36, start=165)
        )

    model.fail = False

    recovered_windows = stream.process_batch(
        create_images(36, start=165)
    )

    final_windows = stream.process_batch(
        create_images(100, start=201)
    )

    all_windows = (
        first_windows
        + recovered_windows
        + final_windows
    )

    assert [
        window["window_index"]
        for window in all_windows
    ] == [0, 1, 2]

    assert stream.next_window_index == 3


def test_recovery_has_no_duplicate_or_missing_samples():
    model = FailingModel()

    stream = StreamingInference(
        model=model,
        device="cpu",
        window_size=100,
    )

    first_windows = stream.process_batch(
        create_images(64)
    )

    assert first_windows == []

    model.fail = True

    with pytest.raises(RuntimeError):
        stream.process_batch(
            create_images(36, start=65)
        )

    model.fail = False

    recovered_windows = stream.process_batch(
        create_images(36, start=65)
    )

    assert len(recovered_windows) == 1

    observed = recovered_windows[0]["logits"][:, 0]

    expected = torch.arange(
        1,
        101,
        dtype=torch.float32,
    )

    assert torch.equal(observed, expected)
    assert observed.unique().numel() == 100

    assert stream.pending_samples == 0
    assert stream.next_window_index == 1

def test_flush_pending_emits_partial_window():
    stream = create_stream()

    stream.process_batch(create_images(65))

    window = stream.flush_pending()

    assert window is not None
    assert window["window_index"] == 0
    assert window["sample_count"] == 65
    assert window["logits"].shape == (65, 2)

    assert stream.pending_samples == 0
    assert stream.next_window_index == 1


def test_flush_pending_returns_none_when_empty():
    stream = create_stream()

    window = stream.flush_pending()

    assert window is None
    assert stream.pending_samples == 0
    assert stream.next_window_index == 0