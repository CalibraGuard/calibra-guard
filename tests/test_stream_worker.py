
import time

import pytest
import torch

from api.image_queue import BoundedImageQueue
from api.stream_worker import (
    StreamingWorker,
    StreamingWorkerError,
)


def create_image(value=0.0):
    return torch.full((3, 32, 32), value, dtype=torch.float32)


class FakeStreamingInference:
    def __init__(self, model, device, window_size):
        self.window_size = 2
        self.pending = 0
        self.next_window_index = 0
        self.received_batches = []

    def process_batch(self, images):
        self.received_batches.append(images.clone())
        self.pending += images.shape[0]

        windows = []

        while self.pending >= self.window_size:
            windows.append({
                "window_index": self.next_window_index,
                "sample_count": self.window_size,
            })

            self.next_window_index += 1
            self.pending -= self.window_size

        return windows

    def discard_pending(self):
        discarded = self.pending
        self.pending = 0
        return discarded


class FakeRunner:
    def __init__(self, monitor, repository):
        self.monitor = monitor
        self.repository = repository
        self.session_id = "test-session-001"
        self.run_calls = 0
        self.windows = []

    def run(self, windows):
        self.run_calls += 1
        self.windows = list(windows)

        return {
            "processed_windows": len(self.windows),
            "session_id": self.session_id,
        }


@pytest.fixture
def worker_components():
    components = {
        "streaming_instances": [],
        "runner_instances": [],
        "database_calls": [],
    }

    def model_loader(device):
        return object(), "cpu", ["class_a", "class_b"]

    def streaming_factory(model, device, window_size):
        instance = FakeStreamingInference(model, device, window_size)
        components["streaming_instances"].append(instance)
        return instance

    def runner_factory(monitor, repository):
        instance = FakeRunner(monitor, repository)
        components["runner_instances"].append(instance)
        return instance

    def database_initializer(database_path):
        components["database_calls"].append(database_path)

    worker = StreamingWorker(
        image_queue=BoundedImageQueue(maxsize=20),
        batch_size=2,
        batch_wait_seconds=0.02,
        database_path="test.db",
        model_loader=model_loader,
        streaming_factory=streaming_factory,
        monitor_factory=lambda: object(),
        repository_factory=lambda database_path: object(),
        runner_factory=runner_factory,
        database_initializer=database_initializer,
    )

    return worker, components


def test_worker_starts_and_creates_one_monitoring_session(worker_components):
    worker, components = worker_components

    worker.start(timeout=2)
    assert worker.session_id == "test-session-001"

    assert len(components["database_calls"]) == 1
    assert len(components["runner_instances"]) == 1
    assert components["runner_instances"][0].run_calls == 1

    worker.stop(timeout=2)

    assert worker.is_finished
    assert components["runner_instances"][0].run_calls == 1


def test_worker_processes_complete_monitoring_windows(worker_components):
    worker, components = worker_components

    worker.start(timeout=2)

    for index in range(4):
        worker.image_queue.put(create_image(float(index)))

    worker.stop(timeout=2)

    runner = components["runner_instances"][0]

    assert len(runner.windows) == 2
    assert runner.windows[0]["window_index"] == 0
    assert runner.windows[1]["window_index"] == 1
    assert all(window["sample_count"] == 2 for window in runner.windows)


def test_worker_discards_incomplete_final_window(worker_components):
    worker, components = worker_components

    worker.start(timeout=2)

    for index in range(3):
        worker.image_queue.put(create_image(float(index)))

    worker.stop(timeout=2)

    runner = components["runner_instances"][0]

    assert len(runner.windows) == 1
    assert worker.discarded_samples == 1


def test_worker_preserves_image_order(worker_components):
    worker, components = worker_components

    worker.start(timeout=2)

    for index in range(4):
        worker.image_queue.put(create_image(float(index)))

    worker.stop(timeout=2)

    streaming = components["streaming_instances"][0]

    received_values = []

    for batch in streaming.received_batches:
        received_values.extend(batch[:, 0, 0, 0].tolist())

    assert received_values == [0.0, 1.0, 2.0, 3.0]


def test_worker_rejects_second_start(worker_components):
    worker, _ = worker_components

    worker.start(timeout=2)

    with pytest.raises(RuntimeError, match="already been started"):
        worker.start(timeout=2)

    worker.stop(timeout=2)


def test_worker_propagates_initialization_failure():
    def failing_model_loader(device):
        raise RuntimeError("Model loading failed.")

    worker = StreamingWorker(
        image_queue=BoundedImageQueue(),
        model_loader=failing_model_loader,
        database_initializer=lambda path: None,
    )

    with pytest.raises(StreamingWorkerError, match="startup"):
        worker.start(timeout=2)

    assert isinstance(worker.error, RuntimeError)
    assert worker.is_finished


def test_worker_propagates_runtime_failure(worker_components):
    worker, components = worker_components

    worker.start(timeout=2)

    # Force the streaming component to fail on inference.
    streaming = components["streaming_instances"][0]

    def failing_process_batch(images):
        raise RuntimeError("Inference failed.")

    streaming.process_batch = failing_process_batch

    worker.image_queue.put(create_image())

    # Wait until the worker observes the inference error.
    deadline = time.monotonic() + 2

    while not worker.is_finished and time.monotonic() < deadline:
        time.sleep(0.01)

    assert worker.is_finished
    assert isinstance(worker.error, RuntimeError)

    with pytest.raises(StreamingWorkerError, match="execution"):
        worker.stop(timeout=2)


def test_worker_closes_queue_during_stop(worker_components):
    worker, _ = worker_components

    worker.start(timeout=2)
    worker.stop(timeout=2)

    assert worker.image_queue.closed
    assert not worker.is_alive
    assert worker.is_finished


def test_worker_rejects_stop_before_start(worker_components):
    worker, _ = worker_components

    with pytest.raises(RuntimeError, match="not been started"):
        worker.stop()
