
from io import BytesIO

import pytest
import torch
from fastapi.testclient import TestClient

import api.main as api_main
from api.image_validation import ImageValidationError


API_TOKEN = "test-calibraguard-token-123456789"


class FakeWorker:
    """Controlled worker for API tests. Never loads a real model."""

    def __init__(self, image_queue):
        self.image_queue = image_queue
        self.session_id = "test-session-001"
        self.is_alive = False
        self.is_finished = False
        self.error = None
        self.discarded_samples = 0
        self.start_error = None
        self.stop_error = None
        self.stop_calls = 0

    def start(self):
        if self.start_error is not None:
            raise self.start_error

        self.is_alive = True

    def stop(self):
        self.stop_calls += 1

        if self.stop_error is not None:
            raise self.stop_error

        self.image_queue.close()
        self.is_alive = False
        self.is_finished = True


@pytest.fixture
def api_client(monkeypatch):
    """Create an isolated API client with a fake streaming worker."""

    workers = []

    def worker_factory(image_queue):
        worker = FakeWorker(image_queue)
        workers.append(worker)
        return worker

    monkeypatch.setenv(
        "CALIBRAGUARD_API_TOKEN",
        API_TOKEN,
    )

    monkeypatch.setattr(
        api_main,
        "StreamingWorker",
        worker_factory,
    )

    monkeypatch.setattr(
        api_main,
        "load_dataset_config",
        lambda path: {
            "normalization": {
                "mean": [0.4914, 0.4822, 0.4465],
                "std": [0.2470, 0.2435, 0.2616],
            }
        },
    )

    monkeypatch.setattr(
        api_main,
        "get_test_transforms",
        lambda mean, std: object(),
    )

    monkeypatch.setattr(
        api_main,
        "preprocess_image",
        lambda image_bytes, transform: torch.zeros(
            (3, 32, 32),
            dtype=torch.float32,
        ),
    )

    manager = api_main.StreamSessionManager()
    app = api_main.create_app(session_manager=manager)

    with TestClient(app) as client:
        yield client, manager, workers


@pytest.fixture
def auth_headers():
    return {
        "Authorization": f"Bearer {API_TOKEN}"
    }


def test_health_endpoint_does_not_require_authentication(api_client):
    client, _, _ = api_client

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "service": "CalibraGuard API",
    }


def test_stream_endpoint_rejects_missing_authentication(api_client):
    client, _, _ = api_client

    response = client.get("/stream/status")

    assert response.status_code == 401


def test_stream_endpoint_rejects_invalid_token(api_client):
    client, _, _ = api_client

    response = client.get(
        "/stream/status",
        headers={"Authorization": "Bearer invalid-token"},
    )

    assert response.status_code == 401


def test_start_stream_creates_session(api_client, auth_headers):
    client, _, workers = api_client

    response = client.post(
        "/stream/start",
        headers=auth_headers,
    )

    assert response.status_code == 200
    assert response.json()["session_id"] == "test-session-001"
    assert response.json()["status"] == "running"
    assert len(workers) == 1


def test_start_stream_rejects_duplicate_active_session(
    api_client,
    auth_headers,
):
    client, _, _ = api_client

    first_response = client.post(
        "/stream/start",
        headers=auth_headers,
    )

    second_response = client.post(
        "/stream/start",
        headers=auth_headers,
    )

    assert first_response.status_code == 200
    assert second_response.status_code == 409


def test_start_stream_reports_worker_initialization_failure(
    api_client,
    auth_headers,
    monkeypatch,
):
    client, manager, workers = api_client

    def failing_worker_factory(image_queue):
        worker = FakeWorker(image_queue)
        worker.start_error = RuntimeError("Initialization failed.")
        workers.append(worker)
        return worker

    monkeypatch.setattr(
        api_main,
        "StreamingWorker",
        failing_worker_factory,
    )

    response = client.post(
        "/stream/start",
        headers=auth_headers,
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Unable to start the monitoring session."
    )

    assert len(workers) == 1
    assert workers[0].stop_calls == 1
    assert workers[0].image_queue.closed
    assert manager._state == "failed"
    assert manager._session_id is None


def test_image_submission_requires_active_session(
    api_client,
    auth_headers,
):
    client, _, _ = api_client

    response = client.post(
        "/stream/images",
        headers=auth_headers,
        files={
            "file": ("image.png", b"image-data", "image/png")
        },
    )

    assert response.status_code == 409


def test_valid_image_submission_is_accepted(
    api_client,
    auth_headers,
):
    client, _, _ = api_client

    client.post(
        "/stream/start",
        headers=auth_headers,
    )

    response = client.post(
        "/stream/images",
        headers=auth_headers,
        files={
            "file": ("image.png", b"image-data", "image/png")
        },
    )

    assert response.status_code == 200
    assert response.json()["session_id"] == "test-session-001"
    assert response.json()["status"] == "accepted"
    assert response.json()["queue_size"] == 1


def test_invalid_image_returns_400(
    api_client,
    auth_headers,
    monkeypatch,
):
    client, _, _ = api_client

    client.post(
        "/stream/start",
        headers=auth_headers,
    )

    def reject_image(image_bytes, transform):
        raise ImageValidationError("Invalid test image.")

    monkeypatch.setattr(
        api_main,
        "preprocess_image",
        reject_image,
    )

    response = client.post(
        "/stream/images",
        headers=auth_headers,
        files={
            "file": ("invalid.png", b"invalid-data", "image/png")
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid test image."


def test_upload_exceeding_size_limit_returns_413(
    api_client,
    auth_headers,
):
    client, _, _ = api_client

    oversized_image = b"x" * (api_main.MAX_UPLOAD_BYTES + 1)

    response = client.post(
        "/stream/images",
        headers=auth_headers,
        files={
            "file": (
                "large.png",
                oversized_image,
                "image/png",
            )
        },
    )

    assert response.status_code == 413


def test_full_queue_returns_429(
    api_client,
    auth_headers,
    monkeypatch,
):
    client, manager, _ = api_client

    monkeypatch.setattr(
        api_main,
        "QUEUE_CAPACITY",
        1,
    )

    client.post(
        "/stream/start",
        headers=auth_headers,
    )

    first_response = client.post(
        "/stream/images",
        headers=auth_headers,
        files={
            "file": ("first.png", b"first", "image/png")
        },
    )

    second_response = client.post(
        "/stream/images",
        headers=auth_headers,
        files={
            "file": ("second.png", b"second", "image/png")
        },
    )

    assert first_response.status_code == 200
    assert second_response.status_code == 429
    assert manager._queue.qsize == 1


def test_status_reports_running_session(
    api_client,
    auth_headers,
):
    client, _, _ = api_client

    client.post(
        "/stream/start",
        headers=auth_headers,
    )

    response = client.get(
        "/stream/status",
        headers=auth_headers,
    )

    assert response.status_code == 200
    assert response.json()["session_id"] == "test-session-001"
    assert response.json()["status"] == "running"
    assert response.json()["worker_alive"] is True


def test_stop_stream_completes_session(
    api_client,
    auth_headers,
):
    client, _, workers = api_client

    client.post(
        "/stream/start",
        headers=auth_headers,
    )

    response = client.post(
        "/stream/stop",
        headers=auth_headers,
    )

    assert response.status_code == 200
    assert response.json()["session_id"] == "test-session-001"
    assert response.json()["status"] == "completed"
    assert workers[0].image_queue.closed
    assert workers[0].is_finished is True


def test_stop_without_active_session_returns_409(
    api_client,
    auth_headers,
):
    client, _, _ = api_client

    response = client.post(
        "/stream/stop",
        headers=auth_headers,
    )

    assert response.status_code == 409


def test_status_reports_failed_worker(
    api_client,
    auth_headers,
):
    client, _, workers = api_client

    client.post(
        "/stream/start",
        headers=auth_headers,
    )

    workers[0].error = RuntimeError("Inference failed.")
    workers[0].is_finished = True
    workers[0].is_alive = False

    response = client.get(
        "/stream/status",
        headers=auth_headers,
    )

    assert response.status_code == 200
    assert response.json()["status"] == "failed"


def test_upload_rejects_closed_queue(
    api_client,
    auth_headers,
):
    client, manager, _ = api_client

    client.post(
        "/stream/start",
        headers=auth_headers,
    )

    manager._queue.close()

    response = client.post(
        "/stream/images",
        headers=auth_headers,
        files={
            "file": ("image.png", b"image-data", "image/png")
        },
    )

    assert response.status_code == 503


def test_stop_reports_worker_shutdown_failure(
    api_client,
    auth_headers,
):
    client, _, workers = api_client

    client.post(
        "/stream/start",
        headers=auth_headers,
    )

    workers[0].stop_error = RuntimeError("Shutdown failed.")

    response = client.post(
        "/stream/stop",
        headers=auth_headers,
    )

    assert response.status_code == 503

def test_start_stream_cleans_up_worker_without_session_id(
    api_client,
    auth_headers,
    monkeypatch,
):
    client, manager, workers = api_client

    def worker_factory(image_queue):
        worker = FakeWorker(image_queue)
        worker.session_id = None
        workers.append(worker)
        return worker

    monkeypatch.setattr(
        api_main,
        "StreamingWorker",
        worker_factory,
    )

    response = client.post(
        "/stream/start",
        headers=auth_headers,
    )

    assert response.status_code == 503
    assert workers[0].stop_calls == 1
    assert workers[0].image_queue.closed
    assert workers[0].is_finished
    assert manager._state == "failed"
    assert manager._session_id is None


def test_start_stream_tracks_worker_when_cleanup_fails(
    api_client,
    auth_headers,
    monkeypatch,
):
    client, manager, workers = api_client

    def worker_factory(image_queue):
        worker = FakeWorker(image_queue)
        worker.session_id = None
        worker.stop_error = RuntimeError("Cleanup failed.")
        workers.append(worker)
        return worker

    monkeypatch.setattr(
        api_main,
        "StreamingWorker",
        worker_factory,
    )

    response = client.post(
        "/stream/start",
        headers=auth_headers,
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Unable to start the monitoring session."
    )

    assert workers[0].stop_calls == 1
    assert manager._worker is workers[0]
    assert manager._state == "failed"
    assert manager._session_id is None

    # A new session must not start while the previous worker is alive.
    second_response = client.post(
        "/stream/start",
        headers=auth_headers,
    )

    assert second_response.status_code == 409
    assert len(workers) == 1


def test_start_stream_does_not_register_failed_worker(
    api_client,
    auth_headers,
    monkeypatch,
):
    client, manager, workers = api_client

    def worker_factory(image_queue):
        worker = FakeWorker(image_queue)
        worker.start_error = RuntimeError("Model loading failed.")
        workers.append(worker)
        return worker

    monkeypatch.setattr(
        api_main,
        "StreamingWorker",
        worker_factory,
    )

    response = client.post(
        "/stream/start",
        headers=auth_headers,
    )

    assert response.status_code == 503
    assert manager._state == "failed"
    assert manager._session_id is None
    assert manager._worker is workers[0]
    assert workers[0].image_queue.closed