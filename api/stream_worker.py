
import os
from threading import Event, Lock, Thread
from time import monotonic
from typing import Optional

import torch

from api.image_queue import BoundedImageQueue
from ingestion.dataset_replay import load_inference_model
from ingestion.streaming import StreamingInference
from monitoring.runner import MonitoringRunner
from monitoring.sequential_monitor import SequentialMonitor
from storage.alert_repository import AlertRepository
from storage.database import initialize_database


class StreamingWorkerError(RuntimeError):
    """Raised when the streaming worker fails."""


class StreamingWorker:
    """
    Dedicated worker for continuous, label-free image monitoring.

    The worker:
        1. Loads the trained model.
        2. Initializes the database and sequential monitor.
        3. Starts exactly one MonitoringRunner session.
        4. Consumes images from a bounded queue.
        5. Performs batched inference.
        6. Yields complete monitoring windows to the runner.
        7. Discards incomplete samples during shutdown.
    """

    def __init__(
        self,
        image_queue: BoundedImageQueue,
        batch_size: int = 32,
        batch_wait_seconds: float = 0.1,
        device: str = "auto",
        database_path: Optional[str] = None,
        model_loader=None,
        streaming_factory=None,
        monitor_factory=None,
        repository_factory=None,
        runner_factory=None,
        database_initializer=None,
    ):
        if not isinstance(image_queue, BoundedImageQueue):
            raise TypeError("image_queue must be a BoundedImageQueue.")

        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise ValueError("batch_size must be a positive integer.")

        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        if (
            isinstance(batch_wait_seconds, bool)
            or not isinstance(batch_wait_seconds, (int, float))
            or batch_wait_seconds < 0
        ):
            raise ValueError(
                "batch_wait_seconds must be a non-negative number."
            )

        self.image_queue = image_queue
        self.batch_size = batch_size
        self.batch_wait_seconds = float(batch_wait_seconds)
        self.device = device

        self.database_path = (
            database_path
            or os.environ.get(
                "CALIBRAGUARD_DATABASE_PATH",
                "data/calibraguard.db",
            )
        )

        # Injectable dependencies allow isolated worker testing.
        self._model_loader = model_loader or load_inference_model
        self._streaming_factory = streaming_factory or StreamingInference
        self._monitor_factory = monitor_factory or SequentialMonitor
        self._repository_factory = repository_factory or AlertRepository
        self._runner_factory = runner_factory or MonitoringRunner
        self._database_initializer = (
            database_initializer or initialize_database
        )

        self._ready_event = Event()
        self._finished_event = Event()
        self._state_lock = Lock()

        self._thread: Optional[Thread] = None
        self._started = False
        self._error: Optional[BaseException] = None
        self._summary = None
        self._streaming = None
        self._runner = None
        self._discarded_samples = 0

    @property
    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_finished(self) -> bool:
        return self._finished_event.is_set()

    @property
    def summary(self):
        return self._summary

    @property
    def session_id(self):
        """Return the persistent monitoring session ID, if available."""
        if self._runner is None:
            return None

        return self._runner.session_id

    @property
    def error(self):
        return self._error

    @property
    def discarded_samples(self) -> int:
        return self._discarded_samples

    def start(self, timeout: Optional[float] = 120.0) -> None:
        """
        Start the worker and wait until its monitoring session is active.

        Raises:
            RuntimeError: If the worker has already been started.
            TimeoutError: If startup does not complete in time.
            StreamingWorkerError: If initialization or session creation fails.
        """

        with self._state_lock:
            if self._started:
                raise RuntimeError("Streaming worker has already been started.")

            self._started = True

            self._thread = Thread(
                target=self._run,
                name="calibraguard-stream-worker",
                daemon=False,
            )

            self._thread.start()

        if not self._ready_event.wait(timeout=timeout):
            raise TimeoutError(
                "Streaming worker did not become ready before the timeout."
            )

        if self._error is not None:
            raise StreamingWorkerError(
                "Streaming worker failed during startup."
            ) from self._error

    def stop(self, timeout: Optional[float] = 30.0) -> None:
        """
        Close the queue and wait for the worker to drain and finish.

        Already accepted images are processed before shutdown.
        Incomplete final monitoring windows are discarded.
        """

        if not self._started:
            raise RuntimeError("Streaming worker has not been started.")

        self.image_queue.close()

        if self._thread is not None:
            self._thread.join(timeout=timeout)

            if self._thread.is_alive():
                raise TimeoutError(
                    "Streaming worker did not stop before the timeout."
                )

        if self._error is not None:
            raise StreamingWorkerError(
                "Streaming worker failed during execution."
            ) from self._error

    def _run(self) -> None:
        try:
            # The schema must exist before MonitoringRunner creates a session.
            self._database_initializer(self.database_path)

            model, resolved_device, _classes = self._model_loader(
                device=self.device
            )

            streaming = self._streaming_factory(
                model=model,
                device=resolved_device,
                window_size=100,
            )

            monitor = self._monitor_factory()

            repository = self._repository_factory(
                database_path=self.database_path
            )

            runner = self._runner_factory(
                monitor=monitor,
                repository=repository,
            )

            self._streaming = streaming
            self._runner = runner

            # This is the only MonitoringRunner.run() call in the worker.
            self._summary = runner.run(
                self._iter_monitoring_windows(streaming)
            )

        except BaseException as exc:
            self._error = exc
            self._ready_event.set()

        finally:
            if self._streaming is not None:
                try:
                    self._discarded_samples = (
                        self._streaming.discard_pending()
                    )
                except BaseException as exc:
                    if self._error is None:
                        self._error = exc

            self._finished_event.set()

    def _iter_monitoring_windows(self, streaming):
        """
        Consume queued images and yield complete monitoring windows.

        This generator is consumed by one MonitoringRunner.run() call.

        Incomplete-window cleanup is handled by _run() so that
        discarded sample accounting happens exactly once.
        """

        self._ready_event.set()

        while True:
            batch = []

            try:
                first_image = self.image_queue.get(timeout=0.1)
            except TimeoutError:
                continue

            if first_image is None:
                break

            batch.append(first_image)

            deadline = monotonic() + self.batch_wait_seconds

            while len(batch) < self.batch_size:
                remaining = deadline - monotonic()

                if remaining <= 0:
                    break

                try:
                    image = self.image_queue.get(timeout=remaining)
                except TimeoutError:
                    break

                if image is None:
                    break

                batch.append(image)

            image_batch = torch.stack(batch, dim=0)

            windows = streaming.process_batch(image_batch)

            for window in windows:
                yield window
