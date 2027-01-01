
import asyncio
from contextlib import asynccontextmanager

from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    UploadFile,
    status,
)
from starlette.concurrency import run_in_threadpool

from api.auth import require_api_token
from api.image_queue import (
    BoundedImageQueue,
    ImageQueueClosedError,
    ImageQueueFullError,
)
from api.image_validation import (
    ImageValidationError,
    preprocess_image,
)
from data.dataset import load_dataset_config
from data.transforms import get_test_transforms
from api.stream_worker import StreamingWorker


MAX_UPLOAD_BYTES = 1024 * 1024
QUEUE_CAPACITY = 256


class StreamSessionManager:
    """
    Manage one active streaming monitoring session.

    Each new session receives a fresh queue and worker.
    The session ID is the persistent MonitoringRunner session ID.
    """

    def __init__(self):
        self._lock = asyncio.Lock()
        self._queue = None
        self._worker = None
        self._session_id = None
        self._state = "idle"
        self._error = None
        self._transform = None

    def _get_transform(self):
        if self._transform is None:
            config = load_dataset_config("configs/dataset.yaml")

            self._transform = get_test_transforms(
                config["normalization"]["mean"],
                config["normalization"]["std"],
            )

        return self._transform

    async def _cleanup_failed_start(self, image_queue, worker):
        """
        Attempt to clean up resources created by an unsuccessful startup.

        Keep references to the failed worker and queue so that a worker
        which has not yet terminated remains tracked by the manager.
        Cleanup failures must not replace the original startup error.
        """

        if worker is not None:
            try:
                await run_in_threadpool(worker.stop)
            except Exception:
                pass

        if image_queue is not None:
            try:
                image_queue.close()
            except Exception:
                pass

        self._queue = image_queue
        self._worker = worker
        self._session_id = None
        self._state = "failed"

    async def start(self):
        async with self._lock:
            if self._state == "running":
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="A monitoring session is already running.",
                )

            if self._worker is not None and self._worker.is_alive:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="The previous monitoring worker is still running.",
                )

            image_queue = None
            worker = None

            try:
                self._get_transform()

                image_queue = BoundedImageQueue(
                    maxsize=QUEUE_CAPACITY
                )

                worker = StreamingWorker(
                    image_queue=image_queue,
                )

                await run_in_threadpool(worker.start)

                session_id = worker.session_id

                if session_id is None:
                    raise RuntimeError(
                        "Monitoring worker started without a persistent "
                        "session ID."
                    )

            except HTTPException:
                await self._cleanup_failed_start(
                    image_queue,
                    worker,
                )
                raise

            except Exception:
                await self._cleanup_failed_start(
                    image_queue,
                    worker,
                )

                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Unable to start the monitoring session.",
                ) from None

            self._queue = image_queue
            self._worker = worker
            self._session_id = session_id
            self._state = "running"
            self._error = None

            return {
                "session_id": self._session_id,
                "status": self._state,
                "message": "Monitoring session started.",
            }

    async def submit_image(self, image_bytes):
        async with self._lock:
            if self._state != "running" or self._worker is None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="No active monitoring session.",
                )

            if self._worker.error is not None or self._worker.is_finished:
                self._state = "failed"

                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="The monitoring worker is no longer available.",
                )

            try:
                transform = self._get_transform()

                tensor = await run_in_threadpool(
                    preprocess_image,
                    image_bytes,
                    transform,
                )

                self._queue.put(tensor)

            except ImageValidationError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=str(exc),
                ) from exc

            except ImageQueueFullError:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Image queue is full. Retry later.",
                ) from None

            except ImageQueueClosedError:
                self._state = "failed"

                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="The image queue is closed.",
                ) from None

            return {
                "session_id": self._session_id,
                "status": "accepted",
                "queue_size": self._queue.qsize,
            }

    async def get_status(self):
        async with self._lock:
            if (
                self._state == "running"
                and self._worker is not None
                and self._worker.is_finished
            ):
                self._state = (
                    "failed"
                    if self._worker.error is not None
                    else "completed"
                )

            return {
                "session_id": self._session_id,
                "status": self._state,
                "queue_size": (
                    self._queue.qsize
                    if self._queue is not None
                    else 0
                ),
                "worker_alive": (
                    self._worker.is_alive
                    if self._worker is not None
                    else False
                ),
                "discarded_samples": (
                    self._worker.discarded_samples
                    if self._worker is not None
                    else 0
                ),
            }

    async def stop(self):
        async with self._lock:
            if self._state != "running" or self._worker is None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="No active monitoring session to stop.",
                )

            worker = self._worker

            try:
                await run_in_threadpool(worker.stop)

            except Exception:
                self._state = "failed"

                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="The monitoring worker failed during shutdown.",
                ) from None

            self._state = "completed"

            return {
                "session_id": self._session_id,
                "status": self._state,
                "discarded_samples": worker.discarded_samples,
                "message": "Monitoring session stopped.",
            }


def create_app(session_manager=None):
    manager = (
        session_manager
        if session_manager is not None
        else StreamSessionManager()
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.session_manager = manager
        yield

    app = FastAPI(
        title="CalibraGuard API",
        description="Label-free calibration drift monitoring API.",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.state.session_manager = manager

    @app.get("/health")
    async def health():
        return {
            "status": "healthy",
            "service": "CalibraGuard API",
        }

    @app.post(
        "/stream/start",
        dependencies=[Depends(require_api_token)],
    )
    async def start_stream():
        return await manager.start()

    @app.post(
        "/stream/images",
        dependencies=[Depends(require_api_token)],
    )
    async def submit_image(
        file: UploadFile = File(...),
    ):
        try:
            image_bytes = await file.read(MAX_UPLOAD_BYTES + 1)

            if len(image_bytes) > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail="Uploaded image exceeds the 1 MB limit.",
                )

            return await manager.submit_image(image_bytes)

        finally:
            await file.close()

    @app.get(
        "/stream/status",
        dependencies=[Depends(require_api_token)],
    )
    async def stream_status():
        return await manager.get_status()

    @app.post(
        "/stream/stop",
        dependencies=[Depends(require_api_token)],
    )
    async def stop_stream():
        return await manager.stop()

    return app


app = create_app()
