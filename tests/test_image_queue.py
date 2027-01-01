
import threading
import time

import pytest
import torch

from api.image_queue import (
    BoundedImageQueue,
    ImageQueueClosedError,
    ImageQueueFullError,
)


def create_image(value=0.0):
    return torch.full((3, 32, 32), value, dtype=torch.float32)


def test_queue_accepts_valid_image():
    image_queue = BoundedImageQueue(maxsize=2)

    image_queue.put(create_image(0.5))

    assert image_queue.qsize == 1


def test_queue_preserves_fifo_order():
    image_queue = BoundedImageQueue(maxsize=3)

    image_queue.put(create_image(1.0))
    image_queue.put(create_image(2.0))
    image_queue.put(create_image(3.0))

    assert torch.all(image_queue.get() == 1.0)
    assert torch.all(image_queue.get() == 2.0)
    assert torch.all(image_queue.get() == 3.0)


def test_queue_enforces_capacity():
    image_queue = BoundedImageQueue(maxsize=2)

    image_queue.put(create_image(1.0))
    image_queue.put(create_image(2.0))

    with pytest.raises(ImageQueueFullError):
        image_queue.put(create_image(3.0))

    assert image_queue.qsize == 2


def test_queue_accepts_image_after_capacity_is_freed():
    image_queue = BoundedImageQueue(maxsize=1)

    image_queue.put(create_image(1.0))
    image_queue.get()
    image_queue.put(create_image(2.0))

    assert image_queue.qsize == 1


def test_queue_rejects_non_tensor():
    image_queue = BoundedImageQueue()

    with pytest.raises(ValueError, match="PyTorch tensor"):
        image_queue.put([1, 2, 3])


def test_queue_rejects_wrong_shape():
    image_queue = BoundedImageQueue()

    with pytest.raises(ValueError, match="Invalid image shape"):
        image_queue.put(torch.zeros((3, 64, 64)))


def test_queue_rejects_integer_tensor():
    image_queue = BoundedImageQueue()

    with pytest.raises(ValueError, match="floating-point"):
        image_queue.put(torch.zeros((3, 32, 32), dtype=torch.int64))


def test_queue_rejects_non_finite_tensor():
    image_queue = BoundedImageQueue()

    image = create_image()
    image[0, 0, 0] = float("nan")

    with pytest.raises(ValueError, match="non-finite"):
        image_queue.put(image)


def test_queue_stores_independent_tensor_copy():
    image_queue = BoundedImageQueue()

    image = create_image(1.0)
    image_queue.put(image)

    image.fill_(9.0)

    queued_image = image_queue.get()

    assert torch.all(queued_image == 1.0)


def test_empty_queue_times_out():
    image_queue = BoundedImageQueue()

    with pytest.raises(TimeoutError):
        image_queue.get(timeout=0)


def test_queue_rejects_negative_timeout():
    image_queue = BoundedImageQueue()

    with pytest.raises(ValueError, match="timeout"):
        image_queue.get(timeout=-1)


@pytest.mark.parametrize("maxsize", [0, -1, True, 1.5, "10"])
def test_queue_rejects_invalid_capacity(maxsize):
    with pytest.raises(ValueError, match="maxsize"):
        BoundedImageQueue(maxsize=maxsize)


def test_closed_queue_rejects_new_images():
    image_queue = BoundedImageQueue()
    image_queue.close()

    with pytest.raises(ImageQueueClosedError):
        image_queue.put(create_image())


def test_close_preserves_pending_images_for_draining():
    image_queue = BoundedImageQueue(maxsize=2)

    image_queue.put(create_image(1.0))
    image_queue.put(create_image(2.0))
    image_queue.close()

    assert torch.all(image_queue.get() == 1.0)
    assert torch.all(image_queue.get() == 2.0)
    assert image_queue.get() is None


def test_close_is_idempotent():
    image_queue = BoundedImageQueue()

    image_queue.close()
    image_queue.close()

    assert image_queue.closed is True
    assert image_queue.get() is None


def test_close_wakes_blocked_consumer():
    image_queue = BoundedImageQueue()
    result = []

    def consumer():
        result.append(image_queue.get(timeout=5))

    worker = threading.Thread(target=consumer)
    worker.start()

    time.sleep(0.05)
    image_queue.close()

    worker.join(timeout=2)

    assert not worker.is_alive()
    assert result == [None]


def test_concurrent_producers_never_exceed_capacity():
    image_queue = BoundedImageQueue(maxsize=10)
    barrier = threading.Barrier(21)
    accepted = []
    rejected = []
    lock = threading.Lock()

    def producer(producer_id):
        barrier.wait()

        try:
            image_queue.put(create_image(float(producer_id)))
            with lock:
                accepted.append(producer_id)
        except ImageQueueFullError:
            with lock:
                rejected.append(producer_id)

    threads = [
        threading.Thread(target=producer, args=(producer_id,))
        for producer_id in range(20)
    ]

    for thread in threads:
        thread.start()

    barrier.wait()

    for thread in threads:
        thread.join(timeout=3)

    assert all(not thread.is_alive() for thread in threads)
    assert len(accepted) == 10
    assert len(rejected) == 10
    assert image_queue.qsize == 10
    assert image_queue.qsize <= image_queue.maxsize


def test_concurrent_consumer_receives_queued_image():
    image_queue = BoundedImageQueue()
    result = []

    def consumer():
        result.append(image_queue.get(timeout=2))

    worker = threading.Thread(target=consumer)
    worker.start()

    image_queue.put(create_image(7.0))

    worker.join(timeout=2)

    assert not worker.is_alive()
    assert len(result) == 1
    assert torch.all(result[0] == 7.0)
