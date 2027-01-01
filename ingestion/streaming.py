import torch

from proxies.signals import extract_prediction_signals


class StreamingInference:
    """
    Stateful inference pipeline for continuous, label-free monitoring.

    Incoming image batches are processed independently. Model logits
    are buffered until a complete monitoring window is available.

    Incomplete windows remain buffered between process_batch() calls.
    Only complete windows are emitted.
    """

    def __init__(
        self,
        model,
        device,
        window_size=100,
    ):
        if not isinstance(window_size, int) or isinstance(window_size, bool):
            raise TypeError("window_size must be a positive integer.")

        if window_size <= 0:
            raise ValueError("window_size must be positive.")

        if not isinstance(model, torch.nn.Module):
            raise TypeError("model must be a PyTorch module.")

        self.device = torch.device(device)
        self.window_size = window_size
        self.model = model

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")

        self.model.to(self.device)
        self.model.eval()

        self.pending_logits = []
        self.pending_samples = 0
        self.next_window_index = 0

    def process_batch(self, images):
        """
        Process one incoming image batch.

        Parameters
        ----------
        images : torch.Tensor
            Input image batch. Ground-truth labels must not be supplied.

        Returns
        -------
        list[dict]
            Zero or more complete label-free monitoring windows.
        """

        if not isinstance(images, torch.Tensor):
            raise TypeError("images must be a PyTorch tensor.")

        if images.ndim < 2:
            raise ValueError(
                "images must contain a batch dimension and feature dimensions."
            )

        if images.shape[0] == 0:
            raise ValueError("images batch cannot be empty.")

        if not torch.is_floating_point(images):
            raise TypeError("images must contain floating-point values.")

        if not torch.isfinite(images).all():
            raise ValueError("images must contain only finite values.")

        self.model.eval()

        with torch.inference_mode():

            batch_logits = self.model(
                images.to(
                    self.device,
                    non_blocking=self.device.type == "cuda",
                )
            )

        if not isinstance(batch_logits, torch.Tensor):
            raise TypeError("model must return a PyTorch tensor.")

        if batch_logits.ndim != 2:
            raise ValueError("model logits must have shape (N, K).")

        if batch_logits.shape[0] != images.shape[0]:
            raise ValueError(
                "Model output sample count must match input batch size."
            )

        if not torch.isfinite(batch_logits).all():
            raise ValueError("Model produced non-finite logits.")

        if batch_logits.shape[1] < 2:
            raise ValueError("Model must produce at least two class logits.")

        # Move predictions to CPU before buffering to avoid
        # retaining unnecessary GPU memory between incoming batches.
        batch_logits = batch_logits.detach().cpu()

        emitted_windows = []
        offset = 0

        while offset < batch_logits.shape[0]:

            remaining = self.window_size - self.pending_samples

            take = min(
                remaining,
                batch_logits.shape[0] - offset,
            )

            self.pending_logits.append(
                batch_logits[offset:offset + take]
            )

            self.pending_samples += take
            offset += take

            if self.pending_samples == self.window_size:

                complete_logits = torch.cat(
                    self.pending_logits,
                    dim=0,
                )

                prediction_signals = extract_prediction_signals(
                    complete_logits
                )

                emitted_windows.append({
                    "window_index": self.next_window_index,
                    "sample_count": self.window_size,
                    "logits": complete_logits,
                    "prediction_signals": prediction_signals,
                })

                self.next_window_index += 1
                self.pending_logits = []
                self.pending_samples = 0

        return emitted_windows

    def flush_pending(self):
        """
        Emit the remaining buffered samples as a final partial window.

        Returns
        -------
        dict or None:
            Final partial monitoring window, or None if no samples
            are currently buffered.

        This method is intended for finite dataset replay.
        Partial windows must not be passed to SequentialMonitor.
        """

        if self.pending_samples == 0:
            return None

        complete_logits = torch.cat(
            self.pending_logits,
            dim=0,
        )

        prediction_signals = extract_prediction_signals(
            complete_logits
        )

        window = {
            "window_index": self.next_window_index,
            "sample_count": self.pending_samples,
            "logits": complete_logits,
            "prediction_signals": prediction_signals,
        }

        self.next_window_index += 1
        self.pending_logits = []
        self.pending_samples = 0

        return window

    def discard_pending(self):
        """
        Explicitly discard an incomplete monitoring window.

        Returns
        -------
        int:
            Number of discarded samples.

        This method does not emit an incomplete monitoring window.
        """

        discarded_samples = self.pending_samples

        self.pending_logits = []
        self.pending_samples = 0

        return discarded_samples

    def get_state(self):
        """Return the current streaming inference state."""

        return {
            "window_size": self.window_size,
            "next_window_index": self.next_window_index,
            "pending_samples": self.pending_samples,
            "pending_capacity": (
                self.window_size - self.pending_samples
            ),
        }
