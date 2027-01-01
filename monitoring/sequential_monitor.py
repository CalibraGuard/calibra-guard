
import hashlib
import json
import math
import random
from pathlib import Path

from evaluation.build_sequential_drift_reference import (
    calculate_directional_scores,
)
from evaluation.run_sequential_conformal_monitor import (
    randomized_conformal_p_value,
    update_power_martingale,
)
from proxies.signals import total_variation_distance


class SequentialMonitor:
    """
    Stateful label-free sequential calibration-drift monitor.

    Loads frozen Stage 2 scoring statistics and Stage 3 calibration
    scores. Processes one prediction window at a time.

    Ground-truth labels are neither required nor accepted.
    """

    def __init__(
        self,
        reference_path="experiments/sequential_drift_reference.json",
        calibration_path="experiments/conformal_calibration_reference.json",
        checkpoint_path="checkpoints/best_resnet18.pth",
        random_seed=42,
        epsilon=0.5,
        alpha=0.05,
    ):
        self.reference_path = Path(reference_path)
        self.calibration_path = Path(calibration_path)
        self.checkpoint_path = Path(checkpoint_path)

        if not 0.0 < epsilon < 1.0:
            raise ValueError("epsilon must be between 0 and 1.")

        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be between 0 and 1.")

        self.epsilon = epsilon
        self.alpha = alpha
        self.threshold = 1.0 / alpha

        self._validate_files()

        with open(self.reference_path, "r", encoding="utf-8") as file:
            reference = json.load(file)

        with open(self.calibration_path, "r", encoding="utf-8") as file:
            calibration = json.load(file)

        self._validate_metadata(reference, calibration)

        self.reference_statistics = reference["reference_statistics"]
        self.pooled_distribution = reference[
            "pooled_predicted_class_distribution"
        ]
        self.calibration_scores = calibration["calibration_scores"]

        self._validate_reference_values()

        self.random_generator = random.Random(random_seed)
        self.previous_monitoring_scores = []
        self.martingale = 1.0
        self.next_window_index = 0
        self.results = []

    @staticmethod
    def _calculate_sha256(path):
        digest = hashlib.sha256()

        with open(path, "rb") as file:
            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b"",
            ):
                digest.update(chunk)

        return digest.hexdigest()

    def _validate_files(self):
        for path in (
            self.reference_path,
            self.calibration_path,
            self.checkpoint_path,
        ):
            if not path.is_file():
                raise FileNotFoundError(
                    f"Required file not found: {path}"
                )

    def _validate_metadata(self, reference, calibration):
        if reference.get("experiment_id") != "LF-007":
            raise ValueError(
                "Unexpected scoring reference experiment."
            )

        if calibration.get("experiment_id") != "LF-007":
            raise ValueError(
                "Unexpected calibration experiment."
            )

        if reference.get("stage") != "score_fitting":
            raise ValueError(
                "Scoring reference must be from score_fitting."
            )

        if calibration.get("partition") != "conformal_calibration":
            raise ValueError(
                "Calibration artifact must use conformal_calibration."
            )

        for artifact_name, artifact in (
            ("scoring reference", reference),
            ("calibration reference", calibration),
        ):
            if artifact.get("dataset") != "CIFAR-10":
                raise ValueError(
                    f"Unexpected dataset in {artifact_name}."
                )

            if artifact.get("window_size") != 100:
                raise ValueError(
                    f"Unexpected window size in {artifact_name}."
                )

            if artifact.get("checkpoint_epoch") != 29:
                raise ValueError(
                    f"Unexpected checkpoint epoch in {artifact_name}."
                )

            if artifact.get("labels_used_for_monitoring") is not False:
                raise ValueError(
                    f"Label-free monitoring requirement failed in {artifact_name}."
                )

        if calibration.get("reference_statistics_reused") is not True:
            raise ValueError(
                "Calibration did not reuse reference statistics."
            )

        if calibration.get("reference_statistics_refitted") is not False:
            raise ValueError(
                "Calibration reference statistics were refitted."
            )

        if calibration.get("pooled_distribution_reused") is not True:
            raise ValueError(
                "Calibration did not reuse pooled distribution."
            )

        reference_hash = reference.get("checkpoint_sha256")
        calibration_hash = calibration.get("checkpoint_sha256")

        if not reference_hash or reference_hash != calibration_hash:
            raise ValueError(
                "Scoring and calibration checkpoint hashes do not match."
            )

        actual_hash = self._calculate_sha256(self.checkpoint_path)

        if actual_hash != reference_hash:
            raise ValueError(
                "Current checkpoint does not match frozen references."
            )

        # Resolve both paths to support equivalent relative paths
        # regardless of slash direction or operating system.
        recorded_reference_path = calibration.get("reference_file")

        if not isinstance(recorded_reference_path, str):
            raise ValueError(
                "Calibration reference points to a different scoring reference."
            )

        recorded_path = Path(
            recorded_reference_path.replace("\\", "/")
        ).resolve()

        expected_path = self.reference_path.resolve()

        if recorded_path != expected_path:
            raise ValueError(
                "Calibration reference points to a different scoring reference."
            )

    def _validate_reference_values(self):
        required_statistics = {
            "mean_confidence",
            "normalized_entropy",
            "tvd",
        }

        if not required_statistics.issubset(
            self.reference_statistics
        ):
            raise ValueError(
                "Reference statistics are incomplete."
            )

        for name in required_statistics:
            statistics = self.reference_statistics[name]

            for field in ("median", "robust_scale"):
                value = statistics.get(field)

                if (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(value)
                ):
                    raise ValueError(
                        f"Invalid {field} in reference statistic {name}."
                    )

            if statistics["robust_scale"] <= 0:
                raise ValueError(
                    f"Robust scale must be positive for {name}."
                )

        # Validate the frozen pooled predicted class distribution.
        if (
            not isinstance(self.pooled_distribution, list)
            or len(self.pooled_distribution) != 10
        ):
            raise ValueError(
                "Expected a 10-class pooled predicted distribution."
            )

        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value >= 0
            for value in self.pooled_distribution
        ):
            raise ValueError(
                "Pooled predicted distribution contains invalid probabilities."
            )

        if not math.isclose(
            sum(self.pooled_distribution),
            1.0,
            rel_tol=0.0,
            abs_tol=1e-6,
        ):
            raise ValueError(
                "Pooled predicted distribution must sum to 1."
            )

        if len(self.calibration_scores) != 25:
            raise ValueError(
                "Expected exactly 25 conformal calibration scores."
            )

        if not all(
            isinstance(score, (int, float))
            and not isinstance(score, bool)
            and math.isfinite(score)
            and score >= 0
            for score in self.calibration_scores
        ):
            raise ValueError(
                "Calibration scores are invalid."
            )

    def process_window(self, replay_window):
        """
        Process one replay window and update sequential monitor state.

        Required replay fields:
        - window_index
        - sample_count
        - prediction_signals

        Ground-truth labels are not accepted.
        """

        if not isinstance(replay_window, dict):
            raise TypeError(
                "replay_window must be a dictionary."
            )

        if "labels" in replay_window or "targets" in replay_window:
            raise ValueError(
                "Ground-truth labels must not enter the monitoring interface."
            )

        required_fields = {
            "window_index",
            "sample_count",
            "prediction_signals",
        }

        missing = required_fields.difference(replay_window)

        if missing:
            raise ValueError(
                f"Replay window is missing fields: {sorted(missing)}"
            )

        window_index = replay_window["window_index"]
        sample_count = replay_window["sample_count"]
        signals = replay_window["prediction_signals"]

        # Validate the window index.
        if (
            not isinstance(window_index, int)
            or isinstance(window_index, bool)
            or window_index < 0
        ):
            raise ValueError(
                "window_index must be a non-negative integer."
            )

        if window_index != self.next_window_index:
            raise ValueError(
                f"Expected window index {self.next_window_index}, "
                f"received {window_index}."
            )

        # Sequential monitoring requires complete windows.
        if (
            not isinstance(sample_count, int)
            or isinstance(sample_count, bool)
            or sample_count != 100
        ):
            raise ValueError(
                "Sequential monitoring requires complete 100-sample windows."
            )

        required_signals = {
            "mean_confidence",
            "normalized_entropy",
            "predicted_class_distribution",
        }

        if not isinstance(signals, dict):
            raise TypeError(
                "prediction_signals must be a dictionary."
            )

        missing_signals = required_signals.difference(signals)

        if missing_signals:
            raise ValueError(
                f"Prediction signals are missing: {sorted(missing_signals)}"
            )

        # Validate the numerical domains of confidence and entropy.
        for name in ("mean_confidence", "normalized_entropy"):
            value = signals[name]

            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or not 0.0 <= value <= 1.0
            ):
                raise ValueError(
                    f"Invalid prediction signal: {name}"
                )

        # Calculate TVD against the frozen reference distribution.
        tvd = total_variation_distance(
            self.pooled_distribution,
            signals["predicted_class_distribution"],
        )

        window_signals = {
            "mean_confidence": signals["mean_confidence"],
            "normalized_entropy": signals["normalized_entropy"],
            "tvd": tvd,
        }

        # Calculate directional prediction-behaviour score.
        scored = calculate_directional_scores(
            [window_signals],
            self.reference_statistics,
        )[0]

        # Reproduce the LF-007 53-bit midpoint randomization.
        uniform_bits = self.random_generator.getrandbits(53)
        uniform_value = (uniform_bits + 0.5) / (2 ** 53)

        # Calculate the randomized sequential conformal p-value.
        conformal = randomized_conformal_p_value(
            calibration_scores=self.calibration_scores,
            previous_monitoring_scores=self.previous_monitoring_scores,
            current_score=scored["combined_score"],
            uniform_value=uniform_value,
        )

        # Calculate the power martingale update.
        martingale_update = update_power_martingale(
            previous_martingale=self.martingale,
            p_value=conformal["p_value"],
            epsilon=self.epsilon,
        )

        # Construct the result before committing sequential state.
        new_martingale = martingale_update["martingale"]

        result = {
            "window_index": window_index,
            "sample_count": sample_count,
            "mean_confidence": window_signals["mean_confidence"],
            "normalized_entropy": window_signals["normalized_entropy"],
            "tvd": tvd,
            "confidence_deviation": scored["confidence_deviation"],
            "entropy_deviation": scored["entropy_deviation"],
            "tvd_deviation": scored["tvd_deviation"],
            "combined_score": scored["combined_score"],
            "uniform_random_value": uniform_value,
            "greater_count": conformal["greater_count"],
            "equal_count": conformal["equal_count"],
            "denominator": conformal["denominator"],
            "p_value": conformal["p_value"],
            "evidence_factor": martingale_update["evidence_factor"],
            "martingale": new_martingale,
            "threshold": self.threshold,
            "alarm": new_martingale >= self.threshold,
        }

        # Commit state only after successful result construction.
        self.martingale = new_martingale

        self.previous_monitoring_scores.append(
            scored["combined_score"]
        )

        self.results.append(result)
        self.next_window_index += 1

        return result

    def get_summary(self):
        """Return the current in-memory monitoring summary."""

        return {
            "processed_windows": len(self.results),
            "processed_samples": sum(
                item["sample_count"] for item in self.results
            ),
            "threshold": self.threshold,
            "first_alarm_window": next(
                (
                    item["window_index"]
                    for item in self.results
                    if item["alarm"]
                ),
                None,
            ),
            "final_martingale": self.martingale,
            "results": list(self.results),
        }
