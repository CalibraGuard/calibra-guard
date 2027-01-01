
import pytest

from monitoring.runner import MonitoringRunner


class MockMonitor:
    """Lightweight monitor for testing runner orchestration."""

    def __init__(self, alarm_indices=None):
        self.received_windows = []
        self.alarm_indices = set(alarm_indices or [])

    def process_window(self, window):
        self.received_windows.append(window)

        return {
            "window_index": window["window_index"],
            "sample_count": window["sample_count"],
            "mean_confidence": 0.95,
            "normalized_entropy": 0.05,
            "tvd": 0.02,
            "confidence_deviation": 0.01,
            "entropy_deviation": 0.02,
            "tvd_deviation": 0.03,
            "combined_score": 0.06,
            "uniform_random_value": 0.45,
            "greater_count": 10,
            "equal_count": 0,
            "denominator": 26,
            "p_value": 0.42,
            "evidence_factor": 0.77,
            "martingale": 1.25,
            "threshold": 20.0,
            "alarm": window["window_index"] in self.alarm_indices,
        }

    def get_summary(self):
        return {
            "processed_windows": len(self.received_windows),
            "processed_samples": sum(
                window["sample_count"]
                for window in self.received_windows
            ),
        }


class MockRepository:
    """In-memory repository for testing runner persistence orchestration."""

    def __init__(self):
        self.sessions = {}
        self.monitoring_windows = []
        self.alerts = []
        self.next_window_id = 1
        self.next_alert_id = 1

    def create_session(self):
        session_id = f"test-session-{len(self.sessions) + 1}"
        self.sessions[session_id] = {
            "status": "running",
        }
        return session_id

    def finish_session(self, session_id, status="completed"):
        if session_id not in self.sessions:
            raise ValueError("Session does not exist.")

        self.sessions[session_id]["status"] = status

    def save_monitoring_window(self, session_id, result):
        if session_id not in self.sessions:
            raise ValueError("Session does not exist.")

        window_id = self.next_window_id
        self.next_window_id += 1

        self.monitoring_windows.append({
            "id": window_id,
            "session_id": session_id,
            "result": result.copy(),
        })

        return window_id

    def save_alert(self, monitoring_window_id, result):
        alert_id = self.next_alert_id
        self.next_alert_id += 1

        self.alerts.append({
            "id": alert_id,
            "monitoring_window_id": monitoring_window_id,
            "result": result.copy(),
        })

        return alert_id


def create_window(index):
    return {
        "window_index": index,
        "sample_count": 100,
        "prediction_signals": {
            "mean_confidence": 0.95,
            "normalized_entropy": 0.05,
            "predicted_class_distribution": [0.1] * 10,
        },
    }


def create_runner(monitor):
    """Create a runner with an in-memory repository."""

    runner = MonitoringRunner.__new__(MonitoringRunner)
    runner.monitor = monitor
    runner.repository = MockRepository()
    runner.session_id = None

    return runner


def test_runner_accepts_mock_monitor():
    monitor = MockMonitor()

    runner = MonitoringRunner.__new__(MonitoringRunner)
    runner.monitor = monitor

    assert runner.monitor is monitor


def test_runner_processes_single_window():
    monitor = MockMonitor()
    runner = create_runner(monitor)

    window = create_window(0)
    result = runner.process_window(window)

    assert result["window_index"] == 0
    assert len(monitor.received_windows) == 1


def test_runner_processes_multiple_windows():
    monitor = MockMonitor()
    runner = create_runner(monitor)

    windows = [
        create_window(0),
        create_window(1),
        create_window(2),
    ]

    summary = runner.run(windows)

    assert summary["processed_windows"] == 3
    assert summary["processed_samples"] == 300
    assert summary["session_id"] == runner.session_id


def test_runner_preserves_window_order():
    monitor = MockMonitor()
    runner = create_runner(monitor)

    windows = [
        create_window(0),
        create_window(1),
        create_window(2),
    ]

    runner.run(windows)

    received_indices = [
        window["window_index"]
        for window in monitor.received_windows
    ]

    assert received_indices == [0, 1, 2]


def test_runner_supports_generator():
    monitor = MockMonitor()
    runner = create_runner(monitor)

    def window_generator():
        for index in range(5):
            yield create_window(index)

    summary = runner.run(window_generator())

    assert summary["processed_windows"] == 5
    assert summary["processed_samples"] == 500


def test_runner_returns_empty_summary_for_empty_source():
    monitor = MockMonitor()
    runner = create_runner(monitor)

    summary = runner.run([])

    assert summary["processed_windows"] == 0
    assert summary["processed_samples"] == 0
    assert summary["session_id"] is not None
    assert runner.repository.sessions[runner.session_id]["status"] == "completed"


def test_runner_rejects_non_iterable_source():
    monitor = MockMonitor()
    runner = create_runner(monitor)

    with pytest.raises(TypeError, match="iterable"):
        runner.run(123)


def test_runner_rejects_dictionary_as_source():
    monitor = MockMonitor()
    runner = create_runner(monitor)

    with pytest.raises(TypeError, match="iterable"):
        runner.run(create_window(0))


def test_runner_rejects_invalid_monitor():
    with pytest.raises(TypeError, match="SequentialMonitor"):
        MonitoringRunner(monitor=MockMonitor())


def test_runner_propagates_monitor_errors():
    class FailingMonitor:
        def process_window(self, window):
            raise ValueError("Monitoring failed.")

        def get_summary(self):
            return {}

    runner = create_runner(FailingMonitor())

    with pytest.raises(ValueError, match="Monitoring failed"):
        runner.run([create_window(0)])

    assert runner.repository.sessions[runner.session_id]["status"] == "failed"


def test_runner_creates_monitoring_session():
    monitor = MockMonitor()
    runner = create_runner(monitor)

    summary = runner.run([create_window(0)])

    assert summary["session_id"] is not None
    assert summary["session_id"] in runner.repository.sessions


def test_runner_completes_session_after_successful_run():
    monitor = MockMonitor()
    runner = create_runner(monitor)

    runner.run([create_window(0)])

    assert (
        runner.repository.sessions[runner.session_id]["status"]
        == "completed"
    )


def test_runner_persists_every_monitoring_window():
    monitor = MockMonitor()
    runner = create_runner(monitor)

    runner.run([
        create_window(0),
        create_window(1),
        create_window(2),
    ])

    saved_windows = runner.repository.monitoring_windows

    assert len(saved_windows) == 3

    assert [
        item["result"]["window_index"]
        for item in saved_windows
    ] == [0, 1, 2]


def test_runner_persists_alert_only_when_alarm_is_triggered():
    monitor = MockMonitor(alarm_indices={1})
    runner = create_runner(monitor)

    runner.run([
        create_window(0),
        create_window(1),
        create_window(2),
    ])

    assert len(runner.repository.alerts) == 1
    assert (
        runner.repository.alerts[0]["result"]["window_index"]
        == 1
    )


def test_runner_does_not_create_alert_for_normal_windows():
    monitor = MockMonitor()
    runner = create_runner(monitor)

    runner.run([
        create_window(0),
        create_window(1),
    ])

    assert runner.repository.alerts == []


def test_runner_marks_session_failed_when_monitor_fails():
    class FailingMonitor:
        def process_window(self, window):
            raise RuntimeError("Inference pipeline failed.")

        def get_summary(self):
            return {}

    runner = create_runner(FailingMonitor())

    with pytest.raises(RuntimeError, match="Inference pipeline failed"):
        runner.run([create_window(0)])

    assert (
        runner.repository.sessions[runner.session_id]["status"]
        == "failed"
    )


def test_runner_marks_session_failed_when_persistence_fails():
    class FailingRepository(MockRepository):
        def save_monitoring_window(self, session_id, result):
            raise RuntimeError("Database write failed.")

    monitor = MockMonitor()
    runner = create_runner(monitor)
    runner.repository = FailingRepository()

    with pytest.raises(RuntimeError, match="Database write failed"):
        runner.run([create_window(0)])

    assert (
        runner.repository.sessions[runner.session_id]["status"]
        == "failed"
    )


def test_runner_creates_new_session_for_each_run():
    monitor = MockMonitor()
    runner = create_runner(monitor)

    first_summary = runner.run([create_window(0)])
    second_summary = runner.run([create_window(0)])

    assert first_summary["session_id"] != second_summary["session_id"]
    assert len(runner.repository.sessions) == 2


def test_runner_persists_windows_under_correct_session():
    monitor = MockMonitor()
    runner = create_runner(monitor)

    first_summary = runner.run([create_window(0)])
    second_summary = runner.run([create_window(0)])

    saved_session_ids = [
        item["session_id"]
        for item in runner.repository.monitoring_windows
    ]

    assert saved_session_ids == [
        first_summary["session_id"],
        second_summary["session_id"],
    ]


def test_runner_preserves_alarm_result_in_persistence():
    monitor = MockMonitor(alarm_indices={0})
    runner = create_runner(monitor)

    runner.run([create_window(0)])

    saved_result = runner.repository.monitoring_windows[0]["result"]

    assert saved_result["alarm"] is True
    assert saved_result["martingale"] == 1.25
    assert saved_result["threshold"] == 20.0
