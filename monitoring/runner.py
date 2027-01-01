
from collections.abc import Iterable

from monitoring.sequential_monitor import SequentialMonitor
from storage.alert_repository import AlertRepository


class MonitoringRunner:
    """
    Orchestrates ingestion, sequential monitoring, and persistence.

    The runner does not perform model inference or calculate
    prediction signals. Those responsibilities remain in the
    ingestion pipeline.

    SequentialMonitor remains responsible for scoring,
    conformal p-values, martingale updates, and alarms.

    AlertRepository handles persistent storage of monitoring
    sessions, window results, and alert events.
    """

    def __init__(self, monitor=None, repository=None):
        self.monitor = (
            monitor if monitor is not None else SequentialMonitor()
        )

        if not isinstance(self.monitor, SequentialMonitor):
            raise TypeError(
                "monitor must be an instance of SequentialMonitor."
            )

        self.repository = (
            repository
            if repository is not None
            else AlertRepository()
        )

        if not isinstance(self.repository, AlertRepository):
            raise TypeError(
                "repository must be an instance of AlertRepository."
            )

        self.session_id = None

    def _get_repository(self):
        """
        Return the configured repository.

        Supports instances created without __init__(),
        particularly in existing unit tests.
        """

        if not hasattr(self, "repository"):
            self.repository = AlertRepository()

        return self.repository

    def process_window(self, window):
        """
        Forward one prediction window to the sequential monitor.

        Persistence is managed by run().
        """

        return self.monitor.process_window(window)

    def run(self, windows: Iterable):
        """
        Process prediction windows and persist monitoring results.

        A new persistent session is created for each run.

        If processing or persistence fails, the session is
        marked as failed and the original exception is propagated.

        Returns
        -------
        dict:
            Final monitoring summary, including session_id.
        """

        if isinstance(windows, (dict, str, bytes)):
            raise TypeError(
                "windows must be an iterable of prediction windows."
            )

        if not isinstance(windows, Iterable):
            raise TypeError(
                "windows must be an iterable of prediction windows."
            )

        repository = self._get_repository()

        self.session_id = repository.create_session()

        try:
            for window in windows:
                result = self.process_window(window)

                monitoring_window_id = (
                    repository.save_monitoring_window(
                        self.session_id,
                        result,
                    )
                )

                if result["alarm"]:
                    repository.save_alert(
                        monitoring_window_id,
                        result,
                    )

            repository.finish_session(
                self.session_id,
                status="completed",
            )

        except Exception:
            repository.finish_session(
                self.session_id,
                status="failed",
            )
            raise

        summary = self.get_summary()
        summary["session_id"] = self.session_id

        return summary

    def get_summary(self):
        """
        Return the current sequential monitoring summary.
        """

        return self.monitor.get_summary()
