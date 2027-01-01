from uuid import uuid4

from storage.database import (
    DEFAULT_DATABASE_PATH,
    get_database_connection,
)


class AlertRepository:
    """Persist and retrieve CalibraGuard monitoring sessions and results."""

    def __init__(self, database_path=DEFAULT_DATABASE_PATH):
        self.database_path = database_path

    def create_session(self):
        """Create a new monitoring session and return its ID."""

        session_id = str(uuid4())
        connection = get_database_connection(self.database_path)

        try:
            connection.execute(
                """
                INSERT INTO monitoring_sessions (session_id, status)
                VALUES (?, 'running')
                """,
                (session_id,),
            )
            connection.commit()
            return session_id

        except Exception:
            connection.rollback()
            raise

        finally:
            connection.close()

    def finish_session(self, session_id, status="completed"):
        """Mark a monitoring session as completed or failed."""

        if status not in {"completed", "failed"}:
            raise ValueError(
                "status must be 'completed' or 'failed'."
            )

        connection = get_database_connection(self.database_path)

        try:
            cursor = connection.execute(
                """
                UPDATE monitoring_sessions
                SET status = ?, completed_at = CURRENT_TIMESTAMP
                WHERE session_id = ? AND status = 'running'
                """,
                (status, session_id),
            )

            if cursor.rowcount == 0:
                raise ValueError(
                    "Session does not exist or is not running."
                )

            connection.commit()

        except Exception:
            connection.rollback()
            raise

        finally:
            connection.close()

    def get_session(self, session_id):
        """Retrieve one monitoring session."""

        connection = get_database_connection(self.database_path)

        try:
            row = connection.execute(
                """
                SELECT *
                FROM monitoring_sessions
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()

            return dict(row) if row else None

        finally:
            connection.close()

    def get_sessions(self, limit=100, offset=0):
        """Retrieve monitoring sessions, newest first."""

        self._validate_pagination(limit, offset)

        connection = get_database_connection(self.database_path)

        try:
            rows = connection.execute(
                """
                SELECT *
                FROM monitoring_sessions
                ORDER BY started_at DESC, rowid DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()

            return [dict(row) for row in rows]

        finally:
            connection.close()

    def save_monitoring_window(self, session_id, result):
        """Persist one monitoring-window result."""

        required_fields = {
            "window_index",
            "sample_count",
            "mean_confidence",
            "normalized_entropy",
            "tvd",
            "confidence_deviation",
            "entropy_deviation",
            "tvd_deviation",
            "combined_score",
            "uniform_random_value",
            "greater_count",
            "equal_count",
            "denominator",
            "p_value",
            "evidence_factor",
            "martingale",
            "threshold",
            "alarm",
        }

        missing = required_fields.difference(result)

        if missing:
            raise ValueError(
                f"Monitoring result is missing fields: {sorted(missing)}"
            )

        connection = get_database_connection(self.database_path)

        try:
            session = connection.execute(
                """
                SELECT status
                FROM monitoring_sessions
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()

            if session is None:
                raise ValueError("Monitoring session does not exist.")

            if session["status"] != "running":
                raise ValueError("Monitoring session is not running.")

            cursor = connection.execute(
                """
                INSERT INTO monitoring_windows (
                    session_id,
                    window_index,
                    sample_count,
                    mean_confidence,
                    normalized_entropy,
                    tvd,
                    confidence_deviation,
                    entropy_deviation,
                    tvd_deviation,
                    combined_score,
                    uniform_random_value,
                    greater_count,
                    equal_count,
                    denominator,
                    p_value,
                    evidence_factor,
                    martingale,
                    threshold,
                    alarm
                )
                VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    session_id,
                    result["window_index"],
                    result["sample_count"],
                    result["mean_confidence"],
                    result["normalized_entropy"],
                    result["tvd"],
                    result["confidence_deviation"],
                    result["entropy_deviation"],
                    result["tvd_deviation"],
                    result["combined_score"],
                    result["uniform_random_value"],
                    result["greater_count"],
                    result["equal_count"],
                    result["denominator"],
                    result["p_value"],
                    result["evidence_factor"],
                    result["martingale"],
                    result["threshold"],
                    int(result["alarm"]),
                ),
            )

            connection.commit()
            return cursor.lastrowid

        except Exception:
            connection.rollback()
            raise

        finally:
            connection.close()

    def save_alert(self, monitoring_window_id, result):
        """Persist an alert associated with an alarm window."""

        required_fields = {
            "window_index",
            "combined_score",
            "p_value",
            "martingale",
            "threshold",
            "alarm",
        }

        missing = required_fields.difference(result)

        if missing:
            raise ValueError(
                f"Alert result is missing fields: {sorted(missing)}"
            )

        if not result["alarm"]:
            raise ValueError(
                "Cannot create an alert for a non-alarm window."
            )

        connection = get_database_connection(self.database_path)

        try:
            cursor = connection.execute(
                """
                INSERT INTO alerts (
                    monitoring_window_id,
                    window_index,
                    combined_score,
                    p_value,
                    martingale,
                    threshold
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    monitoring_window_id,
                    result["window_index"],
                    result["combined_score"],
                    result["p_value"],
                    result["martingale"],
                    result["threshold"],
                ),
            )

            connection.commit()
            return cursor.lastrowid

        except Exception:
            connection.rollback()
            raise

        finally:
            connection.close()

    def get_monitoring_windows(
        self,
        session_id=None,
        limit=100,
        offset=0,
    ):
        """Retrieve monitoring-window history."""

        self._validate_pagination(limit, offset)

        connection = get_database_connection(self.database_path)

        try:
            if session_id is None:
                rows = connection.execute(
                    """
                    SELECT *
                    FROM monitoring_windows
                    ORDER BY id ASC
                    LIMIT ? OFFSET ?
                    """,
                    (limit, offset),
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT *
                    FROM monitoring_windows
                    WHERE session_id = ?
                    ORDER BY window_index ASC
                    LIMIT ? OFFSET ?
                    """,
                    (session_id, limit, offset),
                ).fetchall()

            return [dict(row) for row in rows]

        finally:
            connection.close()

    def get_alerts(self, session_id=None, limit=100, offset=0):
        """Retrieve alert history, optionally filtered by session."""

        self._validate_pagination(limit, offset)

        connection = get_database_connection(self.database_path)

        try:
            query = """
                SELECT
                    alerts.*,
                    monitoring_windows.session_id,
                    monitoring_windows.processed_at
                FROM alerts
                JOIN monitoring_windows
                    ON alerts.monitoring_window_id = monitoring_windows.id
            """

            parameters = []

            if session_id is not None:
                query += " WHERE monitoring_windows.session_id = ?"
                parameters.append(session_id)

            query += " ORDER BY alerts.id ASC LIMIT ? OFFSET ?"
            parameters.extend([limit, offset])

            rows = connection.execute(
                query,
                parameters,
            ).fetchall()

            return [dict(row) for row in rows]

        finally:
            connection.close()

    def get_monitoring_window(self, window_id):
        """Retrieve one monitoring-window record by database ID."""

        connection = get_database_connection(self.database_path)

        try:
            row = connection.execute(
                """
                SELECT *
                FROM monitoring_windows
                WHERE id = ?
                """,
                (window_id,),
            ).fetchone()

            return dict(row) if row else None

        finally:
            connection.close()

    def get_alert(self, alert_id):
        """Retrieve one alert record by database ID."""

        connection = get_database_connection(self.database_path)

        try:
            row = connection.execute(
                """
                SELECT *
                FROM alerts
                WHERE id = ?
                """,
                (alert_id,),
            ).fetchone()

            return dict(row) if row else None

        finally:
            connection.close()

    def get_statistics(self, session_id=None):
        """Retrieve monitoring and alert statistics."""

        connection = get_database_connection(self.database_path)

        try:
            if session_id is None:
                monitoring = connection.execute(
                    """
                    SELECT
                        COUNT(*) AS total_windows,
                        COALESCE(SUM(alarm), 0) AS alarm_windows
                    FROM monitoring_windows
                    """
                ).fetchone()

                alerts = connection.execute(
                    "SELECT COUNT(*) AS total_alerts FROM alerts"
                ).fetchone()

            else:
                monitoring = connection.execute(
                    """
                    SELECT
                        COUNT(*) AS total_windows,
                        COALESCE(SUM(alarm), 0) AS alarm_windows
                    FROM monitoring_windows
                    WHERE session_id = ?
                    """,
                    (session_id,),
                ).fetchone()

                alerts = connection.execute(
                    """
                    SELECT COUNT(*) AS total_alerts
                    FROM alerts
                    JOIN monitoring_windows
                        ON alerts.monitoring_window_id = monitoring_windows.id
                    WHERE monitoring_windows.session_id = ?
                    """,
                    (session_id,),
                ).fetchone()

            return {
                "total_windows": monitoring["total_windows"],
                "alarm_windows": monitoring["alarm_windows"],
                "total_alerts": alerts["total_alerts"],
            }

        finally:
            connection.close()

    @staticmethod
    def _validate_pagination(limit, offset):
        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or limit <= 0
        ):
            raise ValueError("limit must be a positive integer.")

        if (
            not isinstance(offset, int)
            or isinstance(offset, bool)
            or offset < 0
        ):
            raise ValueError("offset must be a non-negative integer.")