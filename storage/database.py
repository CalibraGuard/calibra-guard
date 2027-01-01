import sqlite3
from pathlib import Path


DEFAULT_DATABASE_PATH = "data/calibraguard.db"


def get_database_connection(database_path=DEFAULT_DATABASE_PATH):
    """Create and return a SQLite database connection."""

    database_path = Path(database_path)
    database_path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(
        database_path,
        timeout=30.0,
    )

    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")

    return connection


def initialize_database(database_path=DEFAULT_DATABASE_PATH):
    """
    Initialize the CalibraGuard database.

    Creates:
    - monitoring_sessions
    - monitoring_windows
    - alerts

    Existing records are preserved. An empty legacy schema is
    replaced with the session-aware schema.
    """

    connection = get_database_connection(database_path)

    try:
        existing_tables = {
            row["name"]
            for row in connection.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
                """
            ).fetchall()
        }

        if "monitoring_windows" in existing_tables:
            columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(monitoring_windows)"
                ).fetchall()
            }

            if "session_id" not in columns:
                window_count = connection.execute(
                    "SELECT COUNT(*) FROM monitoring_windows"
                ).fetchone()[0]

                alert_count = 0

                if "alerts" in existing_tables:
                    alert_count = connection.execute(
                        "SELECT COUNT(*) FROM alerts"
                    ).fetchone()[0]

                if window_count > 0 or alert_count > 0:
                    raise RuntimeError(
                        "The legacy database contains records. "
                        "A manual migration is required; existing "
                        "records have not been modified."
                    )

                connection.execute("DROP TABLE IF EXISTS alerts")
                connection.execute(
                    "DROP TABLE IF EXISTS monitoring_windows"
                )

        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS monitoring_sessions (
                session_id TEXT PRIMARY KEY,

                status TEXT NOT NULL
                    CHECK (status IN ('running', 'completed', 'failed')),

                started_at TEXT NOT NULL
                    DEFAULT CURRENT_TIMESTAMP,

                completed_at TEXT
            );

            CREATE TABLE IF NOT EXISTS monitoring_windows (
                id INTEGER PRIMARY KEY AUTOINCREMENT,

                session_id TEXT NOT NULL,
                window_index INTEGER NOT NULL,
                sample_count INTEGER NOT NULL,

                mean_confidence REAL NOT NULL,
                normalized_entropy REAL NOT NULL,
                tvd REAL NOT NULL,

                confidence_deviation REAL NOT NULL,
                entropy_deviation REAL NOT NULL,
                tvd_deviation REAL NOT NULL,

                combined_score REAL NOT NULL,

                uniform_random_value REAL NOT NULL,

                greater_count INTEGER NOT NULL,
                equal_count INTEGER NOT NULL,
                denominator INTEGER NOT NULL,

                p_value REAL NOT NULL,
                evidence_factor REAL NOT NULL,

                martingale REAL NOT NULL,
                threshold REAL NOT NULL,

                alarm INTEGER NOT NULL
                    CHECK (alarm IN (0, 1)),

                processed_at TEXT NOT NULL
                    DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (session_id)
                    REFERENCES monitoring_sessions(session_id),

                UNIQUE (session_id, window_index)
            );

            CREATE INDEX IF NOT EXISTS
                idx_monitoring_windows_session
            ON monitoring_windows(session_id, window_index);

            CREATE INDEX IF NOT EXISTS
                idx_monitoring_windows_processed_at
            ON monitoring_windows(processed_at);

            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,

                monitoring_window_id INTEGER NOT NULL UNIQUE,

                window_index INTEGER NOT NULL,

                combined_score REAL NOT NULL,
                p_value REAL NOT NULL,

                martingale REAL NOT NULL,
                threshold REAL NOT NULL,

                created_at TEXT NOT NULL
                    DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (monitoring_window_id)
                    REFERENCES monitoring_windows(id)
                    ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS
                idx_alerts_created_at
            ON alerts(created_at);
            """
        )

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()