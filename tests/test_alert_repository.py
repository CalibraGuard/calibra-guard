
import pytest

from storage.database import initialize_database
from storage.alert_repository import AlertRepository


@pytest.fixture
def repository(tmp_path):
    database_path = tmp_path / "test_calibraguard.db"
    initialize_database(database_path)
    return AlertRepository(database_path)


def make_result(window_index=0, alarm=False):
    return {
        "window_index": window_index,
        "sample_count": 100,
        "mean_confidence": 0.92,
        "normalized_entropy": 0.12,
        "tvd": 0.08,
        "confidence_deviation": 0.15,
        "entropy_deviation": 0.10,
        "tvd_deviation": 0.08,
        "combined_score": 0.33,
        "uniform_random_value": 0.45,
        "greater_count": 10,
        "equal_count": 0,
        "denominator": 26,
        "p_value": 0.42,
        "evidence_factor": 0.77,
        "martingale": 1.25,
        "threshold": 20.0,
        "alarm": alarm,
    }


def test_create_session(repository):
    session_id = repository.create_session()

    session = repository.get_session(session_id)

    assert session is not None
    assert session["session_id"] == session_id
    assert session["status"] == "running"
    assert session["completed_at"] is None


def test_create_multiple_independent_sessions(repository):
    first_session = repository.create_session()
    second_session = repository.create_session()

    assert first_session != second_session

    first_window = repository.save_monitoring_window(
        first_session,
        make_result(window_index=0),
    )

    second_window = repository.save_monitoring_window(
        second_session,
        make_result(window_index=0),
    )

    assert first_window != second_window
    assert len(repository.get_monitoring_windows(first_session)) == 1
    assert len(repository.get_monitoring_windows(second_session)) == 1


def test_save_monitoring_window(repository):
    session_id = repository.create_session()

    window_id = repository.save_monitoring_window(
        session_id,
        make_result(),
    )

    saved_window = repository.get_monitoring_window(window_id)

    assert saved_window is not None
    assert saved_window["session_id"] == session_id
    assert saved_window["window_index"] == 0
    assert saved_window["sample_count"] == 100
    assert saved_window["alarm"] == 0


def test_duplicate_window_index_in_same_session_is_rejected(repository):
    session_id = repository.create_session()

    repository.save_monitoring_window(
        session_id,
        make_result(window_index=0),
    )

    with pytest.raises(Exception):
        repository.save_monitoring_window(
            session_id,
            make_result(window_index=0),
        )


def test_save_monitoring_window_rejects_missing_fields(repository):
    session_id = repository.create_session()

    result = make_result()
    del result["combined_score"]

    with pytest.raises(ValueError, match="missing fields"):
        repository.save_monitoring_window(session_id, result)


def test_save_monitoring_window_rejects_unknown_session(repository):
    with pytest.raises(ValueError, match="does not exist"):
        repository.save_monitoring_window(
            "unknown-session",
            make_result(),
        )


def test_save_monitoring_window_rejects_completed_session(repository):
    session_id = repository.create_session()
    repository.finish_session(session_id)

    with pytest.raises(ValueError, match="not running"):
        repository.save_monitoring_window(
            session_id,
            make_result(),
        )


def test_finish_session(repository):
    session_id = repository.create_session()

    repository.finish_session(session_id)

    session = repository.get_session(session_id)

    assert session["status"] == "completed"
    assert session["completed_at"] is not None


def test_finish_session_as_failed(repository):
    session_id = repository.create_session()

    repository.finish_session(session_id, status="failed")

    session = repository.get_session(session_id)

    assert session["status"] == "failed"
    assert session["completed_at"] is not None


def test_finish_session_rejects_invalid_status(repository):
    session_id = repository.create_session()

    with pytest.raises(ValueError, match="status"):
        repository.finish_session(session_id, status="unknown")


def test_finish_session_rejects_non_running_session(repository):
    session_id = repository.create_session()
    repository.finish_session(session_id)

    with pytest.raises(ValueError, match="not running"):
        repository.finish_session(session_id)


def test_save_alert(repository):
    session_id = repository.create_session()
    result = make_result(window_index=0, alarm=True)

    window_id = repository.save_monitoring_window(
        session_id,
        result,
    )

    alert_id = repository.save_alert(window_id, result)

    alert = repository.get_alert(alert_id)

    assert alert is not None
    assert alert["monitoring_window_id"] == window_id
    assert alert["window_index"] == 0
    assert alert["martingale"] == 1.25


def test_save_alert_rejects_non_alarm(repository):
    session_id = repository.create_session()
    result = make_result(alarm=False)

    window_id = repository.save_monitoring_window(
        session_id,
        result,
    )

    with pytest.raises(ValueError, match="non-alarm"):
        repository.save_alert(window_id, result)


def test_alert_history_can_be_filtered_by_session(repository):
    first_session = repository.create_session()
    second_session = repository.create_session()

    first_result = make_result(window_index=0, alarm=True)
    second_result = make_result(window_index=0, alarm=True)

    first_window = repository.save_monitoring_window(
        first_session,
        first_result,
    )
    second_window = repository.save_monitoring_window(
        second_session,
        second_result,
    )

    repository.save_alert(first_window, first_result)
    repository.save_alert(second_window, second_result)

    assert len(repository.get_alerts(first_session)) == 1
    assert len(repository.get_alerts(second_session)) == 1
    assert len(repository.get_alerts()) == 2


def test_monitoring_window_history_can_be_filtered_by_session(repository):
    first_session = repository.create_session()
    second_session = repository.create_session()

    repository.save_monitoring_window(
        first_session,
        make_result(window_index=0),
    )
    repository.save_monitoring_window(
        first_session,
        make_result(window_index=1),
    )
    repository.save_monitoring_window(
        second_session,
        make_result(window_index=0),
    )

    assert len(repository.get_monitoring_windows(first_session)) == 2
    assert len(repository.get_monitoring_windows(second_session)) == 1
    assert len(repository.get_monitoring_windows()) == 3


def test_get_statistics(repository):
    session_id = repository.create_session()

    normal_result = make_result(window_index=0)
    alarm_result = make_result(window_index=1, alarm=True)

    repository.save_monitoring_window(session_id, normal_result)

    alarm_window_id = repository.save_monitoring_window(
        session_id,
        alarm_result,
    )
    repository.save_alert(alarm_window_id, alarm_result)

    statistics = repository.get_statistics(session_id)

    assert statistics == {
        "total_windows": 2,
        "alarm_windows": 1,
        "total_alerts": 1,
    }


def test_get_statistics_for_empty_database(repository):
    assert repository.get_statistics() == {
        "total_windows": 0,
        "alarm_windows": 0,
        "total_alerts": 0,
    }


def test_get_sessions(repository):
    first_session = repository.create_session()
    second_session = repository.create_session()

    sessions = repository.get_sessions()

    session_ids = {session["session_id"] for session in sessions}

    assert first_session in session_ids
    assert second_session in session_ids


def test_pagination_validation(repository):
    with pytest.raises(ValueError):
        repository.get_monitoring_windows(limit=0)

    with pytest.raises(ValueError):
        repository.get_alerts(offset=-1)

    with pytest.raises(ValueError):
        repository.get_sessions(limit=True)


def test_get_nonexistent_records(repository):
    assert repository.get_session("unknown") is None
    assert repository.get_monitoring_window(999) is None
    assert repository.get_alert(999) is None
