import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from unittest.mock import Mock

import pytest

from src.storage import _enable_wal, get_monitoring_history, save_monitoring_run


def test_history_wal_and_parallel_writes(tmp_path):
    db_path = str(tmp_path / "history.db")

    def write(index):
        return save_monitoring_run({"report_tag": str(index)}, {}, {}, db_path)

    with ThreadPoolExecutor(max_workers=4) as pool:
        identifiers = list(pool.map(write, range(12)))
    assert len(set(identifiers)) == 12
    assert len(get_monitoring_history(db_path=db_path)) == 12
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1


def test_wal_retries_only_busy_database(monkeypatch):
    delay = Mock()
    monkeypatch.setattr("src.storage.time.sleep", delay)
    conn = Mock(spec=sqlite3.Connection)
    busy = sqlite3.OperationalError("database is locked")
    busy.sqlite_errorcode = getattr(sqlite3, "SQLITE_BUSY", 5)
    conn.execute.side_effect = [busy, Mock()]
    _enable_wal(conn)
    assert conn.execute.call_count == 2
    delay.assert_called_once()

    invalid = sqlite3.OperationalError("permission denied")
    invalid.sqlite_errorcode = getattr(sqlite3, "SQLITE_READONLY", 8)
    conn.execute.side_effect = invalid
    with pytest.raises(sqlite3.OperationalError, match="permission denied"):
        _enable_wal(conn)


def test_wal_does_not_retry_indefinitely(monkeypatch):
    monkeypatch.setattr("src.storage.time.sleep", Mock())
    conn = Mock(spec=sqlite3.Connection)
    busy = sqlite3.OperationalError("database is locked")
    busy.sqlite_errorcode = getattr(sqlite3, "SQLITE_BUSY", 5)
    conn.execute.side_effect = busy
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        _enable_wal(conn)
    assert conn.execute.call_count == 6


def test_wal_handles_pre_311_sqlite_errors(monkeypatch):
    monkeypatch.setattr("src.storage.time.sleep", Mock())
    conn = Mock(spec=sqlite3.Connection)
    conn.execute.side_effect = [sqlite3.OperationalError("database is locked"), Mock()]
    _enable_wal(conn)
    assert conn.execute.call_count == 2
