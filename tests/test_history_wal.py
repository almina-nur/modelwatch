import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

from src.storage import get_monitoring_history, init_db, save_monitoring_run


def test_history_wal_and_parallel_writes(tmp_path):
    db_path = str(tmp_path / "history.db")
    init_db(db_path)

    def write(index):
        return save_monitoring_run({"report_tag": str(index)}, {}, {}, db_path)

    with ThreadPoolExecutor(max_workers=4) as pool:
        identifiers = list(pool.map(write, range(12)))
    assert len(set(identifiers)) == 12
    assert len(get_monitoring_history(db_path=db_path)) == 12
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
