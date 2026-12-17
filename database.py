import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, date
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "attendance.db")


def get_db_path() -> str:
    return os.environ.get("ATTENDANCE_DB_PATH", DEFAULT_DB_PATH)


@contextmanager
def get_connection():
    conn = sqlite3.connect(get_db_path(), check_same_thread=False, timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create database tables and indexes if they do not exist."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                department TEXT NOT NULL,
                image_path TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS attendance_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                department TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 0.0,
                status TEXT NOT NULL DEFAULT 'Present',
                timestamp TEXT NOT NULL,
                date TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (user_id) ON DELETE CASCADE
            );
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance_logs (date);"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_attendance_user_ts ON attendance_logs (user_id, timestamp DESC);"
        )


def add_user(user_id: str, name: str, department: str, image_path: str) -> Dict[str, Any]:
    """Insert a new registered user into the database."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection() as conn:
        existing = conn.execute(
            "SELECT user_id FROM users WHERE user_id = ?", (user_id,)
        ).fetchone()
        if existing:
            raise ValueError(f"User ID '{user_id}' is already registered.")

        conn.execute(
            """
            INSERT INTO users (user_id, name, department, image_path, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (user_id, name, department, image_path, now_str),
        )
        row = conn.execute(
            "SELECT id, user_id, name, department, image_path, created_at FROM users WHERE user_id = ?",
            (user_id,),
        ).fetchone()
    return dict(row)


def get_all_users() -> List[Dict[str, Any]]:
    """Return all registered users ordered by newest first."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, user_id, name, department, image_path, created_at
            FROM users
            ORDER BY id DESC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def get_user_by_id(user_id: str) -> Optional[Dict[str, Any]]:
    """Return a single user record by user_id, or None."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT id, user_id, name, department, image_path, created_at FROM users WHERE user_id = ?",
            (user_id,),
        ).fetchone()
    return dict(row) if row else None


def delete_user(user_id: str) -> Optional[Dict[str, Any]]:
    """Delete a user (and cascade their attendance logs). Returns deleted record or None."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT id, user_id, name, department, image_path, created_at FROM users WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        if not row:
            return None
        conn.execute("DELETE FROM users WHERE user_id = ?", (user_id,))
    return dict(row)


def log_attendance(
    user_id: str,
    name: str,
    department: str,
    confidence: float,
    status: str = "Present",
    cooldown_seconds: int = 600,
) -> Tuple[bool, Optional[Dict[str, Any]], int]:
    """
    Log an attendance event if the user is outside the cooldown window.

    Returns (logged, record_dict_or_none, remaining_cooldown_seconds).
    """
    now = datetime.now()
    now_str = now.strftime("%Y-%m-%d %H:%M:%S")
    today_str = now.strftime("%Y-%m-%d")

    with get_connection() as conn:
        last_row = conn.execute(
            """
            SELECT timestamp FROM attendance_logs
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (user_id,),
        ).fetchone()

        if last_row and cooldown_seconds > 0:
            last_dt = datetime.strptime(last_row["timestamp"], "%Y-%m-%d %H:%M:%S")
            elapsed = (now - last_dt).total_seconds()
            if elapsed < cooldown_seconds:
                remaining = int(max(1, cooldown_seconds - elapsed))
                return False, None, remaining

        cursor = conn.execute(
            """
            INSERT INTO attendance_logs (user_id, name, department, confidence, status, timestamp, date)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (user_id, name, department, round(float(confidence), 2), status, now_str, today_str),
        )
        new_id = cursor.lastrowid
        record = conn.execute(
            """
            SELECT id, user_id, name, department, confidence, status, timestamp, date
            FROM attendance_logs
            WHERE id = ?
            """,
            (new_id,),
        ).fetchone()

    return True, dict(record), 0


def get_attendance_logs(
    date_filter: Optional[str] = None,
    search_query: Optional[str] = None,
    limit: int = 500,
) -> List[Dict[str, Any]]:
    """Fetch filtered attendance logs ordered from most recent to oldest."""
    clauses = []
    params: List[Any] = []

    if date_filter and date_filter.strip():
        clauses.append("date = ?")
        params.append(date_filter.strip())

    if search_query and search_query.strip():
        like = f"%{search_query.strip()}%"
        clauses.append("(name LIKE ? OR user_id LIKE ? OR department LIKE ?)")
        params.extend([like, like, like])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT id, user_id, name, department, confidence, status, timestamp, date
        FROM attendance_logs
        {where_sql}
        ORDER BY id DESC
        LIMIT ?
    """
    params.append(limit)

    with get_connection() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def get_dashboard_stats() -> Dict[str, Any]:
    """Compute summary KPI statistics for the dashboard."""
    today_str = date.today().strftime("%Y-%m-%d")
    with get_connection() as conn:
        total_users_row = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
        present_today_row = conn.execute(
            "SELECT COUNT(DISTINCT user_id) AS cnt FROM attendance_logs WHERE date = ?",
            (today_str,),
        ).fetchone()
        total_logs_today_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM attendance_logs WHERE date = ?",
            (today_str,),
        ).fetchone()
        last_rec_row = conn.execute(
            """
            SELECT user_id, name, department, confidence, status, timestamp
            FROM attendance_logs
            ORDER BY id DESC
            LIMIT 1
            """
        ).fetchone()

    return {
        "total_users": int(total_users_row["cnt"]) if total_users_row else 0,
        "present_today": int(present_today_row["cnt"]) if present_today_row else 0,
        "logs_today": int(total_logs_today_row["cnt"]) if total_logs_today_row else 0,
        "today_date": today_str,
        "last_recognized": dict(last_rec_row) if last_rec_row else None,
    }
