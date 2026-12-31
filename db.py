import sqlite3
from contextlib import closing
from datetime import datetime

DB_PATH = "studymate.db"      # SQLite keeps everything in this one file


def _connect():
    return sqlite3.connect(DB_PATH)


def init_db():
    """Create the two tables if they do not exist yet."""
    with closing(_connect()) as con, con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS attempts (
                id       INTEGER PRIMARY KEY AUTOINCREMENT,
                file     TEXT,
                taken_at TEXT,
                score    INTEGER,
                total    INTEGER
            )""")
        con.execute("""
            CREATE TABLE IF NOT EXISTS answers (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                attempt_id INTEGER,
                topic      TEXT,
                question   TEXT,
                correct    INTEGER
            )""")


def save_attempt(file, results):
    """results = list of {"topic", "question", "correct": True/False}.
    Saves one quiz attempt and every answer in it. Returns the score."""
    score = sum(1 for r in results if r["correct"])
    with closing(_connect()) as con, con:
        cur = con.execute(
            "INSERT INTO attempts (file, taken_at, score, total) VALUES (?, ?, ?, ?)",
            (file, datetime.now().strftime("%Y-%m-%d %H:%M"), score, len(results)),
        )
        attempt_id = cur.lastrowid
        con.executemany(
            "INSERT INTO answers (attempt_id, topic, question, correct) VALUES (?, ?, ?, ?)",
            [(attempt_id, r["topic"], r["question"], int(r["correct"])) for r in results],
        )
    return score


def get_attempts():
    """All quiz attempts, oldest first: (id, file, taken_at, score, total)."""
    with closing(_connect()) as con:
        return con.execute(
            "SELECT id, file, taken_at, score, total FROM attempts ORDER BY id"
        ).fetchall()


def get_topic_stats():
    """For each topic: (topic, correct answers, total answers)."""
    with closing(_connect()) as con:
        return con.execute(
            "SELECT topic, SUM(correct), COUNT(*) FROM answers GROUP BY topic"
        ).fetchall()
