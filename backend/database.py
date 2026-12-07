from pathlib import Path
from datetime import datetime, timezone
import json
import os
import sqlite3
import tempfile

ROOT_DIR = Path(__file__).resolve().parent.parent
IS_SERVERLESS = bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV") or not os.access(ROOT_DIR, os.W_OK))
if IS_SERVERLESS:
    DB_PATH = Path(tempfile.gettempdir()) / "database" / "multimodal.db"
else:
    DB_PATH = ROOT_DIR / "database" / "multimodal.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    conn.execute(
        "CREATE TABLE IF NOT EXISTS analyses ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "modality TEXT, "
        "filename TEXT, "
        "result_json TEXT, "
        "created_at TEXT)"
    )
    conn.commit()
    conn.close()


def save_analysis(modality: str, filename: str | None, result_json: str) -> int:
    conn = get_connection()
    cur = conn.execute(
        "INSERT INTO analyses(modality, filename, result_json, created_at) VALUES(?,?,?,?)",
        (modality, filename, result_json, datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()
    row_id = cur.lastrowid
    conn.close()
    return row_id


def recent_analyses(limit: int = 20, modality: str | None = None) -> list[dict]:
    conn = get_connection()
    if modality and modality != "all":
        rows = conn.execute(
            "SELECT * FROM analyses WHERE modality = ? ORDER BY id DESC LIMIT ?",
            (modality, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM analyses ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    conn.close()

    items = []
    for r in rows:
        d = dict(r)
        raw = d.get("result_json")
        if raw and isinstance(raw, str):
            try:
                d["result"] = json.loads(raw)
            except Exception:
                d["result"] = raw
        items.append(d)
    return items


def delete_analysis(item_id: int) -> bool:
    conn = get_connection()
    cur = conn.execute("DELETE FROM analyses WHERE id = ?", (item_id,))
    conn.commit()
    deleted = cur.rowcount > 0
    conn.close()
    return deleted


def clear_analyses() -> int:
    conn = get_connection()
    cur = conn.execute("DELETE FROM analyses")
    conn.commit()
    count = cur.rowcount
    conn.close()
    return count
