from pathlib import Path
import sqlite3
import json
from datetime import datetime

DB_PATH = Path(__file__).resolve().parent.parent / 'database' / 'multimodal.db'
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

def get_connection():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c

def init_db():
    c = get_connection()
    c.execute(
        'CREATE TABLE IF NOT EXISTS analyses ('
        'id INTEGER PRIMARY KEY AUTOINCREMENT, '
        'modality TEXT, '
        'filename TEXT, '
        'result_json TEXT, '
        'created_at TEXT)'
    )
    c.commit()
    c.close()

def save_analysis(modality, filename, result_json):
    c = get_connection()
    cur = c.execute(
        'INSERT INTO analyses(modality, filename, result_json, created_at) VALUES(?,?,?,?)',
        (modality, filename, result_json, datetime.utcnow().isoformat())
    )
    c.commit()
    i = cur.lastrowid
    c.close()
    return i

def recent_analyses(limit=15):
    c = get_connection()
    rows = c.execute(
        'SELECT * FROM analyses ORDER BY id DESC LIMIT ?',
        (limit,)
    ).fetchall()
    c.close()

    items = []
    for r in rows:
        d = dict(r)
        raw = d.get('result_json')
        if raw and isinstance(raw, str):
            try:
                d['result'] = json.loads(raw)
            except Exception:
                d['result'] = raw
        items.append(d)
    return items
