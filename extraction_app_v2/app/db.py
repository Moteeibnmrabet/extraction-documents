"""Persistance SQLite (modèle ER : DOCUMENTS, FIELDS, TEXTS, EVENTS). Aucun contenu sensible dans EVENTS."""
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  id TEXT PRIMARY KEY, filename TEXT, mime TEXT, size INTEGER, pages INTEGER, status TEXT,
  doc_type TEXT, type_confidence REAL, created_at TEXT, expires_at TEXT, stored_path TEXT);
CREATE TABLE IF NOT EXISTS fields (
  id INTEGER PRIMARY KEY AUTOINCREMENT, document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  name TEXT, value TEXT, confidence REAL, bbox TEXT, validation_status TEXT, corrected_value TEXT, corrected_at TEXT);
CREATE TABLE IF NOT EXISTS texts (
  document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  page INTEGER, raw_text TEXT, mean_ocr_conf REAL, PRIMARY KEY (document_id, page));
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  step TEXT, duration_ms INTEGER, error TEXT);
"""


def _now():
    return datetime.now(timezone.utc)


@contextmanager
def connect():
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(config.DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db():
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    with connect() as c:
        c.executescript(SCHEMA)


def create_document(filename, mime, size, pages, stored_path, doc_id=None):
    doc_id = doc_id or str(uuid.uuid4())
    now = _now()
    with connect() as c:
        c.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                  (doc_id, filename, mime, size, pages, "uploaded", None, None, now.isoformat(),
                   (now + timedelta(hours=config.RETENTION_HOURS)).isoformat(), str(stored_path)))
    return doc_id


def get_document(doc_id):
    with connect() as c:
        r = c.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
        return dict(r) if r else None


def update_document(doc_id, **kw):
    if not kw:
        return
    cols = ", ".join(f"{k}=?" for k in kw)
    with connect() as c:
        c.execute(f"UPDATE documents SET {cols} WHERE id=?", (*kw.values(), doc_id))


def replace_fields(doc_id, fields):
    with connect() as c:
        c.execute("DELETE FROM fields WHERE document_id=?", (doc_id,))
        c.executemany(
            "INSERT INTO fields (document_id,name,value,confidence,bbox,validation_status) VALUES (?,?,?,?,?,?)",
            [(doc_id, f.name, f.value, f.confidence, json.dumps(f.bbox) if f.bbox else None, f.validation)
             for f in fields])


def get_fields(doc_id):
    with connect() as c:
        rows = c.execute("SELECT * FROM fields WHERE document_id=? ORDER BY id", (doc_id,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["bbox"] = json.loads(d["bbox"]) if d["bbox"] else None
        out.append(d)
    return out


def set_correction(doc_id, name, value):
    with connect() as c:
        cur = c.execute("UPDATE fields SET corrected_value=?, corrected_at=? WHERE document_id=? AND name=?",
                        (value, _now().isoformat(), doc_id, name))
        return cur.rowcount > 0


def set_field_status(doc_id, name, status):
    with connect() as c:
        c.execute("UPDATE fields SET validation_status=? WHERE document_id=? AND name=?", (status, doc_id, name))


def replace_texts(doc_id, pages):
    with connect() as c:
        c.execute("DELETE FROM texts WHERE document_id=?", (doc_id,))
        c.executemany("INSERT INTO texts VALUES (?,?,?,?)",
                      [(doc_id, p.page, p.text, p.mean_conf) for p in pages])


def get_texts(doc_id):
    with connect() as c:
        return [dict(r) for r in c.execute("SELECT * FROM texts WHERE document_id=? ORDER BY page", (doc_id,))]


def log_event(doc_id, step, duration_ms, error=None):
    with connect() as c:
        c.execute("INSERT INTO events (document_id,step,duration_ms,error) VALUES (?,?,?,?)",
                  (doc_id, step, int(duration_ms), error))


def get_events(doc_id):
    with connect() as c:
        return [dict(r) for r in c.execute("SELECT * FROM events WHERE document_id=? ORDER BY id", (doc_id,))]


def delete_document(doc_id):
    doc = get_document(doc_id)
    if not doc:
        return False
    Path(doc["stored_path"]).unlink(missing_ok=True)
    with connect() as c:
        c.execute("DELETE FROM documents WHERE id=?", (doc_id,))
    return True


def purge_expired():
    with connect() as c:
        ids = [r["id"] for r in c.execute("SELECT id FROM documents WHERE expires_at < ?", (_now().isoformat(),))]
    for i in ids:
        delete_document(i)
    return len(ids)
