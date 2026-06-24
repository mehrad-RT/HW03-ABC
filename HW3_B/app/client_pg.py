"""app.client_pg — Postgres read-only client (audit + source of truth)."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, List, Optional

try:
    import psycopg
    from psycopg.rows import dict_row
except ImportError:  # local unit tests may run without runtime DB deps installed
    psycopg = None
    dict_row = None

from . import config


def ping() -> bool:
    try:
        with _connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
        return True
    except Exception:
        return False


@contextmanager
def _connect() -> Iterator[object]:
    if psycopg is None or dict_row is None:
        raise RuntimeError("psycopg is not installed")
    conn = psycopg.connect(config.DATABASE_URL, connect_timeout=5, row_factory=dict_row)
    try:
        yield conn
    finally:
        conn.close()


def fetch_corpus_hits(ids: List[str]) -> List[dict]:
    if not ids:
        return []

    sql = """
        SELECT id::text AS id, text, primary_label, labels, lang, source
        FROM core.encoder_corpus
        WHERE id = ANY(%s::uuid[])
    """
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (ids,))
            rows = cur.fetchall()

    by_id = {str(row["id"]): dict(row) for row in rows}
    return [by_id[item_id] for item_id in ids if item_id in by_id]

def count_corpus() -> Optional[int]:
    try:
        with _connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT count(*) AS count FROM core.encoder_corpus")
                row = cur.fetchone()
                return int(row["count"])
    except Exception:
        return None
