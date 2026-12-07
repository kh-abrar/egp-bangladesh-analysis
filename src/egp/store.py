"""SQLite store: raw pages (gzip) + the list index, so every crawl can resume.

Raw HTML is the source of truth. Parsed tables are rebuilt from it by
``egp export``, so a parser fix never needs a re-download.
"""

from __future__ import annotations

import gzip
import hashlib
import sqlite3
from collections.abc import Iterator
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .parse import ListRow

SCHEMA = """
CREATE TABLE IF NOT EXISTS list_pages (
    size        INTEGER NOT NULL,
    page_no     INTEGER NOT NULL,
    fetched_at  TEXT    NOT NULL,
    sha256      TEXT    NOT NULL,
    n_rows      INTEGER NOT NULL,
    total_pages INTEGER,
    html_gz     BLOB    NOT NULL,
    PRIMARY KEY (size, page_no)
);
CREATE TABLE IF NOT EXISTS awards (
    tender_id          INTEGER NOT NULL,
    pkg_lot_id         INTEGER NOT NULL,
    serial_no          INTEGER,
    ministry_division  TEXT,
    ref_no             TEXT,
    title              TEXT,
    advertised_raw     TEXT,
    procuring_entity   TEXT,
    procurement_method TEXT,
    district           TEXT,
    contract_signed    TEXT,
    awardee            TEXT,
    value_crore_raw    TEXT,
    value_crore        REAL,
    first_seen_at      TEXT NOT NULL,
    last_seen_at       TEXT NOT NULL,
    PRIMARY KEY (tender_id, pkg_lot_id)
);
CREATE INDEX IF NOT EXISTS awards_signed ON awards(contract_signed);
CREATE TABLE IF NOT EXISTS details (
    tender_id   INTEGER NOT NULL,
    pkg_lot_id  INTEGER NOT NULL,
    fetched_at  TEXT    NOT NULL,
    sha256      TEXT    NOT NULL,
    html_gz     BLOB    NOT NULL,
    PRIMARY KEY (tender_id, pkg_lot_id)
);
CREATE TABLE IF NOT EXISTS failures (
    kind       TEXT NOT NULL,
    key        TEXT NOT NULL,
    at         TEXT NOT NULL,
    error      TEXT,
    PRIMARY KEY (kind, key)
);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def pack(html: str) -> tuple[bytes, str]:
    data = html.encode("utf-8")
    return gzip.compress(data, compresslevel=6), hashlib.sha256(data).hexdigest()


def unpack(blob: bytes) -> str:
    return gzip.decompress(blob).decode("utf-8")


class Store:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.commit()
        self.db.close()

    # ---- list -----------------------------------------------------------
    def save_list_page(self, size: int, page_no: int, html: str,
                       rows: list[ListRow], total: int | None) -> int:
        """Store the raw page and upsert its rows. Returns number of new rows."""
        blob, digest = pack(html)
        ts = now()
        self.db.execute(
            "INSERT OR REPLACE INTO list_pages VALUES (?,?,?,?,?,?,?)",
            (size, page_no, ts, digest, len(rows), total, blob),
        )
        new = 0
        for r in rows:
            d = asdict(r)
            d["contract_signed"] = r.contract_signed.isoformat() if r.contract_signed else None
            cur = self.db.execute(
                "UPDATE awards SET last_seen_at=? WHERE tender_id=? AND pkg_lot_id=?",
                (ts, r.tender_id, r.pkg_lot_id),
            )
            if cur.rowcount == 0:
                new += 1
                self.db.execute(
                    """INSERT INTO awards VALUES
                       (:tender_id,:pkg_lot_id,:serial_no,:ministry_division,:ref_no,:title,
                        :advertised_raw,:procuring_entity,:procurement_method,:district,
                        :contract_signed,:awardee,:value_crore_raw,:value_crore,:ts,:ts)""",
                    {**d, "ts": ts},
                )
        self.db.commit()
        return new

    def fetched_pages(self, size: int) -> set[int]:
        cur = self.db.execute("SELECT page_no FROM list_pages WHERE size=?", (size,))
        return {p for (p,) in cur}

    def iter_list_pages(self) -> Iterator[tuple[int, int, str]]:
        for size, page_no, blob in self.db.execute(
            "SELECT size, page_no, html_gz FROM list_pages ORDER BY size, page_no"
        ):
            yield size, page_no, unpack(blob)

    # ---- details --------------------------------------------------------
    def pending_details(self, since: str | None, until: str | None,
                        limit: int | None, sample_mod: int | None) -> list[tuple[int, int]]:
        q = ["SELECT a.tender_id, a.pkg_lot_id FROM awards a",
             "LEFT JOIN details d USING (tender_id, pkg_lot_id)",
             "WHERE d.tender_id IS NULL"]
        args: list = []
        if since:
            q.append("AND a.contract_signed >= ?")
            args.append(since)
        if until:
            q.append("AND a.contract_signed <= ?")
            args.append(until)
        if sample_mod:
            # Deterministic 1-in-N sample keyed on the tender ID.
            q.append("AND (a.tender_id % ?) = 0")
            args.append(sample_mod)
        q.append("ORDER BY a.contract_signed DESC, a.tender_id DESC")
        if limit:
            q.append("LIMIT ?")
            args.append(limit)
        return list(self.db.execute(" ".join(q), args))

    def save_detail(self, tender_id: int, pkg_lot_id: int, html: str) -> None:
        blob, digest = pack(html)
        self.db.execute(
            "INSERT OR REPLACE INTO details VALUES (?,?,?,?,?)",
            (tender_id, pkg_lot_id, now(), digest, blob),
        )

    def iter_details(self) -> Iterator[tuple[int, int, str, str, str]]:
        for t, p, ts, digest, blob in self.db.execute(
            "SELECT tender_id, pkg_lot_id, fetched_at, sha256, html_gz FROM details"
        ):
            yield t, p, ts, digest, unpack(blob)

    # ---- misc -----------------------------------------------------------
    def record_failure(self, kind: str, key: str, error: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO failures VALUES (?,?,?,?)",
                        (kind, key, now(), error[:500]))
        self.db.commit()

    def clear_failure(self, kind: str, key: str) -> None:
        self.db.execute("DELETE FROM failures WHERE kind=? AND key=?", (kind, key))

    def status(self) -> dict:
        one = lambda sql: self.db.execute(sql).fetchone()
        awards, lo, hi = one("SELECT COUNT(*), MIN(contract_signed), MAX(contract_signed) FROM awards")
        pages, total = one("SELECT COUNT(*), MAX(total_pages) FROM list_pages")
        size = one("SELECT size FROM list_pages ORDER BY fetched_at DESC LIMIT 1")
        details = one("SELECT COUNT(*) FROM details")[0]
        failures = one("SELECT COUNT(*) FROM failures")[0]
        return {
            "db": str(self.path),
            "db_mb": round(self.path.stat().st_size / 1e6, 1) if self.path.exists() else 0,
            "list_pages_fetched": pages,
            "list_total_pages_reported": total,
            "list_page_size": size[0] if size else None,
            "awards": awards,
            "awards_signed_min": lo,
            "awards_signed_max": hi,
            "details": details,
            "failures": failures,
        }
