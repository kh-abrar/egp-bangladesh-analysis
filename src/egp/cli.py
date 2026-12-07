"""Command line: ``python -m egp <command>``.

    status                     what is in the database
    list                       crawl the award list (newest first), resumable
    details                    fetch award detail pages for listed contracts
    export                     parse raw pages into Parquet/CSV tables

Run ``python -m egp <command> -h`` for options.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path

from .client import Client, FetchError
from .parse import parse_detail, parse_list, total_pages
from .store import Store

log = logging.getLogger("egp")
DEFAULT_DB = Path("data/raw/egp.sqlite")
MAX_CONSECUTIVE_FAILURES = 10  # stop instead of skipping through pages when offline


def _eta(done: int, todo: int, started: float) -> str:
    if done == 0:
        return "?"
    secs = (time.monotonic() - started) / done * (todo - done)
    h, m = divmod(int(secs) // 60, 60)
    return f"{h}h{m:02d}m"


def cmd_status(args: argparse.Namespace) -> int:
    store = Store(args.db)
    print(json.dumps(store.status(), indent=2))
    store.close()
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    store = Store(args.db)
    client = Client(delay=args.delay)
    try:
        first = client.list_page(1, args.size)
    except FetchError as exc:
        log.error("Cannot reach the portal: %s", exc)
        return 2
    n_pages = total_pages(first) or 0
    last = min(n_pages, args.end_page or n_pages)
    log.info("Portal reports %d pages at size %d (~%d awards).",
             n_pages, args.size, n_pages * args.size)

    done = set() if args.refetch else store.fetched_pages(args.size)
    todo = [p for p in range(args.start_page, last + 1) if p not in done]
    log.info("%d pages to fetch (%d already stored).", len(todo), len(done))

    started, new_total, stale_pages, streak = time.monotonic(), 0, 0, 0
    deadline = started + args.max_hours * 3600 if args.max_hours else None
    try:
        for i, page in enumerate(todo, 1):
            if deadline and time.monotonic() >= deadline:
                log.info("Reached --max-hours (%.1f h); run again to continue.", args.max_hours)
                break
            try:
                html = first if page == 1 else client.list_page(page, args.size)
            except FetchError as exc:
                store.record_failure("list", f"{args.size}:{page}", str(exc))
                streak += 1
                if streak >= MAX_CONSECUTIVE_FAILURES:
                    log.error("%d pages failed in a row: the portal or your internet looks down. "
                              "Stopped; run the same command again once it is back.", streak)
                    return 3
                continue
            streak = 0
            rows = parse_list(html)
            new = store.save_list_page(args.size, page, html, rows, total_pages(html))
            store.clear_failure("list", f"{args.size}:{page}")
            new_total += new
            if args.stop_when_known:
                stale_pages = stale_pages + 1 if new == 0 else 0
                if stale_pages >= 3:
                    log.info("Three pages in a row with nothing new: caught up.")
                    break
            if i % 25 == 0 or i == len(todo):
                newest = rows[0].contract_signed if rows else None
                log.info("list %d/%d (page %d, signed ~%s) new=%d eta=%s",
                         i, len(todo), page, newest, new_total, _eta(i, len(todo), started))
    except KeyboardInterrupt:
        log.info("Stopped by user; progress is saved. Run the same command to resume.")
    finally:
        store.close()
    return 0


def cmd_details(args: argparse.Namespace) -> int:
    store = Store(args.db)
    client = Client(delay=args.delay)
    todo = store.pending_details(args.since, args.until, args.limit, args.sample)
    log.info("%d detail pages to fetch.", len(todo))
    started, ok, streak = time.monotonic(), 0, 0
    deadline = started + args.max_hours * 3600 if args.max_hours else None
    try:
        for i, (tid, lot) in enumerate(todo, 1):
            if deadline and time.monotonic() >= deadline:
                store.db.commit()
                log.info("Reached --max-hours (%.1f h) after %d pages; run again to continue.",
                         args.max_hours, ok)
                break
            try:
                html = client.detail(tid, lot)
            except FetchError as exc:
                store.record_failure("detail", f"{tid}:{lot}", str(exc))
                streak += 1
                if streak >= MAX_CONSECUTIVE_FAILURES:
                    log.error("%d pages failed in a row: the portal or your internet looks down. "
                              "Stopped; run the same command again once it is back.", streak)
                    return 3
                continue
            streak = 0
            if "Contract Awards Details" not in html:
                store.record_failure("detail", f"{tid}:{lot}", "unexpected page")
                continue
            store.save_detail(tid, lot, html)
            store.clear_failure("detail", f"{tid}:{lot}")
            ok += 1
            if i % 100 == 0 or i == len(todo):
                store.db.commit()
                log.info("details %d/%d ok=%d eta=%s", i, len(todo), ok,
                         _eta(i, len(todo), started))
    except KeyboardInterrupt:
        log.info("Stopped by user; progress is saved. Run the same command to resume.")
    finally:
        store.close()
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    import pandas as pd

    store = Store(args.db)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    awards = pd.read_sql_query("SELECT * FROM awards", store.db)
    awards["contract_signed"] = pd.to_datetime(awards["contract_signed"])

    det_rows, own_rows, unknown = [], [], Counter()
    for tid, lot, fetched_at, digest, html in store.iter_details():
        d = parse_detail(html)
        rec = d.to_record()
        rec.update(tender_id=tid, pkg_lot_id=lot, fetched_at=fetched_at, sha256=digest)
        det_rows.append(rec)
        for o in d.owners_records():
            own_rows.append({"tender_id": tid, "pkg_lot_id": lot, **o})
        unknown.update(d.unknown_labels)
    store.close()

    details = pd.DataFrame(det_rows)
    owners = pd.DataFrame(own_rows)
    for col in ("advertised", "noa_date", "contract_signed", "contract_start",
                "contract_completion"):
        if col in details:
            details[col] = pd.to_datetime(details[col])

    fmt = args.format
    for name, df in (("awards_list", awards), ("award_details", details),
                     ("beneficial_owners", owners)):
        path = out / f"{name}.{fmt}"
        if fmt == "parquet":
            df.to_parquet(path, index=False)
        else:
            df.to_csv(path, index=False)
        log.info("wrote %s (%d rows)", path, len(df))
    if unknown:
        log.warning("Labels not mapped in parse.LABELS (kept in raw only): %s",
                    dict(unknown.most_common(20)))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="egp", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default=str(DEFAULT_DB), help="SQLite path (default %(default)s)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status").set_defaults(func=cmd_status)

    s = sub.add_parser("list", help="crawl the award list")
    s.add_argument("--size", type=int, default=100, help="rows per page (default 100)")
    s.add_argument("--start-page", type=int, default=1)
    s.add_argument("--end-page", type=int, default=None)
    s.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    s.add_argument("--refetch", action="store_true", help="fetch pages already stored")
    s.add_argument("--max-hours", type=float, help="stop cleanly after this many hours")
    s.add_argument("--stop-when-known", action="store_true",
                   help="stop after 3 pages with no new awards (for daily updates)")
    s.set_defaults(func=cmd_list)

    s = sub.add_parser("details", help="fetch award detail pages")
    s.add_argument("--since", help="contract signed on/after YYYY-MM-DD")
    s.add_argument("--until", help="contract signed on/before YYYY-MM-DD")
    s.add_argument("--limit", type=int, help="at most this many pages")
    s.add_argument("--sample", type=int, metavar="N",
                   help="only tenders whose ID is divisible by N (deterministic 1/N sample)")
    s.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    s.add_argument("--max-hours", type=float, help="stop cleanly after this many hours")
    s.set_defaults(func=cmd_details)

    s = sub.add_parser("export", help="parse raw pages into tables")
    s.add_argument("--out", default="data/processed")
    s.add_argument("--format", choices=["parquet", "csv"], default="parquet")
    s.set_defaults(func=cmd_export)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
