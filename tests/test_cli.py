"""End-to-end run of list -> details -> export against a fake portal."""

from pathlib import Path

import pandas as pd
import pytest

import egp.client as client_mod
from egp.cli import main
from egp.store import Store

FX = Path(__file__).parent / "fixtures"


class FakeResponse:
    def __init__(self, text, status=200):
        self.text, self.status_code, self.encoding = text, status, "utf-8"


class FakeSession:
    """Two list pages (fixtures), then detail pages chosen by tender ID."""

    def __init__(self):
        self.headers = {}
        self.calls = []
        page1 = (FX / "list_page_1.html").read_text(encoding="utf-8")
        page2 = (FX / "list_page_30000.html").read_text(encoding="utf-8")
        self.pages = {1: page1.replace('value="302262"', 'value="2"'),
                      2: page2.replace('value="302262"', 'value="2"')}
        self.detail_bids = (FX / "detail_2018_bids.html").read_text(encoding="utf-8")
        self.detail_none = (FX / "detail_2026_no_bids.html").read_text(encoding="utf-8")
        self.fail_once = {1244425}

    def request(self, method, url, timeout=None, data=None, params=None):
        self.calls.append((method, url, data, params))
        if method == "POST":
            return FakeResponse(self.pages[int(data["pageNo"])])
        tid = int(params["tenderid"])
        if tid in self.fail_once:
            self.fail_once.discard(tid)
            return FakeResponse("", 503)
        return FakeResponse(self.detail_bids if tid % 2 == 0 else self.detail_none)


@pytest.fixture
def fake(monkeypatch):
    sess = FakeSession()
    orig = client_mod.Client.__init__

    def init(self, *a, **kw):
        kw["session"] = sess
        orig(self, *a, **kw)
        self.delay = 0.0

    monkeypatch.setattr(client_mod.Client, "__init__", init)
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: None)
    return sess


def test_full_pipeline(tmp_path, fake):
    db = tmp_path / "egp.sqlite"
    assert main(["--db", str(db), "list", "--size", "3"]) == 0
    st = Store(db).status()
    assert st["awards"] == 6 and st["list_pages_fetched"] == 2
    assert st["awards_signed_min"] == "2026-03-24"

    # Re-running fetches nothing new (resume).
    n_calls = len(fake.calls)
    assert main(["--db", str(db), "list", "--size", "3"]) == 0
    assert len(fake.calls) == n_calls + 1  # only the probe of page 1

    assert main(["--db", str(db), "details", "--since", "2026-11-01"]) == 0
    assert Store(db).status()["details"] == 3
    assert main(["--db", str(db), "details"]) == 0   # one 503 then retry succeeds
    assert Store(db).status()["details"] == 6
    assert Store(db).status()["failures"] == 0

    out = tmp_path / "out"
    assert main(["--db", str(db), "export", "--out", str(out)]) == 0
    det = pd.read_parquet(out / "award_details.parquet")
    lst = pd.read_parquet(out / "awards_list.parquet")
    own = pd.read_parquet(out / "beneficial_owners.parquet")
    assert len(det) == 6 and len(lst) == 6
    assert det["has_bid_counts"].sum() == (lst["tender_id"] % 2 == 0).sum()
    assert set(own.columns) >= {"tender_id", "name", "share_pct"}


def test_sample_filter(tmp_path, fake):
    db = tmp_path / "egp.sqlite"
    main(["--db", str(db), "list", "--size", "3"])
    s = Store(db)
    picked = s.pending_details(None, None, None, sample_mod=2)
    assert picked and all(t % 2 == 0 for t, _ in picked)
    assert len(s.pending_details(None, None, 2, None)) == 2


def test_max_hours_stops_details(tmp_path, fake, monkeypatch):
    db = tmp_path / "egp.sqlite"
    main(["--db", str(db), "list", "--size", "3"])
    import egp.cli as cli_mod
    clock = iter([0.0] + [10_000.0] * 100)  # start, then "past the deadline"
    monkeypatch.setattr(cli_mod.time, "monotonic", lambda: next(clock))
    assert main(["--db", str(db), "details", "--max-hours", "1"]) == 0
    assert Store(db).status()["details"] == 0


def test_details_stops_after_consecutive_failures(tmp_path, fake):
    db = tmp_path / "egp.sqlite"
    main(["--db", str(db), "list", "--size", "3"])
    fake.fail_once = set()
    fake.request_orig = fake.request

    def always_down(method, url, timeout=None, data=None, params=None):
        fake.calls.append((method, url, data, params))
        return FakeResponse("", 503)

    fake.request = always_down
    import egp.cli as cli_mod
    old = cli_mod.MAX_CONSECUTIVE_FAILURES
    cli_mod.MAX_CONSECUTIVE_FAILURES = 2
    try:
        assert main(["--db", str(db), "details"]) == 3
    finally:
        cli_mod.MAX_CONSECUTIVE_FAILURES = old
    st = Store(db).status()
    assert st["details"] == 0 and st["failures"] == 2
