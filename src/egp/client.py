"""Polite HTTP client for the public e-GP portal (eprocure.gov.bd).

Only the two public, login-free pages are used:

* ``POST /SearchNoaServlet`` (form: keyword, pageNo, size) -> list fragment
* ``GET  /resources/common/ViewAwardedContracts.jsp?pkgLotId=..&tenderid=..``

One request at a time, a fixed minimum delay between requests, exponential
backoff on errors, and an identifying User-Agent.
"""

from __future__ import annotations

import logging
import random
import time

import requests

BASE = "https://www.eprocure.gov.bd"
LIST_URL = BASE + "/SearchNoaServlet"
DETAIL_URL = BASE + "/resources/common/ViewAwardedContracts.jsp"

DEFAULT_UA = (
    "egp-research-scraper/0.1 (academic research on public procurement; "
    "+https://github.com/kh-abrar)"
)

log = logging.getLogger(__name__)


class FetchError(RuntimeError):
    pass


class Client:
    def __init__(
        self,
        delay: float = 1.0,
        timeout: float = 60.0,
        max_retries: int = 5,
        user_agent: str = DEFAULT_UA,
        session: requests.Session | None = None,
    ) -> None:
        self.delay = delay
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": user_agent})
        self._last = 0.0

    def _wait(self) -> None:
        gap = time.monotonic() - self._last
        if gap < self.delay:
            time.sleep(self.delay - gap)

    def _request(self, method: str, url: str, **kw) -> str:
        for attempt in range(1, self.max_retries + 1):
            self._wait()
            try:
                r = self.session.request(method, url, timeout=self.timeout, **kw)
                self._last = time.monotonic()
                if r.status_code == 200 and r.text:
                    r.encoding = r.encoding or "utf-8"
                    return r.text
                msg = f"HTTP {r.status_code}"
            except requests.RequestException as exc:  # network, timeout
                self._last = time.monotonic()
                msg = repr(exc)
            backoff = min(300.0, (2**attempt) * self.delay) + random.uniform(0, 1)
            log.warning("%s %s failed (%s); retry %d/%d in %.0fs",
                        method, url, msg, attempt, self.max_retries, backoff)
            time.sleep(backoff)
        raise FetchError(f"{method} {url} failed after {self.max_retries} attempts")

    def list_page(self, page_no: int, size: int = 100, keyword: str = "") -> str:
        data = {"keyword": keyword, "pageNo": str(page_no), "size": str(size)}
        return self._request("POST", LIST_URL, data=data)

    def detail(self, tender_id: int, pkg_lot_id: int) -> str:
        params = {"pkgLotId": str(pkg_lot_id), "tenderid": str(tender_id)}
        return self._request("GET", DETAIL_URL, params=params)
