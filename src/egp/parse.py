"""Parsers for the two e-GP page types.

* ``parse_list`` reads the HTML fragment returned by ``POST /SearchNoaServlet``.
* ``parse_detail`` reads ``/resources/common/ViewAwardedContracts.jsp``.

Both are written against real pages saved in ``tests/fixtures``. The detail
parser is label-driven (every ``td.ff`` label is paired with the cell after
it), so new or renamed fields are kept in ``raw_fields`` rather than lost.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Any
from urllib.parse import parse_qs, urlparse

from bs4 import BeautifulSoup, Tag

_WS = re.compile(r"\s+")


def clean(text: str | None) -> str | None:
    """Collapse whitespace (incl. &nbsp;) and return None for empty strings."""
    if text is None:
        return None
    text = _WS.sub(" ", text.replace("\xa0", " ")).strip()
    return text or None


def parse_date(text: str | None) -> date | None:
    """Parse the date formats seen on the portal; return None if unknown.

    Seen: ``29-Nov-2026``, ``12-Oct-2026 10:10``, ``01/03/2018`` (day first).
    """
    text = clean(text)
    if not text:
        return None
    for fmt in ("%d-%b-%Y %H:%M", "%d-%b-%Y", "%d/%m/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(text, fmt).date()  # noqa: DTZ007 (date only)
        except ValueError:
            continue
    return None


def parse_int(text: str | None) -> int | None:
    text = clean(text)
    if text is None:
        return None
    m = re.fullmatch(r"-?\d+", text.replace(",", ""))
    return int(m.group()) if m else None


def parse_bdt(text: str | None) -> tuple[float | None, str | None]:
    """``'4619800.600 (BDT)'`` -> ``(4619800.6, 'BDT')``.

    Returns (None, raw) for values that are not a single number, e.g.
    ``'USD 1196210 & BDT 35227500'``; the raw text is kept elsewhere.
    """
    text = clean(text)
    if text is None:
        return None, None
    m = re.fullmatch(r"([\d,]+(?:\.\d+)?)\s*\(([A-Za-z]+)\)", text)
    if m:
        return float(m.group(1).replace(",", "")), m.group(2).upper()
    m = re.fullmatch(r"[\d,]+(?:\.\d+)?", text)
    if m:
        return float(text.replace(",", "")), None
    return None, None


# --------------------------------------------------------------------------
# List page
# --------------------------------------------------------------------------


@dataclass
class ListRow:
    tender_id: int
    pkg_lot_id: int
    serial_no: int | None
    ministry_division: str | None
    ref_no: str | None
    title: str | None
    advertised_raw: str | None
    procuring_entity: str | None
    procurement_method: str | None
    district: str | None
    contract_signed: date | None
    awardee: str | None
    value_crore_raw: str | None
    value_crore: float | None


_TOTAL_PAGES = re.compile(r'id="totalPages"\s+value="(\d+)"')


def total_pages(fragment: str) -> int | None:
    m = _TOTAL_PAGES.search(fragment)
    return int(m.group(1)) if m else None


def _ids_from_href(href: str) -> tuple[int, int]:
    q = parse_qs(urlparse(href).query)
    return int(q["tenderid"][0]), int(q["pkgLotId"][0])


def _split_br(cell: Tag) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    for node in cell.children:
        if isinstance(node, Tag) and node.name == "br":
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(node.get_text() if isinstance(node, Tag) else str(node))
    parts.append("".join(buf))
    return [p for p in (clean(x) for x in parts) if p]


def parse_list(fragment: str) -> list[ListRow]:
    soup = BeautifulSoup(f"<table>{fragment}</table>", "html.parser")
    rows: list[ListRow] = []
    for tr in soup.find_all("tr"):
        tds = tr.find_all("td", recursive=False)
        if len(tds) != 8:
            continue
        link = tds[2].find("a", href=True)
        if link is None or "ViewAwardedContracts" not in link["href"]:
            continue
        tender_id, pkg_lot_id = _ids_from_href(link["href"])

        link_text = clean(link.get_text()) or ""
        ref_no = link_text.split(",", 1)[1].strip() if "," in link_text else None
        span = tds[2].find("span", class_="more")
        title = clean(span.get_text()) if span else None
        # Advertisement date is the trailing text after the <span>.
        tail = "".join(
            str(s) for s in (span.next_siblings if span else []) if not isinstance(s, Tag)
        )
        advertised_raw = clean(tail)

        pe_parts = _split_br(tds[3])
        procuring_entity = pe_parts[0] if pe_parts else None
        method = pe_parts[-1] if len(pe_parts) > 1 else None

        value_raw = clean(tds[7].get_text())
        try:
            value = float(value_raw.replace(",", "")) if value_raw else None
        except ValueError:
            value = None

        rows.append(
            ListRow(
                tender_id=tender_id,
                pkg_lot_id=pkg_lot_id,
                serial_no=parse_int(tds[0].get_text()),
                ministry_division=" ".join(_split_br(tds[1])) or None,
                ref_no=ref_no,
                title=title,
                advertised_raw=advertised_raw,
                procuring_entity=procuring_entity,
                procurement_method=method,
                district=clean(tds[4].get_text()),
                contract_signed=parse_date(tds[5].get_text()),
                awardee=clean(tds[6].get_text()),
                value_crore_raw=value_raw,
                value_crore=value,
            )
        )
    return rows


# --------------------------------------------------------------------------
# Detail page
# --------------------------------------------------------------------------

# Label (lower-case, without trailing colon) -> column name. Several labels map
# to one column because the form was reworded over the years.
LABELS: dict[str, str] = {
    "ministry/division": "ministry_division",
    "agency": "agency",
    "procuring entity name": "pe_name",
    "procuring entity code": "pe_code",
    "procuring entity district": "pe_district",
    "contract award for": "award_type",
    "tender/proposal id": "tender_id",
    "invitation/proposal ref. no.": "ref_no",
    "procurement method (national/internation)": "procurement_method",
    "budget and source of funds": "budget_source",
    "development partner (if applicable)": "development_partner",
    "project/program code (if applicable)": "project_code",
    "project/program name (if applicable)": "project_name",
    "tender/proposal package no.": "package_no",
    "tender/proposal package name": "package_name",
    "date of advertisement": "advertised",
    "date of notification of award": "noa_date",
    "date of contract signing": "contract_signed",
    "proposed date of contract start": "contract_start",
    "proposed date of contract completion": "contract_completion",
    "expected date of contract completion": "contract_completion",
    "no. of tenders/proposals sold": "tenders_sold",
    "no. of tenders/proposals received": "tenders_received",
    "tenders/proposals responsive": "tenders_responsive",
    "contract no": "contract_no",
    "brief description of contract": "contract_description",
    "contract price": "contract_price_raw",
    "name of supplier/contractor/consultant": "contractor_name",
    "name of the economic operator (supplier/contractor/service provider/consultant)": "contractor_name",
    "tenderer id of the economic operator (if any)": "tenderer_id",
    "location of supplier/contractor/consultant": "contractor_address",
    "business address of the economic operator": "contractor_address",
    "location of delivery/works/service delivery": "delivery_location",
    "was the performance security provided in due time?": "perf_security_on_time",
    "was the contract singed in due time?": "signed_on_time",
    "name of authorised officer": "officer_name",
    "designation of authorised officer": "officer_designation",
}

DATE_FIELDS = {"advertised", "noa_date", "contract_signed", "contract_start", "contract_completion"}
INT_FIELDS = {"tender_id", "tenders_sold", "tenders_received", "tenders_responsive", "tenderer_id"}


@dataclass
class Owner:
    serial: int | None
    name: str | None
    designation: str | None
    share_pct: float | None
    country: str | None


@dataclass
class Detail:
    fields: dict[str, Any]
    owners: list[Owner] = field(default_factory=list)
    raw_fields: dict[str, str | None] = field(default_factory=dict)
    unknown_labels: list[str] = field(default_factory=list)

    @property
    def has_bid_counts(self) -> bool:
        return self.fields.get("tenders_received") is not None

    def to_record(self) -> dict[str, Any]:
        rec = dict(self.fields)
        rec["has_bid_counts"] = self.has_bid_counts
        rec["n_owners"] = len(self.owners)
        return rec

    def owners_records(self) -> list[dict[str, Any]]:
        return [asdict(o) for o in self.owners]


def _norm_label(text: str) -> str:
    return (clean(text) or "").rstrip(":").strip().lower()


def _parse_owners(cell: Tag) -> list[Owner]:
    owners: list[Owner] = []
    table = cell.find("table")
    if table is None:
        return owners
    headers = [_norm_label(th.get_text()) for th in table.find_all("th")]
    for tr in table.find("tbody").find_all("tr") if table.find("tbody") else []:
        vals = [clean(td.get_text()) for td in tr.find_all("td")]
        if not vals:
            continue
        row = dict(zip(headers, vals))
        share = row.get("beneficial ownership (%)")
        try:
            share_f = float(share) if share else None
        except ValueError:
            share_f = None
        owners.append(
            Owner(
                serial=parse_int(row.get("s. no.")),
                name=row.get("name"),
                designation=row.get("designation"),
                share_pct=share_f,
                country=row.get("country"),
            )
        )
    return owners


def parse_detail(html: str) -> Detail:
    soup = BeautifulSoup(html, "html.parser")
    out: dict[str, Any] = {}
    raw: dict[str, str | None] = {}
    unknown: list[str] = []
    owners: list[Owner] = []

    for label_td in soup.select("td.ff"):
        label = _norm_label(label_td.get_text())
        value_td = label_td.find_next_sibling("td")
        if value_td is None:
            continue
        if label.startswith("beneficial ownership information"):
            owners = _parse_owners(value_td)
            continue
        value = clean(value_td.get_text())
        raw[label] = value
        col = LABELS.get(label)
        if col is None:
            unknown.append(label)
            continue
        if col in DATE_FIELDS:
            out[col] = parse_date(value)
            out[col + "_raw"] = value
        elif col in INT_FIELDS:
            out[col] = parse_int(value)
        else:
            out[col] = value

    price, currency = parse_bdt(out.get("contract_price_raw"))
    out["contract_price"] = price
    out["contract_currency"] = currency
    for col in ("tenders_sold", "tenders_received", "tenders_responsive"):
        out.setdefault(col, None)
    return Detail(fields=out, owners=owners, raw_fields=raw, unknown_labels=unknown)
