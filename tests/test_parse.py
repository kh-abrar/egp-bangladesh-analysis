from datetime import date
from pathlib import Path

import pytest

from egp.parse import parse_bdt, parse_date, parse_detail, parse_list, total_pages

FX = Path(__file__).parent / "fixtures"


def read(name: str) -> str:
    return (FX / name).read_text(encoding="utf-8")


def test_list_page_rows_and_fields():
    html = read("list_page_1.html")
    rows = parse_list(html)
    assert total_pages(html) == 302262
    assert [r.tender_id for r in rows] == [1347378, 1347393, 1346108]
    r = rows[0]
    assert r.pkg_lot_id == 2191478
    assert r.serial_no == 1
    assert r.ref_no == "No: 1180"
    assert r.title.startswith("Rehabilitation (Uniblock) of Pannarpul")
    assert r.advertised_raw == "Dt: 24-09-26"
    assert r.procuring_entity == "Office of the Executive Engineer, LGED, Cumilla"
    assert r.procurement_method == "LTM"
    assert r.district == "Cumilla"
    assert r.contract_signed == date(2026, 11, 29)
    assert r.awardee == "BISMILLAH TRADERS"
    assert r.value_crore == pytest.approx(0.462)
    assert r.ministry_division == (
        "Ministry of Local Government, Rural Development and Co-operatives and "
        "Local Government Division"
    )
    assert rows[1].title.startswith("Rehabilitation of Krishnapur Humyun Kabir's house")
    assert rows[2].advertised_raw == "19-Oct-2026 12:00"


def test_list_page_other_methods_and_ampersands():
    rows = parse_list(read("list_page_30000.html"))
    assert len(rows) == 3
    assert rows[1].procurement_method == "RFQU"
    assert rows[1].ministry_division == "Ministry of Housing and Public Works"
    assert rows[2].ministry_division == "Ministry of Civil Aviation & Tourism"
    assert rows[2].awardee == "M/S Sohag & Brothers"
    assert rows[2].advertised_raw == "date:13.01.26"
    assert rows[0].title.startswith("(a)Maitenance") and "(b)Maitenance" in rows[0].title


def test_detail_2026_without_bid_counts():
    d = parse_detail(read("detail_2026_no_bids.html"))
    f = d.fields
    assert f["tender_id"] == 1347378
    assert f["agency"] == "Local Government Engineering Department (LGED)"
    assert f["pe_district"] == "Cumilla"
    assert f["award_type"] == "Works"
    assert f["procurement_method"] == "LTM"
    assert f["budget_source"] == "Revenue Government"
    assert f["development_partner"] == "NA"
    assert f["advertised"] == date(2026, 10, 12)
    assert f["noa_date"] == date(2026, 11, 15)
    assert f["contract_signed"] == date(2026, 11, 29)
    assert f["contract_completion"] == date(2027, 2, 27)
    assert f["contract_price"] == pytest.approx(4619800.6)
    assert f["contract_currency"] == "BDT"
    assert f["contractor_name"] == "BISMILLAH TRADERS"
    assert f["tenderer_id"] == 1233355
    assert f["contractor_address"] == "Example Bazar, Example Upazila, Cumilla."
    assert f["officer_designation"] == "Executive Engineer"
    assert not d.has_bid_counts
    assert f["tenders_received"] is None
    assert d.unknown_labels == []
    assert len(d.owners) == 1
    o = d.owners[0]
    assert (o.name, o.designation, o.share_pct, o.country) == (
        "OWNER NAME A", "Proprietor", 100.0, "Bangladesh")


def test_detail_2018_with_bid_counts_and_old_labels():
    d = parse_detail(read("detail_2018_bids.html"))
    f = d.fields
    assert d.has_bid_counts
    assert (f["tenders_sold"], f["tenders_received"], f["tenders_responsive"]) == (2, 1, 1)
    assert f["contract_start"] == date(2018, 3, 1)       # dd/mm/yyyy
    assert f["contract_completion"] == date(2019, 2, 28)
    assert f["contractor_name"] == "Example Contractor B"   # old label
    assert f["contractor_address"].startswith("Example House")
    assert f["contract_no"] == "155640"
    assert f["signed_on_time"] == "yes"
    assert f["perf_security_on_time"] == "yes"
    assert f["contract_price"] == pytest.approx(11224893.072)
    assert d.owners == []
    assert d.unknown_labels == []


@pytest.mark.parametrize("text,expected", [
    ("29-Nov-2026", date(2026, 11, 29)),
    ("12-Oct-2026 10:10", date(2026, 10, 12)),
    ("01/03/2018", date(2018, 3, 1)),
    ("Dt: 24-09-26", None),
    ("", None),
    (None, None),
])
def test_parse_date(text, expected):
    assert parse_date(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("4619800.600 (BDT)", (4619800.6, "BDT")),
    ("1,23,456.50 (BDT)", (123456.5, "BDT")),
    ("52995468", (52995468.0, None)),
    ("USD 1196210 & BDT 35227500", (None, None)),
])
def test_parse_bdt(text, expected):
    assert parse_bdt(text) == expected
