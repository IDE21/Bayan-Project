import pytest

from bayan.ingest.tadawul import parse_filename, parse_table

TABLE = {
    "head": ["Financial Statements", "", "2026", "2025", "2024", "Annual"],
    "rows": [
        ["Annual", "-", "353_0_2026-02-04_15-55-04_En.pdf", "353_0_2025-02-09_10-59-21_En.pdf"],
        ["Q4", "-", "-", "-"],
        ["Q3", "353_0_2026-10-29_15-07-44_En.pdf", "353_0_2025-10-28_11-16-31_En.pdf", "-"],
        ["Annual", "-", None, None],
        ["Board Report", "-", "353_0_2026-03-24_08-35-10_En.pdf", "-"],
        ["ESG Report", "-", "-", "-"],
    ],
}


def test_parse_filename():
    m = parse_filename("353_0_2026-10-29_15-07-44_En.pdf")
    assert m == {"id": "353", "date": "2026-10-29", "time": "15-07-44", "lang": "En"}
    with pytest.raises(ValueError):
        parse_filename("report.pdf")


def test_parse_table_aligns_years_and_periods():
    out = {(f.kind, f.fiscal_year, f.fiscal_quarter): f for f in parse_table("1120", TABLE)}
    # السنوية في عمود 2025 منشورة في فبراير 2026
    a = out[("annual", 2025, None)]
    assert a.published_at == "2026-02-04"
    assert a.file_ar == "353_0_2026-02-04_15-55-04_Ar.pdf"
    assert out[("quarter", 2026, 3)].published_at == "2026-10-29"
    assert out[("board_report", 2025, None)].published_at == "2026-03-24"
    assert ("annual", 2026, None) not in out
    assert out[("annual", 2024, None)].published_at == "2025-02-09"
    assert len(out) == 5


def test_published_after_period_end():
    for f in parse_table("1120", TABLE):
        assert int(f.published_at[:4]) >= f.fiscal_year


def test_collect_downloads(tmp_path):
    from bayan.ingest.tadawul import collect_downloads

    src, dest = tmp_path / "dl", tmp_path / "raw"
    src.mkdir()
    (src / "bayan__1120__353_0_2026-10-29_15-07-44_Ar.pdf").write_bytes(b"%PDF-1.7 x")
    (src / "bayan__1120__353_0_2026-10-29_15-07-44_En.pdf").write_bytes(b"<html>")
    (src / "other.pdf").write_bytes(b"%PDF")
    assert collect_downloads(src, dest) == 1
    assert (dest / "1120" / "353_0_2026-10-29_15-07-44_Ar.pdf").exists()
    assert (src / "bayan__1120__353_0_2026-10-29_15-07-44_En.pdf").exists()


def test_collect_downloads_zip(tmp_path):
    import zipfile

    from bayan.ingest.tadawul import collect_downloads

    src, dest = tmp_path / "dl", tmp_path / "raw"
    src.mkdir()
    with zipfile.ZipFile(src / "bayan_batch_main_00.zip", "w") as zf:
        zf.writestr("1120/353_0_2026-10-29_15-07-44_Ar.pdf", b"%PDF-1.7 x")
        zf.writestr("1120/bad.pdf", b"%PDF")
    assert collect_downloads(src, dest) == 1
    assert (dest / "1120" / "353_0_2026-10-29_15-07-44_Ar.pdf").exists()
    assert not (src / "bayan_batch_main_00.zip").exists()
