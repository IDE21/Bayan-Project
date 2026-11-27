import pandas as pd

from bayan.extract.consistency import field_status, pairs

COLS = ("revenue", "net_income", "eps", "total_assets", "total_equity")


def _rep(file, year, q, cur, prev):
    row = {"ticker": "1111", "file": file, "fiscal_year": year, "fiscal_quarter": q}
    row.update({k: cur.get(k) for k in COLS})
    row.update({f"{k}_prev": prev.get(k) for k in COLS})
    return row


def test_pairs_and_status():
    df = pd.DataFrame([
        _rep("a2022", 2022, None, {"revenue": 100, "eps": 1.0, "total_assets": 500}, {}),
        _rep("q2022", 2022, 2, {"revenue": 30, "net_income": 10}, {}),
        # عمود المقارنة في 2023: الإيراد يطابق، وربحية السهم مختلفة كثيرًا، والموجودات معاد إصدارها
        _rep("a2023", 2023, None, {"revenue": 120}, {"revenue": 100, "eps": 0.1, "total_assets": 510}),
        # الربع الثاني يقابل الربع الثاني، والميزانية تقابل السنوي السابق
        _rep("q2023", 2023, 2, {}, {"revenue": 30, "net_income": 10, "total_assets": 500}),
    ])
    p = pairs(df)
    got = {(r.file, r.field): r.status for r in p.itertuples()}
    assert got[("a2023", "revenue")] == "match"
    assert got[("a2023", "eps")] == "differ"
    assert got[("q2023", "revenue")] == "match"
    assert got[("q2023", "total_assets")] == "match"
    fs = field_status(df, p).set_index(["file", "field"]).status
    assert fs[("a2022", "revenue")] == "confirmed"
    assert fs[("a2022", "eps")] == "suspect"
    assert fs[("a2022", "total_assets")] == "confirmed"  # q2023 يطابقه وإن اختلف a2023 بنسبة 2%
    assert fs[("a2023", "revenue")] == "unchecked"
    assert fs[("q2022", "eps")] == "missing"


def test_repair_decide():
    from bayan.extract.repair import decide

    # Tesseract أخطأ في الأقدم، وEasyOCR في الأقدم يطابق عمود المقارنة في الأحدث
    v, how = decide((1_263_101.0, None), (12_631.0, 1_263_101.0), "net_income")
    assert v == 1_263_101.0 and how == "older:easyocr=newer:tesseract"
    assert decide((500.0, 600.0), (700.0, 800.0), "revenue") == (None, "no_agreement")
