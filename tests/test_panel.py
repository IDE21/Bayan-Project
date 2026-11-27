import pandas as pd
import pytest

from bayan.panel import apply_overrides, clean_reports, to_quarters, validate

BASE = {"total_assets": 1000.0, "total_equity": 400.0, "total_liabilities": 600.0, "eps": 1.0,
        "unit": "SAR000", "balance": True, "ni_check": True, "eps_check": True}


def _rep(file, year, q, rev, ni, published, ticker="1111", **kw):
    return {"ticker": ticker, "file": file, "kind": "annual" if q is None else "quarter",
            "fiscal_year": year, "fiscal_quarter": q, "published_at": published,
            **BASE, "revenue": rev, "net_income": ni, **kw}


def _year(year=2024, ticker="1111", **q2):
    return [
        _rep(f"{ticker}q1", year, 1, 100.0, 10.0, f"{year}-04-30", ticker),
        _rep(f"{ticker}q2", year, 2, 110.0, 11.0, f"{year}-07-30", ticker, **q2),
        _rep(f"{ticker}q3", year, 3, 120.0, 12.0, f"{year}-10-30", ticker),
        _rep(f"{ticker}a", year, None, 460.0, 46.0, f"{year + 1}-03-01", ticker),
    ]


NO_STATUS = pd.DataFrame(columns=["file", "field", "status"])


def test_q4_is_annual_minus_nine_months():
    p = to_quarters(clean_reports(pd.DataFrame(_year()), NO_STATUS)).set_index("fiscal_quarter")
    assert p.loc[4, "revenue"] == 130.0 and p.loc[4, "net_income"] == 13.0
    assert p.loc[4, "total_assets"] == 1000.0           # الميزانية = السنوي
    assert p.loc[4, "published_at"] == pd.Timestamp("2025-03-01")
    assert p.loc[4, "source"] == "annual_minus_9m"


def test_q4_missing_when_a_quarter_is_bad():
    df = pd.DataFrame(_year(ni_check=False))  # صافي ربح الربع الثاني فشل فحصه
    p = to_quarters(clean_reports(df, NO_STATUS)).set_index("fiscal_quarter")
    assert pd.isna(p.loc[2, "net_income"]) and pd.isna(p.loc[4, "net_income"])
    assert p.loc[4, "revenue"] == 130.0                  # الإيرادات سليمة


def test_published_q4_is_kept():
    rows = _year() + [_rep("q4", 2024, 4, 125.0, 12.5, "2025-02-10")]
    p = to_quarters(clean_reports(pd.DataFrame(rows), NO_STATUS))
    q4 = p[p.fiscal_quarter == 4]
    assert len(q4) == 1 and q4.revenue.iloc[0] == 125.0 and q4.source.iloc[0] == "report"


def test_units_and_suspect():
    rows = _year()
    rows[0].update(unit="SAR", revenue=100_000.0, net_income=10_000.0, total_assets=1_000_000.0,
                   total_equity=400_000.0, total_liabilities=600_000.0)  # بالريال لا بالآلاف
    status = pd.DataFrame([{"file": "1111q3", "field": "revenue", "status": "suspect"}])
    p = to_quarters(clean_reports(pd.DataFrame(rows), status)).set_index("fiscal_quarter")
    assert p.loc[1, "revenue"] == 100.0
    assert pd.isna(p.loc[3, "revenue"])


def test_thousandfold_unit_error_is_corrected():
    rows = _year()
    rows[1].update(revenue=110_000.0, total_assets=1_000_000.0, total_equity=400_000.0,
                   total_liabilities=600_000.0, net_income=11_000.0)
    p = to_quarters(clean_reports(pd.DataFrame(rows), NO_STATUS)).set_index("fiscal_quarter")
    assert p.loc[2, "revenue"] == 110.0


def test_liabilities_from_assets_minus_equity_when_balance_passed():
    rows = _year()
    rows[0]["total_liabilities"] = 6.0  # قُرئ خطأ، والفحص نجح عبر المكوّنات
    p = to_quarters(clean_reports(pd.DataFrame(rows), NO_STATUS)).set_index("fiscal_quarter")
    assert p.loc[1, "total_liabilities"] == 600.0


def test_overrides_feed_q4():
    reports = clean_reports(pd.DataFrame(_year(ni_check=False)), NO_STATUS)  # الربع الثاني سقط
    o = pd.DataFrame([{"ticker": "1111", "fiscal_year": 2024, "fiscal_quarter": 2,
                       "field": "net_income", "value": 11, "note": "يدوي"}])
    p = to_quarters(apply_overrides(reports, o)).set_index("fiscal_quarter")
    assert p.loc[2, "net_income"] == 11 and p.loc[2, "manual"] == "net_income"
    assert p.loc[4, "net_income"] == 13.0 and p.loc[4, "manual"] == "net_income"  # يصل للربع الرابع
    with pytest.raises(ValueError):
        apply_overrides(reports, o.assign(fiscal_year=2030))


def test_validate_rejects_leak_and_imbalance():
    ok = pd.DataFrame([{"ticker": "A", "fiscal_year": 2024, "fiscal_quarter": 1,
                        "published_at": pd.Timestamp("2024-04-30"), "label_known_at": pd.Timestamp("2024-07-30"),
                        "target": 1, "total_assets": 10.0, "total_liabilities": 6.0, "total_equity": 4.0}])
    validate(ok)
    with pytest.raises(ValueError):
        validate(ok.assign(label_known_at=pd.Timestamp("2024-04-01")))
    with pytest.raises(ValueError):
        validate(ok.assign(total_liabilities=1.0))
    with pytest.raises(ValueError):
        validate(pd.concat([ok, ok]))


def test_repair_replaces_suspect_value():
    status = pd.DataFrame([{"file": "1111q2", "field": "net_income", "status": "suspect"}])
    repairs = pd.DataFrame([{"file": "1111q2", "field": "net_income", "value": 11.5}])
    p = to_quarters(clean_reports(pd.DataFrame(_year()), status, repairs)).set_index("fiscal_quarter")
    assert p.loc[2, "net_income"] == 11.5
    assert p.loc[4, "net_income"] == 46.0 - 10.0 - 11.5 - 12.0


def test_strongly_checked_net_income_survives_suspect():
    rows = _year()
    rows[1].update(net_income_total=12.0, nci=1.0)  # الكلي 12 = المساهمين 11 + أقلية 1
    status = pd.DataFrame([{"file": "1111q2", "field": "net_income", "status": "suspect"},
                           {"file": "1111q3", "field": "net_income", "status": "suspect"}])
    p = to_quarters(clean_reports(pd.DataFrame(rows), status)).set_index("fiscal_quarter")
    assert p.loc[2, "net_income"] == 11.0      # مؤكد بثلاثة أرقام
    assert pd.isna(p.loc[3, "net_income"])      # بلا أقلية: الشك يبقى
