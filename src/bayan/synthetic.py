"""عيّنة صناعية تشغّل بيان من أوله بلا أي بيانات من تداول.

شروط تداول تمنع نشر التقارير والأرقام المستخرجة، فلا يستطيع أحد خارج المشروع تشغيله على
البيانات الحقيقية. هذه العيّنة تصنع شركات وهمية، وتكتب لكل ربع تقريرًا PDF فيه قائمتا المركز
المالي والدخل، ثم تمرّ بالخطوات نفسها:

    PDF ← الاستخراج والفحوص المحاسبية ← الجدول الربعي والهدف ← الميزات ← التحقق المتدحرج ← الشرح

الأرقام كلها مصنوعة ولا تمثّل أي شركة. صافي الربح يتبع نموًا مستمرًا جزئيًا مع موسمية وضجيج،
فالنموذج يجد إشارة متواضعة كما في البيانات الحقيقية.

التشغيل: `python -m bayan.synthetic`. الملفات تُكتب في data/synthetic (لا تُرفع).
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import pymupdf

from bayan.config import DATA
from bayan.target import add_target

OUT = DATA / "synthetic"
YEARS = range(2020, 2027)
SECTORS = ["cement", "retail", "banks", "insurance", "materials", "transport"]


def make_panel(n_companies: int = 24, seed: int = 2026) -> pd.DataFrame:
    """أرقام ربعية مصنوعة لكل شركة وهمية، من 2020 حتى الربع الثاني 2026."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_companies):
        ticker = f"S{c + 1:03d}"
        level = rng.uniform(20_000, 400_000)          # بآلاف الريالات
        season = rng.normal(0, 0.15, 4)
        margin = rng.uniform(0.05, 0.3)
        growth, assets = 0.0, level * rng.uniform(15, 40)
        for y in YEARS:
            for q in range(1, 5):
                if y == 2026 and q > 2:
                    break
                growth = 0.6 * growth + rng.normal(0, 0.06)       # نمو مستمر جزئيًا
                level *= 1 + growth
                ni = level * (1 + season[q - 1]) + rng.normal(0, 0.12) * level
                assets *= 1 + rng.normal(0.01, 0.02)
                equity = assets * rng.uniform(0.25, 0.4)
                pub = pd.Timestamp(year=y, month=3 * q, day=1) + pd.offsets.MonthEnd(0) + pd.Timedelta(days=35)
                rows.append({"ticker": ticker, "fiscal_year": y, "fiscal_quarter": q, "published_at": pub,
                             "revenue": round(abs(ni) / margin), "net_income": round(ni),
                             "total_assets": round(assets), "total_equity": round(equity),
                             "total_liabilities": round(assets) - round(equity),
                             "eps": round(ni / 50_000, 2), "sector": SECTORS[c % len(SECTORS)]})
    return pd.DataFrame(rows)


def _fmt(v: float, dec: int = 0) -> str:
    return f"({abs(v):,.{dec}f})" if v < 0 else f"{v:,.{dec}f}"


def write_report(path, cur: dict, prev: dict) -> None:
    """تقرير من صفحتين: الميزانية وقائمة الدخل، بعمودين (هذا الربع، والربع نفسه قبل سنة)."""
    doc = pymupdf.open()
    company = f"Synthetic Company {cur['ticker']}"
    period = f"For the three months ended Q{cur['fiscal_quarter']} {cur['fiscal_year']}"

    def page(title, lines):
        pg = doc.new_page(width=595, height=842)
        y = 70
        for t in (company, title, period, "(Saudi Riyals in thousands)"):
            pg.insert_text((60, y), t, fontsize=11)
            y += 18
        y += 10
        for x, h in ((430, "This quarter"), (530, "Last year")):
            pg.insert_text((x - pymupdf.get_text_length(h, fontsize=9), y), h, fontsize=9)
        y += 22
        for label, a, b, *dec in lines:
            pg.insert_text((60, y), label, fontsize=10)
            if a is not None:
                for x, v in ((430, a), (530, b)):
                    s = _fmt(v, *dec)
                    pg.insert_text((x - pymupdf.get_text_length(s, fontsize=10), y), s, fontsize=10)
            y += 20

    def g(k):
        return cur[k], prev[k]

    page("STATEMENT OF FINANCIAL POSITION", [
        ("Total assets", *g("total_assets")),
        ("Total liabilities", *g("total_liabilities")),
        ("Total equity", *g("total_equity")),
        ("Total liabilities and equity", *g("total_assets")),
    ])
    page("STATEMENT OF PROFIT OR LOSS", [
        ("Revenue", *g("revenue")),
        ("Net profit for the period", *g("net_income")),
        ("Attributable to:", None, None),
        ("Shareholders of the company", *g("net_income")),
        ("Non-controlling interests", 0, 0),
        ("Basic earnings per share", cur["eps"], prev["eps"], 2),
    ])
    doc.save(path)


def extract_all(truth: pd.DataFrame) -> pd.DataFrame:
    """يكتب تقرير كل ربع (من 2021، فلكل تقرير عمود مقارنة) ثم يستخرجه بالكود نفسه."""
    from bayan.extract.fields import extract

    pdfs = OUT / "reports"
    pdfs.mkdir(parents=True, exist_ok=True)
    idx = truth.set_index(["ticker", "fiscal_year", "fiscal_quarter"])
    rows = []
    for r in truth[truth.fiscal_year >= 2021].to_dict("records"):
        prev = idx.loc[(r["ticker"], r["fiscal_year"] - 1, r["fiscal_quarter"])].to_dict()
        path = pdfs / f"{r['ticker']}_{r['fiscal_year']}Q{r['fiscal_quarter']}_En.pdf"
        write_report(path, r, prev)
        x = extract(path)
        rows.append({**{k: r[k] for k in ("ticker", "fiscal_year", "fiscal_quarter", "published_at")},
                     "file": path.name, "filled": "", "source": "report",
                     **{k: x[k] for k in ("revenue", "net_income", "total_assets", "total_equity",
                                          "total_liabilities", "eps")},
                     "passed": bool(x["checks"]["balance"]) and bool(x["checks"]["net_income"])})
    return pd.DataFrame(rows)


def run(n_companies: int = 24) -> dict:
    from bayan.explain.reasons import explain_rows
    from bayan.features.numeric import feature_columns
    from bayan.models.walkforward import _xgb, bootstrap_auc_diff, metrics, split, walk_forward
    import bayan.features.numeric as numeric

    truth = make_panel(n_companies)
    ext = extract_all(truth)
    t = truth[truth.fiscal_year >= 2021].reset_index(drop=True)
    fields = ["revenue", "net_income", "total_assets", "total_equity"]
    exact = {f: float((ext[f].to_numpy() == t[f].to_numpy()).mean()) for f in fields}

    # القطاع من قائمة العيّنة نفسها بدل قوائم الشركات الحقيقية
    sectors = truth.drop_duplicates("ticker").set_index("ticker").sector
    numeric.sector_map = lambda: sectors
    panel = add_target(ext[ext.passed].drop(columns="passed").reset_index(drop=True))
    feat = numeric.build_features(panel, strict=True)
    dev, val_qs = split(feat)
    cols = feature_columns(feat)
    pred = walk_forward(dev, val_qs, cols)
    m = metrics(pred)

    val = dev[dev._q == val_qs[-1]]
    train = dev[dev.label_available_at < val.published_at.min()]
    model = _xgb().fit(train[cols], train.target.astype(int))
    example = explain_rows(model, val[cols].head(1))[0]
    example["company"] = val.ticker.iloc[0]

    res = {"companies": n_companies, "reports": len(ext), "auto_pass": round(float(ext.passed.mean()), 3),
           "exact_match": {k: round(v, 3) for k, v in exact.items()}, "n_val": len(pred),
           "auc": {k: m.loc[k, "auc"] for k in ("persistence", "logistic", "xgboost")},
           "xgboost_vs_persistence": bootstrap_auc_diff(pred, "xgboost", "persistence"),
           "example_explanation": example}
    (OUT / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return res


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    print(json.dumps(run(n), ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
