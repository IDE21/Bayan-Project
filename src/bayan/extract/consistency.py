"""فحص المقارنة بين السنوات: هل أخذنا العمود الصحيح؟

كل تقرير فيه عمود مقارنة. هذا العمود يجب أن يساوي الرقم الحالي في تقرير سابق:
- قائمة الدخل (الإيرادات وصافي الربح وربحية السهم): نفس الربع من السنة السابقة،
  أو السنة السابقة في التقرير السنوي.
- المركز المالي (الموجودات وحقوق الملكية): نهاية السنة السابقة، أي السنوي السابق.

التطابق يؤكد العمود من تقريرين منفصلين. والاختلاف إما إعادة إصدار للقوائم (restated)،
وإما خطأ في القراءة أو في العمود، فيُعلَّم للمراجعة.

يقرأ data/interim/fields_all.csv، ويكتب data/interim/cross_year.csv.
"""

from __future__ import annotations

import pandas as pd

from bayan.config import INTERIM

IS_FIELDS = ("revenue", "net_income", "eps")
BS_FIELDS = ("total_assets", "total_equity")


def _same(a: float, b: float, field: str) -> bool:
    if field == "eps":
        return abs(a - b) <= 0.005
    return abs(a - b) <= max(1.0, 0.001 * max(abs(a), abs(b)))


def pairs(df: pd.DataFrame) -> pd.DataFrame:
    """لكل تقرير وحقل: عمود المقارنة فيه مقابل الرقم الحالي في التقرير السابق المقابل."""
    df = df.copy()
    df["q"] = df["fiscal_quarter"].fillna(0).astype(int)  # 0 = سنوي
    df["fiscal_year"] = df["fiscal_year"].astype(int)
    idx = df.set_index(["ticker", "q", "fiscal_year"])
    rows = []
    for r in df.itertuples():
        for field in IS_FIELDS + BS_FIELDS:
            prev = getattr(r, f"{field}_prev")
            if pd.isna(prev):
                continue
            # الميزانية: المقارنة نهاية السنة السابقة، أي التقرير السنوي السابق
            q = r.q if field in IS_FIELDS else 0
            key = (r.ticker, q, r.fiscal_year - 1)
            if key not in idx.index:
                continue
            old = idx.loc[key]
            old = old.iloc[0] if isinstance(old, pd.DataFrame) else old
            cur = old[field]
            if pd.isna(cur):
                continue
            same = _same(prev, cur, field)
            rows.append({
                "ticker": r.ticker, "field": field, "fiscal_year": r.fiscal_year, "q": r.q,
                "file": r.file, "older_file": old["file"], "prev_in_newer": prev, "current_in_older": cur,
                "status": "match" if same else "differ",
                "diff_pct": 0.0 if same else round(100 * (prev - cur) / max(abs(cur), 1e-9), 2),
            })
    return pd.DataFrame(rows)


def summary(p: pd.DataFrame) -> pd.DataFrame:
    return (p.assign(match=p.status == "match")
             .groupby("field").agg(pairs=("match", "size"), match=("match", "sum"))
             .assign(rate=lambda x: (x["match"] / x["pairs"]).round(3)))


def main() -> None:
    df = pd.read_csv(INTERIM / "fields_all.csv", dtype={"ticker": str})
    p = pairs(df)
    p.to_csv(INTERIM / "cross_year.csv", index=False)
    fs = field_status(df, p)
    fs.to_csv(INTERIM / "field_status.csv", index=False)
    print(summary(p).to_string())
    print("\n", pd.crosstab(fs.field, fs.status, margins=True).to_string())
    print("\nكل الأزواج:", len(p), "متطابقة:", (p.status == "match").sum())
    pd.set_option("display.width", 220)
    print(p[p.status == "differ"].sort_values("diff_pct", key=abs)
          [["ticker", "field", "fiscal_year", "q", "prev_in_newer", "current_in_older", "diff_pct"]].to_string(index=False))



def _restated_by_eps(p: pd.DataFrame, tol: float = 0.15) -> set[tuple[str, str]]:
    """صافي ربح اختلف بين التقريرين، وربحية السهم (مقروءة من صف آخر) اختلفت بالنسبة نفسها.

    هذا توقيع إعادة إصدار القوائم: الرقمان مقروءان صحيحًا، والشركة عدّلت السنة السابقة.
    يرجع أزواج (التقرير الأقدم، "net_income") التي تُعدّ «معاد إصدارها» لا «مشكوكًا فيها».
    """
    if p.empty:
        return set()
    d = p[p.status == "differ"]
    ni = d[d.field == "net_income"].set_index(["file", "older_file"])
    eps = d[d.field == "eps"].set_index(["file", "older_file"])
    out = set()
    for k in ni.index.intersection(eps.index):
        a, b = ni.loc[k], eps.loc[k]
        a = a.iloc[0] if isinstance(a, pd.DataFrame) else a
        b = b.iloc[0] if isinstance(b, pd.DataFrame) else b
        if not a.current_in_older or not b.current_in_older:
            continue
        ra, rb = a.prev_in_newer / a.current_in_older, b.prev_in_newer / b.current_in_older
        if abs(ra - rb) <= tol * abs(ra) + 0.05:
            out.add((k[1], "net_income"))
    # والإيرادات صف مستقل آخر: إذا تغيّرت هي أيضًا بين التقريرين فقائمة الدخل كلها أُعيد إصدارها
    rev = d[(d.field == "revenue") & (d.diff_pct.abs() >= 1)].set_index(["file", "older_file"])
    for k in ni.index.intersection(rev.index):
        out.add((k[1], "net_income"))
    return out


def field_status(df: pd.DataFrame, p: pd.DataFrame, restated_pct: float = 5.0) -> pd.DataFrame:
    """حالة الرقم الحالي لكل تقرير وحقل، من أزواج المقارنة التي يظهر فيها كرقم حالي (التقرير الأقدم).

    confirmed: طابقه عمود المقارنة في تقرير لاحق.
    restated: اختلف بأقل من restated_pct٪، والأرجح إعادة إصدار لا خطأ قراءة.
    suspect: اختلف أكثر، فأحد الرقمين خطأ.
    unchecked: لا تقرير لاحق يقابله (آخر سنة غالبًا).
    """
    rows = []
    by_old = {(r.older_file, r.field): r for r in p.itertuples()
              if r.status == "match"}  # تطابق واحد يكفي للتأكيد
    diffs = p[p.status == "differ"].groupby(["older_file", "field"]).diff_pct.apply(lambda s: s.abs().min())
    restated = _restated_by_eps(p)
    for r in df.itertuples():
        for field in IS_FIELDS + BS_FIELDS:
            if pd.isna(getattr(r, field)):
                status = "missing"
            elif (r.file, field) in by_old:
                status = "confirmed"
            elif (r.file, field) in diffs.index:
                small = diffs[(r.file, field)] <= restated_pct
                status = "restated" if small or (r.file, field) in restated else "suspect"
            else:
                status = "unchecked"
            rows.append({"ticker": r.ticker, "file": r.file, "fiscal_year": r.fiscal_year,
                         "fiscal_quarter": r.fiscal_quarter, "field": field, "status": status})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
