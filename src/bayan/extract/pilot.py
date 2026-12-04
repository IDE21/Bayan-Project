"""قياس الدفعة التجريبية: 40 شركة جديدة، استخراج آلي بلا أي إدخال يدوي.

الأسئلة الثلاثة قبل التوسع للسوق كامل:
1. كم تقريرًا ينجح آليًا؟ (الفحوص المحاسبية، ثم فحص المقارنة بين السنوات)
2. كم يستغرق التقرير؟
3. أين يفشل، وهل الفشل في قطاع بعينه؟

المعيار المتفق عليه: 85% من التقارير تنجح آليًا، فنشغّل الباقي. وإلا نصلح أكثر خطأين تكرارًا.
"""

from __future__ import annotations

import pandas as pd

from bayan.config import INTERIM, ROOT
from bayan.extract.consistency import field_status, pairs

PILOT = INTERIM / "fields_pilot.csv"
CORE = ("revenue", "net_income", "total_assets", "total_equity")


def _ok(s: pd.Series) -> pd.Series:
    return s.astype(str) == "True"


def classify(df: pd.DataFrame) -> pd.Series:
    """سبب الفشل الأول لكل تقرير، أو «ok»."""
    def why(r):
        if isinstance(r.error, str) and r.error:
            return "error"
        if pd.isna(r.net_income) and pd.isna(r.total_assets):
            return "no_statements"        # لم تُعرف صفحات القوائم
        if pd.isna(r.net_income):
            return "no_net_income"
        if pd.isna(r.total_assets):
            return "no_balance_sheet"
        if str(r.ni_check) == "False":
            return "net_income_check"
        if str(r.balance) == "False":
            return "balance_check"
        return "ok"
    return df.apply(why, axis=1)


def summarize(df: pd.DataFrame, sectors: pd.Series) -> dict:
    df = df.copy()
    df["error"] = df["error"].fillna("").astype(str) if "error" in df else ""
    skip = {"ticker", "kind", "file", "published_at", "unit", "engine", "error", "balance", "ni_check", "eps_check"}
    for c in df.columns.difference(list(skip)):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["sector"] = df.ticker.map(sectors)
    df["reason"] = classify(df)
    df["auto_ok"] = df.reason == "ok"
    p = pairs(df)
    fs = field_status(df, p)
    sus = set(map(tuple, fs[(fs.status == "suspect") & fs.field.isin(CORE)][["file", "field"]].to_numpy()))
    df["suspect"] = [any((f, c) in sus for c in CORE) for f in df.file]
    df["clean"] = df.auto_ok & ~df.suspect
    by_sector = df.groupby("sector").agg(reports=("file", "size"), auto_ok=("auto_ok", "mean"),
                                         clean=("clean", "mean")).round(3)
    return {
        "reports": len(df),
        "companies": int(df.ticker.nunique()),
        "auto_ok": round(df.auto_ok.mean(), 3),
        "clean": round(df.clean.mean(), 3),
        "reasons": df.reason.value_counts().to_dict(),
        "engine": df.engine.value_counts().to_dict() if "engine" in df else {},
        "seconds_median": float(df.seconds.median()), "seconds_p90": float(df.seconds.quantile(0.9)),
        "hours_total": round(df.seconds.sum() / 3600, 2),
        "by_sector": by_sector,
        "weak_companies": df.groupby("ticker").clean.mean().sort_values().head(8).round(2).to_dict(),
        "_df": df,
    }


def main() -> None:
    """بلا وسيط: الاستخراج الأول. «v2»: بعد إصلاح أكثر خطأين تكرارًا."""
    import sys

    # «holdout»: الشركات العشرون غير المستخدمة في الإصلاح
    args = sys.argv[1:]
    name = args[0] if args[:1] in (["holdout"], ["holdout2"], ["holdout3"], ["holdout4"]) else "pilot"
    if name != "pilot":
        args = args[1:]
    tag = args[0] if args else ""
    path = INTERIM / (f"fields_{name}_{tag}.csv" if tag else f"fields_{name}.csv")
    df = pd.read_csv(path, dtype={"ticker": str})
    sectors = pd.read_csv(ROOT / "config" / f"companies_{name}.csv", dtype={"ticker": str}).set_index("ticker").sector
    s = summarize(df, sectors)
    s.pop("_df").to_csv(INTERIM / f"{name}_reasons{'_' + tag if tag else ''}.csv", index=False)
    for k, v in s.items():
        print(k, ":", v.to_string() if isinstance(v, pd.DataFrame) else v)


if __name__ == "__main__":
    main()
