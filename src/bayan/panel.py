"""جدول شركة × ربع (الأسبوع 4).

يقرأ الحقول المستخرجة (data/interim/fields_all.csv) وحالة كل رقم من فحص المقارنة
(data/interim/field_status.csv)، ويبني data/processed/panel.parquet:

- صف لكل شركة وربع مالي، وتاريخ نشره الفعلي.
- الأرقام بآلاف الريالات. التقارير المكتوبة بالريال تُقسم على 1000.
- الربع الرابع: الإيرادات وصافي الربح = السنوي ناقص الأرباع الثلاثة. الميزانية = السنوي.
  تاريخ نشره تاريخ السنوي. والعثيم (4001) تنشر الربع الرابع منفصلًا، فيؤخذ كما هو.
- الأرقام كما نُشرت أول مرة: لا نعدّلها بقوائم أُعيد إصدارها لاحقًا.
- الرقم يُترك فارغًا إن فشل فحص محاسبي في تقريره، أو كان «suspect» في فحص المقارنة.
  ويُستبدل بإدخال يدوي إن وُجد في data/raw/manual/panel_overrides.csv.
"""

from __future__ import annotations

import pandas as pd

from bayan.config import INTERIM, PROCESSED, RAW
from bayan.target import add_target

OVERRIDES = RAW / "manual" / "panel_overrides.csv"  # إدخال يدوي: ticker,fiscal_year,fiscal_quarter,field,value,note
FLOW = ("revenue", "net_income")            # تدفق: يُطرح لاشتقاق الربع الرابع
STOCK = ("total_assets", "total_equity", "total_liabilities")  # رصيد: الربع الرابع = السنوي
VALUES = FLOW + STOCK + ("eps",)


def _bad(v) -> bool:
    return str(v) == "False"


def clean_reports(fields: pd.DataFrame, status: pd.DataFrame) -> pd.DataFrame:
    """رقم واحد لكل تقرير وحقل، بعد إسقاط ما فشل أو شُكّ فيه، وتوحيد الوحدة."""
    df = fields.copy()
    # الوحدة المجهولة: نأخذ الغالبة في الشركة
    mode = df[df.unit != "unknown"].groupby("ticker").unit.agg(lambda s: s.mode().iloc[0])
    unit = df.unit.where(df.unit != "unknown", df.ticker.map(mode))
    scale = unit.map({"SAR": 1 / 1000, "SAR000": 1.0})
    df["unit_scale"] = scale
    suspect = set(map(tuple, status[status.status == "suspect"][["file", "field"]].to_numpy()))
    for f in VALUES:
        bad = pd.Series(False, index=df.index)
        if f in STOCK:
            bad |= df.balance.map(_bad)
        if f == "net_income":
            bad |= df.ni_check.map(_bad)
        if f == "eps":
            bad |= df.eps_check.map(_bad)
        bad |= pd.Series([(fl, f) in suspect for fl in df.file], index=df.index)
        df[f] = df[f].where(~bad)
        if f != "eps":
            df[f] = df[f] * scale
    # الفحص نجح عبر «إجمالي المطلوبات وحقوق الملكية» أو مجموع المكوّنات، فإجمالي المطلوبات
    # المقروء قد يكون خطأ: نأخذه من الموجودات ناقص حقوق الملكية
    ok = df.balance.astype(str) == "True"
    off = (df.total_assets - df.total_liabilities - df.total_equity).abs() > 0.002 * df.total_assets.abs()
    df.loc[ok & (off | df.total_liabilities.isna()), "total_liabilities"] = df.total_assets - df.total_equity
    df["unit_fixed"] = _fix_units(df)
    df["q"] = df.fiscal_quarter.fillna(0).astype(int)
    return df


def _fix_units(df: pd.DataFrame) -> pd.Series:
    """وحدة مقروءة خطأ تجعل أرقام التقرير أكبر أو أصغر بألف مرة من بقية تقارير الشركة.

    نقارن الموجودات (أو الإيرادات) بوسيط الشركة، ونصحح بمعامل 1000 إن ابتعدت أكثر من 300 مرة.
    يعدّل df في مكانه ويرجع المعامل المطبّق لكل تقرير (1 إن لم يُصحَّح).
    """
    factor = pd.Series(1.0, index=df.index)
    for col in ("total_assets", "revenue"):
        med = df.groupby("ticker")[col].transform("median")
        ratio = df[col] / med
        undecided = factor == 1.0
        factor = factor.where(~(undecided & (ratio > 300)), 1 / 1000)
        factor = factor.where(~(undecided & (ratio < 1 / 300)), 1000.0)
    for f in VALUES:
        if f != "eps":
            df[f] = df[f] * factor
    return factor


def to_quarters(df: pd.DataFrame) -> pd.DataFrame:
    """التقارير (ربعية وسنوية) إلى أرباع، مع اشتقاق الربع الرابع."""
    df = df.copy()
    df["source"] = "report"
    rows = [df[df.q.between(1, 4)]]
    for (t, y), a in df[df.q == 0].groupby(["ticker", "fiscal_year"]):
        a = a.iloc[0]
        if ((df.ticker == t) & (df.fiscal_year == y) & (df.q == 4)).any():
            continue  # الربع الرابع منشور منفصلًا
        qs = df[(df.ticker == t) & (df.fiscal_year == y) & df.q.between(1, 3)]
        q4 = {"ticker": t, "fiscal_year": y, "q": 4, "published_at": a.published_at,
              "file": a.file, "source": "annual_minus_9m"}
        for f in FLOW:
            # الطرح يحتاج الأرباع الثلاثة كلها
            q4[f] = a[f] - qs[f].sum() if len(qs) == 3 and qs[f].notna().all() and pd.notna(a[f]) else None
        for f in STOCK:
            q4[f] = a[f]
        q4["eps"] = None  # ربحية السهم السنوية لا تُطرح: عدد الأسهم يتغير
        rows.append(pd.DataFrame([q4]))
    out = pd.concat(rows, ignore_index=True)
    out = out.drop(columns="fiscal_quarter").rename(columns={"q": "fiscal_quarter"})
    out["published_at"] = pd.to_datetime(out.published_at)
    for f in VALUES:
        out[f] = pd.to_numeric(out[f], errors="coerce")
    cols = ["ticker", "fiscal_year", "fiscal_quarter", "published_at", "source", "file", *VALUES]
    return out[cols].sort_values(["ticker", "fiscal_year", "fiscal_quarter"]).reset_index(drop=True)


def apply_overrides(panel: pd.DataFrame, overrides: pd.DataFrame) -> pd.DataFrame:
    p = panel.set_index(["ticker", "fiscal_year", "fiscal_quarter"])
    p["manual"] = ""
    for o in overrides.itertuples():
        key = (str(o.ticker), int(o.fiscal_year), int(o.fiscal_quarter))
        if key in p.index:
            p.loc[key, o.field] = float(o.value)
            p.loc[key, "manual"] = (p.loc[key, "manual"] + f" {o.field}").strip()
    return p.reset_index()


def build() -> pd.DataFrame:
    fields = pd.read_csv(INTERIM / "fields_all.csv", dtype={"ticker": str})
    status = pd.read_csv(INTERIM / "field_status.csv", dtype={"ticker": str})
    panel = to_quarters(clean_reports(fields, status))
    if OVERRIDES.exists():
        panel = apply_overrides(panel, pd.read_csv(OVERRIDES, dtype={"ticker": str}))
    else:
        panel["manual"] = ""
    return add_target(panel)


def validate(panel: pd.DataFrame) -> None:
    """فحوص الجدول قبل حفظه. أي خرق يوقف البناء."""
    key = ["ticker", "fiscal_year", "fiscal_quarter"]
    if panel.duplicated(key).any():
        raise ValueError("صفوف مكررة في الجدول")
    lab = panel[panel.target.notna()]
    if (lab.label_known_at <= lab.published_at).any():
        raise ValueError("الإجابة معروفة قبل نشر التقرير أو معه: تسرّب مستقبل")
    full = panel.dropna(subset=["total_assets", "total_equity", "total_liabilities"])
    off = (full.total_assets - full.total_liabilities - full.total_equity).abs() > 0.002 * full.total_assets.abs()
    if off.any():
        raise ValueError(f"{int(off.sum())} صفًا الميزانية فيه غير متوازنة")


def stats(panel: pd.DataFrame) -> dict:
    t = panel.target
    return {
        "rows": len(panel),
        "companies": panel.ticker.nunique(),
        "net_income_present": int(panel.net_income.notna().sum()),
        "labelled": int(t.notna().sum()),
        "positive_rate": round(float(t.dropna().astype(int).mean()), 3),
    }


def main() -> None:
    panel = build()
    validate(panel)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(PROCESSED / "panel.parquet", index=False)
    print(stats(panel))
    g = panel.groupby("ticker").agg(quarters=("fiscal_quarter", "size"),
                                    net_income=("net_income", "count"), labelled=("target", "count"))
    print(g.T.to_string())


if __name__ == "__main__":
    main()
