"""جدول شركة × ربع (الأسبوع 4).

يقرأ الحقول المستخرجة (data/interim/fields_all.csv) وحالة كل رقم من فحص المقارنة
(data/interim/field_status.csv)، ويبني data/processed/panel.parquet:

- صف لكل شركة وربع مالي، وتاريخ نشره الفعلي.
- الأرقام بآلاف الريالات. التقارير المكتوبة بالريال تُقسم على 1000.
- الربع الرابع: الإيرادات وصافي الربح = السنوي ناقص الأرباع الثلاثة. الميزانية = السنوي.
  تاريخ نشره تاريخ السنوي. والعثيم (4001) تنشر الربع الرابع منفصلًا، فيؤخذ كما هو.
- الأرقام كما نُشرت أول مرة: لا نعدّلها بقوائم أُعيد إصدارها لاحقًا.
- الرقم يُترك فارغًا إن فشل فحص محاسبي في تقريره، أو كان «suspect» في فحص المقارنة.
  ويُستبدل بإدخال يدوي إن وُجد في data/raw/manual/panel_overrides.csv، قبل اشتقاق الربع الرابع.
"""

from __future__ import annotations

import pandas as pd

from bayan.config import INTERIM, PROCESSED, RAW
from bayan.target import add_target

REPAIRS = INTERIM / "repairs.csv"
OVERRIDES = RAW / "manual" / "panel_overrides.csv"  # إدخال يدوي: ticker,fiscal_year,fiscal_quarter,field,value,note
FLOW = ("revenue", "net_income")            # تدفق: يُطرح لاشتقاق الربع الرابع
STOCK = ("total_assets", "total_equity", "total_liabilities")  # رصيد: الربع الرابع = السنوي
VALUES = FLOW + STOCK + ("eps",)
TAGS = ("filled", "manual")  # مصدر الرقم إن لم يكن القراءة الأولى


def _bad(v) -> bool:
    return str(v) == "False"


def clean_reports(fields: pd.DataFrame, status: pd.DataFrame,
                  repairs: pd.DataFrame | None = None) -> pd.DataFrame:
    """رقم واحد لكل تقرير وحقل، بعد إسقاط ما فشل أو شُكّ فيه، وتوحيد الوحدة.

    repairs: أرقام مشكوك فيها أكّدتها قراءة ثانية (src/bayan/extract/repair.py)،
    بوحدة التقرير نفسه. تحل محل المقروء وتُرفع عنها علامة الشك.
    """
    df = fields.copy()
    repaired: set[tuple[str, str]] = set()
    if repairs is not None:
        for r in repairs.dropna(subset=["value"]).itertuples():
            df.loc[df.file == r.file, r.field] = r.value
            repaired.add((r.file, r.field))
    # الوحدة المجهولة: نأخذ الغالبة في الشركة
    mode = df[df.unit != "unknown"].groupby("ticker").unit.agg(lambda s: s.mode().iloc[0])
    unit = df.unit.where(df.unit != "unknown", df.ticker.map(mode))
    scale = unit.map({"SAR": 1 / 1000, "SAR000": 1.0})
    df["unit_scale"] = scale
    suspect = set(map(tuple, status[status.status == "suspect"][["file", "field"]].to_numpy())) - repaired
    for f in VALUES:
        bad = pd.Series(False, index=df.index)
        if f in STOCK:
            bad |= df.balance.map(_bad)
        if f == "net_income":
            bad |= df.ni_check.map(_bad)
        if f == "eps":
            bad |= df.eps_check.map(_bad)
        sus = pd.Series([(fl, f) in suspect for fl in df.file], index=df.index)
        if f == "net_income":
            # صافي ربح أكّدته ثلاثة أرقام مستقلة (الكلي = المساهمين + أقلية غير صفرية) أقوى من
            # عمود مقارنة واحد في تقرير آخر: الخطأ في الأرجح في ذلك العمود
            nci = df["nci"] if "nci" in df else pd.Series(float("nan"), index=df.index)
            strong = (df.ni_check.astype(str) == "True") & nci.notna() & (nci != 0)
            sus &= ~strong
        bad |= sus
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


FILLABLE = ("revenue", "net_income", "total_assets", "total_equity")


def fill_from_comparative(df: pd.DataFrame) -> pd.DataFrame:
    """رقم ناقص يُؤخذ من عمود المقارنة في تقرير السنة التالية.

    قائمة الدخل: نفس الربع من السنة التالية. الميزانية: للتقارير السنوية فقط، لأن عمود
    المقارنة في الأرباع نهاية السنة. التقرير المصدر يجب أن ينجح في فحصه المحاسبي.
    الرقم قد يكون معاد الإصدار، فيُعلَّم في عمود `filled`.
    """
    df = df.copy()
    df["filled"] = ""
    idx = {(r.ticker, r.q, r.fiscal_year): i for i, r in df.iterrows()}
    for i, r in df.iterrows():
        for f in FILLABLE:
            if pd.notna(r[f]) or (f in STOCK and r.q != 0):
                continue
            j = idx.get((r.ticker, r.q, r.fiscal_year + 1))
            if j is None:
                continue
            n = df.loc[j]
            check = {"net_income": "ni_check", "total_assets": "balance", "total_equity": "balance"}.get(f)
            if check and str(n[check]) != "True":
                continue
            prev = n.get(f"{f}_prev")
            if pd.isna(prev):
                continue
            df.loc[i, f] = prev * n.unit_scale * n.unit_fixed
            df.loc[i, "filled"] = (df.loc[i, "filled"] + f" {f}").strip()
    # الأرقام المكمّلة قد تكون معاد إصدارها (التأمين 2022 بعد IFRS 17)، فالمطلوبات المقروءة
    # من القائمة الأصلية لا تطابقها: نشتقها من الموجودات وحقوق الملكية، أو نتركها فارغة
    stock = df.filled.str.contains("total_assets|total_equity")
    df.loc[stock, "total_liabilities"] = df.total_assets - df.total_equity
    return df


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
        for tag in TAGS:  # الربع الرابع يرث علامات السنوي والأرباع الثلاثة
            words = " ".join(str(x) for x in [a.get(tag, ""), *qs.get(tag, pd.Series(dtype=str))] if pd.notna(x))
            q4[tag] = " ".join(sorted(set(words.split())))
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
    for tag in TAGS:
        out[tag] = out[tag].fillna("") if tag in out else ""
    cols = ["ticker", "fiscal_year", "fiscal_quarter", "published_at", "source", "file", *TAGS, *VALUES]
    return out[cols].sort_values(["ticker", "fiscal_year", "fiscal_quarter"]).reset_index(drop=True)


def apply_overrides(df: pd.DataFrame, overrides: pd.DataFrame) -> pd.DataFrame:
    """إدخال يدوي على مستوى التقرير، قبل اشتقاق الربع الرابع.

    fiscal_quarter = 0 يعني التقرير السنوي. القيمة بآلاف الريالات كما في القائمة.
    يُعلَّم الحقل في عمود `manual`، ويُرفع عنه أي علامة `filled`.
    """
    df = df.copy()
    df["manual"] = ""
    idx = {(r.ticker, r.fiscal_year, r.q): i for i, r in df.iterrows()}
    for o in overrides.itertuples():
        i = idx.get((str(o.ticker), int(o.fiscal_year), int(o.fiscal_quarter)))
        if i is None:
            raise ValueError(f"إدخال يدوي لتقرير غير موجود: {o.ticker} {o.fiscal_year} {o.fiscal_quarter}")
        df.loc[i, o.field] = float(o.value)
        df.loc[i, "manual"] = (df.loc[i, "manual"] + f" {o.field}").strip()
        if "filled" in df:
            df.loc[i, "filled"] = " ".join(x for x in str(df.loc[i, "filled"]).split() if x != o.field)
    return df


SAMPLES = ("pilot", "holdout", "holdout2", "holdout3", "holdout4")
SAMPLE_TAG = "r11"  # آخر جولة استخراج للعينات


def market_fields() -> tuple[pd.DataFrame, pd.DataFrame]:
    """الشركات العشرون الأولى مع شركات العينات الخمس، وحالة كل رقم من فحص المقارنة عليها مجتمعة."""
    from bayan.extract.consistency import field_status, pairs

    base = INTERIM / f"fields_all_{SAMPLE_TAG}.csv"  # الشركات العشرون بنفس نسخة الاستخراج
    parts = [pd.read_csv(base if base.exists() else INTERIM / "fields_all.csv", dtype={"ticker": str})]
    parts += [pd.read_csv(INTERIM / f"fields_{s}_{SAMPLE_TAG}.csv", dtype={"ticker": str}) for s in SAMPLES]
    fields = pd.concat(parts, ignore_index=True).drop_duplicates("file", keep="last")
    fields = fields[fields["error"].isna() | (fields["error"].astype(str) == "")]
    skip = {"ticker", "kind", "file", "published_at", "unit", "engine", "error", "balance", "ni_check", "eps_check"}
    for c in fields.columns.difference(list(skip)):
        fields[c] = pd.to_numeric(fields[c], errors="coerce")
    fields = fields.dropna(subset=["fiscal_year"]).reset_index(drop=True)
    return fields, field_status(fields, pairs(fields))


def build(market: bool = False) -> pd.DataFrame:
    if market:
        fields, status = market_fields()
    else:
        fields = pd.read_csv(INTERIM / "fields_all.csv", dtype={"ticker": str})
        status = pd.read_csv(INTERIM / "field_status.csv", dtype={"ticker": str})
    repairs = pd.read_csv(REPAIRS) if REPAIRS.exists() else None
    reports = fill_from_comparative(clean_reports(fields, status, repairs))
    if OVERRIDES.exists():
        reports = apply_overrides(reports, pd.read_csv(OVERRIDES, dtype={"ticker": str}))
    panel = add_target(to_quarters(reports))
    # تقرير نُشر بعد تقرير الربع التالي (سنوي متأخر، أو فترة مكتوبة خطأ): إجابته عُرفت قبله، فلا تنبؤ
    late = panel.target.notna() & (panel.label_known_at <= panel.published_at)
    panel.loc[late, ["target", "next_growth"]] = None
    return panel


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
    import sys

    market = sys.argv[1:] == ["market"]
    panel = build(market)
    validate(panel)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(PROCESSED / ("panel_market.parquet" if market else "panel.parquet"), index=False)
    print(stats(panel))
    g = panel.groupby("ticker").agg(quarters=("fiscal_quarter", "size"),
                                    net_income=("net_income", "count"), labelled=("target", "count"))
    print(g.T.to_string())


if __name__ == "__main__":
    main()
