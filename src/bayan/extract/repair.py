"""إصلاح الأرقام المشكوك فيها بقراءة ثانية مستقلة.

الرقم «suspect» يعني أن عمود المقارنة في تقرير لاحق اختلف عن الرقم الحالي في تقرير أقدم
بأكثر من 5%. أحدهما مقروء خطأ، ولا نعرف أيهما. فنقرأ صفحات القائمتين في التقريرين مرة
ثانية بـ EasyOCR، فيصير عندنا أربع قراءات للرقم نفسه:

    عمود المقارنة في الأحدث: Tesseract وEasyOCR
    الرقم الحالي في الأقدم:  Tesseract وEasyOCR

نقبل قيمة اتفقت عليها قراءتان على الأقل من تقريرين مختلفين. وإلا يبقى الرقم مشكوكًا فيه
ويُترك للإدخال اليدوي. الصفحات النصية (طبقة النص) لا تتغير بإعادة القراءة.

يكتب data/interim/repairs.csv: لكل تقرير أقدم وحقل، القيمة المقبولة وطريقة قبولها.
"""

from __future__ import annotations

import pandas as pd

from bayan.config import INTERIM
from bayan.extract.consistency import _same
from bayan.extract.fields import _fields, load_pages
from bayan.ingest.tadawul import TADAWUL_RAW

REPAIRS = INTERIM / "repairs.csv"
FIELDS = ("revenue", "net_income", "total_assets", "total_equity")


def readings(ticker: str, file: str) -> tuple[dict, dict]:
    """(قراءة أولى، قراءة EasyOCR) لتقرير، كلٌّ منهما قاموس حقول مع أعمدة المقارنة."""
    path = TADAWUL_RAW / ticker / file
    key = path.stem
    pages = load_pages(path, key)
    first = _fields(pages)
    ocr = {p.number for p in pages
           if p.source == "ocr" and p.number in set(first["bs_pages"]) | set(first["is_pages"])}
    if not ocr:
        return first, first
    easy = {p.number: p for p in load_pages(path, key, engine="easyocr", only=ocr)}
    return first, _fields([easy.get(p.number, p) for p in pages])


def decide(newer_prev: tuple, older_cur: tuple, field: str) -> tuple[float | None, str]:
    """القيمة الصحيحة للرقم الحالي في التقرير الأقدم، من القراءات الأربع.

    newer_prev وolder_cur: (قراءة أولى، EasyOCR). نقبل قيمة من الأقدم يؤكدها الأحدث.
    """
    for i, cur in enumerate(older_cur):
        if cur is None or pd.isna(cur):
            continue
        for j, prev in enumerate(newer_prev):
            if prev is not None and not pd.isna(prev) and _same(prev, cur, field):
                engines = ("tesseract", "easyocr")
                return cur, f"older:{engines[i]}=newer:{engines[j]}"
    return None, "no_agreement"


def run() -> pd.DataFrame:
    pairs = pd.read_csv(INTERIM / "cross_year.csv", dtype={"ticker": str})
    todo = pairs[(pairs.status == "differ") & pairs.field.isin(FIELDS) & (pairs.diff_pct.abs() > 5)]
    cache: dict[str, tuple[dict, dict]] = {}
    rows = []
    for r in todo.itertuples():
        for f in (r.file, r.older_file):
            if f not in cache:
                cache[f] = readings(r.ticker, f)
                print("قُرئ", r.ticker, f, flush=True)
        new, old = cache[r.file], cache[r.older_file]
        value, how = decide((new[0][f"{r.field}_prev"], new[1][f"{r.field}_prev"]),
                            (old[0][r.field], old[1][r.field]), r.field)
        rows.append({"ticker": r.ticker, "file": r.older_file, "field": r.field, "value": value,
                     "method": how, "was": r.current_in_older, "newer_file": r.file})
    out = pd.DataFrame(rows)
    # تقرير أقدم قد يقابله أكثر من تقرير أحدث (الميزانية السنوية مثلًا): يكفي اتفاق واحد
    out = out.sort_values("value", na_position="last").drop_duplicates(["file", "field"])
    out.to_csv(REPAIRS, index=False)
    return out


def main() -> None:
    out = run()
    print(out.method.str.split(":").str[0].value_counts().to_string())
    print("أُصلح:", out.value.notna().sum(), "من", len(out),
          "| تغيّرت قيمته:", int((out.value.notna() & (out.value != out.was)).sum()))


if __name__ == "__main__":
    main()
