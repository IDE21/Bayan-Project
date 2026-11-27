"""جدول التغطية: لكل تقرير منزّل، هل نصه قابل للاستخراج أم صورة ممسوحة.

يقرأ data/interim/filings.csv وملفات data/raw/tadawul، ويكتب data/interim/coverage.csv.
"""

from __future__ import annotations

import re

import fitz  # pymupdf
import pandas as pd

from bayan.config import INTERIM
from bayan.ingest.tadawul import FILINGS_CSV, TADAWUL_RAW

_AR = re.compile(r"[؀-ۿ]")
_DIGIT = re.compile(r"[0-9٠-٩]")

# أقل عدد حروف في الصفحة حتى نعدّها صفحة نصية لا صورة
MIN_CHARS_PER_PAGE = 200


def inspect_pdf(path) -> dict:
    with fitz.open(path) as doc:
        pages = doc.page_count
        texts = [doc[i].get_text() for i in range(pages)]
    chars = [len(t.strip()) for t in texts]
    text_pages = sum(c >= MIN_CHARS_PER_PAGE for c in chars)
    joined = "".join(texts)
    return {
        "pages": pages,
        "text_pages": text_pages,
        "text_ratio": round(text_pages / pages, 3) if pages else 0.0,
        "arabic_chars": len(_AR.findall(joined)),
        "digits": len(_DIGIT.findall(joined)),
    }


def build(filings: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rec in filings[filings["kind"].isin(["annual", "quarter"])].itertuples():
        for lang, name in (("ar", rec.file_ar), ("en", rec.file_en)):
            path = TADAWUL_RAW / rec.ticker / name
            base = {"ticker": rec.ticker, "kind": rec.kind, "fiscal_year": rec.fiscal_year,
                    "fiscal_quarter": rec.fiscal_quarter, "published_at": rec.published_at,
                    "lang": lang, "file": name}
            if not path.exists():
                rows.append({**base, "status": "missing"})
                continue
            try:
                rows.append({**base, "status": "ok", **inspect_pdf(path)})
            except Exception as e:  # noqa: BLE001
                rows.append({**base, "status": f"error: {e}"})
    df = pd.DataFrame(rows)
    df["is_text"] = df["text_ratio"].fillna(0) >= 0.5
    return df


def summary(cov: pd.DataFrame) -> pd.DataFrame:
    """لكل شركة: الأرباع المتاحة (Q1–Q3 منشورة + Q4 من السنوي)، ونسبة الملفات النصية."""
    out = []
    for t, g in cov.groupby("ticker"):
        q = g[(g.kind == "quarter")].drop_duplicates(["fiscal_year", "fiscal_quarter"])
        a = g[(g.kind == "annual")].drop_duplicates(["fiscal_year"])
        out.append({
            "ticker": t,
            "quarters_published": len(q),
            "annuals": len(a),
            "quarters_total": len(q) + len(set(a.fiscal_year) - set(q[q.fiscal_quarter == 4].fiscal_year)),
            "files": len(g),
            "text_ar": round(g[g.lang == "ar"].is_text.mean(), 2),
            "text_en": round(g[g.lang == "en"].is_text.mean(), 2),
            "first": g.published_at.min(),
            "last": g.published_at.max(),
        })
    return pd.DataFrame(out)


def main() -> None:
    filings = pd.read_csv(FILINGS_CSV, dtype={"ticker": str})
    cov = build(filings)
    cov.to_csv(INTERIM / "coverage.csv", index=False)
    s = summary(cov)
    s.to_csv(INTERIM / "coverage_summary.csv", index=False)
    print(s.to_string(index=False))
    print(cov["status"].value_counts().to_string())


if __name__ == "__main__":
    main()
