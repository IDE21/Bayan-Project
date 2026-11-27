"""تجربة أدوات الاستخراج على عيّنة العشرة تقارير (الأسبوع 3).

لكل رقم في config/extraction_truth.csv نعطي كل أداة صفحة القائمة الصحيحة،
ونتحقق: هل الرقم الصحيح موجود بين الأرقام التي استخرجتها الأداة من الصفحة؟
هذا يقيس دقة القراءة وحدها. معرفة أي رقم هو «صافي الربح» خطوة لاحقة.

الأدوات: pdfplumber (طبقة النص)، Camelot (جداول من طبقة النص)، Tesseract (OCR على صورة الصفحة).
"""

from __future__ import annotations

import io
import re
import time
from functools import lru_cache
from pathlib import Path

import pandas as pd
import pdfplumber
import pymupdf
import pytesseract
from PIL import Image

from bayan.config import INTERIM, ROOT
from bayan.ingest.tadawul import TADAWUL_RAW

SAMPLE = ROOT / "config" / "extraction_sample.csv"
TRUTH = ROOT / "data" / "raw" / "manual" / "extraction_truth.csv"  # أرقام حقيقية من القوائم: لا تُرفع

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
# أي تسلسل أرقام بفواصل أو نقاط داخله
_TOKEN = re.compile(r"\d[\d,.٫٬،]*\d|\d")


def normalize(text: str) -> str:
    return text.translate(_DIGITS)


def candidates(token: str) -> set[float]:
    """كل القيم المحتملة لرمز رقمي. الفاصلة في التقارير العربية قد تكون للآلاف أو للكسور."""
    t = token.replace("٬", ",").replace("،", ",").replace("٫", ".")
    out: set[float] = set()
    if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?|\d+(\.\d+)?", t):
        out.add(float(t.replace(",", "")))
    m = re.fullmatch(r"(\d+),(\d{1,3})", t)
    if m:  # "1,36" قد تعني 1.36
        out.add(float(f"{m.group(1)}.{m.group(2)}"))
    if re.fullmatch(r"\d+(\.\d{3})+", t):  # فاصلة آلاف مكتوبة نقطة
        out.add(float(t.replace(".", "")))
    return out


def zero_as_separator(token: str) -> str | None:
    """OCR يقرأ الفاصلة العربية «,» صفرًا أحيانًا: ٢٠٦٦٦٠٦٧١ ← ٢,٦٦٦,٦٧١.

    إن كانت كل خانة في موضع فاصل الآلاف (كل أربع خانات من اليمين) صفرًا أو فاصلة،
    نرجع الرقم بعد استبدالها بفواصل.
    """
    t = token.replace(",", "0")
    if not t.isdigit() or len(t) < 5 or (len(t) - 4) % 4 not in (0, 1, 2):
        return None
    chars = list(t)
    pos = [len(t) - 4 - 4 * k for k in range((len(t) - 1) // 4)]
    if not pos or any(p < 1 or chars[p] != "0" for p in pos):
        return None
    for p in pos:
        chars[p] = ","
    return "".join(chars)


def numbers(text: str, ocr_commas: bool = False) -> set[float]:
    vals: set[float] = set()
    for tok in _TOKEN.findall(normalize(text)):
        vals |= candidates(tok)
        if ocr_commas and (fixed := zero_as_separator(tok)):
            vals |= candidates(fixed)
    return vals


def _path(row) -> Path:
    return TADAWUL_RAW / row.ticker / row.file


# ---- الأدوات ----

def run_pdfplumber(path: Path, page: int) -> str:
    with pdfplumber.open(path) as pdf:
        p = pdf.pages[page - 1]
        parts = [p.extract_text() or ""]
        for tbl in p.extract_tables():
            parts += [" ".join(c or "" for c in r) for r in tbl]
    return "\n".join(parts)


def run_camelot(path: Path, page: int) -> str:
    import camelot

    parts = []
    for flavor in ("lattice", "stream"):
        try:
            tables = camelot.read_pdf(str(path), pages=str(page), flavor=flavor)
            parts += [t.df.to_string() for t in tables]
        except Exception as e:  # noqa: BLE001
            parts.append(f"# {flavor} error: {e}")
    return "\n".join(parts)


@lru_cache(maxsize=64)
def _render(path: Path, page: int, dpi: int = 300) -> Image.Image:
    with pymupdf.open(path) as doc:
        pix = doc[page - 1].get_pixmap(dpi=dpi)
    return Image.open(io.BytesIO(pix.tobytes("png")))


def run_tesseract(path: Path, page: int) -> str:
    img = _render(path, page)
    # psm 6: كتلة نص واحدة متسقة، الأنسب للجداول المالية
    return pytesseract.image_to_string(img, lang="ara+eng", config="--psm 6")


@lru_cache(maxsize=1)
def _easy_reader():
    import easyocr

    return easyocr.Reader(["ar", "en"], gpu=False, verbose=False)


def run_easyocr(path: Path, page: int) -> str:
    import numpy as np

    img = np.array(_render(path, page).convert("RGB"))
    return "\n".join(_easy_reader().readtext(img, detail=0, paragraph=False))


TOOLS = {"pdfplumber": run_pdfplumber, "camelot": run_camelot,
         "tesseract": run_tesseract, "easyocr": run_easyocr}
OCR_TOOLS = {"tesseract", "easyocr"}


def evaluate(tools=TOOLS) -> pd.DataFrame:
    sample = pd.read_csv(SAMPLE, dtype=str).set_index("id")
    truth = pd.read_csv(TRUTH, dtype={"id": str})
    rows = []
    cache: dict[tuple, tuple[set[float], float, int]] = {}
    for t in truth.itertuples():
        s = sample.loc[t.id]
        path = TADAWUL_RAW / s.ticker / s.file
        target = abs(float(t.value))
        for name, fn in tools.items():
            key = (name, t.id, int(t.page))
            if key not in cache:
                t0 = time.perf_counter()
                try:
                    text = fn(path, int(t.page))
                except Exception as e:  # noqa: BLE001
                    text = f"error: {e}"
                found = numbers(text, ocr_commas=name in OCR_TOOLS)
                cache[key] = (found, time.perf_counter() - t0, len(text))
            found, secs, nchars = cache[key]
            hit = any(abs(v - target) <= 1e-9 * max(1.0, target) for v in found)
            rows.append({"id": t.id, "ticker": s.ticker, "lang": s.lang, "scanned": s.scanned,
                         "field": t.field, "tool": name, "hit": hit,
                         "page_seconds": round(secs, 2), "page_chars": nchars})
    return pd.DataFrame(rows)


def report(res: pd.DataFrame) -> dict[str, pd.DataFrame]:
    res = res.copy()
    # الأفضل من الطبقتين: النص أولًا ثم OCR إن فشل
    pivot = res.pivot_table(index=["id", "field", "lang", "scanned"], columns="tool",
                            values="hit", aggfunc="first").reset_index()
    pivot["pdfplumber+tesseract"] = pivot["pdfplumber"] | pivot["tesseract"]
    # المقترح: طبقة النص، ثم Tesseract للإنجليزي وEasyOCR للعربي
    ocr = pivot["tesseract"].where(pivot["lang"] == "en", pivot["easyocr"])
    pivot["pdfplumber+ocr_by_lang"] = pivot["pdfplumber"] | ocr
    long = pivot.melt(id_vars=["id", "field", "lang", "scanned"], var_name="tool", value_name="hit")
    return {
        "overall": long.groupby("tool").hit.mean().round(3).to_frame("accuracy"),
        "by_scanned": long.pivot_table(index="tool", columns="scanned", values="hit", aggfunc="mean").round(3),
        "by_lang": long.pivot_table(index="tool", columns="lang", values="hit", aggfunc="mean").round(3),
        "by_report": long.pivot_table(index="id", columns="tool", values="hit", aggfunc="sum"),
        "by_field": long.pivot_table(index="field", columns="tool", values="hit", aggfunc="mean").round(2),
        "speed": res.groupby("tool").page_seconds.mean().round(2).to_frame("sec_per_page"),
    }


def main() -> None:
    res = evaluate()
    res.to_csv(INTERIM / "extraction_trial.csv", index=False)
    for k, v in report(res).items():
        print(f"\n== {k}\n{v.to_string()}")


if __name__ == "__main__":
    main()
