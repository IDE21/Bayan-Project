"""تحديد الحقول من النسخة الإنجليزية للقوائم (الأسبوع 3).

لكل تقرير: نقرأ الصفحات الأولى (طبقة النص إن وُجدت، وإلا Tesseract)، ونحوّل كل صفحة
إلى صفوف: تسمية + أرقام موزّعة على أعمدة. الأعمدة تُستنتج من الحافة اليمنى للأرقام
الكبيرة في الصفحة، فرقم الإيضاح (Note) لا يقع في عمود ويُهمل. العمود الأول من اليسار
هو الفترة الحالية (الربع الحالي، أو السنة الحالية في السنوي).

ثم نطابق التسميات بقواعد بسيطة، ونتحقق محاسبيًا:
- الموجودات = المطلوبات + حقوق الملكية (أو = «إجمالي المطلوبات وحقوق الملكية»)
- صافي الربح = العائد للمساهمين + حقوق الأقلية
"""

from __future__ import annotations

import dataclasses
import difflib
import io
import itertools
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pandas as pd
import pymupdf
import pytesseract
from PIL import Image

from bayan.config import INTERIM

CACHE = INTERIM / "ocr_en"
MAX_PAGES = 20

# ---- الأرقام ----

_NUM = re.compile(r"\(?-?\d[\d,.]*\d\)?|\(?-?\d\)?")


def parse_number(tok: str) -> float | None:
    """«(4,066,106)» → -4066106، «1.10» → 1.1، «0.316» → 0.316. غير الرقم → None."""
    t = tok.strip().strip("|;:_=—–-'\"`©®").strip()
    m = _NUM.fullmatch(t) or _NUM.search(t)
    if not m:
        return None
    s = m.group(0)
    neg = s.startswith("(") or s.endswith(")") or s.startswith("-")
    s = s.strip("()-")
    if re.fullmatch(r"\d{1,3}(,\d{3})+", s) or re.fullmatch(r"\d+", s):
        v = float(s.replace(",", ""))
    elif re.fullmatch(r"\d{1,3}(,\d{3})+\.\d+|\d+\.\d+", s):
        v = float(s.replace(",", ""))
    elif re.fullmatch(r"\d{1,3}(\.\d{3}){2,}", s):  # OCR قرأ الفواصل نقاطًا
        v = float(s.replace(".", ""))
    elif re.fullmatch(r"[\d,]+", s):  # فواصل في غير مكانها: نثق بالخانات
        v = float(s.replace(",", ""))
    else:
        return None
    return -v if neg else v


# ---- الصفحات إلى كلمات بمواقعها ----

@dataclass
class Word:
    text: str
    x0: float
    x1: float
    y: float


_COMMON = {"total", "the", "of", "and", "for", "profit", "income", "assets", "equity", "period", "year",
           "liabilities", "net", "loss", "cost", "sales", "revenue", "expenses", "share", "notes"}


def _english(texts) -> int:
    return sum(str(t).lower().strip(".,:()") in _COMMON for t in texts)


def _garbled(texts) -> bool:
    """صفحة فيها كلمات كثيرة لكن شبه بلا كلمات إنجليزية شائعة: الأرجح أنها مدوّرة."""
    return len(texts) > 80 and _english(texts) < 5


def _tess(img) -> pd.DataFrame:
    df = pytesseract.image_to_data(img, lang="eng", config="--psm 6", output_type=pytesseract.Output.DATAFRAME)
    df = df[df.conf.astype(float) >= 0].copy()
    df["text"] = df["text"].astype(str)
    df["page_w"] = img.width
    return df


def _ocr_words(doc, i: int, cache_key: str | None) -> tuple[list[Word], float]:
    f = CACHE / f"{cache_key}_p{i + 1}.tsv" if cache_key else None
    df = None
    if f and f.exists():
        df = pd.read_csv(f, sep="\t", quoting=3, keep_default_na=False, dtype={"text": str})
        if _garbled(df.text) and not f.with_suffix(".rot").exists():
            df = None          # قراءة قديمة لصفحة مدوّرة: نعيدها
    if df is None:
        pix = doc[i].get_pixmap(dpi=300)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        df = _tess(img)
        if _garbled(df.text):
            # صفحة مطبوعة بالعرض (ساكو، أسترا): نجرّب التدوير ونأخذ القراءة الأوضح
            for angle in (90, 270):
                alt = _tess(img.rotate(angle, expand=True))
                if _english(alt.text) > _english(df.text):
                    df = alt
        if f:
            CACHE.mkdir(parents=True, exist_ok=True)
            df.to_csv(f, sep="\t", index=False, quoting=3)
            if _garbled(df.text):
                f.with_suffix(".rot").touch()   # جرّبنا التدوير ولم ينفع: لا نكرر
    width = float(df["page_w"].iloc[0]) if len(df) else 1.0
    words = [Word(r.text, r.left, r.left + r.width, r.top + r.height / 2)
             for r in df.itertuples() if str(r.text).strip()]
    return words, width


def _easy_words(doc, i: int, cache_key: str | None) -> tuple[list[Word], float]:
    """EasyOCR احتياطًا: أبطأ (نحو 16 ثانية للصفحة) لكنه يلتقط ما يفوت Tesseract."""
    f = CACHE / f"{cache_key}_p{i + 1}.easy.tsv" if cache_key else None
    if f and f.exists():
        df = pd.read_csv(f, sep="\t", quoting=3, keep_default_na=False, dtype={"text": str})
    else:
        import numpy as np

        from bayan.extract.trial import _easy_reader

        pix = doc[i].get_pixmap(dpi=300)
        img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
        reader = _easy_reader()
        res = reader.readtext(np.array(img), detail=1, paragraph=False)
        df = pd.DataFrame([{"text": t, "x0": min(p[0] for p in b), "x1": max(p[0] for p in b),
                            "y": sum(p[1] for p in b) / 4, "page_w": img.width} for b, t, _ in res])
        if f:
            CACHE.mkdir(parents=True, exist_ok=True)
            df.to_csv(f, sep="\t", index=False, quoting=3)
    if df.empty:
        return [], 1.0
    words = []
    for r in df.itertuples():
        # EasyOCR يجمع عدة كلمات في صندوق واحد: نوزّع المواقع على الكلمات حسب عدد الحروف
        text = str(r.text)
        n = max(1, len(text))
        for m in re.finditer(r"\S+", text):
            words.append(Word(m.group(0), r.x0 + (r.x1 - r.x0) * m.start() / n,
                              r.x0 + (r.x1 - r.x0) * m.end() / n, r.y))
    return words, float(df["page_w"].iloc[0])


def page_words(doc, i: int, cache_key: str | None = None, engine: str = "tesseract") -> tuple[list[Word], float, str]:
    page = doc[i]
    raw = page.get_text("words")
    text = " ".join(w[4] for w in raw)
    if len(text) >= 200 and sum(c.isdigit() for c in text) >= 30:
        words = [Word(w[4], w[0], w[2], (w[1] + w[3]) / 2) for w in raw]
        return words, page.rect.width, "text"
    if engine == "easyocr":
        words, width = _easy_words(doc, i, cache_key)
        return words, width, "easyocr"
    words, width = _ocr_words(doc, i, cache_key)
    return words, width, "ocr"


# ---- الكلمات إلى صفوف وأعمدة ----

@dataclass
class Row:
    page: int
    label: str
    values: list[float | None]       # حسب الأعمدة، الأول = الفترة الحالية
    text: str = ""


@dataclass
class Page:
    number: int
    source: str
    text: str
    rows: list[Row] = field(default_factory=list)


def _group_lines(words: list[Word], tol: float) -> list[list[Word]]:
    lines: list[list[Word]] = []
    for w in sorted(words, key=lambda w: w.y):
        if lines and abs(w.y - sum(x.y for x in lines[-1]) / len(lines[-1])) <= tol:
            lines[-1].append(w)
        else:
            lines.append([w])
    return [sorted(l, key=lambda w: w.x0) for l in lines]


def _columns(lines: list[list[Word]], width: float) -> list[float]:
    """مراكز الأعمدة من الحافة اليمنى للأرقام ذات 4 خانات فأكثر."""
    edges = sorted(w.x1 for l in lines for w in l
                   if (v := parse_number(w.text)) is not None and abs(v) >= 1000)
    gap = 0.03 * width
    clusters: list[list[float]] = []
    for e in edges:
        if clusters and e - clusters[-1][-1] <= gap:
            clusters[-1].append(e)
        else:
            clusters.append([e])
    # عمود حقيقي يتكرر في عدة صفوف
    return [sum(c) / len(c) for c in clusters if len(c) >= 3]


def _panel_split(lines: list[list[Word]], cols: list[float], width: float) -> float | None:
    """بعض الصفحات فيها جدولان متجاوران (الموجودات يسارًا والمطلوبات يمينًا).

    العلامة: كلمات تسميات تقع بين عمودين في صفوف فيها أرقام. نرجع موضع الفصل.
    """
    tol = 0.025 * width
    for a, b in zip(cols, cols[1:]):
        xs = []
        for line in lines:
            if not any(parse_number(w.text) is not None and abs(w.x1 - c) <= tol
                       for w in line for c in cols):
                continue
            xs += [w.x0 for w in line
                   if a + tol < w.x0 < b - tol and re.fullmatch(r"[A-Za-z][A-Za-z'’,-]{2,}", w.text)]
        if len(xs) >= 8:
            return sorted(xs)[len(xs) // 10] - tol / 2
    return None


def build_rows(words: list[Word], width: float, page_no: int, split: bool = True) -> list[Row]:
    if not words:
        return []
    if split:
        lines = _group_lines(words, 0.006 * width)
        cols = _columns(lines, width)
        x = _panel_split(lines, cols, width) if len(cols) >= 2 else None
        if x is not None:
            left = [w for w in words if w.x1 <= x]
            right = [w for w in words if w.x1 > x]
            return (build_rows(left, width, page_no, split=False)
                    + build_rows(right, width, page_no, split=False))
    lines = _group_lines(words, 0.006 * width)  # تقريبًا نصف ارتفاع سطر
    cols = _columns(lines, width)
    if not cols:
        return [Row(page_no, "", [], " ".join(w.text for w in l)) for l in lines]
    tol = 0.025 * width
    rows = []
    for line in lines:
        vals: list[float | None] = [None] * len(cols)
        label_parts = []
        for w in line:
            v = parse_number(w.text)
            j = min(range(len(cols)), key=lambda k: abs(cols[k] - w.x1))
            if v is not None and abs(cols[j] - w.x1) <= tol and vals[j] is None:
                vals[j] = v
            elif w.x1 < cols[0] - tol:
                label_parts.append(w.text)
        label = " ".join(label_parts)
        rows.append(Row(page_no, label, vals, " ".join(w.text for w in line)))
    return _join_wrapped_labels(_join_offset_lines(rows, [sum(w.y for w in l) / len(l) for l in lines], width))


def _join_wrapped_labels(rows: list[Row]) -> list[Row]:
    """تسمية طويلة تنكسر على سطرين والأرقام على الثاني (بوبا):
    «Net income attributed to the shareholders» ثم «after zakat and income tax 306,779».
    السطر الثاني يبدأ بحرف صغير، فهو تكملة لا بند جديد."""
    out: list[Row] = []
    for r in rows:
        prev = out[-1] if out else None
        if (prev is not None and all(v is None for v in prev.values) and prev.label
                and any(v is not None for v in r.values) and re.match(r"[a-z]", r.label)):
            out[-1] = Row(r.page, f"{prev.label} {r.label}", r.values, f"{prev.text} {r.text}")
        else:
            out.append(r)
    return out


def _join_offset_lines(rows: list[Row], ys: list[float], width: float) -> list[Row]:
    """طبقة نص بعض الملفات تضع الأرقام أعلى من تسميتها ببضع نقاط (جبل عمر)، فتنفصل في سطرين:
    سطر أرقام بلا تسمية، ثم تسمية بلا أرقام. ندمجهما إن تقاربا أكثر من تباعد الأسطر العادي."""
    gap = 0.015 * width
    def bare(r):  # أرقام بلا تسمية لاتينية (رقم الإيضاح أو حروف عربية لا تُعد تسمية)
        return any(v is not None for v in r.values) and not re.search(r"[A-Za-z]{3}", r.label)
    def label_only(r):
        return all(v is None for v in r.values) and re.search(r"[A-Za-z]{3}", r.label)
    out, used = [], set()
    for k, r in enumerate(rows):
        if k in used:
            continue
        if bare(r):
            near = [j for j in (k - 1, k + 1) if 0 <= j < len(rows) and j not in used
                    and label_only(rows[j]) and abs(ys[j] - ys[k]) <= gap]
            if near:
                j = min(near, key=lambda j: abs(ys[j] - ys[k]))
                lab = rows[j]
                merged = Row(r.page, lab.label, r.values, f"{lab.text} {r.text}")
                if j == k - 1 and out and out[-1] is lab:
                    out[-1] = merged
                else:
                    out.append(merged)
                used.add(j)
                continue
        out.append(r)
    return out


# ---- القوائم ----

# OCR قد يلصق الكلمات («PROFIT ORLOSS») أو يخطئ حرفًا («PROFT»)
# العنوان قد ينقسم على سطرين مع ضجيج OCR بينهما: «STATEMENT OF : a\nFINANCIAL POSITION» (الاستثمار)
_BS = re.compile(r"statements? ?of\W{0,4}(\w\W{1,3})?financial ?position|balance ?sheet", re.I)
_IS = re.compile(r"statements? ?of ?(prof\w* ?(or|and) ?loss|income|operations)|income ?statement", re.I)
# بعض الشركات تدمج الدخل والدخل الشامل في قائمة واحدة بعنوان «الدخل الشامل» (الدريس).
# نقبلها احتياطًا فقط إن لم نجد قائمة دخل مستقلة، لأن غيرها يضع الدخل الشامل بعد قائمة الدخل.
_CI = re.compile(r"statement ?of ?(profit ?(or|and) ?loss ?and ?other\W*)?comp\w*hensive ?income", re.I)
_STOP = re.compile(r"statement of cash flows?|statement of changes in (shareholders'? )?equity", re.I)


def _head(text: str, n: int = 400) -> str:
    # العنوان قد ينكسر على سطرين («statement of» ثم «financial position»)
    s = re.sub(r"\s+", " ", text)[:n]
    # عناوين متباعدة الحروف «S T A T E M E N T O F I N C O M E» (ملاذ للتأمين)
    return re.sub(r"(?<=\b\w) (?=\w\b)", "", s)


def load_pages(path: Path, cache_key: str | None = None, max_pages: int = MAX_PAGES,
               engine: str = "tesseract", only: set[int] | None = None) -> list[Page]:
    out = []
    with pymupdf.open(path) as doc:
        for i in range(min(max_pages, doc.page_count)):
            if only is not None and i + 1 not in only:
                continue
            words, width, src = page_words(doc, i, cache_key, engine)
            rows = build_rows(words, width, i + 1)
            text = "\n".join(" ".join(w.text for w in l) for l in _group_lines(words, 0.006 * width))
            p = Page(i + 1, src, text, [r for r in rows if r.values])
            out.append(p)
            if only is None and _past_statements(out):
                break
    return out


def _is_statement(p: Page, rx: re.Pattern) -> bool:
    return bool(rx.search(_head(p.text))) and any(any(v is not None for v in r.values) for r in p.rows)


def _past_statements(pages: list[Page]) -> bool:
    """وجدنا القائمتين وتجاوزناهما: لا حاجة لقراءة (وOCR) بقية الصفحات."""
    last = pages[-1]
    if _is_statement(last, _BS) or _is_statement(last, _IS):
        return False
    return (any(_is_statement(p, _BS) for p in pages[:-1] if p.number > 2)
            and any(_is_statement(p, _IS) for p in pages[:-1] if p.number > 2))


def statement_rows(pages: list[Page]) -> dict[str, list[Row]]:
    """صفوف قائمة المركز المالي وقائمة الدخل، بترتيب الصفحات.

    صفحة القائمة: عنوانها في رأسها وفيها أعمدة أرقام. القائمة قد تمتد لصفحة تالية (continued).
    """
    out: dict[str, list[Row]] = {"bs": [], "is": []}
    ci: list[Row] = []
    for p in pages:
        head = _head(p.text)
        if _STOP.search(head) and not (_BS.search(head) or _IS.search(head)):
            continue
        if not any(any(v is not None for v in r.values) for r in p.rows):
            continue
        if re.search(r"table of contents|index|contents", head, re.I) and p.number <= 3:
            continue
        if _BS.search(head):
            out["bs"] += p.rows
        if _IS.search(head) and not _BS.search(head[:200]):
            out["is"] += p.rows
        elif _CI.search(head) and not _BS.search(head[:200]):
            ci += p.rows
    if not out["is"]:
        out["is"] = ci
    return out


# ---- قواعد الحقول ----

# كلمات القواعد: نصحّح إليها أخطاء OCR الإملائية («Proflt» ← profit، «pariod» ← period)
_VOCAB = ("profit", "income", "loss", "period", "year", "quarter", "attributable", "equity", "holders",
          "shareholders", "owners", "parent", "controlling", "interests", "total", "assets", "liabilities",
          "revenue", "revenues", "sales", "earnings", "share", "net", "zakat", "after", "before",
          "comprehensive", "operating", "minority", "other", "company", "operations", "statement")


# أخطاء OCR تكررت ولا يلتقطها التشابه (قصيرة جدًا): «Totd» في المواساة
_OCR_FIX = {"totd": "total", "tota": "total", "totat": "total"}


@lru_cache(maxsize=4096)
def _fix_word(w: str) -> str:
    if w in _OCR_FIX:
        return _OCR_FIX[w]
    if len(w) < 4 or w in _VOCAB:
        return w
    m = difflib.get_close_matches(w, _VOCAB, n=1, cutoff=0.8)
    return m[0] if m else w


_SPACED = re.compile(r"\b(?:[a-z] ){3,}[a-z]\b")
_SEG_WORDS = set(_VOCAB) | {"and", "of", "the", "for", "to", "non", "after", "attributable", "loss"}


def _segment(blob: str) -> str:
    """«totalliabilitiesandequity» ← «total liabilities and equity»، أو تبقى كما هي إن لم تُقسَم."""
    best: list[list[str] | None] = [[]] + [None] * len(blob)
    for i in range(1, len(blob) + 1):
        for j in range(max(0, i - 14), i):
            if best[j] is not None and blob[j:i] in _SEG_WORDS:
                best[i] = best[j] + [blob[j:i]]
                break
    return " ".join(best[-1]) if best[-1] else blob


def _norm(s: str) -> str:
    s = s.lower().replace("’", "'").replace("‘", "'")
    # حروف متباعدة «t o t a l a s s e t s» (ملاذ للتأمين): نجمعها ثم نقسمها كلمات
    s = _SPACED.sub(lambda m: " " + _segment(m.group(0).replace(" ", "")) + " ", s)
    s = re.sub(r"[^a-z'/() ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return " ".join(_fix_word(w) for w in s.split(" ")) if s else s


def _first(rows: list[Row], pat: str, exclude: str | None = None) -> Row | None:
    rx, ex = re.compile(pat), re.compile(exclude) if exclude else None
    for r in rows:
        lab = _norm(r.label)
        if rx.search(lab) and not (ex and ex.search(lab)) and r.values[0] is not None:
            return r
    return None


def _all(rows: list[Row], pat: str, exclude: str | None = None) -> list[Row]:
    rx, ex = re.compile(pat), re.compile(exclude) if exclude else None
    return [r for r in rows if rx.search(_norm(r.label)) and not (ex and ex.search(_norm(r.label)))
            and r.values[0] is not None]


def _val(r: Row | None) -> float | None:
    return None if r is None else r.values[0]


_OWNERS = r"(shareholders|equity holders|owners|holders of the parent|parent|bank's|company)"


def _merge_split_labels(rows: list[Row]) -> list[Row]:
    """«NET INCOME ATTRIBUTED TO THE / SHAREHOLDERS AFTER ZAKAT / AND INCOME TAX 371,350»: سطر واحد (بوبا)."""
    out: list[Row] = []
    k = 0
    while k < len(rows):
        r = rows[k]
        # «Earnings per share to / net income for the period / Basic»: هذا سطر ربحية السهم لا صافي الربح
        after_eps = k > 0 and "per share" in _norm(rows[k - 1].label)
        if (all(v is None for v in r.values) and re.match(r"net (income|profit|loss)", _norm(r.label))
                and len(r.label) < 60 and not after_eps):
            lab, j = r.label, k + 1
            while j < len(rows) and j <= k + 2 and all(v is None for v in rows[j].values) and rows[j].label:
                lab, j = lab + " " + rows[j].label, j + 1
            if (j < len(rows) and any(v is not None for v in rows[j].values) and len(rows[j].label) < 40
                    and not re.search(r"\b(basic|diluted)\b", _norm(rows[j].label))):
                out.append(dataclasses.replace(rows[j], label=lab + " " + rows[j].label))
                k = j + 1
                continue
        out.append(r)
        k += 1
    return out


def pick_net_income(rows: list[Row]) -> tuple[Row | None, Row | None, Row | None]:
    """(صافي الربح الكلي، العائد للمساهمين، حقوق الأقلية).

    نبحث عن «attributable to» ثم أول صف للمساهمين بعده. بلا قسم إسناد: صافي الربح نفسه.
    """
    rows = _merge_split_labels(rows)
    totals = _all(rows, r"^(net )?[a-z() /]*?(profit|income|loss)[a-z() /]*?"
                        r"(for the (period|year|quarter)|after (zakat|tax|income tax))",
                  exclude=r"before|comprehensive|per share|attributable|other|operations of|continued operations"
                          r"|gross|operating profit|discontinued")
    # «من العمليات المستمرة» جزء من الربح إن وُجدت عمليات متوقفة: الإجمالي يُقدَّم عليه (أنابيب الصلب)
    totals.sort(key=lambda r: "continuing" in _norm(r.label))
    if not totals:  # التأمين: «صافي الدخل العائد للمساهمين» يسبق البحث العام عن «Net income ...»
        totals = _all(rows, r"^(net )?(income|profit|loss)[a-z() /]*attribut(able|ed) to the shareholders[a-z() /]*after (zakat|tax)",
                      exclude=r"comprehensive|per share|before zakat and")
    if not totals:
        totals = _all(rows, r"^net (income|profit|loss)[a-z() /]*(for the (period|year|quarter) )?attribut(able|ed) to the shareholders",
                      exclude=r"comprehensive|per share|before")
    if not totals:
        totals = _all(rows, r"^net (income|profit|\(loss\)|loss)",
                      exclude=r"before|comprehensive|per share|financing|investment|other|attributable|fee|special"
                              r"|financial assets|insurance|reinsurance|retakaful|contracts|unit.linked")
    if not totals:  # «Period profit» / «Profit of the period» (أسمنت الجنوب)
        totals = _all(rows, r"^(net )?((period|year|quarter)('?s)? (net )?(profit|income|loss)|(profit|income|loss) of the (period|year))",
                      exclude=r"before|comprehensive|per share|attributable|other")
    if not totals:  # التأمين: الربح النهائي هو «العائد للمساهمين بعد الزكاة» (بوبا، تكافل الراجحي)
        totals = _all(rows, r"^(net )?(income|profit|loss)[a-z() /]*attributable to the shareholders[a-z() /]*after (zakat|tax)",
                      exclude=r"comprehensive|per share|before zakat and")
    if not totals:  # التأمين بلا «بعد الزكاة»: «صافي ربح السنة العائد للمساهمين» (الوطنية)
        totals = _all(rows, r"^net (income|profit|loss)[a-z() /]*attributable to the shareholders",
                      exclude=r"comprehensive|per share|before")
    total = totals[0] if totals else None
    owners = nci = None
    start = None
    for k, r in enumerate(rows):
        # الدمج يضع «attributable to» في العنوان لا في النص (مدينة المعرفة)
        t = _norm(r.text) + " " + _norm(r.label)
        if "attributable to" in t and "comprehensive" not in t and "per share" not in t and "earnings" not in t:
            start = k
            break
    if start is None:  # العنوان «attributable to» قد يفوت القراءة
        start = next((k for k, r in enumerate(rows)
                      if re.match(r"(equity holders|shareholders|owners) of", _norm(r.label))), None)
    if start is not None:
        for r in rows[start:start + 8]:
            lab = _norm(r.label)
            if "per share" in _norm(r.text) or "earnings" in lab:
                break  # وصلنا ربحية السهم: ما بعدها ليس صافي ربح
            if r.values[0] is None or abs(r.values[0]) < 100:
                continue
            if re.search(r"before (zakat|tax|income tax)", lab):
                continue  # ربح قبل الزكاة ليس صافي الربح (الوطنية)
            if "non controlling" in lab or "minority" in lab or "non-controlling" in r.label.lower():
                nci = nci or r
            elif re.search(_OWNERS, lab) and owners is None:
                owners = r
            if owners and nci:
                break
    # التأمين قبل IFRS 17: «صافي الدخل للفترة» يسبق فائض عمليات التأمين والزكاة،
    # فالربح النهائي هو العائد للمساهمين (ملاذ)
    if owners and not nci and any(re.search(r"surp\S* attribut\w* to (the )?insurance", _norm(r.label)) for r in rows):
        total = owners
    return total, owners, nci, [r.values[0] for r in totals]


def pick_eps(rows: list[Row]) -> Row | None:
    """ربحية السهم. إن تعددت (من الربح التشغيلي، من العمليات المستمرة، العائدة لمساهمي الأم) نفضّل الأخيرة."""
    side = re.compile(r"operating profit|from operating|continuing|discontinu|comprehensive")
    cands: list[Row] = []
    for k, r in enumerate(rows):
        lab = _norm(r.text)
        if re.search(r"(earnings|loss|profit|income)\)? per share|per share", lab) and "weighted" not in lab:
            for c in rows[k:k + 6]:
                v = c.values[0]
                if v is not None and abs(v) < 1000:
                    cands.append(c)
                    if not side.search(_norm(c.text)):
                        break
    main = [c for c in cands if not side.search(_norm(c.text))]
    return (main or cands or [None])[0]


def _small_numbers_fallback(rows: list[Row]) -> float | None:
    for k, r in enumerate(rows):
        if "per share" in _norm(r.text):
            for c in rows[k:k + 6]:
                nums = [parse_number(t) for t in c.text.split()]
                nums = [n for n in nums if n is not None and "." in str(n) and abs(n) < 100]
                if nums:
                    return nums[0]
    return None


def detect_unit(pages: list[Page]) -> str:
    text = " ".join(_head(p.text, 600) for p in pages if _BS.search(_head(p.text)) or _IS.search(_head(p.text)))
    if re.search(r"thousand|'000|’000|‘000|\(000\)|000s|SR ?000|SAR ?000|#000", text, re.I):
        return "SAR000"
    if re.search(r"saudi (arabian )?riyals?|\bSAR\b|\bSR\b", text, re.I):
        return "SAR"
    return "unknown"


FIELDS = ("total_assets", "total_equity", "revenue", "net_income", "eps")


BS_KEYS = ("total_assets", "total_equity", "total_liabilities", "total_liabilities_equity",
           "current_liabilities", "noncurrent_liabilities")
IS_KEYS = ("net_income", "nci", "net_income_total")


def extract(path: Path, cache_key: str | None = None) -> dict:
    """قراءة أولى بطبقة النص أو Tesseract. إن فشل فحص محاسبي في قائمة ممسوحة،
    نعيد قراءة صفحاتها بـ EasyOCR، ونأخذ القراءة التي تنجح في الفحص."""
    pages = load_pages(path, cache_key)
    out = _fields(pages)
    out["engine"] = "first"
    for chk, key_pages, keys in (("balance", "bs_pages", BS_KEYS), ("net_income", "is_pages", IS_KEYS)):
        if out["checks"][chk] is not False:
            continue
        ocr_pages = {p.number for p in pages if p.number in out[key_pages] and p.source == "ocr"}
        if not ocr_pages:
            continue
        easy = {p.number: p for p in load_pages(path, cache_key, engine="easyocr", only=ocr_pages)}
        alt = _fields([easy.get(p.number, p) for p in pages])
        # نجرب كل مزج بين القراءتين (الأولى مفضّلة) حتى ينجح الفحص
        for mask in itertools.product((0, 1), repeat=len(keys)):
            trial = dict(out)
            for k, use_alt in zip(keys, mask):
                if use_alt and alt[k] is not None:
                    trial[k] = alt[k]
            if checks(trial)[chk]:
                out.update({k: trial[k] for k in keys})
                out["engine"] = "easyocr" if any(mask) else out["engine"]
                break
    out["balance_fixed"] = ",".join(reconcile_balance(out))
    out["checks"] = checks(out)
    return out


def _fields(pages: list[Page]) -> dict:
    st = statement_rows(pages)
    bs, is_ = st["bs"], st["is"]
    # «إجمالي أصول العمليات المتوقفة» جزء من الأصول لا إجماليها (تبوك الزراعية)
    ta = _first(bs, r"^total assets$|^total assets ", exclude=r"discontinu")
    te_pat = (r"^total (shareholders' |shareholders |stockholders' )?equity( |$)"
              r"|^net (shareholders' |shareholders )?equity$")
    # إجمالي حقوق الملكية يشمل الأقلية: نفضّله على «العائد لمساهمي البنك»، ونعود إليه إن لم يوجد غيره
    te = _first(bs, te_pat, exclude=r"liabilit|attributable|before") or _first(bs, te_pat, exclude=r"liabilit")
    tl = _first(bs, r"^total liabilities$|^total liabilities ", exclude=r"equity|discontinu")
    tlc = _first(bs, r"^total current liabilities")
    tlnc = _first(bs, r"^total non ?current liabilities")
    tle = _first(bs, r"^total liabilities and (shareholders' |stockholders' )?equity|^total equity and liabilities")
    rev = _first(is_, r"^(total )?(operating )?(revenues?|sales)$|^revenues? |^sales |^net sales|^total operating income",
                 exclude=r"cost|other|share")
    total, owners, nci, total_alts = pick_net_income(is_)
    eps_row = pick_eps(is_)
    eps = _val(eps_row)
    if eps is None:
        eps = _small_numbers_fallback(is_)
    out = {
        "total_assets": _val(ta), "total_equity": _val(te), "revenue": _val(rev),
        "net_income": _val(owners) if owners is not None else _val(total), "eps": eps,
        "total_liabilities": _val(tl), "total_liabilities_equity": _val(tle),
        "current_liabilities": _val(tlc), "noncurrent_liabilities": _val(tlnc),
        "net_income_total": _val(total), "nci": _val(nci), "net_income_total_alts": total_alts,
        "unit": detect_unit(pages),
        "bs_pages": sorted({r.page for r in bs}), "is_pages": sorted({r.page for r in is_}),
        "sources": "".join(p.source[0] for p in pages),
    }
    # عمود المقارنة (الثاني): يُقارن لاحقًا بالرقم الحالي في تقرير السنة السابقة
    ni_row = owners if owners is not None else total
    for k, r in (("total_assets", ta), ("total_equity", te), ("revenue", rev),
                 ("net_income", ni_row), ("eps", eps_row)):
        out[f"{k}_prev"] = _prev(r)
    out["checks"] = checks(out)
    return out


def _ocr_near(a: float | None, b: float | None) -> bool:
    """هل يمكن أن يكون a قراءة OCR خاطئة لـ b؟ خانة أو خانتان مختلفتان، أو خانة ناقصة أو زائدة."""
    if a is None or b is None or a == 0 or b == 0 or (a > 0) != (b > 0):
        return False
    x, y = str(int(round(abs(a)))), str(int(round(abs(b))))
    if len(x) == len(y):
        return sum(c != d for c, d in zip(x, y)) <= 2
    if abs(len(x) - len(y)) == 1:
        short, long_ = sorted((x, y), key=len)
        return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))
    return False


def reconcile_balance(out: dict) -> list[str]:
    """الميزانية فيها تكرار: الأصول = إجمالي المطلوبات وحقوق الملكية = المطلوبات + حقوق الملكية.

    إذا اتفقت قراءتان مستقلتان وخالفتهما الثالثة بفرق يشبه خطأ OCR (خانة مقروءة خطأ أو ناقصة)،
    نصحح الثالثة. لا نصحح إذا كان الفرق لا يشبه خطأ قراءة. يرجع أسماء الحقول المصححة.
    """
    ta, te, tl, tle = (out.get(k) for k in ("total_assets", "total_equity", "total_liabilities",
                                           "total_liabilities_equity"))
    cl, ncl = out.get("current_liabilities"), out.get("noncurrent_liabilities")
    if tl is None and cl is not None and ncl is not None:
        tl = cl + ncl
    fixed = []
    s = tl + te if tl is not None and te is not None else None
    if tle is not None and s is not None and _close(tle, s) and ta is not None and not _close(ta, tle) \
            and _ocr_near(ta, tle):
        out["total_assets"] = tle
        fixed.append("total_assets")
    elif ta is not None and s is not None and _close(ta, s) and tle is not None and not _close(ta, tle) \
            and _ocr_near(tle, ta):
        out["total_liabilities_equity"] = ta
        fixed.append("total_liabilities_equity")
    elif ta is not None and tle is not None and _close(ta, tle) and s is not None and not _close(ta, s):
        if _ocr_near(te, ta - tl):
            out["total_equity"] = ta - tl
            fixed.append("total_equity")
        elif out.get("total_liabilities") is not None and _ocr_near(out["total_liabilities"], ta - te):
            out["total_liabilities"] = ta - te
            fixed.append("total_liabilities")
    return fixed


def _prev(r: Row | None) -> float | None:
    return r.values[1] if r is not None and len(r.values) > 1 else None


def _close(a, b, rel=0.002) -> bool:
    return a is not None and b is not None and abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def checks(x: dict) -> dict[str, bool | None]:
    """None = لا تكفي البيانات للفحص."""
    ta, te, tl, tle = x["total_assets"], x["total_equity"], x["total_liabilities"], x["total_liabilities_equity"]
    cl, ncl = x.get("current_liabilities"), x.get("noncurrent_liabilities")
    if cl is not None and ncl is not None and not (tl is not None and te is not None and _close(ta, tl + te)):
        # إجمالي المطلوبات قد يُقرأ خطأ: مجموع المتداولة وغير المتداولة بديل مستقل
        if ta is not None and te is not None and _close(ta, cl + ncl + te):
            tl = cl + ncl
    if tle is not None and ta is not None:
        bal = _close(ta, tle) and (tl is None or te is None or _close(ta, tl + te))
    elif None not in (ta, te, tl):
        bal = _close(ta, tl + te)
    else:
        bal = None
    own, nci = x["net_income"], x["nci"]
    # صافي الربح الكلي قد يتكرر في القائمة (قبل الإسناد وبعده): يكفي أن يطابق أحدها
    tots = [t for t in [x["net_income_total"], *x.get("net_income_total_alts", [])] if t is not None]
    if tots and own is not None:
        ni = any(_close(t, own + (nci or 0), rel=0.001) for t in tots)
    else:
        ni = None
    # ربحية السهم: معقولة الحجم، وإشارتها مثل إشارة صافي الربح
    eps = x.get("eps")
    if eps is None:
        eps_ok = None
    else:
        eps_ok = abs(eps) < 50 and (own is None or own == 0 or eps == 0 or (eps > 0) == (own > 0))
    # صافي ربح مبتور: OCR أسقط مجموعات خانات فصار الرقم أصغر من المعقول بآلاف المرات
    scale = max(abs(v) for v in (x.get("revenue"), ta, 0) if v is not None)
    if own is not None and own != 0 and abs(own) < 10_000 and abs(own) * 1e5 < scale:
        ni = False
    return {"balance": bal, "net_income": ni, "eps": eps_ok}


# ---- القياس على المرجع ----

def evaluate() -> pd.DataFrame:
    from bayan.extract.trial import SAMPLE, TRUTH
    from bayan.ingest.tadawul import TADAWUL_RAW

    sample = pd.read_csv(SAMPLE, dtype=str).set_index("id")
    truth = pd.read_csv(TRUTH, dtype={"id": str})
    rows = []
    for sid, s in sample.iterrows():
        en = s.file[: -len("Ar.pdf")] + "En.pdf" if s.file.endswith("_Ar.pdf") else s.file
        x = extract(TADAWUL_RAW / s.ticker / en, cache_key=sid)
        for t in truth[truth.id == sid].itertuples():
            got = x[t.field]
            tol = 0.005 if t.field == "eps" else 0.5
            rows.append({"id": sid, "ticker": s.ticker, "field": t.field, "truth": float(t.value),
                         "got": got, "hit": got is not None and abs(got - float(t.value)) <= tol,
                         "unit_ok": t.field == "eps" or x["unit"] == t.unit,
                         "balance": x["checks"]["balance"], "ni_check": x["checks"]["net_income"],
                         "bs_pages": x["bs_pages"], "is_pages": x["is_pages"]})
    return pd.DataFrame(rows)


def run_all(filings_csv=None, out_csv=None) -> pd.DataFrame:
    """كل التقارير (النسخ الإنجليزية): الحقول ونتيجة الفحوص. لا مرجع هنا، فالفحوص هي المقياس.

    يكمل من حيث توقف: التقرير المكتوب في out_csv لا يُعاد. ويسجّل زمن كل تقرير بالثواني.
    """
    import time

    from bayan.ingest.tadawul import FILINGS_CSV, TADAWUL_RAW

    filings = pd.read_csv(filings_csv or FILINGS_CSV, dtype={"ticker": str})
    filings = filings[filings.kind.isin(["annual", "quarter"])]
    out_csv = out_csv or INTERIM / "fields_all.csv"
    done = set(pd.read_csv(out_csv, dtype=str).file) if out_csv.exists() else set()
    for rec in filings.itertuples():
        if rec.file_en in done:
            continue
        path = TADAWUL_RAW / rec.ticker / rec.file_en
        if not path.exists():
            continue  # لم يُنزَّل بعد: يُقرأ في تشغيل لاحق
        base = {"ticker": rec.ticker, "kind": rec.kind, "fiscal_year": rec.fiscal_year,
                "fiscal_quarter": rec.fiscal_quarter, "published_at": rec.published_at, "file": rec.file_en}
        t0 = time.time()
        try:
            x = extract(path, cache_key=path.stem)
            row = {**base, **{k: x[k] for k in (*FIELDS, *(f"{f}_prev" for f in FIELDS), *BS_KEYS,
                                                "net_income_total", "nci", "unit", "engine")},
                   "balance": x["checks"]["balance"], "ni_check": x["checks"]["net_income"],
                   "eps_check": x["checks"]["eps"], "error": ""}
        except Exception as e:  # noqa: BLE001
            row = {**base, "error": str(e)[:200]}
        row["seconds"] = round(time.time() - t0, 1)
        pd.DataFrame([row]).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
        print(rec.ticker, rec.file_en, row.get("balance"), row.get("ni_check"), flush=True)
    return pd.read_csv(out_csv, dtype={"ticker": str})


def main() -> None:
    import sys

    if sys.argv[1:] == ["all"]:
        run_all()
        return
    # «pilot»: الدفعة التجريبية (40 شركة). «holdout» و«holdout2»: شركات لم تُستخدم في أي إصلاح، للقياس النزيه.
    # وسيط ثانٍ اختياري (v2...) لإعادة التشغيل في ملف منفصل بعد إصلاح
    if sys.argv[1:2] in (["pilot"], ["holdout"], ["holdout2"], ["holdout3"], ["holdout4"]):
        from bayan.ingest.tadawul import TADAWUL_RAW, load_filings

        name = sys.argv[1]
        tag = f"_{sys.argv[2]}" if len(sys.argv) > 2 else ""
        filings_csv = INTERIM / f"filings_{name}.csv"
        load_filings(TADAWUL_RAW / f"manifest_{name}.json").to_csv(filings_csv, index=False)
        run_all(filings_csv, INTERIM / f"fields_{name}{tag}.csv")
        return
    res = evaluate()
    res.to_csv(INTERIM / "fields_eval.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.drop(columns=["ticker"]).to_string(index=False))
    print("\nhit:", res.hit.mean().round(3), f"({res.hit.sum()}/{len(res)})")
    print(res.groupby("field").hit.mean().round(2).to_string())


if __name__ == "__main__":
    main()
