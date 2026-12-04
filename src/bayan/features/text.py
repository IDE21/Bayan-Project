"""ميزات من النص العربي للتقرير المالي (بوابة النص: هل يضيف النص شيئًا فوق الأرقام؟).

لكل صف في الجدول نقرأ النسخة العربية من نفس التقرير الذي أُخذت منه أرقامه، فالنص منشور
يوم نشر الصف نفسه ولا يسبقه. الميزات:

- طول النص (لوغاريتم عدد الكلمات).
- كثافة كلمات كل فئة (لكل ألف كلمة): سلبية، إيجابية، مخاطر وعدم تأكد، انخفاض القيمة
  والمخصصات، قضايا ونزاعات، تمويل وسيولة.
- النبرة: (إيجابية - سلبية) / (إيجابية + سلبية).
- علامات: شك في الاستمرارية، رأي مراجع معدّل.
- تغيّر كل ما سبق عن تقرير الربع المماثل في السنة الماضية (نشر قبله دائمًا).

التقرير المصوّر بلا طبقة نص يأخذ NaN. الكلمات تُطابق بالجذع بعد تطبيع الحروف، لأن
العربية تلصق «ال» وحروف الجر والضمائر بالكلمة.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from bayan.config import INTERIM, RAW
from bayan.features.numeric import quarter_index

TADAWUL = RAW / "tadawul"
TEXT_CACHE = INTERIM / "text_ar"
OVERRIDES = TADAWUL / "ar_name_overrides.json"
MIN_AR_PER_PAGE = 50  # أقل من هذا لكل صفحة = تقرير مصوّر بلا نص

_DIACRITICS = re.compile(r"[ً-ْٰـ]")  # التشكيل والتطويل
_AR_WORD = re.compile(r"[ء-ي]{2,}")


def normalize(text: str) -> str:
    """تطبيع للمطابقة: أشكال الحروف الخاصة إلى العادية، بلا تشكيل، وتوحيد الألف والياء والتاء المربوطة."""
    t = unicodedata.normalize("NFKC", text)
    t = _DIACRITICS.sub("", t)
    t = re.sub("[أإآٱ]", "ا", t)
    return t.replace("ى", "ي").replace("ة", "ه")


LEXICON = {
    "negative": ["خساره", "خسائر", "انخفاض", "تراجع", "هبوط", "عجز", "تدني", "ضعف", "انكماش"],
    "positive": ["ارتفاع", "نمو", "زياده", "تحسن", "ارباح قياسيه", "توسع", "تعافي"],
    "uncertainty": ["مخاطر", "عدم التاكد", "غير مؤكد", "تقلبات", "احتمال", "تقديرات"],
    "impairment": ["الانخفاض في القيمه", "هبوط في القيمه", "اضمحلال", "مخصص", "ديون مشكوك"],
    "litigation": ["دعوي", "دعاوي", "قضايا", "قضيه", "نزاع", "غرامه", "غرامات", "مطالبات"],
    "funding": ["قروض", "قرض", "تمويل", "سيوله", "التزامات محتمله", "مرابحه"],
}
FLAGS = {
    "going_concern": ["شكوك جوهريه", "مبدا الاستمراريه", "قدره الشركه علي الاستمرار"],
    "modified_opinion": ["راي متحفظ", "الراي المتحفظ", "الامتناع عن ابداء الراي", "راي معارض"],
}
_LEX = {k: [normalize(w) for w in ws] for k, ws in LEXICON.items()}
_FLAGS = {k: [normalize(w) for w in ws] for k, ws in FLAGS.items()}
DENSITIES = list(LEXICON)
BASE = ["log_words", *[f"d_{k}" for k in DENSITIES], "tone", *FLAGS]
TEXT_FEATURES = ["has_text", *BASE, *[f"{c}_yoy" for c in BASE if c not in FLAGS]]


def ar_file(ticker: str, en_name: str, overrides: dict | None = None) -> Path:
    """مسار النسخة العربية من تقرير إنجليزي. أغلب الأسماء تختلف في اللاحقة فقط."""
    overrides = overrides if overrides is not None else _overrides()
    name = overrides.get(en_name) or en_name[: -len("En.pdf")] + "Ar.pdf"
    if isinstance(name, list):
        name = name[0]
    return TADAWUL / ticker / name


def _overrides() -> dict:
    return json.loads(OVERRIDES.read_text()) if OVERRIDES.exists() else {}


def extract(path: Path) -> str | None:
    """نص التقرير مطبَّعًا، مخزّنًا في data/interim/text_ar. None إن كان مصوّرًا أو تالفًا."""
    cache = TEXT_CACHE / (path.name + ".txt")
    if cache.exists():
        t = cache.read_text()
        return t or None
    import pymupdf

    try:
        doc = pymupdf.open(path)
        raw = "".join(p.get_text() for p in doc)
        pages = doc.page_count
    except Exception:
        raw, pages = "", 1
    t = normalize(raw)
    if len(re.findall(r"[ء-ي]", t)) < MIN_AR_PER_PAGE * max(pages, 1):
        t = ""
    TEXT_CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_text(t)
    return t or None


def text_stats(text: str | None) -> dict:
    """ميزات تقرير واحد من نصه المطبَّع."""
    if not text:
        return {"has_text": 0.0, **{c: np.nan for c in BASE}}
    words = len(_AR_WORD.findall(text))
    per_k = 1000 / max(words, 1)
    out = {"has_text": 1.0, "log_words": np.log1p(words)}
    for k, stems in _LEX.items():
        out[f"d_{k}"] = sum(text.count(s) for s in stems) * per_k
    pos, neg = out["d_positive"], out["d_negative"]
    out["tone"] = (pos - neg) / (pos + neg) if pos + neg else 0.0
    for k, stems in _FLAGS.items():
        out[k] = float(any(s in text for s in stems))
    return out


def _stats_for(args: tuple[str, str]) -> dict:
    return text_stats(extract(Path(args[0])))


def report_stats(panel: pd.DataFrame, workers: int = 8) -> pd.DataFrame:
    """ميزات كل تقرير في الجدول، صفًّا بصف. التقرير العربي غير الموجود يأخذ has_text=0."""
    ov = _overrides()
    paths = [str(ar_file(t, f, ov)) for t, f in zip(panel.ticker, panel.file)]
    todo = sorted({p for p in paths if Path(p).exists()})
    if workers > 1 and any(not (TEXT_CACHE / (Path(p).name + ".txt")).exists() for p in todo):
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(workers) as ex:
            stats = dict(zip(todo, ex.map(_stats_for, [(p, "") for p in todo], chunksize=8)))
    else:
        stats = {p: _stats_for((p, "")) for p in todo}
    empty = text_stats(None)
    return pd.DataFrame([stats.get(p, empty) for p in paths], index=panel.index)


def build_text_features(panel: pd.DataFrame, workers: int = 8) -> pd.DataFrame:
    """ميزات النص لكل صف، مع تغيّرها عن الربع المماثل في السنة الماضية."""
    s = report_stats(panel, workers)
    key = pd.MultiIndex.from_arrays([panel.ticker.to_numpy(), quarter_index(panel).to_numpy()])
    prev_key = pd.MultiIndex.from_arrays([panel.ticker.to_numpy(), quarter_index(panel).to_numpy() - 4])
    indexed = s.set_axis(key)
    indexed = indexed[~indexed.index.duplicated()]
    prev = indexed.reindex(prev_key).set_axis(s.index)
    # المقارنة السنوية لا تُستخدم إلا إن نُشر تقرير السنة الماضية قبل هذا التقرير
    pub = panel.published_at.set_axis(key)
    pub = pub[~pub.index.duplicated()].reindex(prev_key).to_numpy()
    known = pd.notna(pub) & (pub < panel.published_at.to_numpy())
    out = s.copy()
    for c in BASE:
        if c in FLAGS:
            continue
        out[f"{c}_yoy"] = np.where(known, s[c] - prev[c], np.nan)
    return out[TEXT_FEATURES]
