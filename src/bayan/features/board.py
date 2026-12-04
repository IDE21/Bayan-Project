"""ميزات من تقرير مجلس الإدارة العربي (المحاولة الثانية لبوابة النص).

تقرير المجلس سنوي، وفيه نقاش الإدارة للأداء والمخاطر والخطط، على خلاف إيضاحات القوائم
المالية المتكررة. لكل صف في الجدول نأخذ آخر تقرير مجلس نُشر في يوم نشر الصف أو قبله
(التاريخ من اسم الملف)، فلا يرى الصف تقريرًا لاحقًا. الميزات نفسها في text.py، مع كثافة
كلمات التوقع والخطط، وتغيّرها عن تقرير المجلس الذي قبله، وعمر التقرير بالأيام.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from bayan.config import RAW
from bayan.features.text import BASE, FLAGS, extract, normalize, text_stats

MANIFESTS = RAW / "tadawul"
OUTLOOK = [normalize(w) for w in ["نتوقع", "تتوقع", "المتوقع", "خطط", "الخطه", "المستقبل", "مستقبلا",
                                  "مشاريع جديده", "التوسع", "استراتيجيه"]]
B_BASE = [*BASE, "d_outlook"]
BOARD_FEATURES = ["b_has_text", *[f"b_{c}" for c in B_BASE],
                  *[f"b_{c}_chg" for c in B_BASE if c not in FLAGS], "b_age_days"]
_DATE = re.compile(r"_(\d{4}-\d{2}-\d{2})_\d{2}-\d{2}-\d{2}_(?:Ar|En)\.pdf$")


def board_files() -> pd.DataFrame:
    """تقارير المجلس العربية لكل شركة من قوائم الملفات المحفوظة، مع تاريخ النشر."""
    rows = []
    for f in sorted(MANIFESTS.glob("manifest*.json")):
        for ticker, rec in json.loads(f.read_text()).items():
            for row in rec["rows"]:
                if row and row[0] == "Board Report":
                    for c in row[1:]:
                        if c.endswith("_En.pdf"):
                            ar = c[: -len("En.pdf")] + "Ar.pdf"
                            rows.append((ticker, ar, pd.Timestamp(_DATE.search(ar).group(1))))
    return pd.DataFrame(rows, columns=["ticker", "file", "date"]).drop_duplicates(["ticker", "file"])


def board_stats(text: str | None) -> dict:
    s = text_stats(text)
    if text:
        words = max(len(re.findall(r"[ء-ي]{2,}", text)), 1)
        s["d_outlook"] = sum(text.count(w) for w in OUTLOOK) * 1000 / words
    else:
        s["d_outlook"] = np.nan
    return s


def _stats(path: str) -> dict:
    return board_stats(extract(Path(path)))


def board_table(workers: int = 8) -> pd.DataFrame:
    """ميزات كل تقرير مجلس، مرتبة بالشركة والتاريخ، مع التغيّر عن التقرير الذي قبله."""
    b = board_files()
    paths = [str(MANIFESTS / t / f) for t, f in zip(b.ticker, b.file)]
    exists = [Path(p).exists() for p in paths]
    b = b[exists].reset_index(drop=True)
    paths = [p for p, e in zip(paths, exists) if e]
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(workers) as ex:
            stats = list(ex.map(_stats, paths, chunksize=4))
    else:
        stats = [_stats(p) for p in paths]
    s = pd.DataFrame(stats).add_prefix("b_")
    b = pd.concat([b, s], axis=1).sort_values(["ticker", "date"]).reset_index(drop=True)
    prev = b.groupby("ticker")[[f"b_{c}" for c in B_BASE]].shift(1)
    for c in B_BASE:
        if c not in FLAGS:
            b[f"b_{c}_chg"] = b[f"b_{c}"] - prev[f"b_{c}"]
    return b


def build_board_features(panel: pd.DataFrame, table: pd.DataFrame | None = None) -> pd.DataFrame:
    """لكل صف: آخر تقرير مجلس منشور في يوم الصف أو قبله. لا تقرير = has_text صفر والباقي NaN."""
    table = board_table() if table is None else table
    left = panel[["ticker", "published_at"]].reset_index().sort_values("published_at")
    right = table.rename(columns={"date": "b_date"}).sort_values("b_date")
    m = pd.merge_asof(left, right, left_on="published_at", right_on="b_date", by="ticker",
                      direction="backward").set_index("index").reindex(panel.index)
    m["b_age_days"] = (m.published_at - m.b_date).dt.days
    m["b_has_text"] = m["b_has_text"].fillna(0.0)
    return m[BOARD_FEATURES].astype(float)
