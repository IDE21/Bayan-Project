import numpy as np
import pandas as pd

import bayan.features.text as tx


def test_normalize_unifies_letters_and_shaped_glyphs():
    # «الشركة» بأشكال الحروف الخاصة كما تخرج من بعض ملفات PDF
    shaped = "ﺍﻟﺷﺮﻛﺔ"
    assert tx.normalize(shaped) == "الشركه"
    assert tx.normalize("إجماليّ الأرباح") == "اجمالي الارباح"


def test_text_stats_counts_stems_per_thousand_words():
    text = tx.normalize("انخفاض الأرباح بسبب خسائر وارتفاع المصاريف " + "كلمه " * 94)  # 100 كلمة
    s = tx.text_stats(text)
    assert s["has_text"] == 1.0
    assert np.isclose(s["d_negative"], 2 * 1000 / 100)   # انخفاض، خسائر
    assert np.isclose(s["d_positive"], 1 * 1000 / 100)   # ارتفاع
    assert np.isclose(s["tone"], (10 - 20) / 30)


def test_scanned_report_has_no_text_features():
    s = tx.text_stats(None)
    assert s["has_text"] == 0.0 and np.isnan(s["d_negative"])


def test_yoy_change_uses_only_earlier_report(monkeypatch):
    panel = pd.DataFrame({
        "ticker": ["1120"] * 3, "fiscal_year": [2023, 2024, 2025], "fiscal_quarter": [1, 1, 1],
        "published_at": pd.to_datetime(["2023-05-01", "2024-05-01", "2025-05-01"]),
        "file": ["a_En.pdf", "b_En.pdf", "c_En.pdf"]})
    words = {0: 100.0, 1: 300.0, 2: 200.0}

    def fake(p, workers=1):
        rows = [dict(tx.text_stats(None), has_text=1.0, log_words=np.log1p(words[i])) for i in range(3)]
        return pd.DataFrame(rows, index=p.index)

    monkeypatch.setattr(tx, "report_stats", fake)
    f = tx.build_text_features(panel)
    assert np.isnan(f.log_words_yoy.iloc[0])
    assert np.isclose(f.log_words_yoy.iloc[1], np.log1p(300) - np.log1p(100))
    assert np.isclose(f.log_words_yoy.iloc[2], np.log1p(200) - np.log1p(300))
