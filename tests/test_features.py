import numpy as np
import pandas as pd

from bayan.features.numeric import build_features, growth
from bayan.models.walkforward import split, walk_forward
from bayan.target import add_target


def _panel(n_years=4, ticker="1120", filled_at=None):
    rows = []
    for y in range(2022, 2022 + n_years):
        for q in range(1, 5):
            rows.append({"ticker": ticker, "fiscal_year": y, "fiscal_quarter": q,
                         "published_at": pd.Timestamp(y, 3 * q, 28) + pd.Timedelta(days=30),
                         "filled": "", "manual": "",
                         "revenue": 1000.0 + 10 * q + 50 * (y - 2022),
                         "net_income": 100.0 + q + 10 * (y - 2022) * (1 if q % 2 else -1),
                         "total_assets": 5000.0, "total_equity": 2000.0, "total_liabilities": 3000.0})
    p = pd.DataFrame(rows)
    if filled_at:
        p.loc[(p.fiscal_year == filled_at[0]) & (p.fiscal_quarter == filled_at[1]), "filled"] = "net_income"
    return add_target(p)


def test_growth_uses_abs_and_clips():
    assert np.isclose(growth(-50, -100), 0.5)          # خسارة أصغر = نمو
    assert np.isnan(growth(10, 0))
    assert growth(1e6, 1) == 5.0


def test_filled_value_hidden_until_next_year_report():
    p = _panel(filled_at=(2022, 4))
    strict = build_features(p).set_index(["fiscal_year", "fiscal_quarter"])
    lenient = build_features(p, strict=False).set_index(["fiscal_year", "fiscal_quarter"])
    # صف 2023 الربع الرابع يقارن بالربع الرابع 2022، والرقم المكمّل عُرف معه: مسموح
    assert pd.notna(strict.loc[(2023, 4), "ni_yoy"])
    # صف 2023 الربع الأول يحتاج الربع الرابع 2022 (ni_qoq)، ولم يُعرف بعد
    assert pd.isna(strict.loc[(2023, 1), "ni_qoq"]) and pd.notna(lenient.loc[(2023, 1), "ni_qoq"])
    # الإجابة التي تعتمد على رقم مكمّل لا تُعدّ معروفة قبل نشره المتأخر
    late = build_features(_panel(filled_at=(2023, 4))).set_index(["fiscal_year", "fiscal_quarter"])
    assert late.loc[(2023, 3), "label_available_at"] == late.loc[(2024, 4), "published_at"]
    assert late.loc[(2023, 2), "label_available_at"] == late.loc[(2023, 3), "published_at"]


def test_walk_forward_trains_only_on_known_labels():
    p = pd.concat([_panel(ticker=t) for t in ("1120", "2010", "4190")], ignore_index=True)
    p["net_income"] += np.random.default_rng(0).normal(0, 20, len(p))
    p = add_target(p.drop(columns=["next_growth", "label_known_at", "target"]))
    feat = build_features(p)
    dev, val_qs = split(feat)
    assert dev._q.max() < feat.assign(_q=feat.fiscal_year * 4 + feat.fiscal_quarter - 1)[feat.target.notna()]._q.max()
    pred = walk_forward(dev, val_qs[-2:], ["ni_yoy", "persist_growth", "roa"])
    for vq in val_qs[-2:]:
        start = dev[dev._q == vq].published_at.min()
        assert pred[pred._q == vq].n_train.iloc[0] == (dev.label_available_at < start).sum()


def test_new_features_do_not_see_future_quarters():
    p = _panel(n_years=5)
    base = build_features(p).set_index(["fiscal_year", "fiscal_quarter"])
    later = p.copy()
    later.loc[later.fiscal_year >= 2025, "net_income"] *= -7  # نغيّر المستقبل فقط
    moved = build_features(add_target(later.drop(columns=["target", "next_growth", "label_known_at"],
                                                 errors="ignore"))).set_index(["fiscal_year", "fiscal_quarter"])
    cols = ["ni_volatility", "direction_persistence", "seasonal_growth_2y", "seasonal_agree"]
    before = base.loc[base.index.get_level_values(0) <= 2024, cols]
    after = moved.loc[moved.index.get_level_values(0) <= 2024, cols]
    pd.testing.assert_frame_equal(before, after)
    assert before.loc[(2024, 4)].notna().all()  # بعد ثلاث سنوات تتوفر كل الميزات الجديدة
