import numpy as np
import pandas as pd

from bayan.features.board import BOARD_FEATURES, build_board_features


def _table():
    return pd.DataFrame({
        "ticker": ["1120", "1120"], "file": ["a_Ar.pdf", "b_Ar.pdf"],
        "date": pd.to_datetime(["2024-03-10", "2025-03-10"]),
        **{c: [np.nan, np.nan] for c in BOARD_FEATURES if c != "b_age_days"},
    }).assign(b_has_text=[1.0, 1.0], b_log_words=[9.0, 10.0], b_log_words_chg=[np.nan, 1.0])


def test_row_sees_only_board_report_published_before_it():
    panel = pd.DataFrame({"ticker": ["1120"] * 4,
                          "published_at": pd.to_datetime(["2024-02-01", "2024-05-01", "2025-03-10", "2025-05-01"])})
    f = build_board_features(panel, _table())
    assert f.b_has_text.tolist() == [0.0, 1.0, 1.0, 1.0]
    assert np.isnan(f.b_log_words.iloc[0])
    assert f.b_log_words.tolist()[1:] == [9.0, 10.0, 10.0]      # يوم النشر نفسه مسموح
    assert f.b_age_days.tolist()[1:] == [52.0, 0.0, 52.0]


def test_other_company_board_report_is_not_used():
    panel = pd.DataFrame({"ticker": ["2010"], "published_at": pd.to_datetime(["2025-05-01"])})
    f = build_board_features(panel, _table())
    assert f.b_has_text.iloc[0] == 0.0 and np.isnan(f.b_log_words.iloc[0])
