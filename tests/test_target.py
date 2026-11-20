import pandas as pd
import pytest

from bayan.target import add_target, assert_point_in_time, yoy_growth


def make_panel(values, ticker="1120", start_year=2023):
    rows = []
    for i, v in enumerate(values):
        y, q = start_year + i // 4, i % 4 + 1
        rows.append({"ticker": ticker, "fiscal_year": y, "fiscal_quarter": q,
                     "published_at": pd.Timestamp(y, min(q * 3 + 1, 12), 15), "net_profit": v})
    return pd.DataFrame(rows)


def test_label_compares_next_quarter_with_same_quarter_last_year():
    # 2023 Q1..Q4 then 2024 Q1..Q2
    panel = make_panel([100, 100, 100, 100, 110, 104])
    out = add_target(panel, threshold=0.05).set_index(["fiscal_year", "fiscal_quarter"])
    # Row 2023Q4 predicts 2024Q1 (110) vs 2023Q1 (100): +10% -> 1
    assert out.loc[(2023, 4), "target"] == 1
    assert out.loc[(2023, 4), "next_growth"] == pytest.approx(0.10)
    # Row 2024Q1 predicts 2024Q2 (104) vs 2023Q2 (100): +4% -> 0
    assert out.loc[(2024, 1), "target"] == 0


def test_label_unknown_without_history_or_future():
    out = add_target(make_panel([100, 100, 100, 100, 110]))
    # 2023Q1 -> 2023Q2 needs 2022Q2, absent
    assert pd.isna(out.loc[0, "target"])
    # Last row has no next quarter
    assert pd.isna(out.iloc[-1]["target"])


def test_label_known_at_is_next_publication_date():
    panel = make_panel([100] * 5)
    out = add_target(panel)
    assert out.loc[3, "label_known_at"] == panel.loc[4, "published_at"]


def test_smaller_loss_counts_as_growth():
    g = yoy_growth(pd.Series([-100.0]), pd.Series([-50.0]))
    assert g.iloc[0] == pytest.approx(0.5)


def test_zero_base_is_undefined():
    assert pd.isna(yoy_growth(pd.Series([0.0]), pd.Series([10.0])).iloc[0])


def test_tickers_do_not_leak_into_each_other():
    a = make_panel([100] * 4, ticker="A")
    b = make_panel([100] * 4, ticker="B", start_year=2024)
    out = add_target(pd.concat([a, b], ignore_index=True))
    assert out["target"].isna().all()


def test_duplicate_rows_rejected():
    panel = make_panel([100, 100])
    with pytest.raises(ValueError):
        add_target(pd.concat([panel, panel]))


def test_point_in_time_guard():
    ok = pd.DataFrame({"ticker": ["A"], "fiscal_year": [2024], "fiscal_quarter": [1],
                       "published_at": [pd.Timestamp("2024-04-30")],
                       "feature_date": [pd.Timestamp("2024-04-30")]})
    assert_point_in_time(ok)
    late = ok.assign(feature_date=pd.Timestamp("2024-05-01"))
    with pytest.raises(ValueError):
        assert_point_in_time(late)
