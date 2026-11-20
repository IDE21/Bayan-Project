"""Target definition and point-in-time guards.

The panel has one row per company and fiscal quarter, with at least:
    ticker, fiscal_year, fiscal_quarter (1-4), published_at (date), <metric>

For a report published for quarter Q, the label answers: will the metric for
quarter Q+1 exceed the metric for the same quarter one year earlier (Q-3) by
more than the threshold? The label is only known once the Q+1 report is out,
and every feature must be dated on or before the Q report's publication date.
"""

from __future__ import annotations

import pandas as pd

from bayan.config import TARGET_METRIC, TARGET_THRESHOLD

KEY = ["ticker", "fiscal_year", "fiscal_quarter"]


def _quarter_index(df: pd.DataFrame) -> pd.Series:
    return df["fiscal_year"] * 4 + (df["fiscal_quarter"] - 1)


def yoy_growth(prev: pd.Series, curr: pd.Series) -> pd.Series:
    """Growth of curr over prev. Uses |prev| so a smaller loss counts as growth.

    Undefined (NaN) when prev is zero or missing.
    """
    denom = prev.abs().where(prev != 0)
    return (curr - prev) / denom


def add_target(
    panel: pd.DataFrame,
    metric: str = TARGET_METRIC,
    threshold: float = TARGET_THRESHOLD,
) -> pd.DataFrame:
    """Return a copy of the panel with next-quarter label columns.

    Adds:
        next_growth   YoY growth of the next quarter's metric
        target        1 if next_growth > threshold, 0 if not, <NA> if unknown
        label_known_at  publication date of the next quarter's report
    """
    if panel.duplicated(KEY).any():
        raise ValueError("panel has duplicate (ticker, fiscal_year, fiscal_quarter) rows")

    df = panel.copy()
    df["_q"] = _quarter_index(df)
    lookup = df.set_index(["ticker", "_q"])

    def shifted(col: str, offset: int) -> pd.Series:
        idx = pd.MultiIndex.from_arrays([df["ticker"], df["_q"] + offset])
        return pd.Series(lookup[col].reindex(idx).to_numpy(), index=df.index)

    next_val = shifted(metric, 1)       # quarter Q+1
    base_val = shifted(metric, -3)      # same quarter as Q+1, one year earlier
    df["next_growth"] = yoy_growth(base_val, next_val)
    df["label_known_at"] = shifted("published_at", 1)
    df["target"] = (df["next_growth"] > threshold).astype("Int64")
    df.loc[df["next_growth"].isna(), "target"] = pd.NA
    return df.drop(columns="_q")


def assert_point_in_time(features: pd.DataFrame, as_of_col: str = "published_at",
                         feature_date_col: str = "feature_date") -> None:
    """Fail if any feature is dated after the report it is attached to."""
    late = features[features[feature_date_col] > features[as_of_col]]
    if not late.empty:
        raise ValueError(f"{len(late)} feature rows are dated after their report: "
                         f"{late[KEY].head().to_dict('records')}")
