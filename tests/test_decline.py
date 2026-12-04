import pandas as pd

from bayan.models.decline import decline_target


def test_decline_target_keeps_unknown_rows_unknown():
    feat = pd.DataFrame({"next_growth": [-0.5, -0.1, 0.3, float("nan")],
                         "target": pd.array([0, 0, 1, pd.NA], dtype="Int64")})
    t = decline_target(feat).target
    assert t.tolist()[:3] == [1, 0, 0]
    assert pd.isna(t.iloc[3])
