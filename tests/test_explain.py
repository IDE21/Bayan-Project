import numpy as np
import pandas as pd

from bayan.explain.reasons import contributions, sentence, top_reasons
from bayan.models.walkforward import _xgb


def _fit():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"ni_yoy": rng.normal(size=300), "margin": rng.normal(size=300),
                      "sector_banks": rng.integers(0, 2, 300).astype(float)})
    y = (X.ni_yoy + 0.2 * rng.normal(size=300) > 0).astype(int)
    return _xgb().fit(X, y), X


def test_shap_values_sum_to_model_output():
    m, X = _fit()
    c = contributions(m, X)
    logit = np.log(m.predict_proba(X)[:, 1] / (1 - m.predict_proba(X)[:, 1]))
    assert np.allclose(c.sum(axis=1), logit, atol=1e-4)


def test_top_reason_is_the_driving_feature_in_plain_arabic():
    m, X = _fit()
    c = contributions(m, X)
    r = top_reasons(X.iloc[0], c.iloc[0], k=1)[0]
    assert r["feature"] == "ni_yoy"
    assert r["text"].startswith("صافي ربح هذا الربع")


def test_missing_values_and_other_sectors_give_no_sentence():
    assert sentence("ni_yoy", float("nan")) is None
    assert sentence("sector_banks", 0.0) is None
    assert sentence("sector_banks", 1.0) == "قطاع الشركة: البنوك"
    assert sentence("ni_yoy", -0.25) == "صافي ربح هذا الربع -25% عن الربع نفسه في السنة الماضية"
