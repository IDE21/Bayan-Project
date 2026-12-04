"""شرح توقعات آخر ربع تحقق، ومتوسط أهمية الميزات.

النموذج يُدرَّب كما في التحقق المتدحرج: على كل صف عُرفت إجابته قبل أول تقرير في آخر ربع
تحقق، ثم تُشرح توقعات ذلك الربع. الاختبار مقفل ولا يُقرأ.

يكتب:
- reports/explain_market.json: الأهمية المجمّعة ونسب الأسباب (نسب فقط، بلا أرقام شركات).
- data/processed/explanations_market.json: شرح كل صف (محلي ولا يُرفع، فيه أرقام شركات).
"""

from __future__ import annotations

import json
from collections import Counter

import pandas as pd

from bayan.config import PROCESSED, ROOT
from bayan.explain.reasons import explain_rows, global_importance
from bayan.features.numeric import build_features, feature_columns
from bayan.models.walkforward import _xgb, split


def run(panel_name: str = "panel_market") -> dict:
    panel = pd.read_parquet(PROCESSED / f"{panel_name}.parquet")
    feat = build_features(panel, strict=True)
    dev, val_qs = split(feat)
    cols = feature_columns(feat)
    val = dev[dev._q == val_qs[-1]]
    train = dev[dev.label_available_at < val.published_at.min()]
    model = _xgb().fit(train[cols], train.target.astype(int))
    rows = explain_rows(model, val[cols])
    for r, (_, v) in zip(rows, val.iterrows()):
        r.update(ticker=v.ticker, fiscal_year=int(v.fiscal_year), fiscal_quarter=int(v.fiscal_quarter),
                 actual=int(v.target))
    imp = global_importance(model, val[cols])
    top1 = Counter(r["reasons"][0]["feature"] for r in rows if r["reasons"])
    agg = {"quarter": f"{val_qs[-1] // 4}Q{val_qs[-1] % 4 + 1}", "n_rows": len(rows), "n_train": len(train),
           "mean_abs_shap": imp.round(4).head(12).to_dict(),
           "top_reason_share": {k: round(v / len(rows), 3) for k, v in top1.most_common(8)}}
    (PROCESSED / "explanations_market.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    (ROOT / "reports" / "explain_market.json").write_text(json.dumps(agg, ensure_ascii=False, indent=1))
    return agg


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=1))
