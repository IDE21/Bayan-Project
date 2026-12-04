"""فتح الاختبار المقفل مرة واحدة، للهدفين معًا كما سُجّل في reports/target.md.

الاختبار هو آخر TEST_QUARTERS أرباع لها هدف. نتنبأ بها بالتحقق المتدحرج نفسه: لكل ربع
نموذج دُرّب على كل صف كانت إجابته معروفة قبل أول تقرير في ذلك الربع. الميزات والمعاملات
والعتبات كما هي بلا أي تعديل، وخط الأساس المقارَن هو الذي اختاره التحقق (الثبات للهدفين)،
لا الأفضل على الاختبار.

يرفض التشغيل إن كانت النتيجة مكتوبة من قبل، فالاختبار يُفتح مرة واحدة فقط.
يكتب reports/test_result.json.
"""

from __future__ import annotations

import json
import sys

import pandas as pd

from bayan.config import PROCESSED, ROOT, TEST_QUARTERS
from bayan.features.numeric import build_features, feature_columns, quarter_index
from bayan.models.decline import DECLINE, decline_target
from bayan.models.walkforward import bootstrap_auc_diff, metrics, walk_forward

OUT = ROOT / "reports" / "test_result.json"
COMPARATOR = "persistence"   # خط الأساس الأفضل على التحقق للهدفين


def evaluate(feat: pd.DataFrame, **kw) -> dict:
    lab = feat[feat.target.notna()].copy()
    lab["_q"] = quarter_index(lab)
    test_qs = sorted(lab._q.unique())[-TEST_QUARTERS:]
    pred = walk_forward(lab, test_qs, feature_columns(feat), **kw)
    m = metrics(pred)
    return {"n_test": len(pred), "companies": int(pred.ticker.nunique()),
            "positive_rate": round(pred.target.astype(int).mean(), 3),
            "test_quarters": [f"{q // 4}Q{q % 4 + 1}" for q in test_qs],
            "metrics": m.to_dict("index"),
            "xgboost_vs_persistence": bootstrap_auc_diff(pred, "xgboost", COMPARATOR),
            "logistic_vs_persistence": bootstrap_auc_diff(pred, "logistic", COMPARATOR)}


def run(panel_name: str = "panel_market") -> dict:
    feat = build_features(pd.read_parquet(PROCESSED / f"{panel_name}.parquet"), strict=True)
    return {"growth_over_5pct": evaluate(feat),
            "decline_over_20pct": evaluate(decline_target(feat), threshold=DECLINE, sign=-1)}


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT.name} موجود: الاختبار فُتح من قبل ولا يُفتح مرة ثانية.")
    res = run()
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
