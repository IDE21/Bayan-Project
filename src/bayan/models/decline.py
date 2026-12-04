"""الهدف البديل المسجّل مسبقًا: هل يتراجع صافي الربح في الربع القادم بأكثر من 20%؟

التعريف والقواعد في reports/target.md (قسم «هدف بديل مسجّل مسبقًا»). نفس الميزات والمعاملات
والتقسيم والتحقق المتدحرج في walkforward.py، والاختبار مقفل لا يقرؤه هذا الملف.

يكتب reports/decline_market.json.
"""

from __future__ import annotations

import json

import pandas as pd

from bayan.config import PROCESSED, ROOT
from bayan.features.numeric import build_features, feature_columns
from bayan.models.walkforward import BASELINES, bootstrap_auc_diff, metrics, split, walk_forward

DECLINE = -0.20


def decline_target(feat: pd.DataFrame, threshold: float = DECLINE) -> pd.DataFrame:
    """نفس الصفوف، والهدف 1 إن قل نمو الربع القادم عن العتبة. الصف غير المعروف يبقى غير معروف."""
    out = feat.copy()
    t = (out.next_growth < threshold).astype("Int64")
    out["target"] = t.where(out.target.notna())
    return out


def run(panel_name: str = "panel_market") -> dict:
    panel = pd.read_parquet(PROCESSED / f"{panel_name}.parquet")
    feat = decline_target(build_features(panel, strict=True))
    dev, val_qs = split(feat)
    pred = walk_forward(dev, val_qs, feature_columns(feat), threshold=DECLINE, sign=-1)
    m = metrics(pred)
    best = m.loc[list(BASELINES), "auc"].idxmax()
    return {"target": f"next_growth < {DECLINE}", "n_val": len(pred),
            "positive_rate": round(pred.target.astype(int).mean(), 3),
            "metrics": m.to_dict("index"), "best_baseline": best,
            "xgboost_vs_best": bootstrap_auc_diff(pred, "xgboost", best),
            "logistic_vs_best": bootstrap_auc_diff(pred, "logistic", best)}


def main() -> None:
    res = run()
    print(json.dumps(res, ensure_ascii=False, indent=1))
    (ROOT / "reports" / "decline_market.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
