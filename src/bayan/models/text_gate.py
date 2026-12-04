"""بوابة النص العربي: هل تضيف ميزات النص شيئًا فوق الأرقام؟ على التحقق فقط.

نفس التقسيم والتحقق المتدحرج في walkforward.py، والاختبار مقفل. نقارن ثلاث مجموعات ميزات:
الأرقام وحدها، والأرقام مع النص، والنص وحده (مع الربع). الشرط في الخطة: فرق AUC بين
«الأرقام+النص» و«الأرقام» بفترة ثقة لا تشمل الصفر.

يكتب reports/text_gate_market.json.
"""

from __future__ import annotations

import json

import pandas as pd

from bayan.config import PROCESSED, ROOT
from bayan.features.numeric import build_features, feature_columns
from bayan.features.text import TEXT_FEATURES, build_text_features
from bayan.models.walkforward import bootstrap_auc_diff, metrics, split, walk_forward

SETS = ("numbers", "numbers_text", "text_only")


def feature_sets(feat: pd.DataFrame) -> dict[str, list[str]]:
    num = [c for c in feature_columns(feat) if c not in TEXT_FEATURES]
    return {"numbers": num, "numbers_text": num + TEXT_FEATURES,
            "text_only": TEXT_FEATURES + ["fiscal_quarter"]}


def run(panel_name: str = "panel_market") -> dict:
    panel = pd.read_parquet(PROCESSED / f"{panel_name}.parquet")
    feat = pd.concat([build_features(panel, strict=True), build_text_features(panel)], axis=1)
    dev, val_qs = split(feat)
    preds = {name: walk_forward(dev, val_qs, cols) for name, cols in feature_sets(feat).items()}
    base = preds["numbers"]
    joined = base[["ticker", "fiscal_year", "fiscal_quarter", "target", "persistence"]].copy()
    for name, p in preds.items():
        for m in ("xgboost", "logistic"):
            joined[f"{m}_{name}"] = p[m].to_numpy()
    res = {"n_val": len(base), "text_coverage_val": round(float(dev[dev._q.isin(val_qs)].has_text.mean()), 3),
           "metrics": {name: metrics(p).loc[["xgboost", "logistic", "persistence"]].to_dict("index")
                       for name, p in preds.items()}}
    res["diffs"] = {
        f"{m}: numbers_text - numbers": bootstrap_auc_diff(joined, f"{m}_numbers_text", f"{m}_numbers")
        for m in ("xgboost", "logistic")}
    res["diffs"].update({
        f"{m}: text_only - persistence": bootstrap_auc_diff(joined, f"{m}_text_only", "persistence")
        for m in ("xgboost", "logistic")})
    res["diffs"]["xgboost: numbers_text - persistence"] = bootstrap_auc_diff(
        joined, "xgboost_numbers_text", "persistence")
    return res


def main() -> None:
    res = run()
    print(json.dumps(res, ensure_ascii=False, indent=1))
    (ROOT / "reports" / "text_gate_market.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
