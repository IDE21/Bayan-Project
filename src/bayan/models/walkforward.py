"""خطوط الأساس والنماذج بتحقق زمني متدحرج (الأسبوع 5).

التقسيم:
- الاختبار: آخر TEST_QUARTERS أرباع لها هدف. مقفل حتى المرحلة 4، ولا يقرؤه هذا الملف.
- التحقق: الأرباع الثمانية قبل الاختبار. لكل ربع منها نتنبأ بصفوفه بنموذج دُرّب على كل
  صف كانت إجابته معروفة قبل أول تقرير في ذلك الربع (`label_available_at`).

خطوط الأساس الثلاثة لا تتعلم شيئًا، وتُقاس على نفس الصفوف:
1. اتجاه هذا الربع: الربع القادم ينمو إن نما هذا الربع عن مماثله.
2. اتجاه الربع المماثل في السنة الماضية.
3. الثبات: الربع القادم مثل هذا الربع، فنقارنه بأساس المقارنة القادم.

يكتب reports/baselines.json، ويسجّل كل تشغيل في MLflow (mlruns/mlflow.db، محلي ولا يُرفع).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bayan.config import PROCESSED, ROOT, TARGET_THRESHOLD, TEST_QUARTERS
from bayan.features.numeric import build_features, feature_columns, quarter_index

VAL_QUARTERS = 8
BASELINES = {"trend_now": "ni_yoy", "trend_last_year": "seasonal_growth", "persistence": "persist_growth"}
SEED = 7


def split(feat: pd.DataFrame) -> tuple[pd.DataFrame, list[int]]:
    """صفوف التطوير (بلا الاختبار) وأرقام أرباع التحقق."""
    lab = feat[feat.target.notna()].copy()
    lab["_q"] = quarter_index(lab)
    qs = sorted(lab._q.unique())
    test = set(qs[-TEST_QUARTERS:])
    dev = lab[~lab._q.isin(test)]
    return dev, qs[-TEST_QUARTERS - VAL_QUARTERS:-TEST_QUARTERS]


def _xgb():
    from xgboost import XGBClassifier
    # عيّنة صغيرة: أشجار ضحلة، وتعلم بطيء، وعيّنات جزئية. لا ضبط للمعاملات في هذه المرحلة
    return XGBClassifier(n_estimators=300, max_depth=2, learning_rate=0.03, subsample=0.8,
                         colsample_bytree=0.8, min_child_weight=3, reg_lambda=2.0,
                         random_state=SEED, n_jobs=1, eval_metric="logloss")


def _logit():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.3, max_iter=2000))


MODELS = {"logistic": _logit, "xgboost": _xgb}


def walk_forward(dev: pd.DataFrame, val_qs: list[int], cols: list[str],
                 threshold: float = TARGET_THRESHOLD, sign: int = 1) -> pd.DataFrame:
    """توقعات كل نموذج وخط أساس لصفوف التحقق، ربعًا ربعًا.

    sign=-1 لهدف التراجع: درجة خط الأساس سالب النمو، والتوقع موجب إن قل النمو عن العتبة.
    """
    out = []
    for vq in val_qs:
        val = dev[dev._q == vq]
        start = val.published_at.min()
        train = dev[dev.label_available_at < start]
        y = train.target.astype(int)
        rec = val[["ticker", "fiscal_year", "fiscal_quarter", "_q", "target"]].copy()
        rec["n_train"] = len(train)
        for name, col in BASELINES.items():
            # الدرجة هي النمو نفسه، والتوقع موجب إن تجاوز العتبة. الناقص يأخذ العتبة (لا رأي)
            s = (sign * val[col]).fillna(sign * threshold)
            rec[name] = s.to_numpy()
            rec[f"{name}_pred"] = (s > sign * threshold).astype(int).to_numpy()
        for name, make in MODELS.items():
            m = make().fit(train[cols], y)
            p = m.predict_proba(val[cols])[:, 1]
            rec[name] = p
            rec[f"{name}_pred"] = (p > 0.5).astype(int)
        rec["base_rate"] = y.mean()
        rec["base_rate_pred"] = int(y.mean() > 0.5)
        out.append(rec)
    return pd.concat(out, ignore_index=True)


SCORERS = ["base_rate", *BASELINES, *MODELS]


def metrics(pred: pd.DataFrame) -> pd.DataFrame:
    y = pred.target.astype(int)
    rows = {}
    for name in SCORERS:
        r = {"auc": roc_auc_score(y, pred[name]) if pred[name].nunique() > 1 else 0.5,
             "f1": f1_score(y, pred[f"{name}_pred"], zero_division=0),
             "accuracy": accuracy_score(y, pred[f"{name}_pred"])}
        if name in MODELS:
            r["brier"] = brier_score_loss(y, pred[name])
        rows[name] = r
    return pd.DataFrame(rows).T.round(3)


def bootstrap_auc_diff(pred: pd.DataFrame, a: str, b: str, n: int = 2000) -> dict:
    """فترة ثقة 95% لفرق AUC بين a وb، بإعادة سحب الشركات (الصفوف داخل الشركة مترابطة)."""
    rng = np.random.default_rng(SEED)
    tickers = pred.ticker.unique()
    groups = {t: pred.index[pred.ticker == t].to_numpy() for t in tickers}
    diffs = []
    for _ in range(n):
        idx = np.concatenate([groups[t] for t in rng.choice(tickers, len(tickers))])
        s = pred.loc[idx]
        if s.target.nunique() < 2:
            continue
        y = s.target.astype(int)
        diffs.append(roc_auc_score(y, s[a]) - roc_auc_score(y, s[b]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    y = pred.target.astype(int)
    return {"diff": round(roc_auc_score(y, pred[a]) - roc_auc_score(y, pred[b]), 3),
            "ci95": [round(lo, 3), round(hi, 3)]}


def run(strict: bool = True, panel_name: str = "panel") -> dict:
    panel = pd.read_parquet(PROCESSED / f"{panel_name}.parquet")
    feat = build_features(panel, strict=strict)
    dev, val_qs = split(feat)
    cols = feature_columns(feat)
    pred = walk_forward(dev, val_qs, cols)
    m = metrics(pred)
    best = m.loc[list(BASELINES), "auc"].idxmax()
    return {"strict": strict, "n_val": len(pred), "positive_rate": round(pred.target.astype(int).mean(), 3),
            "val_quarters": [f"{q // 4}Q{q % 4 + 1}" for q in val_qs],
            "train_size": [int(pred.n_train.min()), int(pred.n_train.max())],
            "metrics": m.to_dict("index"), "best_baseline": best,
            "xgboost_vs_best": bootstrap_auc_diff(pred, "xgboost", best),
            "logistic_vs_best": bootstrap_auc_diff(pred, "logistic", best),
            "features": cols, "_pred": pred}


def _log_mlflow(res: dict) -> None:
    import mlflow
    (ROOT / "mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlruns' / 'mlflow.db'}")
    mlflow.set_experiment("bayan-week5-baselines")
    for name, r in res["metrics"].items():
        with mlflow.start_run(run_name=f"{name}-{'strict' if res['strict'] else 'lenient'}"):
            mlflow.log_params({"model": name, "strict_pit": res["strict"], "val_quarters": VAL_QUARTERS})
            mlflow.log_metrics({k: v for k, v in r.items() if pd.notna(v)})


def main() -> None:
    import sys

    market = sys.argv[1:] == ["market"]
    name, sfx = ("panel_market", "_market") if market else ("panel", "")
    results = {}
    for strict in (True, False):
        res = run(strict, name)
        if not market:
            _log_mlflow(res)
        key = "strict" if strict else "lenient"
        res.pop("_pred").to_csv(PROCESSED / f"val_predictions{sfx}_{key}.csv", index=False)
        results[key] = res
        print(key, "| n =", res["n_val"], "| best baseline:", res["best_baseline"])
        print(pd.DataFrame(res["metrics"]).T.to_string())
        print("xgboost - best:", res["xgboost_vs_best"], "| logistic - best:", res["logistic_vs_best"])
    (ROOT / "reports" / f"baselines{sfx}.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
