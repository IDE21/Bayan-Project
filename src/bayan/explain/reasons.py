"""شرح كل توقع: أهم ثلاثة أسباب بلغة مفهومة، من قيم SHAP لنموذج XGBoost.

قيم SHAP تُحسب بطريقة TreeSHAP الدقيقة المدمجة في XGBoost (`pred_contribs`)، فلا تحتاج
مكتبة إضافية. كل قيمة هي إسهام ميزة واحدة في لوغاريتم احتمال النمو لهذا الصف تحديدًا،
ومجموعها مع القيمة الأساسية يساوي توقع النموذج.

كل ميزة تُكتب جملةً من أرقام التقرير نفسه: صافي ربح الربع وإيراداته وأصوله، كما نُشرت
يوم التقرير. هكذا يرى المستخدم الرقم الذي دفع التوقع، لا اسم الميزة.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SECTORS_AR = {
    "banks": "البنوك", "capital_goods": "السلع الرأسمالية", "cement": "الأسمنت", "consumer": "الاستهلاكي",
    "energy": "الطاقة", "financials": "الخدمات المالية", "food": "الأغذية", "healthcare": "الرعاية الصحية",
    "insurance": "التأمين", "materials": "المواد الأساسية", "petrochemicals": "البتروكيماويات",
    "real_estate": "العقار", "retail": "التجزئة", "telecom": "الاتصالات", "transport": "النقل",
    "utilities": "المرافق", "utilities_energy": "المرافق والطاقة",
}


def _pct(x: float) -> str:
    return f"{x * 100:+.0f}%"


def sentence(feature: str, value: float) -> str | None:
    """جملة عربية تصف قيمة الميزة في هذا التقرير. None إن كانت القيمة ناقصة."""
    if feature.startswith("sector_"):
        return f"قطاع الشركة: {SECTORS_AR.get(feature[7:], feature[7:])}" if value == 1 else None
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    t = {
        "ni_yoy": "صافي ربح هذا الربع {p} عن الربع نفسه في السنة الماضية",
        "ni_qoq": "صافي ربح هذا الربع {p} عن الربع الذي قبله",
        "persist_growth": "لو تكرر ربح هذا الربع في الربع القادم، لكان {p} عن أساس المقارنة",
        "seasonal_growth": "الربع المماثل للقادم نما {p} في السنة الماضية",
        "ttm_growth": "ربح آخر 12 شهرًا {p} عن الـ12 شهرًا التي قبلها",
        "rev_yoy": "إيرادات هذا الربع {p} عن الربع نفسه في السنة الماضية",
        "rev_qoq": "إيرادات هذا الربع {p} عن الربع الذي قبله",
        "assets_yoy": "إجمالي الأصول {p} عن السنة الماضية",
    }
    if feature in t:
        return t[feature].format(p=_pct(value))
    if feature == "base_vs_ttm":
        return f"أساس المقارنة القادم يساوي {value:.1f} ضعف متوسط ربح الربع في آخر سنة"
    if feature == "margin":
        return f"هامش صافي الربح في هذا الربع {value * 100:.0f}%"
    if feature == "margin_change":
        if abs(value) < 0.005:
            return "هامش صافي الربح لم يتغير تقريبًا عن السنة الماضية"
        return f"هامش صافي الربح تغيّر {value * 100:+.0f} نقطة عن السنة الماضية"
    if feature == "roa":
        return f"العائد على الأصول في الربع {value * 100:.1f}%"
    if feature == "roe":
        return f"العائد على حقوق الملكية في الربع {value * 100:.1f}%"
    if feature == "leverage":
        return f"المطلوبات {value * 100:.0f}% من الأصول"
    if feature == "loss":
        return "الشركة خاسرة في هذا الربع" if value == 1 else "الشركة رابحة في هذا الربع"
    if feature == "fiscal_quarter":
        return f"التقرير للربع {'الأول الثاني الثالث الرابع'.split()[int(value) - 1]} من السنة"
    return None


def contributions(model, X: pd.DataFrame) -> pd.DataFrame:
    """قيم SHAP لكل صف وميزة، مع عمود `_base` للقيمة الأساسية (بلوغاريتم الاحتمال)."""
    import xgboost as xgb

    c = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    return pd.DataFrame(c, index=X.index, columns=[*X.columns, "_base"])


def top_reasons(row: pd.Series, contrib: pd.Series, k: int = 3) -> list[dict]:
    """أكبر k أسباب بالقيمة المطلقة، كل سبب بجملته واتجاهه. يتخطى الميزات الناقصة."""
    out = []
    for f in contrib.drop("_base").abs().sort_values(ascending=False).index:
        s = sentence(f, row[f])
        if s is None:
            continue
        out.append({"feature": f, "text": s, "shap": round(float(contrib[f]), 3),
                    "direction": "يرفع احتمال النمو" if contrib[f] > 0 else "يخفض احتمال النمو"})
        if len(out) == k:
            break
    return out


def explain_rows(model, X: pd.DataFrame, k: int = 3) -> list[dict]:
    """لكل صف: احتمال النمو وأهم k أسباب."""
    c = contributions(model, X)
    p = model.predict_proba(X)[:, 1]
    return [{"prob_growth": round(float(p[i]), 3), "reasons": top_reasons(X.iloc[i], c.iloc[i], k)}
            for i in range(len(X))]


def global_importance(model, X: pd.DataFrame) -> pd.Series:
    """متوسط |SHAP| لكل ميزة على صفوف X، مرتبًا تنازليًا."""
    return contributions(model, X).drop(columns="_base").abs().mean().sort_values(ascending=False)
