"""ميزات رقمية لكل صف في الجدول، معروفة كلها يوم نشر تقريره.

كل ميزة تُبنى من أرباع الشركة نفسها حتى الربع الحالي. والقاعدة الصارمة: الرقم لا يدخل
الميزة إلا إن كان منشورًا يوم نشر التقرير. الرقم المكمّل من عمود المقارنة (`filled`)
لم يُعرف إلا مع تقرير السنة التالية، فتاريخ توفّره تاريخ نشر الربع نفسه بعد أربعة أرباع.

strict=False يتجاهل هذه القاعدة، ويُستخدم فقط لقياس أثرها.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from bayan.config import COMPANIES_CSV, TARGET_METRIC
from bayan.target import KEY

FIELDS = ("revenue", "net_income", "total_assets", "total_equity", "total_liabilities")
CLIP = 5.0  # النمو المقصوص: خسارة صغيرة تقلب النسبة إلى آلاف


def quarter_index(df: pd.DataFrame) -> pd.Series:
    return df.fiscal_year * 4 + df.fiscal_quarter - 1


def growth(cur, prev):
    """نمو cur على prev بالقيمة المطلقة للمقام، مقصوصًا. NaN إن كان المقام صفرًا أو ناقصًا."""
    cur, prev = np.asarray(cur, float), np.asarray(prev, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = (cur - prev) / np.where(prev == 0, np.nan, np.abs(prev))
    return np.clip(g, -CLIP, CLIP)


def _ratio(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return a / np.where(b == 0, np.nan, b)


class _History:
    """قيم شركة واحدة حسب رقم الربع، مع تاريخ توفّر كل قيمة."""

    def __init__(self, panel: pd.DataFrame):
        p = panel.assign(_q=quarter_index(panel)).set_index(["ticker", "_q"])
        self.pub = p.published_at
        self.values = {f: p[f] for f in FIELDS}
        # تاريخ توفّر الرقم: تاريخ نشره، أو تاريخ نشر نفس الربع في السنة التالية إن كان مكمّلًا
        later = self.pub.copy()
        later.index = pd.MultiIndex.from_arrays([later.index.get_level_values(0),
                                                 later.index.get_level_values(1) - 4])
        later = later.reindex(p.index)
        self.avail = {}
        for f in FIELDS:
            filled = p.filled.fillna("").str.split().map(lambda w, f=f: f in w)
            self.avail[f] = self.pub.where(~filled, later)

    def get(self, field, tickers, qs, as_of, strict=True):
        idx = pd.MultiIndex.from_arrays([tickers, qs])
        v = self.values[field].reindex(idx).to_numpy(float)
        if strict:
            a = self.avail[field].reindex(idx).to_numpy()
            ok = pd.notna(a) & (a <= as_of)
            v = np.where(ok, v, np.nan)
        return v


def build_features(panel: pd.DataFrame, strict: bool = True) -> pd.DataFrame:
    """جدول الميزات: صف لكل صف في الجدول، مع المفتاح والهدف وتاريخ توفّر الإجابة."""
    h = _History(panel)
    t = panel.ticker.to_numpy()
    q = quarter_index(panel).to_numpy()
    as_of = panel.published_at.to_numpy()

    def v(field, lag):
        return h.get(field, t, q - lag, as_of, strict)

    ni = {k: v("net_income", k) for k in range(12)}
    rev = {k: v("revenue", k) for k in (0, 1, 4)}
    assets, equity, liab = v("total_assets", 0), v("total_equity", 0), v("total_liabilities", 0)
    ttm = ni[0] + ni[1] + ni[2] + ni[3]
    ttm_prev = ni[4] + ni[5] + ni[6] + ni[7]

    f = pd.DataFrame(index=panel.index)
    f["ni_yoy"] = growth(ni[0], ni[4])                 # اتجاه هذا الربع
    f["ni_qoq"] = growth(ni[0], ni[1])
    f["persist_growth"] = growth(ni[0], ni[3])         # لو جاء الربع القادم مثل هذا الربع
    f["seasonal_growth"] = growth(ni[3], ni[7])        # اتجاه الربع المماثل في السنة الماضية
    f["ttm_growth"] = growth(ttm, ttm_prev)
    f["base_vs_ttm"] = _ratio(ni[3], np.abs(ttm) / 4)  # ضعف أساس المقارنة القادم
    f["rev_yoy"] = growth(rev[0], rev[4])
    f["rev_qoq"] = growth(rev[0], rev[1])
    f["margin"] = np.clip(_ratio(ni[0], rev[0]), -CLIP, CLIP)
    f["margin_change"] = f.margin - np.clip(_ratio(ni[4], rev[4]), -CLIP, CLIP)
    f["roa"] = _ratio(ni[0], assets)
    f["roe"] = np.clip(_ratio(ni[0], equity), -CLIP, CLIP)
    f["leverage"] = _ratio(liab, assets)
    f["assets_yoy"] = growth(assets, v("total_assets", 4))
    f["loss"] = (ni[0] < 0).astype(float)
    # التذبذب: هل أرباح الشركة مستقرة (الثبات يكفي) أم متقلبة؟
    last8 = np.column_stack([ni[k] for k in range(8)])
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        enough = np.sum(~np.isnan(last8), axis=1) >= 6
        cv = np.nanstd(last8, axis=1) / np.where(np.nanmean(np.abs(last8), axis=1) == 0, np.nan,
                                                np.nanmean(np.abs(last8), axis=1))
    f["ni_volatility"] = np.where(enough, np.clip(cv, 0, CLIP), np.nan)
    # كم مرة استمر اتجاه النمو السنوي من ربع لربع في السنة الماضية (0 = يتقلب دائمًا، 1 = يستمر دائمًا)
    dirs = [np.sign(ni[k] - ni[k + 4]) for k in range(5)]
    same = np.column_stack([np.where(np.isnan(dirs[k]) | np.isnan(dirs[k + 1]), np.nan,
                                     (dirs[k] == dirs[k + 1]).astype(float)) for k in range(4)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        f["direction_persistence"] = np.where(np.sum(~np.isnan(same), axis=1) >= 3, np.nanmean(same, axis=1), np.nan)
    # الموسمية على سنتين: الربع المماثل قبل سنتين، وهل اتفقت السنتان
    f["seasonal_growth_2y"] = growth(ni[7], ni[11])
    f["seasonal_agree"] = np.where(np.isnan(f.seasonal_growth) | np.isnan(f.seasonal_growth_2y), np.nan,
                                   (np.sign(f.seasonal_growth) == np.sign(f.seasonal_growth_2y)).astype(float))
    sector = panel.ticker.map(sector_map())
    for s in sorted(sector.dropna().unique()):
        f[f"sector_{s}"] = (sector == s).astype(float)

    out = pd.concat([panel[KEY + ["published_at", "label_known_at", "target", "next_growth"]], f], axis=1)
    out["label_available_at"] = _label_available(panel, h)
    return out


def sector_map() -> pd.Series:
    """قطاع كل شركة من كل قوائم الشركات (الأصلية والعينات). أول ظهور هو المعتمد."""
    files = [COMPANIES_CSV, *sorted(COMPANIES_CSV.parent.glob("companies_*.csv"))]
    all_ = pd.concat([pd.read_csv(f, dtype={"ticker": str})[["ticker", "sector"]] for f in files])
    return all_.drop_duplicates("ticker").set_index("ticker").sector


def _label_available(panel: pd.DataFrame, h: _History) -> pd.Series:
    """متى عُرفت الإجابة فعلًا: بعد نشر الربع التالي، وبعد توفّر رقمي المقارنة كليهما."""
    t = panel.ticker.to_numpy()
    q = quarter_index(panel).to_numpy()
    out = []
    for lag in (-1, 3):  # الربع التالي، ونفس الربع قبل سنة
        idx = pd.MultiIndex.from_arrays([t, q - lag])
        out.append(pd.to_datetime(h.avail[TARGET_METRIC].reindex(idx).to_numpy()))
    a = pd.Series(np.maximum(out[0].values.astype("datetime64[ns]"), out[1].values.astype("datetime64[ns]")),
                  index=panel.index)
    return a.where(panel.target.notna())


# جُرّبت في 4 ديسمبر 2026 ولم تحسّن النموذج (انظر reports/market_model.md)، فتُحسب ولا تُستخدم
TRIED_NOT_USED = {"ni_volatility", "direction_persistence", "seasonal_growth_2y", "seasonal_agree"}
FEATURES_EXCLUDE = (set(KEY) | {"published_at", "label_known_at", "label_available_at", "target", "next_growth"}
                    | TRIED_NOT_USED)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in FEATURES_EXCLUDE and c != "fiscal_quarter"] + ["fiscal_quarter"]
