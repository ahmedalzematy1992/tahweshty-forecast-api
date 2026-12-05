import io
import math
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from crypto_router import router as crypto_router
from markets_router import router as markets_router
from spot_router import router as spot_router

# ---------------------------------------------------------------------------
# Configuration: Assets & Direct Multi-Horizon Specs
# ---------------------------------------------------------------------------

ASSETS: Dict[str, Dict[str, Any]] = {
    "gold": {
        "ticker": "GC=F",
        "name_ar": "الذهب العالمي (أونصة)",
        "name_en": "Global Gold (oz)",
        "unit": "USD/oz",
        "trading_days_per_year": 252,
        "base_alert_threshold": 2.5,
    },
    "silver": {
        "ticker": "SI=F",
        "name_ar": "الفضة العالمية (أونصة)",
        "name_en": "Global Silver (oz)",
        "unit": "USD/oz",
        "trading_days_per_year": 252,
        "base_alert_threshold": 4.0,
    },
    "usd_egp": {
        "ticker": "EGP=X",
        "name_ar": "الدولار مقابل الجنيه",
        "name_en": "USD / EGP",
        "unit": "EGP",
        "trading_days_per_year": 252,
        "base_alert_threshold": 1.5,
    },
    "btc": {
        "ticker": "BTC-USD",
        "name_ar": "البيتكوين",
        "name_en": "Bitcoin",
        "unit": "USD",
        "trading_days_per_year": 365,
        "base_alert_threshold": 6.0,
    },
}

HORIZONS: List[Dict[str, Any]] = [
    {"key": "3d", "label_ar": "3 أيام", "label_en": "3 Days", "cal_days": 3, "mult": 0.6},
    {"key": "1w", "label_ar": "أسبوع", "label_en": "1 Week", "cal_days": 7, "mult": 1.0},
    {"key": "1m", "label_ar": "شهر", "label_en": "1 Month", "cal_days": 30, "mult": 1.8},
    {"key": "3m", "label_ar": "3 شهور", "label_en": "3 Months", "cal_days": 90, "mult": 2.8},
    {"key": "6m", "label_ar": "6 شهور", "label_en": "6 Months", "cal_days": 180, "mult": 3.8},
    {"key": "1y", "label_ar": "سنة", "label_en": "1 Year", "cal_days": 365, "mult": 5.0},
]

MACRO_TICKERS = {
    "oil": "CL=F",
    "rate_3m": "^IRX",
    "rate_10y": "^TNX",
    "dxy": "DX-Y.NYB",
    "vix": "^VIX",
    "egx30": "^CASE30",
}

FORECAST_CACHE_TTL_SEC = 1800   # 30 minutes
SENTIMENT_CACHE_TTL_SEC = 21600 # 6 hours
FRED_CACHE_TTL_SEC = 21600      # 6 hours

_forecast_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_sentiment_cache: Tuple[float, Dict[str, Any]] = (0.0, {"score": 0.0, "headlines_count": 0, "updated_at": ""})
_fred_cache: Tuple[float, pd.DataFrame] = (0.0, pd.DataFrame())

# ---------------------------------------------------------------------------
# FastAPI App & CORS
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Tahweshty Multi-Asset Macro Forecast & Smart Alerts API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(crypto_router)
app.include_router(markets_router)
app.include_router(spot_router)

# ---------------------------------------------------------------------------
# Helpers: Technicals, FRED Labor Data, Egypt RSS Sentiment
# ---------------------------------------------------------------------------

def compute_rsi_14(close: pd.Series) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0).clip(0.0, 100.0)


def _fetch_fred_csv(series_id: str) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    resp = requests.get(url, timeout=15, headers={"User-Agent": "TahweshtyForecastBot/1.0"})
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    date_col = df.columns[0]
    val_col = df.columns[1]
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
    df = df.dropna(subset=[date_col, val_col]).set_index(date_col).sort_index()
    return df[val_col]


def load_fred_labor_data() -> pd.DataFrame:
    global _fred_cache
    now = time.time()
    if now - _fred_cache[0] < FRED_CACHE_TTL_SEC and not _fred_cache[1].empty:
        return _fred_cache[1]
    try:
        payems = _fetch_fred_csv("PAYEMS")
        unrate = _fetch_fred_csv("UNRATE")
        nfp_mom = payems.pct_change().fillna(0.0) * 100.0
        labor = pd.DataFrame({"nfp_change": nfp_mom, "unemployment": unrate}).sort_index()
        labor = labor.ffill().bfill()
        _fred_cache = (now, labor)
        return labor
    except Exception:
        if not _fred_cache[1].empty:
            return _fred_cache[1]
        return pd.DataFrame(columns=["nfp_change", "unemployment"])


POSITIVE_EGP_KEYWORDS = [
    "ارتفاع الاحتياطي", "زيادة الاحتياطي", "تدفقات دولارية", "استثمارات أجنبية", "تراجع التضخم",
    "انخفاض التضخم", "تباطؤ التضخم", "استقرار الجنيه", "تحسن الجنيه", "صندوق النقد",
    "تمويل جديد", "شريحة جديدة", "موافقة صندوق النقد", "فائض", "رأس الحكمة", "إيرادات قناة السويس",
    "تحويلات المصريين", "تثبيت الفائدة", "رفع التصنيف", "نظرة مستقبلية إيجابية", "أذون الخزانة",
    "fx reserves rise", "reserves increase", "imf approval", "imf disbursement", "inflows",
    "inflation slows", "inflation eases", "egp strengthens", "upgrade", "positive outlook",
]

NEGATIVE_EGP_KEYWORDS = [
    "ارتفاع التضخم", "زيادة التضخم", "قفزة التضخم", "ضغوط على الجنيه", "تراجع الجنيه",
    "هبوط الجنيه", "انخفاض الجنيه", "تعويم", "خفض قيمة الجنيه", "عجز الميزان",
    "تراجع الاحتياطي", "خروج أموال ساخنة", "أزمة دولارية", "نقص الدولار", "خفض التصنيف",
    "نظرة سلبية", "توترات إقليمية", "تراجع إيرادات قناة السويس", "سوق سوداء", "تضخم مرتفع",
    "inflation rises", "inflation surges", "devaluation", "egp falls", "egp weakens",
    "fx shortage", "downgrade", "negative outlook", "outflows", "deficit widens",
]


def load_egypt_rss_sentiment() -> Dict[str, Any]:
    global _sentiment_cache
    now = time.time()
    if now - _sentiment_cache[0] < SENTIMENT_CACHE_TTL_SEC and _sentiment_cache[1].get("updated_at"):
        return _sentiment_cache[1]

    queries = [
        "البنك المركزي المصري أسعار الفائدة التضخم الاحتياطي النقدي",
        "صندوق النقد الدولي مصر الجنيه الدولار",
    ]
    pos_hits = 0
    neg_hits = 0
    total_headlines = 0

    for q in queries:
        url = (
            "https://news.google.com/rss/search?q="
            + urllib.parse.quote(q)
            + "&hl=ar&gl=EG&ceid=EG:ar"
        )
        try:
            resp = requests.get(url, timeout=12, headers={"User-Agent": "TahweshtyForecastBot/1.0"})
            if resp.status_code != 200:
                continue
            root = ET.fromstring(resp.content)
            for item in root.findall(".//item")[:20]:
                title = (item.findtext("title") or "").lower()
                if not title:
                    continue
                total_headlines += 1
                for kw in POSITIVE_EGP_KEYWORDS:
                    if kw in title:
                        pos_hits += 1
                for kw in NEGATIVE_EGP_KEYWORDS:
                    if kw in title:
                        neg_hits += 1
        except Exception:
            continue

    denom = pos_hits + neg_hits
    score = float(np.clip((pos_hits - neg_hits) / denom, -1.0, 1.0)) if denom > 0 else 0.0
    result = {
        "score": round(score, 4),
        "positive_hits": pos_hits,
        "negative_hits": neg_hits,
        "headlines_count": total_headlines,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    _sentiment_cache = (now, result)
    return result


def _download_close_series(tickers: List[str], period: str = "5y") -> Dict[str, pd.Series]:
    series_map: Dict[str, pd.Series] = {}
    try:
        raw = yf.download(
            tickers=tickers,
            period=period,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        if isinstance(raw.columns, pd.MultiIndex):
            close_df = raw["Close"] if "Close" in raw.columns.get_level_values(0) else raw.xs("Close", axis=1, level=-1)
            for t in tickers:
                if t in close_df.columns:
                    s = pd.to_numeric(close_df[t], errors="coerce").dropna()
                    s.index = pd.to_datetime(s.index).tz_localize(None)
                    if not s.empty:
                        series_map[t] = s.sort_index()
        elif "Close" in raw.columns and len(tickers) == 1:
            s = pd.to_numeric(raw["Close"], errors="coerce").dropna()
            s.index = pd.to_datetime(s.index).tz_localize(None)
            if not s.empty:
                series_map[tickers[0]] = s.sort_index()
    except Exception:
        pass

    # Fallback individual download for any missing ticker (yfinance + direct Yahoo v8 chart JSON)
    for t in tickers:
        if t in series_map and len(series_map[t]) >= 120:
            continue
        try:
            hist = yf.Ticker(t).history(period=period, interval="1d", auto_adjust=True)
            if not hist.empty and "Close" in hist.columns:
                s = pd.to_numeric(hist["Close"], errors="coerce").dropna()
                s.index = pd.to_datetime(s.index).tz_localize(None)
                if len(s) >= 120:
                    series_map[t] = s.sort_index()
                    continue
        except Exception:
            pass
        # Direct Yahoo Finance v8 chart endpoint fallback (fast, zero-key, resilient)
        try:
            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(t)}?range={period}&interval=1d"
            resp = requests.get(
                url,
                timeout=15,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
            )
            if resp.status_code == 200:
                payload = resp.json()
                res_list = payload.get("chart", {}).get("result") or []
                if res_list:
                    r0 = res_list[0]
                    timestamps = r0.get("timestamp") or []
                    closes = (r0.get("indicators", {}).get("quote") or [{}])[0].get("close") or []
                    if timestamps and closes and len(timestamps) == len(closes):
                        idx = pd.to_datetime(timestamps, unit="s").normalize()
                        s = pd.Series(closes, index=idx, dtype="float64").dropna()
                        s = s[~s.index.duplicated(keep="last")].sort_index()
                        if len(s) >= 120:
                            series_map[t] = s
        except Exception:
            continue
    return series_map


# ---------------------------------------------------------------------------
# Direct Multi-Horizon ML Forecast Engine
# ---------------------------------------------------------------------------

FEATURE_COLUMNS = [
    "ret_5d",
    "ret_20d",
    "vol_20d",
    "sma_50_ratio",
    "rsi_14",
    "oil_ret_20d",
    "dxy_ret_20d",
    "yield_spread",
    "rate_10y_chg_20d",
    "vix",
    "nfp_change",
    "unemployment",
]


def build_feature_frame(
    asset_close: pd.Series,
    macro_series: Dict[str, pd.Series],
    labor_df: pd.DataFrame,
) -> pd.DataFrame:
    df = pd.DataFrame({"close": asset_close}).sort_index()
    df["log_close"] = np.log(df["close"].clip(lower=1e-9))
    df["log_ret_1d"] = df["log_close"].diff()
    df["ret_5d"] = df["log_close"] - df["log_close"].shift(5)
    df["ret_20d"] = df["log_close"] - df["log_close"].shift(20)
    df["vol_20d"] = df["log_ret_1d"].rolling(20, min_periods=10).std()
    sma50 = df["close"].rolling(50, min_periods=20).mean()
    df["sma_50_ratio"] = (df["close"] / sma50) - 1.0
    df["rsi_14"] = compute_rsi_14(df["close"])

    # Align macro series via forward-fill onto asset trading dates
    def align(name: str, default_val: float) -> pd.Series:
        s = macro_series.get(MACRO_TICKERS[name])
        if s is None or s.empty:
            return pd.Series(default_val, index=df.index)
        reidx = s.reindex(df.index.union(s.index)).sort_index().ffill().bfill()
        return reidx.reindex(df.index).fillna(default_val)

    oil = align("oil", 70.0)
    dxy = align("dxy", 103.0)
    rate_3m = align("rate_3m", 4.5)
    rate_10y = align("rate_10y", 4.2)
    vix = align("vix", 18.0)
    egx30 = align("egx30", 28000.0)

    df["oil_ret_20d"] = np.log(oil.clip(lower=1e-6)) - np.log(oil.clip(lower=1e-6).shift(20))
    df["dxy_ret_20d"] = np.log(dxy.clip(lower=1e-6)) - np.log(dxy.clip(lower=1e-6).shift(20))
    df["yield_spread"] = rate_10y - rate_3m
    df["rate_10y_chg_20d"] = rate_10y - rate_10y.shift(20)
    df["vix"] = vix
    df["egx30_ret_20d"] = np.log(egx30.clip(lower=1e-6)) - np.log(egx30.clip(lower=1e-6).shift(20))

    # Align FRED monthly labor series via forward-fill
    if not labor_df.empty:
        labor_reidx = labor_df.reindex(df.index.union(labor_df.index)).sort_index().ffill().bfill()
        df["nfp_change"] = labor_reidx["nfp_change"].reindex(df.index).fillna(0.15)
        df["unemployment"] = labor_reidx["unemployment"].reindex(df.index).fillna(4.0)
    else:
        df["nfp_change"] = 0.15
        df["unemployment"] = 4.0

    # Store latest macro raw values for snapshot
    df["oil_last"] = oil
    df["dxy_last"] = dxy
    df["rate_10y_last"] = rate_10y
    df["rate_3m_last"] = rate_3m
    return df


def compute_asset_forecast(
    asset_key: str,
    series_map: Dict[str, pd.Series],
    labor_df: pd.DataFrame,
    egypt_sentiment: Dict[str, Any],
) -> Dict[str, Any]:
    meta = ASSETS[asset_key]
    ticker = meta["ticker"]
    close = series_map.get(ticker)
    if close is None or len(close) < 120:
        raise ValueError(f"Insufficient historical data for {asset_key} ({ticker}).")

    df = build_feature_frame(close, series_map, labor_df)
    latest_row = df.iloc[-1]
    current_price = float(latest_row["close"])
    current_rsi = float(latest_row["rsi_14"])
    egx30_20d_ret = float(latest_row["egx30_ret_20d"]) if pd.notna(latest_row["egx30_ret_20d"]) else 0.0

    macro_snapshot = {
        "oil_wti": round(float(latest_row["oil_last"]), 2),
        "us_10y_yield": round(float(latest_row["rate_10y_last"]), 2),
        "us_3m_yield": round(float(latest_row["rate_3m_last"]), 2),
        "yield_spread": round(float(latest_row["yield_spread"]), 2),
        "dxy": round(float(latest_row["dxy_last"]), 2),
        "vix": round(float(latest_row["vix"]), 2),
        "nfp_mom_pct": round(float(latest_row["nfp_change"]), 3),
        "us_unemployment": round(float(latest_row["unemployment"]), 2),
    }
    if asset_key == "usd_egp":
        macro_snapshot["egypt_sentiment_score"] = egypt_sentiment["score"]
        macro_snapshot["egypt_headlines_scored"] = egypt_sentiment["headlines_count"]

    trading_days = meta["trading_days_per_year"]
    base_threshold = meta["base_alert_threshold"]

    horizons_out: List[Dict[str, Any]] = []
    asset_alerts: List[Dict[str, Any]] = []

    X_latest = df[FEATURE_COLUMNS].ffill().bfill().iloc[[-1]].to_numpy(dtype=float)

    for h in HORIZONS:
        step_days = max(1, int(round(h["cal_days"] * (trading_days / 365.0))))
        target = df["log_close"].shift(-step_days) - df["log_close"]

        dataset = df[FEATURE_COLUMNS].copy()
        dataset["target"] = target
        dataset = dataset.replace([np.inf, -np.inf], np.nan).dropna()

        if len(dataset) < 80:
            pred_log_ret = 0.0
            residual_std = 0.05
            dir_acc = 0.50
        else:
            X = dataset[FEATURE_COLUMNS].to_numpy(dtype=float)
            y = dataset["target"].to_numpy(dtype=float)
            split_idx = int(len(X) * 0.8)
            X_train, X_val = X[:split_idx], X[split_idx:]
            y_train, y_val = y[:split_idx], y[split_idx:]

            val_pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=15.0)),
            ])
            val_pipe.fit(X_train, y_train)
            val_pred = val_pipe.predict(X_val)
            residuals = y_val - val_pred
            residual_std = float(np.std(residuals)) if len(residuals) > 1 else 0.05
            dir_acc = float(np.mean(np.sign(val_pred) == np.sign(y_val))) if len(y_val) > 0 else 0.50

            full_pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=15.0)),
            ])
            full_pipe.fit(X, y)
            pred_log_ret = float(full_pipe.predict(X_latest)[0])

        # Local Egypt economic sentiment + EGX30 drift adjustment for USD/EGP only
        if asset_key == "usd_egp":
            news_drift = -float(egypt_sentiment["score"]) * 0.035
            egx_drift = float(np.clip(egx30_20d_ret * 0.08, -0.02, 0.02))
            pred_log_ret += (news_drift + egx_drift) * (h["cal_days"] / 365.0)

        # Keep extreme outlier predictions sane
        max_abs_ret = min(0.85, 0.12 + 0.55 * (h["cal_days"] / 365.0))
        pred_log_ret = float(np.clip(pred_log_ret, -max_abs_ret, max_abs_ret))

        predicted_price = current_price * math.exp(pred_log_ret)
        change_pct = ((predicted_price - current_price) / current_price) * 100.0
        band_low = current_price * math.exp(pred_log_ret - 1.28 * residual_std)
        band_high = current_price * math.exp(pred_log_ret + 1.28 * residual_std)
        confidence_pct = float(
            np.clip((0.55 * math.exp(-1.8 * residual_std) + 0.45 * dir_acc) * 100.0, 25.0, 88.0)
        )

        # Smart Alert Rule
        trigger_threshold = base_threshold * h["mult"]
        alert_obj: Optional[Dict[str, Any]] = None
        if change_pct >= trigger_threshold and confidence_pct >= 58.0 and current_rsi < 68.0:
            severity = "high" if confidence_pct >= 70.0 else "medium"
            alert_obj = {
                "asset": asset_key,
                "asset_name_ar": meta["name_ar"],
                "horizon": h["key"],
                "horizon_label_ar": h["label_ar"],
                "type": "STRONG_BUY",
                "severity": severity,
                "change_pct": round(change_pct, 2),
                "confidence_pct": round(confidence_pct, 1),
                "title_ar": f"فرصة شراء قوية: {meta['name_ar']} ({h['label_ar']})",
                "message_ar": (
                    f"النموذج الإحصائي يتوقع صعود {meta['name_ar']} بنسبة +{change_pct:.1f}% "
                    f"خلال {h['label_ar']} بنسبة يقين {confidence_pct:.0f}% (RSI={current_rsi:.1f})."
                ),
            }
            asset_alerts.append(alert_obj)
        elif change_pct <= -trigger_threshold and confidence_pct >= 58.0 and current_rsi > 32.0:
            severity = "high" if confidence_pct >= 70.0 else "medium"
            alert_obj = {
                "asset": asset_key,
                "asset_name_ar": meta["name_ar"],
                "horizon": h["key"],
                "horizon_label_ar": h["label_ar"],
                "type": "STRONG_SELL_WARNING",
                "severity": severity,
                "change_pct": round(change_pct, 2),
                "confidence_pct": round(confidence_pct, 1),
                "title_ar": f"تحذير هبوط محتمل: {meta['name_ar']} ({h['label_ar']})",
                "message_ar": (
                    f"النموذج الإحصائي يرصد احتمال تراجع {meta['name_ar']} بنسبة {change_pct:.1f}% "
                    f"خلال {h['label_ar']} بنسبة يقين {confidence_pct:.0f}% (RSI={current_rsi:.1f})."
                ),
            }
            asset_alerts.append(alert_obj)

        decimals = 2 if current_price >= 10 else 4
        horizons_out.append({
            "horizon": h["key"],
            "label_ar": h["label_ar"],
            "label_en": h["label_en"],
            "cal_days": h["cal_days"],
            "predicted_price": round(predicted_price, decimals),
            "change_pct": round(change_pct, 2),
            "band_low": round(band_low, decimals),
            "band_high": round(band_high, decimals),
            "confidence_pct": round(confidence_pct, 1),
            "directional_accuracy_pct": round(dir_acc * 100.0, 1),
            "alert": alert_obj,
        })

    rsi_status_ar = "تشبع شرائي" if current_rsi >= 70 else ("تشبع بيعي" if current_rsi <= 30 else "متوازن")
    hist_tail = close.tail(60)
    dec_hist = 2 if current_price >= 10 else 4
    history_points = [
        {"ts": int(pd.Timestamp(ts).timestamp()), "c": round(float(val), dec_hist)}
        for ts, val in hist_tail.items()
        if pd.notna(val)
    ]
    return {
        "asset": asset_key,
        "ticker": ticker,
        "name_ar": meta["name_ar"],
        "name_en": meta["name_en"],
        "unit": meta["unit"],
        "current_price": round(current_price, 2 if current_price >= 10 else 4),
        "rsi_14": round(current_rsi, 1),
        "rsi_status_ar": rsi_status_ar,
        "macro_snapshot": macro_snapshot,
        "horizons": horizons_out,
        "history": history_points,
        "alerts": asset_alerts,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def compute_all_forecasts(force_refresh: bool = False) -> Dict[str, Any]:
    now = time.time()
    cached = _forecast_cache.get("all")
    if not force_refresh and cached and (now - cached[0] < FORECAST_CACHE_TTL_SEC):
        return cached[1]

    all_tickers = list({m["ticker"] for m in ASSETS.values()} | set(MACRO_TICKERS.values()))
    series_map = _download_close_series(all_tickers, period="5y")
    labor_df = load_fred_labor_data()
    egypt_sentiment = load_egypt_rss_sentiment()

    assets_out: Dict[str, Any] = {}
    global_alerts: List[Dict[str, Any]] = []
    errors: Dict[str, str] = {}

    for key in ASSETS.keys():
        try:
            res = compute_asset_forecast(key, series_map, labor_df, egypt_sentiment)
            assets_out[key] = res
            global_alerts.extend(res["alerts"])
        except Exception as exc:
            errors[key] = str(exc)
            if cached and key in cached[1].get("assets", {}):
                assets_out[key] = cached[1]["assets"][key]
                global_alerts.extend(assets_out[key].get("alerts", []))

    global_alerts.sort(
        key=lambda a: (0 if a["severity"] == "high" else 1, -abs(a["change_pct"])),
    )

    payload = {
        "status": "ok" if assets_out else "degraded",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cache_ttl_sec": FORECAST_CACHE_TTL_SEC,
        "global_alerts": global_alerts,
        "assets": assets_out,
        "disclaimer_ar": "تقديرات إحصائية آلية بناءً على المؤشرات الاقتصادية العالمية والمحلية وليست نصيحة استثمارية.",
        "errors": errors,
    }
    if assets_out:
        _forecast_cache["all"] = (now, payload)
        for k, v in assets_out.items():
            _forecast_cache[k] = (now, v)
    return payload


# ---------------------------------------------------------------------------
# HTTP Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "tahweshty-forecast-api",
        "assets": list(ASSETS.keys()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/v1/forecast/all")
def get_all_forecasts(refresh: bool = False) -> Dict[str, Any]:
    return compute_all_forecasts(force_refresh=refresh)


@app.get("/api/v1/forecast/{asset}")
def get_asset_forecast(asset: str, refresh: bool = False) -> Dict[str, Any]:
    key = asset.strip().lower()
    if key not in ASSETS:
        raise HTTPException(
            status_code=404,
            detail=f"Unsupported asset '{asset}'. Supported: {list(ASSETS.keys())}",
        )
    data = compute_all_forecasts(force_refresh=refresh)
    if key not in data["assets"]:
        raise HTTPException(status_code=503, detail=f"Forecast temporarily unavailable for '{key}'.")
    return {
        "status": "ok",
        "generated_at": data["generated_at"],
        "asset_forecast": data["assets"][key],
        "disclaimer_ar": data["disclaimer_ar"],
    }
