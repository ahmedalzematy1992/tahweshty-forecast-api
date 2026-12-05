import time
import urllib.parse
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import pandas as pd
import requests
import yfinance as yf
from fastapi import APIRouter, HTTPException, Query

from trading_engine import compute_forecast_24h, compute_indicators_and_sniper, price_decimals

router = APIRouter(prefix="/api/v1/markets", tags=["Regional, Global Stocks & Energy"])

MARKET_CATALOG: Dict[str, Dict[str, Any]] = {
    "egx": {
        "label_ar": "مصر (EGX)",
        "label_en": "Egypt (EGX)",
        "unit": "EGP",
        "assets": [
            {"ticker": "COMI.CA", "name_ar": "التجاري الدولي (CIB)", "name_en": "CIB Egypt"},
            {"ticker": "TMGH.CA", "name_ar": "طلعت مصطفى", "name_en": "Talaat Moustafa"},
            {"ticker": "EAST.CA", "name_ar": "الشرقية للدخان", "name_en": "Eastern Co"},
            {"ticker": "FWRY.CA", "name_ar": "فوري", "name_en": "Fawry"},
            {"ticker": "SWDY.CA", "name_ar": "السويدي إليكتريك", "name_en": "Elsewedy Electric"},
            {"ticker": "HRHO.CA", "name_ar": "هيرميس القابضة", "name_en": "EFG Holding"},
        ],
    },
    "ksa": {
        "label_ar": "السعودية (تداول)",
        "label_en": "Saudi (Tadawul)",
        "unit": "SAR",
        "assets": [
            {"ticker": "2222.SR", "name_ar": "أرامكو السعودية", "name_en": "Saudi Aramco"},
            {"ticker": "1120.SR", "name_ar": "مصرف الراجحي", "name_en": "Al Rajhi Bank"},
            {"ticker": "2010.SR", "name_ar": "سابك", "name_en": "SABIC"},
            {"ticker": "7010.SR", "name_ar": "إس تي سي (STC)", "name_en": "STC"},
            {"ticker": "1180.SR", "name_ar": "البنك الأهلي السعودي", "name_en": "SNB"},
        ],
    },
    "uae": {
        "label_ar": "الإمارات (ADX/DFM)",
        "label_en": "UAE (ADX/DFM)",
        "unit": "AED",
        "assets": [
            {"ticker": "EMAAR.AE", "name_ar": "إعمار العقارية", "name_en": "Emaar Properties"},
            {"ticker": "FAB.AE", "name_ar": "أبوظبي الأول", "name_en": "First Abu Dhabi Bank"},
            {"ticker": "ADNOCDIST.AE", "name_ar": "أدنوك للتوزيع", "name_en": "ADNOC Distribution"},
            {"ticker": "ALDAR.AE", "name_ar": "الدار العقارية", "name_en": "Aldar Properties"},
            {"ticker": "DIB.AE", "name_ar": "دبي الإسلامي", "name_en": "Dubai Islamic Bank"},
        ],
    },
    "global": {
        "label_ar": "أسهم عالمية",
        "label_en": "Global Blue Chips",
        "unit": "USD",
        "assets": [
            {"ticker": "NVDA", "name_ar": "إنفيديا (NVDA)", "name_en": "NVIDIA"},
            {"ticker": "AAPL", "name_ar": "أبل (AAPL)", "name_en": "Apple"},
            {"ticker": "TSLA", "name_ar": "تسلا (TSLA)", "name_en": "Tesla"},
            {"ticker": "MSFT", "name_ar": "مايكروسوفت (MSFT)", "name_en": "Microsoft"},
            {"ticker": "AMZN", "name_ar": "أمازون (AMZN)", "name_en": "Amazon"},
            {"ticker": "META", "name_ar": "ميتا (META)", "name_en": "Meta"},
            {"ticker": "GOOGL", "name_ar": "جوجل (GOOGL)", "name_en": "Alphabet"},
        ],
    },
    "energy": {
        "label_ar": "الطاقة والنفط",
        "label_en": "Energy & Oil",
        "unit": "USD",
        "assets": [
            {"ticker": "CL=F", "name_ar": "خام غرب تكساس (WTI)", "name_en": "WTI Crude Oil"},
            {"ticker": "BZ=F", "name_ar": "خام برنت (Brent)", "name_en": "Brent Crude Oil"},
            {"ticker": "NG=F", "name_ar": "الغاز الطبيعي", "name_en": "Natural Gas"},
        ],
    },
}

ALLOWED_INTERVALS = {"15m", "1h", "1d", "1wk"}
_market_cache: Dict[str, Tuple[float, Any]] = {}


def _lookup_meta(ticker: str) -> Tuple[str, str, str, str]:
    up = ticker.strip().upper()
    for gkey, grp in MARKET_CATALOG.items():
        for a in grp["assets"]:
            if a["ticker"].upper() == up:
                return gkey, a["name_ar"], a["name_en"], grp["unit"]
    unit = "EGP" if up.endswith(".CA") else ("SAR" if up.endswith(".SR") else ("AED" if up.endswith(".AE") else "USD"))
    return "global", up, up, unit


def _fetch_ohlcv_df(ticker: str, interval: str) -> pd.DataFrame:
    cache_key = f"ohlcv:{ticker}:{interval}"
    ttl = 60 if interval in {"15m", "1h"} else 900  # 60s intraday, 15m daily/weekly
    now = time.time()
    cached = _market_cache.get(cache_key)
    if cached and (now - cached[0] < ttl):
        return cached[1]

    yf_range = {
        "15m": "5d",
        "1h": "60d",
        "1d": "1y",
        "1wk": "5y",
    }.get(interval, "1y")

    df = pd.DataFrame()
    # Direct Yahoo Finance v8 Chart JSON first (fast & avoids yfinance rate-limit issues on Render)
    try:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(ticker)}?range={yf_range}&interval={interval}"
        resp = requests.get(
            url,
            timeout=14,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
        )
        if resp.status_code == 200:
            payload = resp.json()
            res_list = payload.get("chart", {}).get("result") or []
            if res_list:
                r0 = res_list[0]
                ts_list = r0.get("timestamp") or []
                q = (r0.get("indicators", {}).get("quote") or [{}])[0]
                opens = q.get("open") or []
                highs = q.get("high") or []
                lows = q.get("low") or []
                closes = q.get("close") or []
                vols = q.get("volume") or []
                rows = []
                for i in range(min(len(ts_list), len(closes))):
                    if closes[i] is None or opens[i] is None or highs[i] is None or lows[i] is None:
                        continue
                    rows.append({
                        "ts": int(ts_list[i]),
                        "open": float(opens[i]),
                        "high": float(highs[i]),
                        "low": float(lows[i]),
                        "close": float(closes[i]),
                        "volume": float(vols[i] or 0.0) if i < len(vols) else 0.0,
                    })
                if len(rows) >= 20:
                    df = pd.DataFrame(rows)
    except Exception:
        pass

    # Fallback to yfinance if direct chart failed
    if df.empty:
        try:
            hist = yf.Ticker(ticker).history(period=yf_range, interval=interval, auto_adjust=True)
            if not hist.empty and len(hist) >= 20:
                hist = hist.dropna(subset=["Open", "High", "Low", "Close"])
                df = pd.DataFrame({
                    "ts": (hist.index.astype("int64") // 10**9).astype(int),
                    "open": hist["Open"].astype(float).values,
                    "high": hist["High"].astype(float).values,
                    "low": hist["Low"].astype(float).values,
                    "close": hist["Close"].astype(float).values,
                    "volume": hist["Volume"].astype(float).values if "Volume" in hist.columns else 0.0,
                })
        except Exception:
            pass

    if df.empty or len(df) < 20:
        raise HTTPException(status_code=404, detail=f"No market data available for '{ticker}' ({interval}).")

    _market_cache[cache_key] = (now, df)
    return df


def _analyze_market_ticker(ticker: str, interval: str = "1d") -> Dict[str, Any]:
    tk = ticker.strip().upper()
    if interval not in ALLOWED_INTERVALS:
        raise HTTPException(status_code=400, detail=f"Unsupported interval '{interval}'. Allowed: {sorted(ALLOWED_INTERVALS)}")

    cache_key = f"mkt_analyze:{tk}:{interval}"
    ttl = 60 if interval in {"15m", "1h"} else 900
    now = time.time()
    cached = _market_cache.get(cache_key)
    if cached and (now - cached[0] < ttl):
        return cached[1]

    chart_df = _fetch_ohlcv_df(tk, interval)
    # Try hourly candles for 24h AI Forecast; fallback to daily (1 trading day = 24h) if regional hourly < 60 bars
    try:
        hourly_df = chart_df if interval == "1h" else _fetch_ohlcv_df(tk, "1h")
        if len(hourly_df) < 60:
            hourly_df = chart_df
            fwd_steps = 1
        else:
            fwd_steps = 20 if tk.endswith("=F") else 7
    except Exception:
        hourly_df = chart_df
        fwd_steps = 1

    gkey, name_ar, name_en, unit = _lookup_meta(tk)
    forecast_24h = compute_forecast_24h(hourly_df, forward_steps=fwd_steps)
    analysis = compute_indicators_and_sniper(tk, name_ar, chart_df.tail(150), forecast_24h)

    last_close = float(chart_df["close"].iloc[-1])
    prev_close = float(chart_df["close"].iloc[-2]) if len(chart_df) >= 2 else last_close
    chg_pct = ((last_close - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0
    dec = price_decimals(last_close)

    payload = {
        "status": "ok",
        "market_type": gkey,
        "symbol": tk,
        "name_ar": name_ar,
        "name_en": name_en,
        "unit": unit,
        "interval": interval,
        "current_price": round(last_close, dec),
        "change_24h_pct": round(chg_pct, 2),
        "high_24h": round(float(chart_df["high"].tail(5).max()), dec),
        "low_24h": round(float(chart_df["low"].tail(5).min()), dec),
        "volume_24h": round(float(chart_df["volume"].iloc[-1]), 2),
        "forecast_24h": forecast_24h,
        "indicators": analysis["indicators"],
        "sniper": analysis["sniper"],
        "candles": analysis["candles"],
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    _market_cache[cache_key] = (now, payload)
    return payload


@router.get("/catalog")
def get_markets_catalog() -> Dict[str, Any]:
    return {"status": "ok", "groups": MARKET_CATALOG}


@router.get("/analyze/{ticker}")
def analyze_market(
    ticker: str,
    interval: str = Query("1d"),
) -> Dict[str, Any]:
    return _analyze_market_ticker(ticker, interval)


@router.get("/sniper-scan")
def sniper_scan_markets(group: str = Query("all")) -> Dict[str, Any]:
    g = group.strip().lower()
    cache_key = f"mkt_sniper:{g}"
    now = time.time()
    cached = _market_cache.get(cache_key)
    if cached and (now - cached[0] < 300):
        return cached[1]

    # Pick flagship symbols when scanning "all" to stay fast & within free-tier timeouts
    if g == "all":
        targets = ["COMI.CA", "TMGH.CA", "2222.SR", "1120.SR", "EMAAR.AE", "FAB.AE", "NVDA", "AAPL", "TSLA", "CL=F", "BZ=F"]
    elif g in MARKET_CATALOG:
        targets = [a["ticker"] for a in MARKET_CATALOG[g]["assets"]]
    else:
        raise HTTPException(status_code=400, detail=f"Unknown group '{group}'.")

    alerts: List[Dict[str, Any]] = []
    scanned: List[Dict[str, Any]] = []
    for tk in targets:
        try:
            res = _analyze_market_ticker(tk, interval="1d")
            sn = res["sniper"]
            row = {
                "market_type": res["market_type"],
                "symbol": tk,
                "name_ar": res["name_ar"],
                "unit": res["unit"],
                "price": res["current_price"],
                "signal": sn["signal"],
                "score": sn["score"],
                "forecast_24h": res["forecast_24h"],
                "entry_price": sn["entry_price"],
                "stop_loss": sn["stop_loss"],
                "tp1": sn["tp1"],
                "title_ar": sn["title_ar"],
                "reason_ar": sn["reason_ar"],
                "push_worthy": sn["push_worthy"],
            }
            scanned.append(row)
            if sn["signal"] != "WAIT":
                alerts.append(row)
        except Exception:
            continue

    alerts.sort(key=lambda x: -x["score"])
    out = {
        "status": "ok",
        "group": g,
        "alerts": alerts,
        "scanned": scanned,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    _market_cache[cache_key] = (now, out)
    return out
