import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import pandas as pd
import requests
from fastapi import APIRouter, HTTPException, Query

from trading_engine import compute_forecast_24h, compute_indicators_and_sniper, price_decimals

router = APIRouter(prefix="/api/v1/crypto", tags=["Crypto Trading Engine"])

BINANCE_BASES = [
    "https://data-api.binance.vision",
    "https://api.binance.com",
    "https://api.binance.us",
]

YAHOO_CRYPTO_MAP = {
    "BTCUSDT": "BTC-USD",
    "ETHUSDT": "ETH-USD",
    "SOLUSDT": "SOL-USD",
    "BNBUSDT": "BNB-USD",
    "XRPUSDT": "XRP-USD",
    "DOGEUSDT": "DOGE-USD",
    "TONUSDT": "TON11419-USD",
    "ADAUSDT": "ADA-USD",
    "TRXUSDT": "TRX-USD",
    "AVAXUSDT": "AVAX-USD",
    "SHIBUSDT": "SHIB-USD",
    "LINKUSDT": "LINK-USD",
    "DOTUSDT": "DOT-USD",
    "BCHUSDT": "BCH-USD",
    "SUIUSDT": "SUI20947-USD",
    "PEPEUSDT": "PEPE24478-USD",
    "LTCUSDT": "LTC-USD",
    "NEARUSDT": "NEAR-USD",
    "APTUSDT": "APT21794-USD",
    "UNIUSDT": "UNI7083-USD",
    "ICPUSDT": "ICP-USD",
    "ETCUSDT": "ETC-USD",
    "RENDERUSDT": "RENDER-USD",
    "TAOUSDT": "TAO22974-USD",
    "FETUSDT": "FET-USD",
    "AAVEUSDT": "AAVE-USD",
    "XLMUSDT": "XLM-USD",
    "HBARUSDT": "HBAR-USD",
    "VETUSDT": "VET-USD",
    "FILUSDT": "FIL-USD",
    "ATOMUSDT": "ATOM-USD",
    "ARBUSDT": "ARB11841-USD",
    "OPUSDT": "OP-USD",
    "INJUSDT": "INJ-USD",
    "STXUSDT": "STX4847-USD",
    "IMXUSDT": "IMX10603-USD",
    "MKRUSDT": "MKR-USD",
    "GRTUSDT": "GRT6719-USD",
    "RUNEUSDT": "RUNE-USD",
    "THETAUSDT": "THETA-USD",
    "ALGOUSDT": "ALGO-USD",
    "BONKUSDT": "BONK-USD",
    "WIFUSDT": "WIF-USD",
    "FLOKIUSDT": "FLOKI-USD",
    "SEIUSDT": "SEI-USD",
    "TIAUSDT": "TIA22861-USD",
    "JUPUSDT": "JUP29210-USD",
    "PYTHUSDT": "PYTH-USD",
    "ENAUSDT": "ENA30171-USD",
    "PENDLEUSDT": "PENDLE-USD",
}

CRYPTO_WATCHLIST: List[Dict[str, str]] = [
    {"symbol": "BTCUSDT", "name_ar": "بيتكوين (BTC)", "name_en": "Bitcoin"},
    {"symbol": "ETHUSDT", "name_ar": "إيثيريوم (ETH)", "name_en": "Ethereum"},
    {"symbol": "SOLUSDT", "name_ar": "سولانا (SOL)", "name_en": "Solana"},
    {"symbol": "BNBUSDT", "name_ar": "بينانس (BNB)", "name_en": "BNB"},
    {"symbol": "XRPUSDT", "name_ar": "ريبل (XRP)", "name_en": "XRP"},
    {"symbol": "DOGEUSDT", "name_ar": "دوجكوين (DOGE)", "name_en": "Dogecoin"},
    {"symbol": "TONUSDT", "name_ar": "تونكوين (TON)", "name_en": "Toncoin"},
    {"symbol": "ADAUSDT", "name_ar": "كاردانو (ADA)", "name_en": "Cardano"},
    {"symbol": "TRXUSDT", "name_ar": "ترون (TRX)", "name_en": "TRON"},
    {"symbol": "AVAXUSDT", "name_ar": "أفالانش (AVAX)", "name_en": "Avalanche"},
    {"symbol": "SHIBUSDT", "name_ar": "شيبا إينو (SHIB)", "name_en": "Shiba Inu"},
    {"symbol": "LINKUSDT", "name_ar": "تشين لينك (LINK)", "name_en": "Chainlink"},
    {"symbol": "DOTUSDT", "name_ar": "بولكادوت (DOT)", "name_en": "Polkadot"},
    {"symbol": "BCHUSDT", "name_ar": "بيتكوين كاش (BCH)", "name_en": "Bitcoin Cash"},
    {"symbol": "SUIUSDT", "name_ar": "سوي (SUI)", "name_en": "Sui"},
    {"symbol": "PEPEUSDT", "name_ar": "بيبي (PEPE)", "name_en": "Pepe"},
    {"symbol": "LTCUSDT", "name_ar": "لايتكوين (LTC)", "name_en": "Litecoin"},
    {"symbol": "NEARUSDT", "name_ar": "نير (NEAR)", "name_en": "NEAR Protocol"},
    {"symbol": "APTUSDT", "name_ar": "أبتوس (APT)", "name_en": "Aptos"},
    {"symbol": "UNIUSDT", "name_ar": "يونيسواب (UNI)", "name_en": "Uniswap"},
    {"symbol": "ICPUSDT", "name_ar": "إنترنت كمبيوتر (ICP)", "name_en": "Internet Computer"},
    {"symbol": "ETCUSDT", "name_ar": "إيثيريوم كلاسيك (ETC)", "name_en": "Ethereum Classic"},
    {"symbol": "RENDERUSDT", "name_ar": "ريندر (RENDER)", "name_en": "Render"},
    {"symbol": "TAOUSDT", "name_ar": "بيتنسور (TAO)", "name_en": "Bittensor"},
    {"symbol": "FETUSDT", "name_ar": "فيتش AI (FET)", "name_en": "Fetch.ai"},
    {"symbol": "AAVEUSDT", "name_ar": "آفي (AAVE)", "name_en": "Aave"},
    {"symbol": "XLMUSDT", "name_ar": "ستيلار (XLM)", "name_en": "Stellar"},
    {"symbol": "HBARUSDT", "name_ar": "هيديرا (HBAR)", "name_en": "Hedera"},
    {"symbol": "VETUSDT", "name_ar": "في تشين (VET)", "name_en": "VeChain"},
    {"symbol": "FILUSDT", "name_ar": "فايلكوين (FIL)", "name_en": "Filecoin"},
    {"symbol": "ATOMUSDT", "name_ar": "كوزموس (ATOM)", "name_en": "Cosmos"},
    {"symbol": "ARBUSDT", "name_ar": "أربيتروم (ARB)", "name_en": "Arbitrum"},
    {"symbol": "OPUSDT", "name_ar": "أوبتيميزم (OP)", "name_en": "Optimism"},
    {"symbol": "INJUSDT", "name_ar": "إنجيكتيف (INJ)", "name_en": "Injective"},
    {"symbol": "STXUSDT", "name_ar": "ستاكس (STX)", "name_en": "Stacks"},
    {"symbol": "IMXUSDT", "name_ar": "إميوتابل (IMX)", "name_en": "Immutable"},
    {"symbol": "MKRUSDT", "name_ar": "ميكر (MKR)", "name_en": "Maker"},
    {"symbol": "GRTUSDT", "name_ar": "ذا جراف (GRT)", "name_en": "The Graph"},
    {"symbol": "RUNEUSDT", "name_ar": "ثورتشين (RUNE)", "name_en": "THORChain"},
    {"symbol": "THETAUSDT", "name_ar": "ثيتا (THETA)", "name_en": "Theta Network"},
    {"symbol": "ALGOUSDT", "name_ar": "ألجوراند (ALGO)", "name_en": "Algorand"},
    {"symbol": "BONKUSDT", "name_ar": "بونك (BONK)", "name_en": "Bonk"},
    {"symbol": "WIFUSDT", "name_ar": "دوج ويف هات (WIF)", "name_en": "dogwifhat"},
    {"symbol": "FLOKIUSDT", "name_ar": "فلوكي (FLOKI)", "name_en": "FLOKI"},
    {"symbol": "SEIUSDT", "name_ar": "سي (SEI)", "name_en": "Sei"},
    {"symbol": "TIAUSDT", "name_ar": "سيليستيا (TIA)", "name_en": "Celestia"},
    {"symbol": "JUPUSDT", "name_ar": "جوبيتر (JUP)", "name_en": "Jupiter"},
    {"symbol": "PYTHUSDT", "name_ar": "بيث (PYTH)", "name_en": "Pyth Network"},
    {"symbol": "ENAUSDT", "name_ar": "إيثينا (ENA)", "name_en": "Ethena"},
    {"symbol": "PENDLEUSDT", "name_ar": "بندل (PENDLE)", "name_en": "Pendle"},
]

ALLOWED_INTERVALS = {"1m", "5m", "15m", "1h", "4h", "1d"}
_crypto_cache: Dict[str, Tuple[float, Any]] = {}


def _binance_get(path: str, params: Dict[str, Any]) -> Any:
    last_err: Exception | None = None
    for base in BINANCE_BASES:
        try:
            resp = requests.get(
                f"{base}{path}",
                params=params,
                timeout=12,
                headers={"User-Agent": "TahweshtyTradingEngine/1.0"},
            )
            if resp.status_code == 200:
                return resp.json()
            last_err = RuntimeError(f"Binance HTTP {resp.status_code}")
        except Exception as exc:
            last_err = exc
            continue
    raise HTTPException(status_code=503, detail=f"Binance public feed unavailable: {last_err}")


def _fetch_yahoo_crypto_klines(symbol: str, interval: str, limit: int) -> pd.DataFrame | None:
    yf_sym = YAHOO_CRYPTO_MAP.get(symbol, symbol.replace("USDT", "-USD") if symbol.endswith("USDT") else f"{symbol}-USD")
    yf_int = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1h", "4h": "1h", "1d": "1d"}.get(interval, "1h")
    yf_range = {"1m": "1d", "5m": "5d", "15m": "5d", "1h": "60d", "4h": "60d", "1d": "2y"}.get(interval, "60d")
    try:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{yf_sym}?range={yf_range}&interval={yf_int}"
        resp = requests.get(
            url,
            timeout=14,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
        )
        if resp.status_code != 200:
            return None
        res_list = resp.json().get("chart", {}).get("result") or []
        if not res_list:
            return None
        r0 = res_list[0]
        ts_list = r0.get("timestamp") or []
        q = (r0.get("indicators", {}).get("quote") or [{}])[0]
        opens, highs, lows, closes, vols = q.get("open") or [], q.get("high") or [], q.get("low") or [], q.get("close") or [], q.get("volume") or []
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
        if len(rows) < 20:
            return None
        return pd.DataFrame(rows).tail(limit).reset_index(drop=True)
    except Exception:
        return None


def _fetch_klines_df(symbol: str, interval: str, limit: int) -> pd.DataFrame:
    cache_key = f"klines:{symbol}:{interval}:{limit}"
    ttl = 25 if interval in {"1m", "5m", "15m"} else (60 if interval in {"1h", "4h"} else 300)
    now = time.time()
    cached = _crypto_cache.get(cache_key)
    if cached and (now - cached[0] < ttl):
        return cached[1]

    df: pd.DataFrame | None = None
    try:
        raw = _binance_get("/api/v3/klines", {"symbol": symbol, "interval": interval, "limit": limit})
        if isinstance(raw, list) and len(raw) >= 20:
            rows = [{
                "ts": int(k[0] // 1000),
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "volume": float(k[5]),
            } for k in raw]
            df = pd.DataFrame(rows)
    except Exception:
        df = None

    if df is None or len(df) < 20:
        for fb_int in (interval, "1h", "1d"):
            df = _fetch_yahoo_crypto_klines(symbol, fb_int, limit)
            if df is not None and len(df) >= 20:
                break

    if df is None or len(df) < 20:
        raise HTTPException(status_code=503, detail=f"No kline data found for symbol '{symbol}'.")

    _crypto_cache[cache_key] = (now, df)
    return df


def _display_name_for(symbol: str) -> tuple[str, str]:
    for item in CRYPTO_WATCHLIST:
        if item["symbol"] == symbol:
            return item["name_ar"], item["name_en"]
    clean = symbol.replace("USDT", "")
    return f"{clean} ({symbol})", symbol


def _analyze_crypto_symbol(symbol: str, interval: str = "1h", limit: int = 120) -> Dict[str, Any]:
    sym = symbol.strip().upper()
    if not sym.isalnum() or len(sym) < 4 or len(sym) > 18:
        raise HTTPException(status_code=400, detail="Invalid Binance symbol.")
    if interval not in ALLOWED_INTERVALS:
        raise HTTPException(status_code=400, detail=f"Unsupported interval '{interval}'. Allowed: {sorted(ALLOWED_INTERVALS)}")

    cache_key = f"analyze:{sym}:{interval}:{limit}"
    ttl = 30 if interval in {"1m", "5m", "15m"} else 60
    now = time.time()
    cached = _crypto_cache.get(cache_key)
    if cached and (now - cached[0] < ttl):
        return cached[1]

    chart_df = _fetch_klines_df(sym, interval, max(60, min(limit, 300)))
    hourly_df = chart_df if interval == "1h" and len(chart_df) >= 200 else _fetch_klines_df(sym, "1h", 500)

    ticker = {}
    try:
        ticker = _binance_get("/api/v3/ticker/24hr", {"symbol": sym})
    except Exception:
        ticker = {}

    name_ar, name_en = _display_name_for(sym)
    forecast_24h = compute_forecast_24h(hourly_df, forward_steps=24)
    analysis = compute_indicators_and_sniper(sym, name_ar, chart_df, forecast_24h)

    last_price = float(ticker.get("lastPrice", chart_df["close"].iloc[-1]))
    dec = price_decimals(last_price)
    payload = {
        "status": "ok",
        "market_type": "crypto",
        "symbol": sym,
        "name_ar": name_ar,
        "name_en": name_en,
        "unit": "USDT",
        "interval": interval,
        "current_price": round(last_price, dec),
        "change_24h_pct": round(float(ticker.get("priceChangePercent", 0.0)), 2),
        "high_24h": round(float(ticker.get("highPrice", chart_df["high"].tail(24).max())), dec),
        "low_24h": round(float(ticker.get("lowPrice", chart_df["low"].tail(24).min())), dec),
        "volume_24h": round(float(ticker.get("quoteVolume", chart_df["volume"].tail(24).sum())), 2),
        "forecast_24h": forecast_24h,
        "indicators": analysis["indicators"],
        "sniper": analysis["sniper"],
        "candles": analysis["candles"],
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    _crypto_cache[cache_key] = (now, payload)
    return payload


@router.get("/watchlist")
def get_crypto_watchlist() -> Dict[str, Any]:
    now = time.time()
    cached = _crypto_cache.get("watchlist")
    if cached and (now - cached[0] < 30):
        return cached[1]

    symbols = [c["symbol"] for c in CRYPTO_WATCHLIST]
    raw_tickers = _binance_get("/api/v3/ticker/24hr", {"symbols": str(symbols).replace("'", '"').replace(" ", "")})
    by_sym = {t["symbol"]: t for t in raw_tickers if isinstance(t, dict) and "symbol" in t}
    items = []
    for meta in CRYPTO_WATCHLIST:
        t = by_sym.get(meta["symbol"], {})
        p = float(t.get("lastPrice", 0.0))
        dec = price_decimals(p) if p > 0 else 2
        items.append({
            "symbol": meta["symbol"],
            "name_ar": meta["name_ar"],
            "name_en": meta["name_en"],
            "price": round(p, dec),
            "change_24h_pct": round(float(t.get("priceChangePercent", 0.0)), 2),
            "quote_volume_24h": round(float(t.get("quoteVolume", 0.0)), 2),
        })
    out = {"status": "ok", "items": items, "updated_at": datetime.now(timezone.utc).isoformat()}
    _crypto_cache["watchlist"] = (now, out)
    return out


@router.get("/analyze/{symbol}")
def analyze_crypto(
    symbol: str,
    interval: str = Query("1h"),
    limit: int = Query(120, ge=60, le=300),
) -> Dict[str, Any]:
    return _analyze_crypto_symbol(symbol, interval, limit)


@router.get("/sniper-scan")
def sniper_scan_crypto() -> Dict[str, Any]:
    now = time.time()
    cached = _crypto_cache.get("sniper_scan")
    if cached and (now - cached[0] < 60):
        return cached[1]

    alerts: List[Dict[str, Any]] = []
    scanned: List[Dict[str, Any]] = []
    for meta in CRYPTO_WATCHLIST[:12]:
        try:
            res = _analyze_crypto_symbol(meta["symbol"], interval="1h", limit=120)
            sn = res["sniper"]
            row = {
                "market_type": "crypto",
                "symbol": meta["symbol"],
                "name_ar": meta["name_ar"],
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
        "alerts": alerts,
        "scanned": scanned,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    _crypto_cache["sniper_scan"] = (now, out)
    return out
