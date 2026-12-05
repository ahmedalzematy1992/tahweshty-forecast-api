import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, Tuple

import requests
from fastapi import APIRouter

router = APIRouter(prefix="/api/v1/spot", tags=["Commercial-Safe Spot & Regional Gold/FX"])

TROY_OUNCE_GRAMS = 31.1034768
SPOT_CACHE_TTL_SEC = 300  # 5 minutes
_spot_cache: Tuple[float, Dict[str, Any]] = (0.0, {})


def _fetch_open_er_fx() -> Dict[str, float]:
    """Commercial-safe CC-BY 4.0 FX feed (open.er-api.com) with Fawaz MIT fallback."""
    urls = [
        "https://open.er-api.com/v6/latest/USD",
        "https://cdn.jsdelivr.net/npm/@fawazahmed0/currency-api@latest/v1/currencies/usd.json",
    ]
    for u in urls:
        try:
            r = requests.get(u, timeout=10, headers={"User-Agent": "TahweshtyCommercialSpot/1.0"})
            if r.status_code != 200:
                continue
            j = r.json()
            if "rates" in j and isinstance(j["rates"], dict):
                return {k.upper(): float(v) for k, v in j["rates"].items() if isinstance(v, (int, float)) and v > 0}
            if "usd" in j and isinstance(j["usd"], dict):
                return {k.upper(): float(v) for k, v in j["usd"].items() if isinstance(v, (int, float)) and v > 0}
        except Exception:
            continue
    return {}


def _fetch_metal_spot_usd(metal: str) -> Tuple[float, str]:
    """Commercial-safe Gold (XAU) & Silver (XAG) spot price in USD/oz."""
    try:
        r = requests.get(
            f"https://api.gold-api.com/price/{metal}",
            timeout=10,
            headers={"User-Agent": "TahweshtyCommercialSpot/1.0"},
        )
        if r.status_code == 200:
            p = float(r.json().get("price") or 0.0)
            if p > 0:
                return p, "gold-api.com"
    except Exception:
        pass

    if metal == "XAU":
        for base in ("https://data-api.binance.vision", "https://api.binance.com"):
            try:
                r = requests.get(f"{base}/api/v3/ticker/price?symbol=PAXGUSDT", timeout=8)
                if r.status_code == 200:
                    p = float(r.json().get("price") or 0.0)
                    if p > 0:
                        return p, "Binance Public (PAXGUSDT)"
            except Exception:
                continue
    return 0.0, "unavailable"


def _build_regional_board(
    country_code: str,
    currency: str,
    fx_per_usd: float,
    xau_oz_usd: float,
    xag_oz_usd: float,
    local_premium_pct: float = 0.0,
) -> Dict[str, Any]:
    mult = 1.0 + (local_premium_pct / 100.0)
    g24_mid = (xau_oz_usd / TROY_OUNCE_GRAMS) * fx_per_usd * mult
    g21_mid = g24_mid * (21.0 / 24.0)
    g18_mid = g24_mid * (18.0 / 24.0)
    pound_mid = g21_mid * 8.0
    s999_mid = (xag_oz_usd / TROY_OUNCE_GRAMS) * fx_per_usd * mult

    gold_spread = 0.0045
    silver_spread = 0.015

    return {
        "country": country_code,
        "currency": currency,
        "gold24k": round(g24_mid, 2),
        "gold24kBuy": round(g24_mid * (1.0 - gold_spread), 2),
        "gold24kSell": round(g24_mid * (1.0 + gold_spread), 2),
        "gold21k": round(g21_mid, 2),
        "gold21kBuy": round(g21_mid * (1.0 - gold_spread), 2),
        "gold21kSell": round(g21_mid * (1.0 + gold_spread), 2),
        "gold18k": round(g18_mid, 2),
        "gold18kBuy": round(g18_mid * (1.0 - gold_spread), 2),
        "gold18kSell": round(g18_mid * (1.0 + gold_spread), 2),
        "goldPound": round(pound_mid, 2),
        "goldPoundBuy": round(pound_mid * (1.0 - gold_spread), 2),
        "goldPoundSell": round(pound_mid * (1.0 + gold_spread), 2),
        "silver999": round(s999_mid, 2),
        "silver999Buy": round(s999_mid * (1.0 - silver_spread), 2),
        "silver999Sell": round(s999_mid * (1.0 + silver_spread), 2),
        "source": "Commercial Spot (Global XAU/XAG × Official FX)",
    }


@router.get("/all")
def get_commercial_spot_all(refresh: bool = False) -> Dict[str, Any]:
    global _spot_cache
    now = time.time()
    if not refresh and _spot_cache[1] and (now - _spot_cache[0] < SPOT_CACHE_TTL_SEC):
        return _spot_cache[1]

    fx = _fetch_open_er_fx()
    xau_usd, xau_src = _fetch_metal_spot_usd("XAU")
    xag_usd, xag_src = _fetch_metal_spot_usd("XAG")

    egp_rate = fx.get("EGP", 0.0)
    aed_rate = fx.get("AED", 3.6725)
    sar_rate = fx.get("SAR", 3.75)

    egypt_premium_pct = float(os.getenv("EGYPT_SAGHA_PREMIUM_PCT", "0.0") or 0.0)

    boards: Dict[str, Any] = {}
    if xau_usd > 0 and egp_rate > 0:
        boards["EG"] = _build_regional_board("EG", "EGP", egp_rate, xau_usd, xag_usd, egypt_premium_pct)
    if xau_usd > 0 and aed_rate > 0:
        boards["AE"] = _build_regional_board("AE", "AED", aed_rate, xau_usd, xag_usd, 0.0)
    if xau_usd > 0 and sar_rate > 0:
        boards["SA"] = _build_regional_board("SA", "SAR", sar_rate, xau_usd, xag_usd, 0.0)

    wanted_fx = ["EGP", "AED", "SAR", "EUR", "GBP", "KWD", "QAR", "BHD", "OMR", "JOD", "TRY", "CAD", "AUD", "CHF", "JPY", "CNY"]
    fx_subset = {k: round(fx[k], 6) for k in wanted_fx if k in fx}

    payload = {
        "status": "ok",
        "license_mode": "COMMERCIAL_SAFE",
        "attribution": "FX via ExchangeRate-API (CC-BY 4.0) & Fawaz MIT; Metals via Gold-API / Binance Public",
        "xau_oz_usd": round(xau_usd, 2),
        "xau_source": xau_src,
        "xag_oz_usd": round(xag_usd, 3),
        "xag_source": xag_src,
        "fx_per_usd": fx_subset,
        "regional_gold": boards,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    _spot_cache = (now, payload)
    return payload
