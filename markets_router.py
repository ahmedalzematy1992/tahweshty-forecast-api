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
            {"ticker": "HRHO.CA", "name_ar": "إي إف جي القابضة (هيرميس)", "name_en": "EFG Holding"},
            {"ticker": "ETEL.CA", "name_ar": "المصرية للاتصالات", "name_en": "Telecom Egypt"},
            {"ticker": "PHDC.CA", "name_ar": "بالم هيلز", "name_en": "Palm Hills"},
            {"ticker": "ORAS.CA", "name_ar": "أوراسكوم كونستراكشون", "name_en": "Orascom Construction"},
            {"ticker": "ABUK.CA", "name_ar": "أبو قير للأسمدة", "name_en": "Abu Qir Fertilizers"},
            {"ticker": "MFPC.CA", "name_ar": "موبكو للأسمدة", "name_en": "MOPCO"},
            {"ticker": "SKPC.CA", "name_ar": "سيدي كرير للبتروكيماويات", "name_en": "Sidi Kerir"},
            {"ticker": "AMOC.CA", "name_ar": "أموك للزيوت", "name_en": "AMOC"},
            {"ticker": "ESRS.CA", "name_ar": "حديد عز", "name_en": "Ezz Steel"},
            {"ticker": "EFID.CA", "name_ar": "إيديتا للصناعات الغذائية", "name_en": "Edita Food"},
            {"ticker": "JUFO.CA", "name_ar": "جهينة للصناعات الغذائية", "name_en": "Juhayna"},
            {"ticker": "ORWE.CA", "name_ar": "النساجون الشرقيون", "name_en": "Oriental Weavers"},
            {"ticker": "CIEB.CA", "name_ar": "كريدي أجريكول مصر", "name_en": "Credit Agricole Egypt"},
            {"ticker": "ADIB.CA", "name_ar": "مصرف أبوظبي الإسلامي مصر", "name_en": "ADIB Egypt"},
            {"ticker": "FAIT.CA", "name_ar": "بنك فيصل الإسلامي", "name_en": "Faisal Islamic Bank"},
            {"ticker": "HDBK.CA", "name_ar": "بنك التعمير والإسكان", "name_en": "Housing & Dev Bank"},
            {"ticker": "EXPA.CA", "name_ar": "بنك تنمية الصادرات", "name_en": "Export Dev Bank"},
            {"ticker": "CANA.CA", "name_ar": "بنك قناة السويس", "name_en": "Suez Canal Bank"},
            {"ticker": "BTFH.CA", "name_ar": "بلتون القابضة", "name_en": "Beltone Holding"},
            {"ticker": "EFIH.CA", "name_ar": "إي فاينانس", "name_en": "e-finance"},
            {"ticker": "EKHO.CA", "name_ar": "القابضة المصرية الكويتية ($)", "name_en": "Egypt Kuwait Holding"},
            {"ticker": "EKHOA.CA", "name_ar": "القابضة المصرية الكويتية (جنيه)", "name_en": "EKH EGP"},
            {"ticker": "HELI.CA", "name_ar": "مصر الجديدة للإسكان", "name_en": "Heliopolis Housing"},
            {"ticker": "MASR.CA", "name_ar": "مدينة مصر للإسكان", "name_en": "Madinet Masr"},
            {"ticker": "EMFD.CA", "name_ar": "إعمار مصر", "name_en": "Emaar Misr"},
            {"ticker": "ORHD.CA", "name_ar": "أوراسكوم للتنمية", "name_en": "Orascom Development"},
            {"ticker": "OCDI.CA", "name_ar": "سوديك", "name_en": "SODIC"},
            {"ticker": "CLHO.CA", "name_ar": "مستشفيات كليوباترا", "name_en": "Cleopatra Hospitals"},
            {"ticker": "ISPH.CA", "name_ar": "ابن سينا فارما", "name_en": "Ibnsina Pharma"},
            {"ticker": "RMDA.CA", "name_ar": "راميدا للأدوية", "name_en": "Rameda Pharma"},
            {"ticker": "GBCO.CA", "name_ar": "جي بي كورب (غبور)", "name_en": "GB Corp"},
            {"ticker": "ALCN.CA", "name_ar": "الإسكندرية لتداول الحاويات", "name_en": "Alex Containers"},
            {"ticker": "CSAG.CA", "name_ar": "القناة للتوكيلات الملاحية", "name_en": "Canal Shipping"},
            {"ticker": "ARCC.CA", "name_ar": "العربية للأسمنت", "name_en": "Arabian Cement"},
            {"ticker": "MCQE.CA", "name_ar": "مصر للأسمنت قنا", "name_en": "Misr Cement Qena"},
            {"ticker": "SVCE.CA", "name_ar": "جنوب الوادي للأسمنت", "name_en": "South Valley Cement"},
            {"ticker": "EGAL.CA", "name_ar": "مصر للألومنيوم", "name_en": "Egypt Aluminum"},
            {"ticker": "KIMA.CA", "name_ar": "كيما للكيماويات", "name_en": "KIMA"},
            {"ticker": "EGCH.CA", "name_ar": "كيما (الأسهم)", "name_en": "Egyptian Chemical"},
            {"ticker": "DOMT.CA", "name_ar": "دومتي للصناعات الغذائية", "name_en": "Domty"},
            {"ticker": "POUL.CA", "name_ar": "القاهرة للدواجن", "name_en": "Cairo Poultry"},
            {"ticker": "ISMQ.CA", "name_ar": "حديد والصلب للمناجم", "name_en": "Iron & Steel Mines"},
            {"ticker": "CCAP.CA", "name_ar": "القلعة القابضة", "name_en": "Qalaa Holdings"},
            {"ticker": "RAYA.CA", "name_ar": "راية القابضة", "name_en": "Raya Holding"},
            {"ticker": "DSCW.CA", "name_ar": "دايس للملابس الجاهزة", "name_en": "Dice Sport"},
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
            {"ticker": "1211.SR", "name_ar": "معادن", "name_en": "Ma'aden"},
            {"ticker": "2082.SR", "name_ar": "أكوا باور", "name_en": "ACWA Power"},
            {"ticker": "1010.SR", "name_ar": "بنك الرياض", "name_en": "Riyad Bank"},
            {"ticker": "1150.SR", "name_ar": "مصرف الإنماء", "name_en": "Alinma Bank"},
            {"ticker": "2280.SR", "name_ar": "المراعي", "name_en": "Almarai"},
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
            {"ticker": "EAND.AE", "name_ar": "اتصالات (&e)", "name_en": "e& (Etisalat)"},
            {"ticker": "IHC.AE", "name_ar": "العالمية القابضة (IHC)", "name_en": "IHC"},
            {"ticker": "TAQA.AE", "name_ar": "أبوظبي الوطنية للطاقة", "name_en": "TAQA"},
            {"ticker": "DEWA.AE", "name_ar": "ديوا (كهرباء ومياه دبي)", "name_en": "DEWA"},
            {"ticker": "EMIRATESNBD.AE", "name_ar": "الإمارات دبي الوطني", "name_en": "Emirates NBD"},
        ],
    },
    "global": {
        "label_ar": "أسهم عالمية",
        "label_en": "Global Blue Chips",
        "unit": "USD",
        "assets": [
            {"ticker": "NVDA", "name_ar": "إنفيديا (NVDA)", "name_en": "NVIDIA"},
            {"ticker": "AAPL", "name_ar": "أبل (AAPL)", "name_en": "Apple"},
            {"ticker": "MSFT", "name_ar": "مايكروسوفت (MSFT)", "name_en": "Microsoft"},
            {"ticker": "AMZN", "name_ar": "أمازون (AMZN)", "name_en": "Amazon"},
            {"ticker": "GOOGL", "name_ar": "جوجل (GOOGL)", "name_en": "Alphabet"},
            {"ticker": "META", "name_ar": "ميتا (META)", "name_en": "Meta"},
            {"ticker": "TSLA", "name_ar": "تسلا (TSLA)", "name_en": "Tesla"},
            {"ticker": "BRK-B", "name_ar": "بيركشاير هاثاواي (BRK-B)", "name_en": "Berkshire Hathaway"},
            {"ticker": "AVGO", "name_ar": "برودكوم (AVGO)", "name_en": "Broadcom"},
            {"ticker": "TSM", "name_ar": "تي إس إم سي (TSM)", "name_en": "TSMC"},
            {"ticker": "JPM", "name_ar": "جي بي مورجان (JPM)", "name_en": "JPMorgan Chase"},
            {"ticker": "V", "name_ar": "فيزا (V)", "name_en": "Visa"},
            {"ticker": "WMT", "name_ar": "وولمارت (WMT)", "name_en": "Walmart"},
            {"ticker": "LLY", "name_ar": "إيلي ليلي (LLY)", "name_en": "Eli Lilly"},
            {"ticker": "UNH", "name_ar": "يونايتد هيلث (UNH)", "name_en": "UnitedHealth"},
            {"ticker": "MA", "name_ar": "ماستركارد (MA)", "name_en": "Mastercard"},
            {"ticker": "XOM", "name_ar": "إكسون موبيل (XOM)", "name_en": "Exxon Mobil"},
            {"ticker": "ORCL", "name_ar": "أوراكل (ORCL)", "name_en": "Oracle"},
            {"ticker": "COST", "name_ar": "كوستكو (COST)", "name_en": "Costco"},
            {"ticker": "HD", "name_ar": "هوم ديبوت (HD)", "name_en": "Home Depot"},
            {"ticker": "PG", "name_ar": "بروكتر آند جامبل (PG)", "name_en": "Procter & Gamble"},
            {"ticker": "NFLX", "name_ar": "نتفليكس (NFLX)", "name_en": "Netflix"},
            {"ticker": "JNJ", "name_ar": "جونسون آند جونسون (JNJ)", "name_en": "Johnson & Johnson"},
            {"ticker": "BAC", "name_ar": "بنك أوف أمريكا (BAC)", "name_en": "Bank of America"},
            {"ticker": "ABBV", "name_ar": "أبفي (ABBV)", "name_en": "AbbVie"},
            {"ticker": "CRM", "name_ar": "سيلزفورس (CRM)", "name_en": "Salesforce"},
            {"ticker": "KO", "name_ar": "كوكاكولا (KO)", "name_en": "Coca-Cola"},
            {"ticker": "CVX", "name_ar": "شيفرون (CVX)", "name_en": "Chevron"},
            {"ticker": "MRK", "name_ar": "ميرك (MRK)", "name_en": "Merck"},
            {"ticker": "AMD", "name_ar": "إيه إم دي (AMD)", "name_en": "AMD"},
            {"ticker": "PEP", "name_ar": "بيبسيكو (PEP)", "name_en": "PepsiCo"},
            {"ticker": "TMO", "name_ar": "ثيرمو فيشر (TMO)", "name_en": "Thermo Fisher"},
            {"ticker": "LIN", "name_ar": "ليندي (LIN)", "name_en": "Linde"},
            {"ticker": "ACN", "name_ar": "أكسنتشر (ACN)", "name_en": "Accenture"},
            {"ticker": "MCD", "name_ar": "ماكدونالدز (MCD)", "name_en": "McDonald's"},
            {"ticker": "ADBE", "name_ar": "أدوبي (ADBE)", "name_en": "Adobe"},
            {"ticker": "CSCO", "name_ar": "سيسكو (CSCO)", "name_en": "Cisco"},
            {"ticker": "WFC", "name_ar": "ويلز فارجو (WFC)", "name_en": "Wells Fargo"},
            {"ticker": "ABT", "name_ar": "أبوت (ABT)", "name_en": "Abbott"},
            {"ticker": "IBM", "name_ar": "آي بي إم (IBM)", "name_en": "IBM"},
            {"ticker": "GE", "name_ar": "جنرال إلكتريك (GE)", "name_en": "GE Aerospace"},
            {"ticker": "CAT", "name_ar": "كاتربيلر (CAT)", "name_en": "Caterpillar"},
            {"ticker": "INTU", "name_ar": "إنتويت (INTU)", "name_en": "Intuit"},
            {"ticker": "QCOM", "name_ar": "كوالكوم (QCOM)", "name_en": "Qualcomm"},
            {"ticker": "TXN", "name_ar": "تكساس إنسترومنتس (TXN)", "name_en": "Texas Instruments"},
            {"ticker": "AMGN", "name_ar": "أمجن (AMGN)", "name_en": "Amgen"},
            {"ticker": "UBER", "name_ar": "أوبر (UBER)", "name_en": "Uber"},
            {"ticker": "PLTR", "name_ar": "بالانتير (PLTR)", "name_en": "Palantir"},
            {"ticker": "NKE", "name_ar": "نايكي (NKE)", "name_en": "Nike"},
            {"ticker": "DIS", "name_ar": "ديزني (DIS)", "name_en": "Disney"},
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

    if (df.empty or len(df) < 20) and interval != "1d":
        # Graceful fallback to daily candles for regional/illiquid markets when intraday bars are unavailable (eliminates HTTP 404)
        return _fetch_ohlcv_df(ticker, "1d")

    if df.empty or len(df) < 5:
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
        targets = [a["ticker"] for a in MARKET_CATALOG[g]["assets"][:12]]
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
