import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0).clip(0.0, 100.0)


def compute_macd(close: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    hist = macd - signal
    return macd, signal, hist


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean().bfill()


def price_decimals(price: float) -> int:
    if price >= 1000:
        return 2
    if price >= 10:
        return 2
    if price >= 1:
        return 4
    return 6


def compute_forecast_24h(hourly_df: pd.DataFrame, forward_steps: int = 24) -> Dict[str, Any]:
    """
    Lightweight 24h AI Price Forecast trained on up to 500 hourly candles using
    StandardScaler + Ridge(alpha=10.0) with 80/20 chronological validation.
    """
    if hourly_df is None or len(hourly_df) < 60:
        last_p = float(hourly_df["close"].iloc[-1]) if hourly_df is not None and not hourly_df.empty else 0.0
        dec = price_decimals(last_p)
        return {
            "predicted_price": round(last_p, dec),
            "change_pct": 0.0,
            "direction": "sideways",
            "band_low_80": round(last_p * 0.985, dec),
            "band_high_80": round(last_p * 1.015, dec),
            "ai_confidence_pct": 40.0,
        }

    df = hourly_df.tail(500).copy().reset_index(drop=True)
    close = df["close"].astype(float).clip(lower=1e-9)
    vol = df["volume"].astype(float).replace(0.0, np.nan).ffill().fillna(1.0)

    log_c = np.log(close)
    df["ret_1h"] = log_c - log_c.shift(1)
    df["ret_4h"] = log_c - log_c.shift(4)
    df["ret_12h"] = log_c - log_c.shift(12)
    df["ret_24h"] = log_c - log_c.shift(24)
    df["vol_24h"] = df["ret_1h"].rolling(24, min_periods=8).std()

    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    df["ema_ratio"] = (ema20 / ema50.replace(0.0, np.nan)) - 1.0
    df["rsi_14"] = compute_rsi(close, 14)
    _, _, macd_hist = compute_macd(close)
    df["macd_hist"] = macd_hist / close
    vol_sma = vol.rolling(24, min_periods=6).mean().replace(0.0, np.nan)
    df["vol_ratio"] = (vol / vol_sma).fillna(1.0).clip(0.1, 10.0)

    feat_cols = [
        "ret_1h",
        "ret_4h",
        "ret_12h",
        "ret_24h",
        "vol_24h",
        "ema_ratio",
        "rsi_14",
        "macd_hist",
        "vol_ratio",
    ]

    step = max(2, min(forward_steps, max(2, len(df) // 6)))
    df["target"] = log_c.shift(-step) - log_c

    train_df = df[feat_cols + ["target"]].replace([np.inf, -np.inf], np.nan).dropna()
    current_price = float(close.iloc[-1])
    dec = price_decimals(current_price)

    if len(train_df) < 40:
        return {
            "predicted_price": round(current_price, dec),
            "change_pct": 0.0,
            "direction": "sideways",
            "band_low_80": round(current_price * 0.985, dec),
            "band_high_80": round(current_price * 1.015, dec),
            "ai_confidence_pct": 42.0,
        }

    X = train_df[feat_cols].to_numpy(dtype=float)
    y = train_df["target"].to_numpy(dtype=float)
    split_idx = int(len(X) * 0.8)
    X_tr, X_val = X[:split_idx], X[split_idx:]
    y_tr, y_val = y[:split_idx], y[split_idx:]

    val_pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=10.0))])
    val_pipe.fit(X_tr, y_tr)
    val_pred = val_pipe.predict(X_val)
    residuals = y_val - val_pred
    residual_std = float(np.std(residuals)) if len(residuals) > 1 else 0.025
    dir_acc = float(np.mean(np.sign(val_pred) == np.sign(y_val))) if len(y_val) > 0 else 0.50

    full_pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=10.0))])
    full_pipe.fit(X, y)
    X_latest = df[feat_cols].replace([np.inf, -np.inf], np.nan).ffill().bfill().iloc[[-1]].to_numpy(dtype=float)
    pred_log_ret = float(np.clip(full_pipe.predict(X_latest)[0], -0.18, 0.18))

    predicted_price = current_price * math.exp(pred_log_ret)
    change_pct = ((predicted_price - current_price) / current_price) * 100.0
    band_low = current_price * math.exp(pred_log_ret - 1.28 * residual_std)
    band_high = current_price * math.exp(pred_log_ret + 1.28 * residual_std)
    ai_conf = float(np.clip((0.55 * math.exp(-3.0 * residual_std) + 0.45 * dir_acc) * 100.0, 28.0, 89.0))

    direction = "up" if change_pct >= 0.35 else ("down" if change_pct <= -0.35 else "sideways")
    return {
        "predicted_price": round(predicted_price, dec),
        "change_pct": round(change_pct, 2),
        "direction": direction,
        "band_low_80": round(band_low, dec),
        "band_high_80": round(band_high, dec),
        "ai_confidence_pct": round(ai_conf, 1),
    }


def compute_indicators_and_sniper(
    symbol: str,
    display_name_ar: str,
    chart_df: pd.DataFrame,
    forecast_24h: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Computes chart overlays (EMA20, EMA50, RSI14, MACD, ATR14, S1/R1)
    and evaluates strict Sniper Mode (وضع القنص) multi-confluence signals.
    """
    df = chart_df.copy().reset_index(drop=True)
    close = df["close"].astype(float)
    vol = df["volume"].astype(float).fillna(0.0)

    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    rsi14 = compute_rsi(close, 14)
    macd_line, macd_sig, macd_hist = compute_macd(close)
    atr14 = compute_atr(df, 14)
    vol_sma = vol.rolling(20, min_periods=5).mean().replace(0.0, np.nan)
    vol_ratio_series = (vol / vol_sma).fillna(1.0)

    last_close = float(close.iloc[-1])
    last_ema20 = float(ema20.iloc[-1])
    last_ema50 = float(ema50.iloc[-1])
    last_rsi = float(rsi14.iloc[-1])
    last_macd_hist = float(macd_hist.iloc[-1])
    prev_macd_hist = float(macd_hist.iloc[-2]) if len(macd_hist) >= 2 else last_macd_hist
    last_atr = float(atr14.iloc[-1]) if pd.notna(atr14.iloc[-1]) else last_close * 0.015
    last_vol_ratio = float(vol_ratio_series.iloc[-1])

    recent_window = df.tail(30)
    support_1 = float(recent_window["low"].min())
    resistance_1 = float(recent_window["high"].max())
    dec = price_decimals(last_close)

    # Strict Sniper Mode Scoring (0..100)
    bull_pts = 0
    bear_pts = 0
    fc_dir = forecast_24h.get("direction", "sideways")
    fc_conf = float(forecast_24h.get("ai_confidence_pct", 50.0))

    if last_ema20 > last_ema50:
        bull_pts += 25
    elif last_ema20 < last_ema50:
        bear_pts += 25

    if 28.0 <= last_rsi <= 58.0:
        bull_pts += 20
    elif last_rsi < 28.0:
        bull_pts += 25  # deep oversold bounce zone
    elif last_rsi >= 66.0:
        bear_pts += 25

    if last_macd_hist > 0 or last_macd_hist > prev_macd_hist:
        bull_pts += 20
    if last_macd_hist < 0 and last_macd_hist <= prev_macd_hist:
        bear_pts += 20

    if last_vol_ratio >= 1.1:
        bull_pts += 10
        bear_pts += 10

    if fc_dir == "up" and fc_conf >= 58.0:
        bull_pts += 25
    elif fc_dir == "down" and fc_conf >= 58.0:
        bear_pts += 25

    # Strict trigger thresholds
    if bull_pts >= 75 and last_rsi < 66.0 and fc_dir != "down":
        signal = "SNIPER_BUY"
        score = min(98, bull_pts)
        entry = last_close
        stop_loss = max(support_1 * 0.995, last_close - 1.5 * last_atr)
        risk = max(last_close * 0.005, entry - stop_loss)
        tp1 = entry + 2.0 * risk
        tp2 = entry + 3.2 * risk
        title_ar = f"🎯 فرصة قنص شراء: {display_name_ar}"
        reason_ar = (
            f"تقاطع إيجابي EMA20/50 مع RSI={last_rsi:.1f} وزخم MACD داعم "
            f"وتوقع 24 ساعة صاعد (+{forecast_24h['change_pct']}%) بيقين {fc_conf:.0f}%."
        )
        push_worthy = score >= 80 and fc_conf >= 60.0
    elif bear_pts >= 75 and last_rsi > 34.0 and fc_dir != "up":
        signal = "SNIPER_SELL"
        score = min(98, bear_pts)
        entry = last_close
        stop_loss = min(resistance_1 * 1.005, last_close + 1.5 * last_atr)
        risk = max(last_close * 0.005, stop_loss - entry)
        tp1 = max(0.0, entry - 2.0 * risk)
        tp2 = max(0.0, entry - 3.2 * risk)
        title_ar = f"🎯 تحذير قنص بيع/جني أرباح: {display_name_ar}"
        reason_ar = (
            f"ضعف زخم تحت EMA50 مع RSI={last_rsi:.1f} وMACD سلبي "
            f"وتوقع 24 ساعة هابط ({forecast_24h['change_pct']}%) بيقين {fc_conf:.0f}%."
        )
        push_worthy = score >= 80 and fc_conf >= 60.0
    else:
        signal = "WAIT"
        score = max(bull_pts, bear_pts)
        entry = last_close
        stop_loss = max(0.0, last_close - 1.5 * last_atr)
        tp1 = last_close + 2.0 * last_atr
        tp2 = last_close + 3.2 * last_atr
        title_ar = f"⏳ وضع الانتظار: {display_name_ar}"
        reason_ar = (
            f"لا يوجد تقاطع قنص مكتمل حالياً (RSI={last_rsi:.1f} • توقع 24 ساعة: {forecast_24h['change_pct']:+.2f}%). "
            "وضع القنص ينتظر تأكيد الاتجاه والزخم معاً."
        )
        push_worthy = False

    rr = round(abs(tp1 - entry) / max(1e-9, abs(entry - stop_loss)), 2)

    # Compact candle array for fast Binance-style Canvas rendering
    candles_out: List[Dict[str, Any]] = []
    for i in range(len(df)):
        row = df.iloc[i]
        candles_out.append({
            "t": int(row["ts"]),
            "o": round(float(row["open"]), dec),
            "h": round(float(row["high"]), dec),
            "l": round(float(row["low"]), dec),
            "c": round(float(row["close"]), dec),
            "v": round(float(row["volume"]), 2),
            "ema20": round(float(ema20.iloc[i]), dec),
            "ema50": round(float(ema50.iloc[i]), dec),
        })

    return {
        "indicators": {
            "ema20": round(last_ema20, dec),
            "ema50": round(last_ema50, dec),
            "rsi_14": round(last_rsi, 1),
            "macd_hist": round(last_macd_hist, 6),
            "atr_14": round(last_atr, dec),
            "volume_ratio": round(last_vol_ratio, 2),
            "support_1": round(support_1, dec),
            "resistance_1": round(resistance_1, dec),
        },
        "sniper": {
            "signal": signal,
            "score": int(score),
            "entry_price": round(entry, dec),
            "stop_loss": round(stop_loss, dec),
            "tp1": round(tp1, dec),
            "tp2": round(tp2, dec),
            "risk_reward": rr,
            "title_ar": title_ar,
            "reason_ar": reason_ar,
            "push_worthy": push_worthy,
        },
        "candles": candles_out,
    }
