"""Yahoo Finance adapters for market regimes and price snapshots."""

from typing import Dict, List, Optional

import pandas as pd
import yfinance as yf

from stock_core.market_metrics import compute_atr, compute_rsi


def get_market_regime(index_sym: str, vix_sym: str) -> Dict:
    regime = {
        "index_symbol": index_sym,
        "vix_symbol": vix_sym,
        "index_close": None,
        "index_dma20": None,
        "vix": None,
        "status": "NEUTRAL",
        "risk_off": False,
        "buy_threshold": 60.0,
        "strong_buy_threshold": 75.0,
        "note": "Normal thresholds (BUY 60+, STRONG BUY 75+).",
    }
    try:
        idx_df = yf.download(index_sym, period="3mo", auto_adjust=True, progress=False)
        if not idx_df.empty:
            if isinstance(idx_df.columns, pd.MultiIndex):
                idx_df.columns = idx_df.columns.get_level_values(0)
            close = idx_df["Close"].dropna()
            if len(close) >= 20:
                last_c = float(close.iloc[-1])
                dma20 = float(close.tail(20).mean())
                regime["index_close"] = round(last_c, 2)
                regime["index_dma20"] = round(dma20, 2)
                above = last_c >= dma20
                regime["status"] = "RISK-ON" if above else "RISK-OFF"
                regime["risk_off"] = not above
    except Exception:
        pass

    try:
        vix_df = yf.download(vix_sym, period="1mo", auto_adjust=True, progress=False)
        if not vix_df.empty:
            if isinstance(vix_df.columns, pd.MultiIndex):
                vix_df.columns = vix_df.columns.get_level_values(0)
            v = float(vix_df["Close"].dropna().iloc[-1])
            regime["vix"] = round(v, 2)
            if v >= 22.0:
                regime["status"] = "RISK-OFF"
                regime["risk_off"] = True
    except Exception:
        pass

    if regime["risk_off"]:
        regime["buy_threshold"] = 68.0
        regime["strong_buy_threshold"] = 82.0
        regime["note"] = "Defensive regime: raised thresholds (BUY 68+, STRONG BUY 82+)."
    return regime


def batch_price_snapshots(symbols: List[str]) -> Dict[str, Dict[str, Optional[float]]]:
    """Bound provider requests when scoring a full market universe."""
    snapshots = {}
    for offset in range(0, len(symbols), 100):
        snapshots.update(_batch_price_snapshots(symbols[offset:offset + 100]))
    return snapshots


def _batch_price_snapshots(symbols: List[str]) -> Dict[str, Dict[str, Optional[float]]]:
    empty = {
        "last_close": None, "vol_ratio": None, "ret_5d_pct": None,
        "ema20": None, "dma50": None, "rsi14": None, "atr14": None,
        "trend_ok": None,
    }
    snaps: Dict[str, Dict[str, Optional[float]]] = {s: dict(empty) for s in symbols}
    if not symbols:
        return snaps
    try:
        raw = yf.download(symbols, period="4mo", auto_adjust=True, progress=False, group_by="ticker", threads=True)
    except Exception as exc:
        print(f"Batch price download warning: {exc}")
        return snaps

    single = len(symbols) == 1
    if single and isinstance(raw.columns, pd.MultiIndex):
        for level in range(raw.columns.nlevels):
            if "Close" in raw.columns.get_level_values(level):
                raw.columns = raw.columns.get_level_values(level)
                break
    for sym in symbols:
        try:
            df = raw if single else raw[sym]
            if df is None or df.empty:
                continue
            df = df.dropna(subset=["Close"])
            if df.empty:
                continue
            close = df["Close"]
            last_close = float(close.iloc[-1])
            avg_vol = float(df["Volume"].iloc[:-1].tail(20).mean()) if len(df) > 2 else 0.0
            last_vol = float(df["Volume"].iloc[-1])
            vol_ratio = round(last_vol / avg_vol, 2) if avg_vol > 0 else None
            ret_5d = round((last_close - float(close.iloc[-6])) / float(close.iloc[-6]) * 100.0, 2) if len(close) >= 6 else None
            ema20 = round(float(close.ewm(span=20, adjust=False).mean().iloc[-1]), 2) if len(close) >= 20 else None
            dma50 = round(float(close.tail(50).mean()), 2) if len(close) >= 50 else None
            rsi14 = compute_rsi(close, 14)
            atr14 = compute_atr(df, 14)
            trend_ok = bool(last_close >= dma50) if dma50 is not None else None
            snaps[sym] = {
                "last_close": round(last_close, 2),
                "vol_ratio": vol_ratio,
                "ret_5d_pct": ret_5d,
                "ema20": ema20,
                "dma50": dma50,
                "rsi14": rsi14,
                "atr14": atr14,
                "trend_ok": trend_ok,
            }
        except Exception:
            continue
    return snaps
