"""Shared rating policy for both markets."""

from typing import Optional, Tuple


def assign_rating(
    score: float,
    buy_thr: float,
    sb_thr: float,
    vetoed: bool,
    trend_ok: Optional[bool],
    rsi14: Optional[float],
    has_real_catalyst: bool,
) -> Tuple[str, str]:
    if vetoed:
        return "AVOID", "Veto: regulatory/negative risk"
    if score >= sb_thr:
        if trend_ok is False:
            return "HOLD", "Capped: below 50-DMA"
        if rsi14 is not None and rsi14 > 75:
            return "BUY", "Capped: RSI overbought"
        if not has_real_catalyst:
            return "BUY", "Capped: no major catalyst"
        return "STRONG BUY", "All filters passed"
    if score >= buy_thr:
        if trend_ok is False:
            return "HOLD", "Capped: below 50-DMA"
        return "BUY", "Uptrend confirmed"
    if score >= 45.0:
        return "HOLD", ""
    return "AVOID", ""
