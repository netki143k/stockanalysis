"""Select one forecast per stock and trading date for evaluation.

Selection uses forecast information only, never realized returns. Highest score
wins, with the first input row breaking ties. Without scores, input order wins.
"""

import pandas as pd


def unique_stock_days(frame: pd.DataFrame) -> pd.DataFrame:
    """Return one row per valid date and normalized symbol."""
    if frame.empty:
        return frame.copy()
    out = frame.copy()
    out["symbol"] = out["symbol"].fillna("").astype(str).str.strip().str.upper()
    out = out[out["symbol"].ne("") & out["date"].notna() & out["date"].ne("")].copy()
    if "score" in out.columns:
        out["_selection_score"] = pd.to_numeric(out["score"], errors="coerce")
        out = out.sort_values("_selection_score", ascending=False, kind="stable", na_position="last")
        out = out.drop(columns="_selection_score")
    return out.drop_duplicates(["date", "symbol"], keep="first").reset_index(drop=True)
