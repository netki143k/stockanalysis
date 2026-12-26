"""
Build a static GitHub Pages HTML dashboard from the latest NSE and US pre-market CSV reports.

Outputs:
  - docs/index.html
  - docs/latest.json
"""

from __future__ import annotations

import datetime as dt
import html
import json
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


def find_latest_report(folder: Path) -> Optional[Path]:
    if not folder.exists():
        return None
    reports = sorted(folder.glob("premarket_report_*.csv"))
    return reports[-1] if reports else None


def load_market_rows(report_path: Optional[Path], market: str, currency: str, price_col: str) -> List[Dict]:
    if not report_path or not report_path.exists():
        return []
    df = pd.read_csv(report_path)
    report_date = report_path.stem.replace("premarket_report_", "")
    rows: List[Dict] = []
    for _, r in df.iterrows():
        price_val = r.get(price_col)
        if pd.isna(price_val):
            price_val = None
        else:
            price_val = round(float(price_val), 2)

        def _num(col: str, default: float = 0.0) -> float:
            val = r.get(col, default)
            return round(float(val), 2) if not pd.isna(val) else default

        rows.append({
            "market": market,
            "currency": currency,
            "report_date": report_date,
            "symbol": str(r.get("symbol", "")),
            "company_name": str(r.get("company_name", "")),
            "sector": str(r.get("sector", "")),
            "last_close": price_val,
            "news_count": int(r.get("news_count", 0)) if not pd.isna(r.get("news_count", 0)) else 0,
            "avg_sentiment": round(float(r.get("avg_sentiment", 0.0)), 3) if not pd.isna(r.get("avg_sentiment", 0.0)) else 0.0,
            "matched_rules": int(r.get("matched_rules", 0)) if not pd.isna(r.get("matched_rules", 0)) else 0,
            "expected_move_pct": _num("expected_move_pct"),
            "upside_p75_pct": _num("upside_p75_pct"),
            "hist_win_rate_pct": round(float(r.get("hist_win_rate_pct", 50.0)), 1) if not pd.isna(r.get("hist_win_rate_pct", 50.0)) else 50.0,
            "score": round(float(r.get("score", 0.0)), 1) if not pd.isna(r.get("score", 0.0)) else 0.0,
            "rating": str(r.get("rating", "HOLD")),
            "top_category": str(r.get("top_category", "General")),
            "top_headline": str(r.get("top_headline", "")),
        })
    return rows


def rating_badge(rating: str) -> str:
    r = rating.upper()
    if "STRONG BUY" in r:
        cls = "badge-strong-buy"
    elif r == "BUY":
        cls = "badge-buy"
    elif r == "HOLD":
        cls = "badge-hold"
    else:
        cls = "badge-avoid"
    return f'<span class="badge {cls}">{html.escape(r)}</span>'


def fmt_price(val: Optional[float], currency: str) -> str:
    if val is None:
        return "—"
    return f"{currency}{val:,.2f}"


def fmt_pct(val: float) -> str:
    sign = "+" if val > 0 else ""
    cls = "pos" if val > 0 else ("neg" if val < 0 else "flat")
    return f'<span class="{cls}">{sign}{val:.2f}%</span>'


def build_html(payload: Dict) -> str:
    all_rows: List[Dict] = payload["rows"]
    updated_at: str = payload["updated_utc"]
    nse_date: str = payload["nse_report_date"] or "Not yet run"
    us_date: str = payload["us_report_date"] or "Not yet run"

    strong_buys = [r for r in all_rows if r["rating"].upper() == "STRONG BUY"]
    buys = [r for r in all_rows if r["rating"].upper() == "BUY"]
    # Top 10 priority: STRONG BUY first, then highest composite score
    top_10 = sorted(
        all_rows,
        key=lambda x: (
            2 if x["rating"].upper() == "STRONG BUY" else (1 if x["rating"].upper() == "BUY" else 0),
            x["score"],
        ),
        reverse=True,
    )[:10]

    def render_tr(idx: int, r: Dict) -> str:
        headline_esc = html.escape(r["top_headline"])
        sym_esc = html.escape(r["symbol"])
        name_esc = html.escape(r["company_name"])
        mkt = html.escape(r["market"])
        cat_esc = html.escape(r["top_category"])
        return (
            f'<tr data-market="{mkt}" data-rating="{html.escape(r["rating"].upper())}" '
            f'data-search="{sym_esc.lower()} {name_esc.lower()} {mkt.lower()} {cat_esc.lower()}">'
            f'<td class="num">{idx}</td>'
            f'<td><div class="sym">{sym_esc} <span class="mkt-tag mkt-{mkt.lower()}">{mkt}</span></div>'
            f'<div class="sub">{name_esc}</div></td>'
            f'<td>{rating_badge(r["rating"])}</td>'
            f'<td class="num score-cell">{r["score"]:.1f}</td>'
            f'<td class="num">{fmt_price(r["last_close"], r["currency"])}</td>'
            f'<td class="num">{fmt_pct(r["expected_move_pct"])}</td>'
            f'<td class="num">{fmt_pct(r["upside_p75_pct"])}</td>'
            f'<td class="num">{r["hist_win_rate_pct"]:.1f}%</td>'
            f'<td><span class="cat">{cat_esc}</span><div class="headline">{headline_esc}</div></td>'
            f"</tr>"
        )

    top_rows_html = "\n".join(render_tr(i + 1, r) for i, r in enumerate(top_10))
    all_rows_html = "\n".join(
        render_tr(i + 1, r)
        for i, r in enumerate(sorted(all_rows, key=lambda x: x["score"], reverse=True))
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Daily Strong Buy Stock Dashboard</title>
  <style>
    :root {{
      --bg: #0b1020;
      --card: #121a30;
      --card-border: #223052;
      --text: #eef2ff;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --pos: #22c55e;
      --neg: #f43f5e;
      --warn: #f59e0b;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }}
    .wrap {{
      max-width: 1220px;
      margin: 0 auto;
      padding: 24px 16px 48px;
    }}
    header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-end;
      gap: 12px;
      margin-bottom: 20px;
    }}
    h1 {{
      margin: 0;
      font-size: 1.75rem;
      letter-spacing: -0.02em;
    }}
    .subtitle {{
      color: var(--muted);
      font-size: 0.92rem;
      margin-top: 4px;
    }}
    .stats {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 12px;
      margin-bottom: 22px;
    }}
    .stat {{
      background: var(--card);
      border: 1px solid var(--card-border);
      border-radius: 12px;
      padding: 14px 16px;
    }}
    .stat-label {{
      color: var(--muted);
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }}
    .stat-val {{
      font-size: 1.45rem;
      font-weight: 700;
      margin-top: 4px;
    }}
    .section {{
      background: var(--card);
      border: 1px solid var(--card-border);
      border-radius: 14px;
      padding: 18px;
      margin-bottom: 20px;
    }}
    .section-head {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      margin-bottom: 12px;
    }}
    h2 {{
      margin: 0;
      font-size: 1.15rem;
    }}
    .controls {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }}
    button, input {{
      background: #0d1426;
      color: var(--text);
      border: 1px solid var(--card-border);
      border-radius: 8px;
      padding: 6px 12px;
      font-size: 0.85rem;
    }}
    button {{ cursor: pointer; }}
    button.active {{
      background: var(--accent);
      color: #08101f;
      border-color: var(--accent);
      font-weight: 600;
    }}
    input {{ min-width: 190px; }}
    .table-wrap {{ overflow-x: auto; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      min-width: 860px;
    }}
    th, td {{
      text-align: left;
      padding: 10px 8px;
      border-bottom: 1px solid #1c2742;
      vertical-align: top;
      font-size: 0.88rem;
    }}
    th {{
      color: var(--muted);
      font-size: 0.76rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    .num {{ text-align: right; white-space: nowrap; }}
    .sym {{ font-weight: 700; }}
    .sub {{ color: var(--muted); font-size: 0.78rem; }}
    .score-cell {{ font-weight: 700; color: var(--accent); }}
    .pos {{ color: var(--pos); font-weight: 600; }}
    .neg {{ color: var(--neg); font-weight: 600; }}
    .flat {{ color: var(--muted); }}
    .badge {{
      display: inline-block;
      padding: 3px 8px;
      border-radius: 999px;
      font-size: 0.72rem;
      font-weight: 700;
      white-space: nowrap;
    }}
    .badge-strong-buy {{ background: rgba(34, 197, 94, 0.22); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.45); }}
    .badge-buy {{ background: rgba(56, 189, 248, 0.18); color: #7dd3fc; border: 1px solid rgba(56, 189, 248, 0.4); }}
    .badge-hold {{ background: rgba(245, 158, 11, 0.18); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.35); }}
    .badge-avoid {{ background: rgba(244, 63, 94, 0.18); color: #fda4af; border: 1px solid rgba(244, 63, 94, 0.4); }}
    .mkt-tag {{
      font-size: 0.65rem;
      padding: 1px 5px;
      border-radius: 4px;
      margin-left: 4px;
      vertical-align: middle;
      font-weight: 700;
    }}
    .mkt-nse {{ background: #312e81; color: #c7d2fe; }}
    .mkt-us {{ background: #14532d; color: #bbf7d0; }}
    .cat {{
      display: inline-block;
      font-size: 0.7rem;
      color: var(--accent);
      background: rgba(56, 189, 248, 0.12);
      padding: 1px 6px;
      border-radius: 4px;
      margin-bottom: 3px;
    }}
    .headline {{ color: #cbd5e1; font-size: 0.8rem; max-width: 340px; }}
    footer {{
      color: var(--muted);
      font-size: 0.78rem;
      text-align: center;
      margin-top: 24px;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Daily Strong Buy Stock Dashboard</h1>
        <div class="subtitle">Automated pre-market news &amp; rule-based scoring for NSE (India) and US markets</div>
      </div>
      <div class="subtitle">Last built: {html.escape(updated_at)}</div>
    </header>

    <div class="stats">
      <div class="stat">
        <div class="stat-label">Strong Buy Signals</div>
        <div class="stat-val" style="color: var(--pos);">{len(strong_buys)}</div>
      </div>
      <div class="stat">
        <div class="stat-label">Buy Signals</div>
        <div class="stat-val" style="color: var(--accent);">{len(buys)}</div>
      </div>
      <div class="stat">
        <div class="stat-label">NSE Report Date</div>
        <div class="stat-val" style="font-size: 1.15rem;">{html.escape(nse_date)}</div>
      </div>
      <div class="stat">
        <div class="stat-label">US Report Date</div>
        <div class="stat-val" style="font-size: 1.15rem;">{html.escape(us_date)}</div>
      </div>
    </div>

    <div class="section">
      <div class="section-head">
        <h2>Top 10 Picks (Strong Buy &amp; Highest Score)</h2>
        <span class="subtitle">{len(all_rows)} stocks scored across latest runs</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th class="num">#</th>
              <th>Stock</th>
              <th>Rating</th>
              <th class="num">Score</th>
              <th class="num">Last Close</th>
              <th class="num">Exp 1D</th>
              <th class="num">P75 Upside</th>
              <th class="num">Win Rate</th>
              <th>Top Catalyst</th>
            </tr>
          </thead>
          <tbody>
            {top_rows_html if top_rows_html else '<tr><td colspan="9" style="text-align:center;color:var(--muted);padding:24px;">No pre-market reports found yet. Run the GitHub Action or Phase 2 scripts.</td></tr>'}
          </tbody>
        </table>
      </div>
    </div>

    <div class="section">
      <div class="section-head">
        <h2>All Tracked Stocks</h2>
        <div class="controls">
          <button class="active" data-filter="ALL">All</button>
          <button data-filter="STRONG BUY">Strong Buy</button>
          <button data-filter="NSE">NSE</button>
          <button data-filter="US">US</button>
          <input type="search" id="searchBox" placeholder="Search symbol or company..." />
        </div>
      </div>
      <div class="table-wrap">
        <table id="allTable">
          <thead>
            <tr>
              <th class="num">#</th>
              <th>Stock</th>
              <th>Rating</th>
              <th class="num">Score</th>
              <th class="num">Last Close</th>
              <th class="num">Exp 1D</th>
              <th class="num">P75 Upside</th>
              <th class="num">Win Rate</th>
              <th>Top Catalyst</th>
            </tr>
          </thead>
          <tbody>
            {all_rows_html}
          </tbody>
        </table>
      </div>
    </div>

    <footer>
      <em>This is for informational purposes only. For financial advice, consult a professional.</em>
    </footer>
  </div>

  <script>
    const buttons = document.querySelectorAll('.controls button[data-filter]');
    const searchBox = document.getElementById('searchBox');
    const rows = document.querySelectorAll('#allTable tbody tr');
    let activeFilter = 'ALL';

    function applyFilters() {{
      const q = (searchBox.value || '').trim().toLowerCase();
      rows.forEach((tr) => {{
        const mkt = tr.getAttribute('data-market') || '';
        const rating = tr.getAttribute('data-rating') || '';
        const search = tr.getAttribute('data-search') || '';
        let ok = true;
        if (activeFilter === 'STRONG BUY') ok = rating === 'STRONG BUY';
        else if (activeFilter === 'NSE' || activeFilter === 'US') ok = mkt === activeFilter;
        if (ok && q) ok = search.includes(q);
        tr.style.display = ok ? '' : 'none';
      }});
    }}

    buttons.forEach((btn) => {{
      btn.addEventListener('click', () => {{
        buttons.forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        activeFilter = btn.getAttribute('data-filter');
        applyFilters();
      }});
    }});
    searchBox.addEventListener('input', applyFilters);
  </script>
</body>
</html>
"""


def main() -> None:
    nse_path = find_latest_report(Path("data"))
    us_path = find_latest_report(Path("data_us"))

    nse_rows = load_market_rows(nse_path, "NSE", "₹", "last_close_inr")
    us_rows = load_market_rows(us_path, "US", "$", "last_close_usd")

    payload = {
        "updated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "nse_report_date": nse_path.stem.replace("premarket_report_", "") if nse_path else None,
        "us_report_date": us_path.stem.replace("premarket_report_", "") if us_path else None,
        "rows": nse_rows + us_rows,
    }

    docs_dir = Path("docs")
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "latest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (docs_dir / "index.html").write_text(build_html(payload), encoding="utf-8")
    print(f"Built docs/index.html with {len(payload['rows'])} rows (NSE: {len(nse_rows)}, US: {len(us_rows)})")


if __name__ == "__main__":
    main()
