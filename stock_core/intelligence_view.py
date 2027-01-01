"""Accessible, mobile-friendly HTML for model diagnostics."""
import html

from stock_core.display_time import format_ist


def render_intelligence(data):
    def text(value):
        return html.escape(str(value)) if value is not None else "—"

    def pct(value):
        return f"{value:.2f}%" if isinstance(value, (int, float)) else "—"

    def table(headers, rows):
        head = "".join(f"<th>{text(h)}</th>" for h in headers)
        body = "".join("<tr>" + "".join(f"<td>{text(v)}</td>" for v in row) + "</tr>" for row in rows)
        return (f'<div class="scroll-table"><table class="tbl"><thead><tr>{head}</tr></thead>'
                f'<tbody>{body or "<tr><td colspan=" + chr(34) + str(len(headers)) + chr(34) + ">No data yet</td></tr>"}</tbody></table></div>')

    parts = ['<div class="subtitle">Forward results from captured predictions. Times shown in IST. '
             'Returns include configured estimated costs.</div>']
    parts.append(f'<div class="subtitle">Updated {text(format_ist(data.get("updated_utc", "")))}</div>')
    for market, label in (("india", "India"), ("us", "US")):
        m = data.get("markets", {}).get(market, {})
        health, drift = m.get("health", {}), m.get("drift", {})
        last = health.get("last_capture") or {}
        last_time = format_ist(last["recorded_at"]) if last.get("recorded_at") else "No recorded attempt"
        status = "Drift alert" if drift.get("alert") else "No alert" if drift.get("recent_minus_baseline_win_pp") is not None else "Insufficient sessions"
        parts.append(f'<div class="panel"><h2>{label} model intelligence</h2>'
                     f'<p>Data health · Captured {text(health.get("captured"))} · '
                     f'Excluded {text(health.get("excluded"))} · Pending {text(health.get("pending"))} · '
                     f'News older than 24h {text(health.get("stale_news"))} · '
                     f'Unknown news time {text(health.get("missing_news_time"))}</p>'
                     f'<p>Last capture · {text(last.get("status", "Unknown"))} · {text(last_time)}</p>'
                     f'<p>Exclusions · {text(health.get("exclusion_reasons") or "None recorded")}</p>'
                     f'<p><strong>Drift</strong> · {status} · Recent win-rate change '
                     f'{text(drift.get("recent_minus_baseline_win_pp"))} percentage points</p>')
        if not health.get("captured"):
            parts.append('<p><strong>Waiting for forward captures.</strong> Run Forward Prediction Validation '
                         'during the market’s pre-open window. Historical training results appear below.</p>')
        parts.append("<h3>Weekly accuracy</h3>" + table(
            ["Week starting", "Signals", "Sessions", "Win rate", "Net return", "Excess", "MAE"],
            [[r["week_start"], r["signals"], r["sessions"], pct(r["win_rate_pct"]), pct(r["avg_net_pct"]),
              pct(r["avg_excess_pct"]), pct(r["mae_pct"])] for r in m.get("weekly", [])[:12]]))
        parts.append("<h3>Market regimes</h3>" + table(
            ["Regime", "Signals", "Win rate", "Net return", "Excess"],
            [[k, r["signals"], pct(r["win_rate_pct"]), pct(r["avg_net_pct"]), pct(r["avg_excess_pct"])]
             for k, r in m.get("regimes", {}).items()]))
        parts.append("<h3>Confidence calibration</h3><p>Score bands use historical positive net returns. "
                     "Brier scores closer to zero are better.</p>" + table(
            ["Score band", "Signals", "Sessions", "Estimated confidence", "Observed wins", "Brier"],
            [[r["score_band"], r["signals"], r["sessions"], pct(r["mean_confidence_pct"]),
              pct(r["win_rate_pct"]), r["brier"]] for r in m.get("calibration", [])]))
        historical = data.get("historical_rules", {}).get(market, {})
        parts.append('<h3>Historical training rules</h3><p>These are Phase 1 training results, '
                     'not verified forward performance. Average returns are historical one-day moves.</p>')
        if historical:
            parts.append(f'<p>{text(historical.get("total_rules"))} rules · '
                         f'{text(historical.get("total_events"))} training events · '
                         f'Updated {text(format_ist(historical.get("generated_at") or ""))}</p>')
        parts.append(table(["News category", "Sentiment", "Samples", "Win rate", "Avg 1-day", "Avg excess"],
            [[r.get("category"), r.get("sentiment_bucket"), r.get("samples"), pct(r.get("win_rate_pct")),
              pct(r.get("avg_1d_pct")), pct(r.get("avg_abn_1d_pct"))] for r in historical.get("rules", [])]))
        parts.append("</div>")
    parts.append('<div class="panel"><h2>Latest captured signals</h2><p>Confidence is the historical '
                 'frequency of positive net returns in the score band. It requires 20 signals '
                 'across 5 sessions. A dash means insufficient history.</p>' + table(
        ["Market", "Session", "Stock", "Score", "Confidence", "Regime", "News age at capture (h)", "Why"],
        [[r["market"], r["date"], r["symbol"], r["score"], pct(r.get("positive_net_probability_pct")),
          r.get("market_regime"), r.get("newest_news_age_hours"), r.get("explanation")]
         for r in data.get("signals", [])]) + "</div>")
    parts.append('<div class="panel"><h2>Gemini vs rules</h2><p>Gemini bullish picks versus the same number '
                 'of highest-scoring rules picks. Complete pre-open universes are required.</p>' + table(
        ["Market", "Session", "Picks", "Gemini net", "Rules net"],
        [[r["market"], r["date"], r["picks"], pct(r["llm_net_pct"]), pct(r["rules_net_pct"])]
         for r in data.get("llm_vs_rules", [])[-30:][::-1]]) + "</div>")
    parts.append('<div class="panel"><h2>Rule performance</h2>' + table(
        ["Market", "Pattern", "Samples", "Excess", "Status"],
        [[market, r.get("pattern"), r.get("samples"), pct(r.get("avg_excess_1d_pct")),
          "Verified" if r.get("passed") else r.get("reason", "Provisional")]
         for market, rules in data.get("rules", {}).items() for r in rules]) + "</div>")
    parts.append('<div class="panel"><h2>Forward rule results</h2>' + table(
        ["Market", "Rule", "Signals", "Sessions", "Win rate", "Net", "Excess"],
        [[r["market"], r["pattern"], r["signals"], r["sessions"], pct(r["win_rate_pct"]),
          pct(r["avg_net_pct"]), pct(r["avg_excess_pct"])] for r in data.get("forward_rules", [])]) + "</div>")
    feedback = data.get("daily_sentiment", {})
    parts.append('<div class="panel"><h2>Daily sentiment feedback</h2><p>'
                 f'{text(feedback.get("total_outcomes", 0))} graded Top 10 picks. '
                 'Rules need five sessions and a two-session holdout before activation.</p>' + table(
        ["Market", "Category", "Sentiment", "Samples", "Sessions", "Training excess", "Holdout excess", "Adjustment", "Status"],
        [[r.get("market"), r.get("category"), r.get("sentiment"), r.get("samples"), r.get("sessions"),
          pct(r.get("train_excess_pct")), pct(r.get("holdout_excess_pct")), r.get("score_adjustment"),
          r.get("status")] for r in feedback.get("rules", [])]) + "</div>")
    parts.append('<div class="panel"><h2>Recent daily sentiment outcomes</h2>' + table(
        ["Date", "Market", "Stock", "Category", "Sentiment", "Predicted", "Actual", "Net excess"],
        [[r.get("date"), r.get("market"), r.get("symbol"), r.get("category"), r.get("sentiment"),
          pct(r.get("predicted_pct")), pct(r.get("actual_pct")), pct(r.get("excess_net_pct"))]
         for r in feedback.get("outcomes", [])]) + "</div>")
    history = data.get("history", [])
    points = [r for r in history if isinstance(r.get("predicted_pct"), (int, float))
              and isinstance(r.get("actual_pct"), (int, float))]
    chart = ""
    if points:
        limit = max(1, max(abs(r[k]) for r in points for k in ("predicted_pct", "actual_pct")))
        def coord(v):
            return 150 + 110 * v / limit
        dots = "".join(f'<circle cx="{coord(r["predicted_pct"]):.1f}" cy="{300-coord(r["actual_pct"]):.1f}" '
                       f'r="3" fill="#2563eb"><title>{text(r["symbol"])}</title></circle>' for r in points)
        chart = ('<svg viewBox="0 0 300 300" role="img" aria-label="Predicted versus actual return scatter plot" '
                 'style="width:100%;max-width:360px"><path d="M40 40 V260 H260 M40 260 L260 40" '
                 'fill="none" stroke="#9ca3af"/>' + dots + '<text x="105" y="285" font-size="12">Predicted %</text>'
                 '<text x="6" y="20" font-size="12">Actual %</text></svg>')
    parts.append('<div class="panel"><h2>Prediction history</h2><p>Each dot is a graded prediction. '
                 'The diagonal represents an exact forecast.</p>' + chart + table(
        ["Session", "Market", "Stock", "Predicted", "Actual", "Explanation"],
        [[r["date"], r["market"], r["symbol"], pct(r["predicted_pct"]), pct(r["actual_pct"]),
          r.get("explanation")] for r in history[:30]]) + "</div>")
    for series in data.get("price_series", []):
        values = series["values"]
        low = min(min(r["predicted"], r["actual"]) for r in values)
        high = max(max(r["predicted"], r["actual"]) for r in values)
        def points(key):
            return " ".join(f'{30 + i * 260 / max(1, len(values)-1):.1f},'
                            f'{130 - (r[key]-low) * 110 / max(high-low, 0.01):.1f}'
                            for i, r in enumerate(values))
        parts.append(f'<div class="panel"><h3>{text(series["market"])} · {text(series["symbol"])} closing prices</h3>'
                     f'<p>Blue predicted · Green actual · {text(values[0]["date"])} to {text(values[-1]["date"])}</p>'
                     f'<svg viewBox="0 0 320 155" role="img" aria-label="Predicted and actual closing prices" '
                     f'style="width:100%;max-width:420px"><polyline points="{points("predicted")}" '
                     f'fill="none" stroke="#2563eb" stroke-width="2"/><polyline points="{points("actual")}" '
                     f'fill="none" stroke="#16a34a" stroke-width="2"/></svg></div>')
    return "".join(parts)
