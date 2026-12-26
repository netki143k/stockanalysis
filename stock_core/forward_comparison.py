"""Paired, equal-weight top-K comparisons on the same forward universe."""
from collections import defaultdict
import hashlib
import random
from statistics import mean


def _random_rank(identifier):
    return hashlib.sha256(identifier.encode("utf-8")).hexdigest()


def _block_interval(values, block=5, repetitions=1000):
    """Approximate 95% interval using circular blocks of trading days."""
    if len(values) < 20:
        return None
    rng = random.Random(2026)
    n = len(values)
    samples = []
    for _ in range(repetitions):
        draw = []
        while len(draw) < n:
            start = rng.randrange(n)
            draw.extend(values[(start + j) % n] for j in range(block))
        samples.append(mean(draw[:n]))
    samples.sort()
    return [round(samples[int(0.025 * repetitions)], 4),
            round(samples[int(0.975 * repetitions)], 4)]


def compare_models(predictions, outcomes, top_k=10):
    if top_k < 1:
        raise ValueError("top_k must be positive")
    lookup = {p["id"]: p for p in predictions if p.get("quality_status") == "valid"}
    expected = defaultdict(set)
    for p in lookup.values():
        if all(p.get(k) is not None for k in ("score", "momentum_5d_pct", "sentiment")):
            expected[(p["market"], p["date"])].add(p["id"])
    groups = defaultdict(list)
    for outcome in outcomes:
        p = lookup.get(outcome["id"])
        if p and all(p.get(k) is not None for k in ("score", "momentum_5d_pct", "sentiment")):
            groups[(p["market"], p["date"])].append((p, outcome))
    daily = []
    for (market, day), rows in sorted(groups.items()):
        if len(rows) < top_k or {p["id"] for p, _ in rows} != expected[(market, day)]:
            continue
        ranks = {
            "champion": lambda r: (-r[0]["score"], r[0]["id"]),
            "momentum": lambda r: (-r[0]["momentum_5d_pct"], r[0]["id"]),
            "sentiment": lambda r: (-r[0]["sentiment"], r[0]["id"]),
            "random": lambda r: _random_rank(r[0]["id"]),
        }
        for model, rank in ranks.items():
            picks = sorted(rows, key=rank)[:top_k]
            daily.append({
                "market": market, "date": day, "model": model, "universe": len(rows),
                "picks": len(picks), "net_pct": round(mean(o["net_pct"] for _, o in picks), 4),
                "excess_pct": round(mean(o["net_pct"] - o["benchmark_pct"] for _, o in picks), 4),
            })
    markets = {}
    for market in ("india", "us"):
        series = {model: [r for r in daily if r["market"] == market and r["model"] == model]
                  for model in ("champion", "momentum", "sentiment", "random")}
        metrics = {}
        champion = [r["excess_pct"] for r in series["champion"]]
        for model, rows in series.items():
            differences = [r["excess_pct"] - c for r, c in zip(rows, champion)]
            metrics[model] = {
                "sessions": len(rows),
                "avg_net_pct": round(mean(r["net_pct"] for r in rows), 4) if rows else None,
                "avg_excess_pct": round(mean(r["excess_pct"] for r in rows), 4) if rows else None,
                "excess_vs_champion_pct": round(mean(differences), 4) if differences else None,
                "paired_95pct_interval": _block_interval(differences) if model != "champion" else None,
            }
        markets[market] = metrics
    return {"top_k": top_k, "markets": markets, "daily": daily,
            "note": "Only complete common-universe sessions are compared. No automatic promotion."}
