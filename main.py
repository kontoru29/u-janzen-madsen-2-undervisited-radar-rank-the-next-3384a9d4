#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

For each snapshot, score every eligible game (visits < 25000) with a
fitted logistic regression over 14 features of its 14-day visit history,
then output the top k ids where k is chosen by expected discounted
score.  A week-level gate outputs an empty list when the whole board
is flat (no breakout week).

Standard library only, no network, deterministic.
"""

import json
import math
import os
import statistics
import sys

FEATURES = [
    "log_last3", "log_visits", "slope_r", "slope_r_pos", "r2",
    "growth_med7", "log_spike", "fav", "session", "log_age",
    "log_gap", "nonzero", "young", "drift_l3f3",
]

MU = [4.7122, 8.0603, 0.1183, 0.1306, 0.4092, 0.3103, 0.6744, 0.0525,
      13.8987, 3.6517, 6.7652, 11.9316, 0.0955, 1.3523]
SD = [1.5461, 1.315, 0.2035, 0.1937, 0.3, 1.1026, 0.826, 0.0298,
      7.7481, 1.4809, 1.6219, 4.0278, 0.2939, 0.3413]
W = [1.0166, -0.3114, -0.1289, -0.4485, 0.4726, 0.5559, -0.762, 0.4243,
     0.2666, -0.3133, -0.8981, -0.1288, -0.0262, 0.6627]
BIAS = -5.2276

DISC = [1.0 / math.log2(i + 2) for i in range(10)]

ELIGIBLE_VISITS = 25000
BREAKOUT_TARGET = 100000


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def week_drift(games):
    """Aggregate daily totals across all games.

    Returns (drift_l3f3, drift_d14).  Snapshots normally carry 14 days;
    shorter histories use whatever days exist (last day stands in for
    day 14).  A 1-day history carries no trend at all, so both drifts
    read as 1.0 and the gate treats it as a flat week.
    """
    histories = [g.get("daily_visits") or [] for g in games]
    n_days = max((len(h) for h in histories), default=0)
    if n_days == 0:
        return 1.0, 1.0
    totals = []
    for k in range(n_days):
        totals.append(sum(h[k] if k < len(h) else 0 for h in histories))
    first3 = _mean(totals[:3])
    last3 = _mean(totals[-3:])
    if first3 == 0:
        drift_l3f3 = float("inf") if last3 > 0 else 1.0
    else:
        drift_l3f3 = last3 / first3
    drift_d14 = totals[-1] / totals[0] if totals[0] else 0.0
    return drift_l3f3, drift_d14


def _log_linear(dv):
    """Slope and R^2 of log(daily visits) against day index."""
    n = len(dv)
    if n == 0:
        return 0.0, 0.0
    xs = list(range(n))
    ys = [math.log(max(float(v), 1.0)) for v in dv]
    mx = _mean(xs)
    my = _mean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (my + slope * (x - mx))) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return slope, r2


def features(game, drift_l3f3):
    """The 14 model features, in FEATURES order."""
    dv = [float(v) for v in (game.get("daily_visits") or [])]
    n = len(dv)
    visits = float(game.get("visits") or 0)
    last3 = _mean(dv[-3:]) if dv else 0.0
    med = statistics.median(dv) if dv else 0.0
    med7_first = statistics.median(dv[:7]) if dv else 0.0
    med7_last = statistics.median(dv[-7:]) if dv else 0.0

    _, r2 = _log_linear(dv)

    dv_w = list(dv)
    if med > 0 and dv_w and max(dv_w) > 3 * med:
        dv_w[dv_w.index(max(dv_w))] = med
    slope_r, _ = _log_linear(dv_w)

    if med7_first > 0:
        growth_med7 = (med7_last - med7_first) / med7_first
    else:
        growth_med7 = 0.0
    log_spike = math.log(max(dv) / med) if med > 0 and dv else 0.0
    fav = (float(game.get("favorites") or 0) / visits) if visits else 0.0
    need = BREAKOUT_TARGET - visits
    if last3 > 0 and need > 0:
        log_gap = math.log(need / last3)
    else:
        log_gap = 10.0
    nonzero = sum(1 for v in dv if v > 0)
    young = 1.0 if (game.get("days_since_release") or 0) <= 3 else 0.0

    return {
        "log_last3": math.log(last3 + 1),
        "log_visits": math.log(visits + 1),
        "slope_r": slope_r,
        "slope_r_pos": max(slope_r, 0.0),
        "r2": r2,
        "growth_med7": growth_med7,
        "log_spike": log_spike,
        "fav": fav,
        "session": float(game.get("avg_session_min") or 0),
        "log_age": math.log((game.get("days_since_release") or 0) + 1),
        "log_gap": log_gap,
        "nonzero": float(nonzero),
        "young": young,
        "drift_l3f3": drift_l3f3,
    }


def breakout_prob(feat):
    z = BIAS
    for i, name in enumerate(FEATURES):
        sd = SD[i] if SD[i] != 0 else 1.0
        z += W[i] * (feat[name] - MU[i]) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 700 else 1.0
    ez = math.exp(z) if z > -700 else 0.0
    return ez / (1.0 + ez)


def choose_k(probs):
    """Smallest k maximising expected discounted score."""
    total = sum(probs)
    b = max(0, min(10, int(round(total))))
    best_k = 0
    best_e = 0.0
    for k in range(0, 11):
        denom = sum(DISC[:max(k, b)])
        numer = sum(probs[i] * DISC[i] for i in range(min(k, len(probs))))
        e = numer / denom if denom else 0.0
        if e > best_e:
            best_e = e
            best_k = k
    return best_k


def rank_snapshot(snapshot):
    games = snapshot.get("games") if isinstance(snapshot, dict) else None
    games = games or []
    drift_l3f3, drift_d14 = week_drift(games)
    if drift_l3f3 < 1.10 and drift_d14 < 1.05:
        return []
    scored = []
    seen_ids = set()
    for game in games:
        visits = game.get("visits")
        gid = game.get("id")
        # Skip malformed records instead of crashing the whole snapshot:
        # a game without an id cannot be listed, and a repeated id must
        # not appear twice in the ranked output.
        if visits is None or visits >= ELIGIBLE_VISITS:
            continue
        if gid is None or gid in seen_ids:
            continue
        seen_ids.add(gid)
        feat = features(game, drift_l3f3)
        scored.append((breakout_prob(feat), gid))
    scored.sort(key=lambda item: (-item[0], item[1]))
    probs = [p for p, _ in scored]
    k = choose_k(probs)
    return [gid for _, gid in scored[:k]]


def main(argv):
    input_dir = argv[1] if len(argv) > 1 else os.environ.get(
        "MAKEFUN_INPUT_DIR", "/input")
    output_dir = argv[2] if len(argv) > 2 else os.environ.get(
        "MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(output_dir, exist_ok=True)
    names = sorted(
        name for name in os.listdir(input_dir) if name.endswith(".in")
    )
    for name in names:
        with open(os.path.join(input_dir, name), "r", encoding="utf-8") as f:
            snapshot = json.load(f)
        ranked = rank_snapshot(snapshot)
        stem = name[:-3]
        with open(os.path.join(output_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            json.dump({"ranked": ranked}, f)
            f.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
