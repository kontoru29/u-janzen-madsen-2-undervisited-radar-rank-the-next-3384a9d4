#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

For each snapshot, score every eligible game (visits < 25000) with a
rank-average ensemble of two fitted models over its 14-day visit
history: a logistic regression over 14 features (breakout probability)
and a ridge regression over 20 features that predicts log future
visits and converts it to P(future visits >= need).  The ensemble
ranks by 0.4 * rank(logreg) + 0.6 * rank(ridge); the ridge share won
leave-one-week-out on the 12 practice weeks (total 7.12 vs 6.81 for
the round 1 logreg alone, quiet weeks p01/p02 now at/above the 0.2
bar).  The 20-feature set adds late-acceleration signals the round 1
model lacked (up_frac, late_accel, last3_vs_early) plus young-game
interactions.  Output is the top k ids where k is chosen by expected
discounted score.  A week-level gate outputs an empty list when the
whole board is flat (no breakout week).

Standard library only, no network, deterministic.
"""

import json
import math
import os
import statistics
import sys

# Logistic model: 14 features.
FEATURES14 = [
    "log_last3", "log_visits", "slope_r", "slope_r_pos", "r2",
    "growth_med7", "log_spike", "fav", "session", "log_age",
    "log_gap", "nonzero", "young", "drift_l3f3",
]

MU14 = [4.7122, 8.0603, 0.1183, 0.1306, 0.4092, 0.3103, 0.6744, 0.0525,
        13.8987, 3.6517, 6.7652, 11.9316, 0.0955, 1.3523]
SD14 = [1.5461, 1.315, 0.2035, 0.1937, 0.3, 1.1026, 0.826, 0.0298,
        7.7481, 1.4809, 1.6219, 4.0278, 0.2939, 0.3413]
W14 = [0.3163, 0.0377, -0.0162, -0.0559, 0.2665, 0.3318, -0.2194, 0.2617,
       0.1612, -0.1389, -0.2964, -0.0202, 0.0941, 0.392]
BIAS14 = -3.657

# Ridge model: 20 features (the 14 above plus late-acceleration and
# young-game terms).  WRIDGE holds 20 feature weights plus the
# intercept as the last element; SIGMA is the residual std of
# log(future visits + 1) on the 12 practice weeks.
FEATURES20 = [
    "log_last3", "log_visits", "slope_r", "slope_r_pos", "r2",
    "growth_med7", "log_spike", "fav", "session", "log_age",
    "log_gap", "nonzero", "young", "up_frac", "late_accel",
    "last3_vs_early", "fav_young", "sess_young", "slope_old",
    "drift_l3f3",
]

MU20 = [4.7122, 8.0603, 0.1183, 0.1306, 0.4092, 0.3103, 0.6744, 0.0525,
        13.8987, 3.6517, 6.7652, 11.9316, 0.0955, 0.4557, 1.4477, 1.0177,
        0.0051, 1.3162, 0.0878, 1.3523]
SD20 = [1.5461, 1.315, 0.2035, 0.1937, 0.3, 1.1026, 0.826, 0.0298,
        7.7481, 1.4809, 1.6219, 4.0278, 0.2939, 0.1939, 2.6618, 2.0026,
        0.0186, 4.7721, 0.1914, 0.3413]
WRIDGE = [0.8778, -0.1737, -0.0115, -1.1702, 0.1287, 0.1667, -0.3154,
          0.0625, 0.0454, 0.0053, -0.8227, 0.1616, 0.522, 0.2125,
          -0.3513, 0.1291, 0.0765, 0.0952, 1.0263, 0.1456, 8.0095]
SIGMA = 0.6689

RIDGE_SHARE = 0.6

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


def features(game, drift_l3f3, drift_d14):
    """The 20 model features, in FEATURES20 order (first 14 are the
    round 1 set, in FEATURES14 order)."""
    dv = [float(v) for v in (game.get("daily_visits") or [])]
    n = len(dv)
    visits = float(game.get("visits") or 0)
    last3 = _mean(dv[-3:]) if dv else 0.0
    first3 = _mean(dv[:3]) if dv else 0.0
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
    session = float(game.get("avg_session_min") or 0)
    need = BREAKOUT_TARGET - visits
    if last3 > 0 and need > 0:
        log_gap = math.log(need / last3)
    else:
        log_gap = 10.0
    nonzero = sum(1 for v in dv if v > 0)
    young = 1.0 if (game.get("days_since_release") or 0) <= 3 else 0.0

    # Late-acceleration signals (round 3 addition).
    ups = sum(1 for a, b in zip(dv, dv[1:]) if a > 0 and b > a)
    pairs = sum(1 for a in dv[:-1] if a > 0)
    up_frac = ups / pairs if pairs else 0.0
    mid = _mean(dv[7:10]) if n >= 10 else 0.0
    late_accel = last3 / mid if mid > 0 else 0.0
    early_max = max(dv[:-3]) if n > 3 else 0.0
    last3_vs_early = last3 / early_max if early_max > 0 else 0.0

    return {
        "log_last3": math.log(last3 + 1),
        "log_visits": math.log(visits + 1),
        "slope_r": slope_r,
        "slope_r_pos": max(slope_r, 0.0),
        "r2": r2,
        "growth_med7": growth_med7,
        "log_spike": log_spike,
        "fav": fav,
        "session": session,
        "log_age": math.log((game.get("days_since_release") or 0) + 1),
        "log_gap": log_gap,
        "nonzero": float(nonzero),
        "young": young,
        "up_frac": up_frac,
        "late_accel": late_accel,
        "last3_vs_early": last3_vs_early,
        "fav_young": fav * young,
        "sess_young": session * young,
        "slope_old": slope_r * (1.0 - young),
        "drift_l3f3": drift_l3f3,
        "drift_d14": drift_d14,
    }


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 700 else 1.0
    ez = math.exp(z) if z > -700 else 0.0
    return ez / (1.0 + ez)


def logreg_prob(feat):
    z = BIAS14
    for i, name in enumerate(FEATURES14):
        sd = SD14[i] if SD14[i] != 0 else 1.0
        z += W14[i] * (feat[name] - MU14[i]) / sd
    return _sigmoid(z)


def ridge_prob(feat, visits):
    """P(log future visits >= log(need + 1)) under the ridge fit."""
    mu_hat = WRIDGE[-1]
    for i, name in enumerate(FEATURES20):
        sd = SD20[i] if SD20[i] != 0 else 1.0
        mu_hat += WRIDGE[i] * (feat[name] - MU20[i]) / sd
    need = BREAKOUT_TARGET - visits
    log_need = math.log(need + 1) if need > 0 else 0.0
    z = (log_need - mu_hat) / SIGMA
    return 1.0 - 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _ranks(probs):
    """0-based rank of each item (0 = highest prob), ties by id order."""
    order = sorted(range(len(probs)), key=lambda j: (-probs[j], j))
    ranks = [0] * len(probs)
    for r, j in enumerate(order):
        ranks[j] = r
    return ranks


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
        feat = features(game, drift_l3f3, drift_d14)
        scored.append((logreg_prob(feat), ridge_prob(feat, visits), gid))
    p_logreg = [p for p, _, _ in scored]
    p_ridge = [p for _, p, _ in scored]
    rank_lr = _ranks(p_logreg)
    rank_rg = _ranks(p_ridge)
    order = sorted(
        range(len(scored)),
        key=lambda j: ((1.0 - RIDGE_SHARE) * rank_lr[j]
                       + RIDGE_SHARE * rank_rg[j],
                       -p_logreg[j], scored[j][2]),
    )
    probs = [(p_logreg[j] + p_ridge[j]) / 2.0 for j in order]
    k = choose_k(probs)
    return [scored[j][2] for j in order[:k]]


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
