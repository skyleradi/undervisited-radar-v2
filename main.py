#!/usr/bin/env python3
"""Undervisited Radar: rank games most likely to break out.

For every ``*.in`` snapshot in ``$MAKEFUN_INPUT_DIR`` (default ``/input``),
score each eligible game with a fixed 7-feature logistic regression and write
``<id>.out`` holding ``{"ranked": [...]}`` to ``$MAKEFUN_OUTPUT_DIR``
(default ``/output``).

Note: picks score ``1/log2(rank+1)``, so precision at the head matters more
than list length.
"""

import json
import math
import os
import statistics

FEATURES = ["logl1", "slope", "r", "smooth", "ups", "fav", "logspike"]
WEIGHTS = [1.2542, 0.8809, -0.4436, 0.3380, 0.5151, 0.5650, -0.6633]
BIAS = -5.5710
MEANS = [4.7275, 0.0155, 3.4506, 0.3420, 0.5942, 0.0525, 0.3390]
STDS = [1.5710, 0.0819, 1.5299, 0.3230, 0.1959, 0.0298, 0.9546]

VISIT_CAP = 25000
PROB_FLOOR = 0.28
GATE_MEDIAN = -0.009
MAX_PICKS = 8


def log_fit(d):
    """OLS slope and R^2 of log(d[i]) over i for the days with d[i] > 0."""
    xs = []
    ys = []
    for i, v in enumerate(d):
        if v > 0:
            xs.append(float(i))
            ys.append(math.log(v))
    n = len(xs)
    if n < 4:
        return 0.0, 0.0, n

    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    if vx == 0.0:
        return 0.0, 0.0, n

    cxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = cxy / vx
    intercept = my - slope * mx

    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))
    r2 = 0.0 if ss_tot == 0.0 else 1.0 - ss_res / ss_tot
    return slope, max(0.0, r2), n


def features(game):
    """Return the seven standardised feature inputs for one game."""
    d = game.get("daily_visits") or []
    visits = game.get("visits", 0)
    favorites = game.get("favorites", 0)

    slope, r2, nonzero = log_fit(d)
    smooth = r2 * (1.0 if nonzero >= 10 else 0.5)

    if len(d) > 1:
        ups = sum(1 for i in range(1, len(d)) if d[i] >= d[i - 1]) / (len(d) - 1)
    else:
        ups = 0.0

    fav = favorites / max(1, visits)

    need = (100000 - visits) / 30.0
    last3 = sum(d[-3:]) / len(d[-3:]) if d else 0.0
    r = math.log(1.0 + need / max(1.0, last3))

    spike = 0.0
    for i in range(2, len(d)):
        window = d[max(0, i - 7):i]
        if window:
            med = statistics.median(window)
            if med > 0 and d[i] / med > 3.0:
                spike = max(spike, d[i] / med)
    logspike = math.log(1.0 + spike)

    logl1 = math.log(1.0 + d[-1]) if d else 0.0
    return [logl1, slope, r, smooth, ups, fav, logspike]


def probability(feat):
    """Fixed-constant logistic probability, with z clamped to [-35, 35]."""
    z = BIAS
    for f, w, mean, std in zip(feat, WEIGHTS, MEANS, STDS):
        z += w * (f - mean) / std
    z = max(-35.0, min(35.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def rank_snapshot(snapshot):
    """Score and rank the eligible games of one snapshot."""
    games = snapshot.get("games") or []
    eligible = [g for g in games if g.get("visits", 0) < VISIT_CAP]
    if not eligible:
        return []

    slopes = [log_fit(g.get("daily_visits") or [])[0] for g in eligible]
    if statistics.median(slopes) <= GATE_MEDIAN:
        return []

    picks = []
    for g in eligible:
        p = probability(features(g))
        if p >= PROB_FLOOR:
            picks.append((p, g.get("id", "")))
    picks.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _, gid in picks[:MAX_PICKS]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)

    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []

    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        ranked = []
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
            ranked = rank_snapshot(snapshot)
        except Exception:
            ranked = []
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)


if __name__ == "__main__":
    main()
