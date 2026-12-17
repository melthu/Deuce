"""Kalman plus extra events: the `kalman` candidate, with continental
championships and multi-sport Games (Asian, Commonwealth, Pan American,
European and SEA Games, the Olympics) fed into the rating as well.
From the December 2026 review (overnight/NIGHT2.md).

The extra matches (data/external/extra_events.csv, from Wikipedia draws) only
move ratings; they are never scored. Each one is applied LAG_DAYS after its
event's start date, so a multi-week Games cannot reach a World Tour match
played while it was still running. A player first seen at one of these events
starts lower and less certain (MU0_X, P0_X) than a World Tour debutant: what
we know when they appear is that they came through a continental event, not
whether they will ever reach the World Tour."""
import math
import os

import numpy as np
import pandas as pd

from evaluation.candidates._common import symmetric_logistic
from evaluation.candidates.kalman import P0, Q, TAU2
from evaluation.candidates.p6 import features as p6_features

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
DATA_FILES = ("data/external/extra_events.csv",)
LAG_DAYS = 14
MU0_X, P0_X = -0.8, 0.4      # prior for a player first seen at an extra event


def extra_matches(path=DATA_FILES[0], date_col="start_date", lag=LAG_DAYS):
    """(day applied, winner, loser, winner points, loser points), in order."""
    e = pd.read_csv(os.path.join(ROOT, path))
    e = e[e.walkover == 0]
    out = []
    for r in e.itertuples():
        games = [tuple(map(int, g.split("-"))) for g in str(r.score).split(", ") if "-" in g]
        w, l = sum(g[0] for g in games), sum(g[1] for g in games)
        if w + l:
            t = int(np.datetime64(getattr(r, date_col), "D").astype(np.int64)) + lag
            out.append((t, r.winner, r.loser, w, l))
    return sorted(out, key=lambda x: x[0])


def rating(frame, extras=None):
    extras = extra_matches() if extras is None else extras
    pa, pb = frame.player_a.values, frame.player_b.values
    days = frame.start_date.values.astype("datetime64[D]").astype(np.int64)
    ap, bp, ok = frame.a_points.values, frame.b_points.values, frame.scored.values
    mu, P, last = {}, {}, {}

    def touch(p, t, extra=False):
        if p not in mu:
            mu[p], P[p], last[p] = (MU0_X, P0_X, t) if extra else (0.0, P0, t)
        if t > last[p]:
            P[p] += Q * (t - last[p])
            last[p] = t

    def update(a, b, a_pts, b_pts):
        n = a_pts + b_pts
        s = (a_pts + 0.5) / (n + 1)
        S = P[a] + P[b] + 1 / (n * s * (1 - s)) + TAU2
        innov = math.log(s / (1 - s)) - (mu[a] - mu[b])
        mu[a] += P[a] / S * innov
        mu[b] -= P[b] / S * innov
        P[a] -= P[a] ** 2 / S
        P[b] -= P[b] ** 2 / S

    out = np.empty(len(frame))
    j = 0
    for i in range(len(frame)):
        a, b, t = pa[i], pb[i], days[i]
        while j < len(extras) and extras[j][0] < t:
            te, w, l, wp, lp = extras[j]
            touch(w, te, True)
            touch(l, te, True)
            update(w, l, wp, lp)
            j += 1
        touch(a, t)
        touch(b, t)
        m, v = mu[a] - mu[b], P[a] + P[b]
        out[i] = m / math.sqrt(1 + math.pi * v / 8)
        if ok[i] and not np.isnan(ap[i]):
            update(a, b, ap[i], bp[i])
    return out


def predict(frame, start_season):
    X = np.column_stack([rating(frame), p6_features(frame)])
    return symmetric_logistic(frame, start_season, X)
