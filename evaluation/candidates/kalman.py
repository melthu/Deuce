"""No Elo: a Kalman-filter rating fitted on points won, plus the P6 inputs
other than Elo, in a symmetric logistic regression.
The best Elo-free model from the December 2026 review (overnight/NO_ELO.md).

Each player has a strength in point-logit units with its own uncertainty.
Uncertainty grows with time away; every match is a noisy reading of the
strength gap, the logit of A's share of points, weighted by how many points
were played. Constants were tuned on 2021-23 in that review."""
import math

import numpy as np

from evaluation.candidates._common import symmetric_logistic
from evaluation.candidates.p6 import features as p6_features

Q, TAU2, P0 = 1e-5, 0.0, 0.01   # drift per day, extra match noise, starting variance


def rating(frame):
    pa, pb = frame.player_a.values, frame.player_b.values
    days = frame.start_date.values.astype("datetime64[D]").astype(np.int64)
    ap, bp, ok = frame.a_points.values, frame.b_points.values, frame.scored.values
    mu, P, last = {}, {}, {}
    out = np.empty(len(frame))
    for i in range(len(frame)):
        a, b, t = pa[i], pb[i], days[i]
        for p in (a, b):
            if p not in mu:
                mu[p], P[p], last[p] = 0.0, P0, t
            if t > last[p]:
                P[p] += Q * (t - last[p])
                last[p] = t
        m, v = mu[a] - mu[b], P[a] + P[b]
        out[i] = m / math.sqrt(1 + math.pi * v / 8)
        if not ok[i] or np.isnan(ap[i]):
            continue
        n = ap[i] + bp[i]
        s = (ap[i] + 0.5) / (n + 1)
        R = 1 / (n * s * (1 - s)) + TAU2
        innov = math.log(s / (1 - s)) - m
        mu[a] += P[a] / (v + R) * innov
        mu[b] -= P[b] / (v + R) * innov
        P[a] -= P[a] ** 2 / (v + R)
        P[b] -= P[b] ** 2 / (v + R)
    return out


def predict(frame, start_season):
    X = np.column_stack([rating(frame), p6_features(frame)])
    return symmetric_logistic(frame, start_season, X)
