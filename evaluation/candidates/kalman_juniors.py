"""Kalman plus extra events plus junior results: `kalman_extra`, with one
more input, how a player did at the World, Asian and European junior
championships, which counts most for players new to the World Tour.

Junior results (data/external/junior_events.csv) do not go into the main
rating: juniors play on their own scale, and feeding them in anchors a
debutant too low. They get a separate rating of the same kind, read as
A minus B, and multiplied by how new the two players are to the World Tour
(exp(-n/20) summed over both, n = World Tour matches played so far), so it
fades as a player's own senior record builds up. Each junior event counts from
the day after it ended."""
import math

import numpy as np

from evaluation.candidates._common import symmetric_logistic
from evaluation.candidates.kalman_extra import extra_matches, rating
from evaluation.candidates.p6 import features as p6_features

DATA_FILES = ("data/external/extra_events.csv", "data/external/junior_events.csv")
JQ, JP0 = 1e-5, 0.1          # junior rating: drift per day, starting variance
NEW_SCALE = 20               # World Tour matches over which the junior signal fades


def junior_signal(frame):
    juniors = extra_matches(DATA_FILES[1], date_col="end_date", lag=1)
    days = frame.start_date.values.astype("datetime64[D]").astype(np.int64)
    pa, pb, ok = frame.player_a.values, frame.player_b.values, frame.scored.values
    mu, P, last, played = {}, {}, {}, {}
    out = np.zeros(len(frame))
    j = 0
    for i in range(len(frame)):
        while j < len(juniors) and juniors[j][0] < days[i]:
            t, w, l, wp, lp = juniors[j]
            for p in (w, l):
                if p not in mu:
                    mu[p], P[p], last[p] = 0.0, JP0, t
                P[p] += JQ * (t - last[p])
                last[p] = t
            n = wp + lp
            s = (wp + 0.5) / (n + 1)
            S = P[w] + P[l] + 1 / (n * s * (1 - s))
            innov = math.log(s / (1 - s)) - (mu[w] - mu[l])
            mu[w] += P[w] / S * innov
            mu[l] -= P[l] / S * innov
            P[w] -= P[w] ** 2 / S
            P[l] -= P[l] ** 2 / S
            j += 1
        a, b = pa[i], pb[i]
        newness = (math.exp(-played.get(a, 0) / NEW_SCALE)
                   + math.exp(-played.get(b, 0) / NEW_SCALE))
        out[i] = (mu.get(a, 0.0) - mu.get(b, 0.0)) * newness
        if ok[i]:
            played[a] = played.get(a, 0) + 1
            played[b] = played.get(b, 0) + 1
    return out


def predict(frame, start_season):
    X = np.column_stack([rating(frame), junior_signal(frame), p6_features(frame)])
    return symmetric_logistic(frame, start_season, X)
