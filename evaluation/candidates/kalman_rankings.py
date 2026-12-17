"""Kalman, extra events, juniors and BWF ranking points: `kalman_juniors`
plus the log of each player's BWF ranking points from the last list published
before the tournament started (A minus B).

Two files hold the points. data/external/bwf_ranking_points.csv has them per
tournament for 2014 to 2026: lists before Oct 2025 carry no date from BWF and
were dated from their own contents (a list follows the first event whose
semi-finalists it credits), so each tournament uses the latest list that is
safely older than its start. data/external/bwf_ranking_lists.csv holds whole
lists as BWF dates them, added by hand with tools/add_bwf_ranking_list.py; a
tournament missing from the first file uses the newest of these published
before it starts. A player outside the list gets FILL points; a tournament
with no usable list gets 0. FILL was chosen on 2021-23 in the ranking review,
before this candidate existed."""
import os

import numpy as np
import pandas as pd

from evaluation.candidates._common import symmetric_logistic
from evaluation.candidates.kalman_juniors import DATA_FILES as KJ_FILES, junior_signal
from evaluation.candidates.kalman_extra import ROOT, rating
from evaluation.candidates.p6 import features as p6_features

DATA_FILES = KJ_FILES + ("data/external/bwf_ranking_points.csv",
                         "data/external/bwf_ranking_lists.csv")
FILL = 800


def ranking_points(tournament, start_date, player):
    """Points for each (tournament, start date, player); FILL if the player is
    not on the list the tournament uses, 0 if it uses none."""
    per = pd.read_csv(os.path.join(ROOT, DATA_FILES[-2]))
    listed = set(per.tournament)
    per = per.dropna(subset=["points"])         # matched to no list entry: FILL
    lists = pd.read_csv(os.path.join(ROOT, DATA_FILES[-1]))
    pts = dict(zip(zip(per.tournament, per.player), per.points))
    by_list = {np.datetime64(d, "D"): dict(zip(g.player, g.points))
               for d, g in lists.groupby("list_date")}
    dates = np.array(sorted(by_list), dtype="datetime64[D]")
    out = np.zeros(len(player))
    days = pd.to_datetime(pd.Series(start_date)).values.astype("datetime64[D]")
    for i, (t, d, p) in enumerate(zip(tournament, days, player)):
        if t in listed:
            out[i] = pts.get((t, p), FILL)
        else:
            k = np.searchsorted(dates, d) - 1          # newest list strictly before the start
            if k >= 0:
                out[i] = by_list[dates[k]].get(p, FILL)
    return out


def ranking_signal(frame):
    a = ranking_points(frame.tournament.values, frame.start_date.values, frame.player_a.values)
    b = ranking_points(frame.tournament.values, frame.start_date.values, frame.player_b.values)
    x = np.zeros(len(frame))
    ok = (a > 0) & (b > 0)
    x[ok] = np.log(a[ok]) - np.log(b[ok])
    return x


def predict(frame, start_season):
    X = np.column_stack([rating(frame), junior_signal(frame), ranking_signal(frame), p6_features(frame)])
    return symmetric_logistic(frame, start_season, X)
