"""
The site's model (src/modeling/kalman_model.py) must be the model the eval
scored (evaluation/candidates/kalman_rankings.py): same ratings, same inputs,
same predictions. If one is changed without the other, this fails.
"""
import os

import numpy as np
import pandas as pd
import pytest

from evaluation import harness as H
from evaluation.candidates import kalman_rankings
from evaluation.candidates._common import walk_forward
from src.modeling import kalman_model as KM


@pytest.fixture(scope="module")
def frame():
    if not os.path.exists(H.RAW_PATH):
        pytest.skip("data/raw missing")
    return H.load_frame()


def test_site_model_reproduces_the_eval_candidate(frame):
    rows, _ = KM.run_filters(frame.player_a.values, frame.player_b.values,
                             frame.start_date.values, frame.a_points.values,
                             frame.b_points.values, frame.scored.values)
    rk = KM.Rankings()
    for side in ("a", "b"):
        rows[f"rk_{side}"] = rk.rows(frame.tournament.values, frame.start_date.values,
                                     frame[f"player_{side}"].values)
    X = KM.frame_features(frame, rows)
    ours = walk_forward(frame, H.SCORE_FROM, X, fit=KM.fit, predict=KM.predict)
    theirs = kalman_rankings.predict(frame.copy(), H.SCORE_FROM)
    m = H.window(frame)
    assert np.abs(ours[m] - theirs[m]).max() < 1e-6


def test_swapping_players_flips_the_probability():
    w = np.array([4.7, 0.5, 0.2, -0.5, 0.02, -0.1, 0.2, 0.1])
    sa = dict(k_mu=0.3, k_P=0.02, j_mu=0.1, n_wt=4, rk=52000, ema_form=0.6, avg_point_diff=3,
              days_since=10, seed=2, is_home=1)
    sb = dict(k_mu=-0.1, k_P=0.05, j_mu=0.0, n_wt=40, rk=800, ema_form=0.4, avg_point_diff=1,
              days_since=30, seed=0, is_home=0)
    p_ab = KM.predict(w, KM.state_features(sa, sb))
    p_ba = KM.predict(w, KM.state_features(sb, sa))
    assert abs(p_ab + p_ba - 1) < 1e-12


def test_contributions_add_up_to_the_log_odds():
    w = np.array([4.7, 0.5, 0.2, -0.5, 0.02, -0.1, 0.2, 0.1])
    x = np.array([0.2, 0.1, 1.5, 0.3, 2.0, -0.4, 1.0, 0.0])
    total = sum(c["s"] for c in KM.contributions(w, x))
    assert abs(total - float(w @ x)) < 1e-3


def test_rankings_use_the_newest_list_before_the_tournament(tmp_path):
    per = tmp_path / "per.csv"
    per.write_text("tournament,start_date,list_age_days,player,points\n"
                   "Old Open 2020,2020-03-01,7,A,5000\n")
    lists = tmp_path / "lists.csv"
    lists.write_text("list_date,rank,player,bwf_name,points\n"
                     "2027-01-06,1,A,A,90000\n2027-01-06,2,B,B,80000\n"
                     "2027-01-13,1,B,B,91000\n")
    rk = KM.Rankings(str(per), str(lists))
    assert rk.points("Old Open 2020", "2020-03-01", "A") == 5000
    assert rk.points("Old Open 2020", "2020-03-01", "B") == KM.FILL   # listed event, off the list
    assert rk.points("New Open 2027", "2027-01-13", "B") == 80000     # same-day list not yet used
    assert rk.points("New Open 2027", "2027-01-14", "B") == 91000
    assert rk.points("New Open 2027", "2027-01-14", "A") == KM.FILL
    assert rk.points("Early Open 2026", "2026-12-01", "A") == 0.0     # no list yet: no signal
    got = rk.rows(["Old Open 2020", "New Open 2027"],
                  ["2020-03-01", "2027-01-14"], ["A", "B"])
    assert list(got) == [5000, 91000]
