"""
The evaluation harness (evaluation/) is the yardstick model changes are
judged by, so it gets the same treatment as the pipeline:

  * the leak check must catch the two ways a model can see the future
    (reading a match's own result, or fitting on the season it predicts);
  * every leaderboard row must still be reproducible from the code that is
    committed - a candidate edited without re-recording fails here.
"""
import json
import os

import numpy as np
import pandas as pd
import pytest

from evaluation import harness as H
from evaluation.candidates._common import walk_forward
from sklearn.linear_model import LogisticRegression

BOARD = os.path.join(H.ROOT, "evaluation", "leaderboard.json")


def _toy(n_per_season=60, seasons=(2019, 2020, 2021, 2022)):
    rng = np.random.default_rng(0)
    rows = []
    for s in seasons:
        for i in range(n_per_season):
            x = rng.normal()
            rows.append(dict(season=s, start_date=pd.Timestamp(f"{s}-01-01") + pd.Timedelta(days=i),
                             tournament=f"T{s}-{i // 10}", round="first round",
                             player_a=f"p{i % 7}", player_b=f"q{i % 5}", x=x,
                             player_a_won=int(rng.random() < 1 / (1 + np.exp(-x))),
                             score="21-15, 21-17", scored=True))
    return H._outcome_columns(pd.DataFrame(rows))


class Honest:
    @staticmethod
    def predict(frame, start):
        return walk_forward(frame, start, frame[["x"]].values,
                            fit=lambda X, y: LogisticRegression(fit_intercept=False).fit(X, y),
                            predict=lambda m, X: m.predict_proba(X)[:, 1], train_from=0)


class ReadsOwnResult:
    @staticmethod
    def predict(frame, start):
        return np.clip(frame.player_a_won.values * 0.8 + 0.1, 0, 1)


class FitsOnItsOwnSeason:
    @staticmethod
    def predict(frame, start):
        ok = frame.scored.values
        m = LogisticRegression().fit(frame[["x"]].values[ok], frame.player_a_won.values[ok].astype(int))
        return m.predict_proba(frame[["x"]].values)[:, 1]


def test_leak_check_passes_an_honest_model():
    f = _toy()
    H.leak_check(Honest, f, H.run(Honest, f, 2021), (2021, 2022))


@pytest.mark.parametrize("cand", [ReadsOwnResult, FitsOnItsOwnSeason])
def test_leak_check_catches_peeking(cand):
    f = _toy()
    with pytest.raises(AssertionError, match="LEAK"):
        H.leak_check(cand, f, H.run(cand, f, 2021), (2021, 2022))


def test_paired_delta_of_a_model_with_itself_is_zero():
    y = np.array([1, 0, 1, 1, 0])
    p = np.array([.7, .4, .6, .8, .3])
    assert H.paired_delta(y, p, p, np.array(list("aabbc"))) == (0.0, 0.0, 0.0)


def test_protocol_splits_do_not_overlap():
    assert not set(H.DEV_SEASONS) & set(H.TEST_SEASONS)
    assert max(H.DEV_SEASONS) < min(H.TEST_SEASONS) < H.LIVE_FROM.year


@pytest.fixture(scope="module")
def frame():
    if not os.path.exists(H.RAW_PATH):
        pytest.skip("data/raw missing")
    return H.load_frame()


@pytest.fixture(scope="module")
def board():
    return json.load(open(BOARD))


def test_every_candidate_is_on_the_leaderboard(board):
    missing = set(H.list_candidates()) - set(board["models"])
    assert not missing, f"run `python3 -m evaluation.run {' '.join(sorted(missing))} --record`"


def test_leaderboard_matches_committed_code(board):
    stale = [n for n in H.list_candidates()
             if board["models"].get(n, {}).get("source") != H.candidate_sha(n)]
    assert not stale, (f"{', '.join(stale)} changed since its score was recorded; "
                       f"run `python3 -m evaluation.run {' '.join(stale)} --record`")


# LightGBM's output shifts slightly between library versions, so the incumbent
# is checked by source hash only; the closed-form candidates must reproduce.
@pytest.mark.parametrize("name", ["elo", "p6", "kalman"])
def test_recorded_dev_score_reproduces(frame, board, name):
    mask = frame.scored.values & np.isin(frame.season.values, H.DEV_SEASONS)
    if H.fingerprint(frame, mask) != board["dev_fingerprint"]:
        pytest.skip("dev matches were corrected since the board was recorded; re-record it")
    cand = H.load_candidate(name)
    p = H.run(cand, frame, H.DEV_SEASONS[0])
    H.leak_check(cand, frame, p, H.DEV_SEASONS)
    got = H.score(frame, p, name, "dev", seasons=H.DEV_SEASONS).metrics["log_loss"]
    assert abs(got - board["models"][name]["dev"]["log_loss"]) < 1e-4
