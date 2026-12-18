"""
The model the site ships: a Kalman rating on points won, fed also by
continental championships, multi-sport Games and junior championships, plus
five A-minus-B differences, in a logistic regression with no intercept.

It is `kalman_rankings` from evaluation/candidates, the best entry on
evaluation/LEADERBOARD.md; tests/test_kalman_model.py checks that this file
reproduces that candidate's predictions exactly, so the site runs the model
the eval scored.

Pieces:

  * Rating. Each player has a strength in point-logit units and its own
    variance. Variance grows with time away; each match is a noisy reading of
    the strength gap (the logit of A's share of points), weighted by points
    played. Extra events (data/external/extra_events.csv) move ratings too,
    14 days after they start; a player first seen at one starts lower and less
    certain than a World Tour debutant.
  * Junior signal. A separate rating of the same kind from junior
    championships (data/external/junior_events.csv), read as A minus B and
    scaled by how new both players are to the World Tour, so it fades as their
    senior record builds up.
  * World ranking. The log of each player's BWF ranking points from the
    last list published before the tournament starts, A minus B. Per-tournament
    points for 2014-2026 are in data/external/bwf_ranking_points.csv; whole
    lists added since (tools/add_bwf_ranking_list.py) are in
    data/external/bwf_ranking_lists.csv and cover any tournament the first
    file does not. A player off the list counts as FILL points; a tournament
    with no list before it gets 0.
  * Differences: EMA form, average point difference, log rest days, seeded
    or not, at home or not.

Because the regression has no intercept and every input is A minus B,
P(A beats B) = 1 - P(B beats A) exactly, with no mirrored rows.
"""
from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXTRA_PATH = os.path.join(ROOT, "data", "external", "extra_events.csv")
JUNIOR_PATH = os.path.join(ROOT, "data", "external", "junior_events.csv")
RANK_PATH = os.path.join(ROOT, "data", "external", "bwf_ranking_points.csv")
LISTS_PATH = os.path.join(ROOT, "data", "external", "bwf_ranking_lists.csv")

Q, TAU2, P0 = 1e-5, 0.0, 0.01     # drift per day, extra match noise, debutant variance
LAG_X = 14                        # days after an extra event's start before it counts
MU0_X, P0_X = -0.8, 0.4           # prior for a player first seen at an extra event
JQ, JP0 = 1e-5, 0.1               # junior rating: drift per day, starting variance
NEW_SCALE = 20                    # World Tour matches over which the junior signal fades
FILL = 800                        # ranking points for a player off the list
TRAIN_FROM = 2016                 # 2010-15 only warm up the ratings

INPUTS = ["Rating", "Junior record", "World ranking", "Recent form", "Scoring margin",
          "Rest", "Seeding", "Home"]


# ---------------------------------------------------------------- external data
def external_matches(path, date_col, lag):
    """(day applied, winner, loser, winner points, loser points), in order."""
    e = pd.read_csv(path)
    e = e[e.walkover == 0]
    out = []
    for r in e.itertuples():
        games = [tuple(map(int, g.split("-"))) for g in str(r.score).split(", ") if "-" in g]
        w, l = sum(g[0] for g in games), sum(g[1] for g in games)
        if w + l:
            t = int(np.datetime64(getattr(r, date_col), "D").astype(np.int64)) + lag
            out.append((t, r.winner, r.loser, w, l))
    return sorted(out, key=lambda x: x[0])


class Rankings:
    """BWF ranking points as of a tournament: its own row in the per-tournament
    file if it has one, else the newest whole list published before it starts."""

    def __init__(self, per_path=RANK_PATH, lists_path=LISTS_PATH):
        per = pd.read_csv(per_path)
        self.listed = set(per.tournament)
        per = per.dropna(subset=["points"])          # matched to no list entry: FILL
        self.per = dict(zip(zip(per.tournament, per.player), per.points))
        lists = pd.read_csv(lists_path)
        self.by_list = {np.datetime64(d, "D"): dict(zip(g.player, g.points))
                        for d, g in lists.groupby("list_date")}
        self.dates = np.array(sorted(self.by_list), dtype="datetime64[D]")

    def latest(self, day):
        """The newest whole list published strictly before `day`, or None."""
        k = np.searchsorted(self.dates, np.datetime64(pd.Timestamp(day), "D")) - 1
        return self.by_list[self.dates[k]] if k >= 0 else None

    def points(self, tournament, day, player) -> float:
        if tournament in self.listed:
            return float(self.per.get((tournament, player), FILL))
        lst = self.latest(day)
        return float(lst.get(player, FILL)) if lst is not None else 0.0

    def rows(self, tournament, start_date, player) -> np.ndarray:
        days = _days(start_date)
        cache, out = {}, np.empty(len(player))
        for i, (t, d, p) in enumerate(zip(tournament, days, player)):
            if t not in self.listed and d not in cache:
                cache[d] = self.latest(np.datetime64(int(d), "D"))
            if t in self.listed:
                out[i] = self.per.get((t, p), FILL)
            else:
                lst = cache[d]
                out[i] = lst.get(p, FILL) if lst is not None else 0.0
        return out


def _days(dates) -> np.ndarray:
    return pd.to_datetime(pd.Series(dates)).values.astype("datetime64[D]").astype(np.int64)


# ---------------------------------------------------------------- filters
class _Filter:
    def __init__(self, q, p0):
        self.q, self.p0 = q, p0
        self.mu, self.P, self.last = {}, {}, {}

    def touch(self, p, t, mu0=0.0, p0=None):
        if p not in self.mu:
            self.mu[p], self.P[p], self.last[p] = mu0, self.p0 if p0 is None else p0, t
        if t > self.last[p]:
            self.P[p] += self.q * (t - self.last[p])
            self.last[p] = t

    def update(self, a, b, a_pts, b_pts):
        n = a_pts + b_pts
        s = (a_pts + 0.5) / (n + 1)
        S = self.P[a] + self.P[b] + 1 / (n * s * (1 - s)) + TAU2
        innov = math.log(s / (1 - s)) - (self.mu[a] - self.mu[b])
        self.mu[a] += self.P[a] / S * innov
        self.mu[b] -= self.P[b] / S * innov
        self.P[a] -= self.P[a] ** 2 / S
        self.P[b] -= self.P[b] ** 2 / S


def run_filters(player_a, player_b, start_date, a_points, b_points, scored,
                extras=None, juniors=None):
    """Walk the World Tour matches in playing order and return each row's
    pre-match state for both players, plus everyone's state after the last row.

    Returns (rows, final): rows is a dict of arrays mu_a, P_a, mu_b, P_b, j_a,
    j_b, n_a, n_b; final maps a player to (mu, P, last day, junior mu, n)."""
    extras = external_matches(EXTRA_PATH, "start_date", LAG_X) if extras is None else extras
    juniors = external_matches(JUNIOR_PATH, "end_date", 1) if juniors is None else juniors
    days = _days(start_date)
    N = len(days)
    K, J = _Filter(Q, P0), _Filter(JQ, JP0)
    played = {}
    cols = {k: np.empty(N) for k in ("mu_a", "P_a", "mu_b", "P_b", "j_a", "j_b", "n_a", "n_b")}
    ei = ji = 0
    for i in range(N):
        a, b, t = player_a[i], player_b[i], days[i]
        while ei < len(extras) and extras[ei][0] < t:
            te, w, l, wp, lp = extras[ei]
            K.touch(w, te, MU0_X, P0_X)
            K.touch(l, te, MU0_X, P0_X)
            K.update(w, l, wp, lp)
            ei += 1
        while ji < len(juniors) and juniors[ji][0] < t:
            te, w, l, wp, lp = juniors[ji]
            J.touch(w, te)
            J.touch(l, te)
            J.update(w, l, wp, lp)
            ji += 1
        K.touch(a, t)
        K.touch(b, t)
        cols["mu_a"][i], cols["P_a"][i] = K.mu[a], K.P[a]
        cols["mu_b"][i], cols["P_b"][i] = K.mu[b], K.P[b]
        cols["j_a"][i], cols["j_b"][i] = J.mu.get(a, 0.0), J.mu.get(b, 0.0)
        cols["n_a"][i], cols["n_b"][i] = played.get(a, 0), played.get(b, 0)
        if scored[i] and not np.isnan(a_points[i]):
            K.update(a, b, a_points[i], b_points[i])
        if scored[i]:
            played[a] = played.get(a, 0) + 1
            played[b] = played.get(b, 0) + 1
    final = {p: (K.mu[p], K.P[p], K.last[p], J.mu.get(p, 0.0), played.get(p, 0))
             for p in K.mu}
    return cols, final


# ---------------------------------------------------------------- features
def features(mu_a, P_a, mu_b, P_b, j_a, j_b, n_a, n_b, rk_a, rk_b,
             ema_a, ema_b, apd_a, apd_b, days_a, days_b, seed_a, seed_b, home_a, home_b):
    """The model's inputs, A minus B, in INPUTS order. Works on scalars or arrays."""
    f = lambda x: np.asarray(x, dtype=float)
    rating = (f(mu_a) - f(mu_b)) / np.sqrt(1 + math.pi * (f(P_a) + f(P_b)) / 8)
    newness = np.exp(-f(n_a) / NEW_SCALE) + np.exp(-f(n_b) / NEW_SCALE)
    junior = (f(j_a) - f(j_b)) * newness
    ra, rb = f(rk_a), f(rk_b)
    ok = (ra > 0) & (rb > 0)          # 0 = no list for this tournament
    ranking = np.where(ok, np.log(np.where(ok, ra, 1.0)) - np.log(np.where(ok, rb, 1.0)), 0.0)
    rest = np.log1p(np.clip(f(days_a), 0, 400)) - np.log1p(np.clip(f(days_b), 0, 400))
    seeded = (f(seed_a) > 0).astype(float) - (f(seed_b) > 0).astype(float)
    return np.stack(np.broadcast_arrays(
        rating, junior, ranking, f(ema_a) - f(ema_b), f(apd_a) - f(apd_b), rest, seeded,
        f(home_a) - f(home_b)), axis=-1)


def frame_features(frame: pd.DataFrame, rows: dict) -> np.ndarray:
    """features() for every row of an engineered (unmirrored) frame."""
    c = lambda s, k: frame[f"player_{s}_{k}"].values
    return features(rows["mu_a"], rows["P_a"], rows["mu_b"], rows["P_b"],
                    rows["j_a"], rows["j_b"], rows["n_a"], rows["n_b"],
                    rows["rk_a"], rows["rk_b"],
                    c("a", "ema_form"), c("b", "ema_form"),
                    c("a", "avg_point_diff"), c("b", "avg_point_diff"),
                    c("a", "days_since_last_match"), c("b", "days_since_last_match"),
                    c("a", "seed"), c("b", "seed"),
                    c("a", "is_home"), c("b", "is_home"))


def state_features(sa: dict, sb: dict) -> np.ndarray:
    """features() from two player-state dicts (the simulator's player_stats)."""
    g = lambda s, k: s.get(k, 0.0)
    return features(g(sa, "k_mu"), g(sa, "k_P") or P0, g(sb, "k_mu"), g(sb, "k_P") or P0,
                    g(sa, "j_mu"), g(sb, "j_mu"), g(sa, "n_wt"), g(sb, "n_wt"),
                    g(sa, "rk"), g(sb, "rk"),
                    g(sa, "ema_form"), g(sb, "ema_form"),
                    g(sa, "avg_point_diff"), g(sb, "avg_point_diff"),
                    g(sa, "days_since"), g(sb, "days_since"),
                    g(sa, "seed"), g(sb, "seed"), g(sa, "is_home"), g(sb, "is_home"))


# ---------------------------------------------------------------- fit / predict
def fit(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(fit_intercept=False, max_iter=5000).fit(X, y).coef_[0]


def predict(w, X) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(np.asarray(X) @ np.asarray(w))))


def contributions(w, x) -> list:
    """Each input's push on the log-odds of A winning, largest first, in the
    shape the site's "why" panel reads ({"f": name, "s": value})."""
    c = np.asarray(w) * np.asarray(x, dtype=float).reshape(-1)
    return [{"f": INPUTS[i], "s": round(float(c[i]), 4)}
            for i in np.argsort(-np.abs(c)) if abs(c[i]) >= 5e-5]


def payload(w, trained_through=None, n_train_rows=None) -> dict:
    return {"type": "kalman", "w": np.asarray(w, dtype=float),
            "name": "Kalman rating + logistic regression",
            "trained_through": trained_through, "n_train_rows": n_train_rows}


# ---------------------------------------------------------------- serving context
class Served:
    """Everything the exporter needs, computed once from the mirrored training
    frame: each row's pre-match rating state (attached to the frame as player
    columns), a point-in-time fit for any date, and everyone's current state."""

    def __init__(self, df: pd.DataFrame, raw: pd.DataFrame):
        from src.pipeline.feature_engineering import _parse_score, order_by_round
        n = len(df) // 2
        orig = df.iloc[:n]
        raw = order_by_round(raw)
        if (len(df) % 2 or len(raw) != n
                or not (orig.player_a.values == raw.player_a.values).all()
                or not (df.player_a.values[n:] == orig.player_b.values).all()):
            raise RuntimeError("training frame is not [originals][mirrors] in raw order; "
                               "rebuild it with feature_engineering.py + data_loader.py")
        won = orig.player_a_won.values
        a_pts = np.full(n, np.nan)
        b_pts = np.full(n, np.nan)
        for i, (s, w) in enumerate(zip(raw["score"].fillna("").values, won)):
            p = _parse_score(s, int(w)) if w == w else None
            if p:
                a_pts[i], b_pts[i] = p[0], p[1]
        scored = ((orig.is_pending.values == 0) & (orig.is_walkover.values == 0)
                  & pd.notna(won))
        rows, self.final = run_filters(orig.player_a.values, orig.player_b.values,
                                       orig.start_date.values, a_pts, b_pts, scored)
        self.rankings = Rankings()
        for side in ("a", "b"):
            rows[f"rk_{side}"] = self.rankings.rows(orig.tournament.values,
                                                    orig.start_date.values,
                                                    orig[f"player_{side}"].values)
        self.X = frame_features(orig, rows)
        self.y = np.nan_to_num(won.astype(float)).astype(int)
        self.ok = scored & (pd.to_datetime(orig.start_date).dt.year.values >= TRAIN_FROM)
        self.dates = pd.to_datetime(orig.start_date).values
        # Per-player columns on both halves of the mirrored frame.
        for side, other in (("a", "b"), ("b", "a")):
            for key, col in (("k_mu", "mu"), ("k_P", "P"), ("j_mu", "j"), ("n_wt", "n"),
                             ("rk", "rk")):
                df[f"player_{side}_{key}"] = np.concatenate(
                    [rows[f"{col}_{side}"], rows[f"{col}_{other}"]])
        self._fits = {}

    def fit_before(self, date) -> dict:
        """The point-in-time model for a tournament starting on `date`."""
        date = np.datetime64(pd.Timestamp(date))
        if date not in self._fits:
            m = self.ok & (self.dates < date)
            w = fit(self.X[m], self.y[m])
            last = pd.Timestamp(self.dates[m].max()).strftime("%Y-%m-%d") if m.any() else None
            self._fits[date] = payload(w, last, int(m.sum()))
        return self._fits[date]

    def current_state(self, name, as_of) -> dict:
        """A player's rating state today: after their last result, with the
        drift since then, and their points on the newest ranking list."""
        lst = self.rankings.latest(as_of)
        rk = float(lst.get(name, FILL)) if lst is not None else 0.0
        if name not in self.final:
            return {"k_mu": 0.0, "k_P": P0, "j_mu": 0.0, "n_wt": 0, "rk": rk}
        mu, P, last, j, n = self.final[name]
        t = int(np.datetime64(pd.Timestamp(as_of), "D").astype(np.int64))
        return {"k_mu": mu, "k_P": P + Q * max(0, t - last), "j_mu": j, "n_wt": n, "rk": rk}
