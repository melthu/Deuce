"""
The fixed yardstick every model change is measured against.

One frame, one contract, one score:

  frame     Every match in data/raw (pending and walkovers included), in the
            pipeline's playing order, joined to the engineered pre-match
            features. Built once and cached by the hash of the raw file.

  contract  A candidate is a module with `predict(frame, start_season)` that
            returns P(player A wins) for every row from `start_season` on.
            The prediction for a row may use the rows listed BEFORE it, plus
            the row's own pre-match facts (players, seeds, event, date). It
            may never use the row's result or anything after it. The harness
            checks this on every run (see `leak_check`), so a candidate that
            peeks fails loudly instead of scoring well.

  score     Mean log loss over every contested match from SCORE_FROM to the
            latest result in the data, each season predicted by a model
            refit on the seasons before it. Lower is better. This is the
            number to hillclimb. The window grows as new tournaments are
            scraped, so every run re-scores the incumbent on the same rows,
            and new tournaments act as the fresh check on past changes.
"""
from __future__ import annotations

import hashlib
import importlib
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.pipeline.feature_engineering import (  # noqa: E402
    _parse_score, engineer_features, order_by_round)

RAW_PATH = os.path.join(ROOT, "data/raw/raw_matches.csv")
FEATURES_PATH = os.path.join(ROOT, "data/interim/engineered_matches.csv")
STAMP_PATH = os.path.join(ROOT, "data/interim/engineered_matches.raw_sha256")

# ---- frozen protocol (changing any of these resets every recorded score) ----
SCORE_FROM = 2021                        # first season scored; earlier ones only train
N_BOOT = 2000
LEAK_CUTS = 2                            # truncation points tested per run
TOL = 1e-6                               # how far a prediction may move when the future is removed

INCUMBENT = "kalman_rankings"             # the model the site ships today (src/modeling/kalman_model.py)


# --------------------------------------------------------------------------- frame
def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _outcome_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Points won by each side and games played, from A's point of view.
    Derived from the row's own result, so they are recomputed whenever a
    result changes (the leak check flips one)."""
    a = np.full(len(frame), np.nan)
    b = np.full(len(frame), np.nan)
    g = np.full(len(frame), np.nan)
    for i, (s, w) in enumerate(zip(frame["score"].values, frame["player_a_won"].values)):
        p = _parse_score(s, int(w)) if w == w else None
        if p:
            a[i], b[i], g[i] = p
    frame["a_points"], frame["b_points"], frame["n_games"] = a, b, g
    return frame


def load_frame(rebuild: bool = False) -> pd.DataFrame:
    raw_sha = _sha256(RAW_PATH)
    if os.path.exists(STAMP_PATH):
        stale = open(STAMP_PATH).read().strip() != raw_sha
    else:   # built by `make features` / CI: trust it if it is newer than the raw data
        stale = (not os.path.exists(FEATURES_PATH)
                 or os.path.getmtime(FEATURES_PATH) < os.path.getmtime(RAW_PATH))
    stale = stale or rebuild
    if stale:
        print("Engineering features from data/raw (about 90 s, cached afterwards)...", flush=True)
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            engineer_features(RAW_PATH, FEATURES_PATH)
        with open(STAMP_PATH, "w") as f:
            f.write(raw_sha)

    raw = pd.read_csv(RAW_PATH, parse_dates=["start_date"])
    raw = order_by_round(raw)
    feats = pd.read_csv(FEATURES_PATH, parse_dates=["start_date"])
    if len(raw) != len(feats) or not (
            (raw.player_a.values == feats.player_a.values).all()
            and (raw.player_b.values == feats.player_b.values).all()):
        raise RuntimeError("engineered features do not line up with data/raw; rerun with --rebuild")

    frame = feats.copy()
    frame["score"] = raw["score"].fillna("").values
    frame["season"] = frame["start_date"].dt.year
    frame["scored"] = ((frame.is_pending == 0) & (frame.is_walkover == 0)
                       & frame.player_a_won.notna())
    return _outcome_columns(frame)


def fingerprint(frame: pd.DataFrame, mask: np.ndarray) -> str:
    """Identity of the scored rows: changes if any match in the window is added,
    removed, renamed or re-scored, and only then."""
    cols = ["start_date", "tournament", "round", "player_a", "player_b", "player_a_won", "score"]
    s = frame.loc[mask, cols].astype(str).agg("|".join, axis=1).str.cat(sep="\n")
    return hashlib.sha256(s.encode()).hexdigest()[:12]


# --------------------------------------------------------------------------- candidates
def list_candidates() -> list[str]:
    d = os.path.join(os.path.dirname(__file__), "candidates")
    return sorted(f[:-3] for f in os.listdir(d)
                  if f.endswith(".py") and not f.startswith("_"))


def load_candidate(name: str):
    return importlib.import_module(f"evaluation.candidates.{name}")


def candidate_sha(name: str) -> str:
    """Hash of the candidate's source, the shared helpers it may import, and
    any external data files it lists in DATA_FILES (paths from the repo root),
    so editing that data also marks the recorded score stale."""
    h = hashlib.sha256()
    paths = [os.path.join(os.path.dirname(__file__), "candidates", f"{name}.py"),
             os.path.join(os.path.dirname(__file__), "candidates", "_common.py")]
    paths += [os.path.join(ROOT, f) for f in getattr(load_candidate(name), "DATA_FILES", ())]
    for p in paths:
        if os.path.exists(p):
            h.update(open(p, "rb").read())
    return h.hexdigest()[:12]


def run(cand, frame: pd.DataFrame, start_season: int) -> np.ndarray:
    p = np.asarray(cand.predict(frame.copy(), start_season), dtype=float)
    if p.shape != (len(frame),):
        raise ValueError(f"predict returned shape {p.shape}, expected ({len(frame)},)")
    need = frame.scored.values & (frame.season.values >= start_season)
    bad = need & ~((p >= 0) & (p <= 1))
    if bad.any():
        raise ValueError(f"{bad.sum()} scored rows have a missing or out-of-range probability")
    return p


# --------------------------------------------------------------------------- leak check
def leak_check(cand, frame: pd.DataFrame, preds: np.ndarray, mask: np.ndarray, seed: int = 0):
    """Cut the data at a random match k, flip k's result, drop everything after
    it, and predict again. Every prediction from the start of k's season up to
    and including k must come out the same: if one moves, the candidate used a
    result it could not have known before the match."""
    rng = np.random.default_rng(seed)
    rows = np.flatnonzero(mask)
    for k in rng.choice(rows, size=min(LEAK_CUTS, len(rows)), replace=False):
        cut = frame.iloc[:k + 1].copy()
        cut.loc[cut.index[-1], "player_a_won"] = 1 - cut["player_a_won"].iloc[-1]
        cut = _outcome_columns(cut)
        s = int(frame.season.values[k])
        again = run(cand, cut, s)
        lo = int(np.flatnonzero(frame.season.values >= s)[0])
        idx = np.arange(lo, k + 1)
        idx = idx[frame.scored.values[idx]]
        diff = np.abs(again[idx] - preds[idx])
        if not (diff <= TOL).all():
            j = idx[np.argmax(diff)]
            r = frame.iloc[j]
            raise AssertionError(
                f"LEAK: removing matches after row {k} ({frame.tournament.iloc[k]}) changed the "
                f"prediction for {r.player_a} v {r.player_b} ({r.tournament}, {r['round']}) "
                f"by {diff.max():.3g}. A prediction may only use earlier matches.")


# --------------------------------------------------------------------------- scoring
def _ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    from sklearn.metrics import roc_auc_score
    p = np.clip(p, 1e-6, 1 - 1e-6)
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs(p[bins == i].mean() - y[bins == i].mean()) * (bins == i).sum()
              for i in range(10) if (bins == i).any()) / len(y)
    return dict(n=int(len(y)), log_loss=float(_ll(y, p).mean()),
                brier=float(((p - y) ** 2).mean()), accuracy=float(((p > 0.5) == y).mean()),
                auc=float(roc_auc_score(y, p)), calibration_error=float(ece))


def paired_delta(y, p, q, groups, seed: int = 0):
    """Mean log-loss difference p - q with a 95% interval from a bootstrap that
    resamples whole tournaments (matches in one event are not independent)."""
    d = _ll(y, p) - _ll(y, q)
    codes, g = np.unique(groups, return_inverse=True)
    sums = np.bincount(g, weights=d)
    cnts = np.bincount(g)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(codes), size=(N_BOOT, len(codes)))
    boot = sums[pick].sum(1) / cnts[pick].sum(1)
    return float(d.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def window(frame: pd.DataFrame, through=None) -> np.ndarray:
    """The scored rows: contested matches from SCORE_FROM on, optionally only
    up to a date (used to reproduce a score recorded before newer data)."""
    m = frame.scored.values & (frame.season.values >= SCORE_FROM)
    if through is not None:
        m &= (frame.start_date <= pd.Timestamp(through)).values
    return m


@dataclass
class Scored:
    name: str
    preds: np.ndarray
    mask: np.ndarray
    metrics: dict


def score(frame, preds, name, mask) -> Scored:
    y = frame.player_a_won.values[mask].astype(int)
    return Scored(name, preds, mask, metrics(y, preds[mask]))


def compare(frame, a: Scored, b: Scored):
    y = frame.player_a_won.values[a.mask].astype(int)
    groups = (frame.tournament.astype(str) + "|" + frame.season.astype(str)).values[a.mask]
    return paired_delta(y, a.preds[a.mask], b.preds[a.mask], groups)


# --------------------------------------------------------------------------- feature audit
def feature_audit(frame: pd.DataFrame, seed: int = 0, cuts: int = 1):
    """The same cut-and-flip test as `leak_check`, one level down: rebuild the
    shared engineered features from data/raw truncated at match k (with k's
    result flipped) and check no feature of any match up to k moves. Slow
    (about 90 s per cut), so it runs on request (`--audit-features`) rather
    than on every score."""
    import contextlib, io, tempfile
    raw = order_by_round(pd.read_csv(RAW_PATH, parse_dates=["start_date"]))
    rng = np.random.default_rng(seed)
    rows = np.flatnonzero(window(frame))
    num = frame.select_dtypes("number").columns.drop(
        ["player_a_won", "a_points", "b_points", "n_games", "season"], errors="ignore")
    full = pd.read_csv(FEATURES_PATH)
    for k in rng.choice(rows, size=cuts, replace=False):
        cut = raw.iloc[:k + 1].copy()
        cut.loc[cut.index[-1], "player_a_won"] = 1 - cut["player_a_won"].iloc[-1]
        with tempfile.TemporaryDirectory() as d:
            src, dst = os.path.join(d, "raw.csv"), os.path.join(d, "feat.csv")
            cut.to_csv(src, index=False)
            with contextlib.redirect_stdout(io.StringIO()):
                engineer_features(src, dst)
            again = pd.read_csv(dst)
        a = again[num].to_numpy(float)
        b = full.iloc[:k + 1][num].to_numpy(float)
        bad = ~np.isclose(a, b, atol=1e-6, equal_nan=True)
        if bad.any():
            i, j = np.argwhere(bad)[0]
            raise AssertionError(f"LEAK in engineered features: cutting at row {k} changed "
                                 f"{num[j]} for row {i}")
        print(f"  feature audit: cut at row {k} ({raw.tournament.iloc[k]}) - no feature moved")
