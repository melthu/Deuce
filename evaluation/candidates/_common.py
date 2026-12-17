"""Helpers shared by candidates. Not a candidate itself (leading underscore)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

TRAIN_FROM = 2016   # 2010-15 only warm up the ratings


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def diff(frame: pd.DataFrame, col: str) -> np.ndarray:
    return (frame[f"player_a_{col}"] - frame[f"player_b_{col}"]).values.astype(float)


def walk_forward(frame, start_season, X, fit, predict, train_from=TRAIN_FROM):
    """Refit at the start of every season on the scored rows of earlier seasons,
    then predict that season. `fit(X, y) -> model`, `predict(model, X) -> p`."""
    out = np.full(len(frame), np.nan)
    season = frame.season.values
    ok = frame.scored.values
    y = np.nan_to_num(frame.player_a_won.values).astype(int)
    for s in sorted(set(season[season >= start_season])):
        tr = ok & (season >= train_from) & (season < s)
        te = season == s
        model = fit(X[tr], y[tr])
        out[te] = predict(model, X[te])
    return out


def symmetric_logistic(frame, start_season, X):
    """Logistic regression with no intercept on A-minus-B inputs, so swapping
    the players exactly flips the probability. No mirrored rows needed."""
    return walk_forward(
        frame, start_season, X,
        fit=lambda X, y: LogisticRegression(fit_intercept=False, max_iter=5000).fit(X, y),
        predict=lambda m, X: m.predict_proba(X)[:, 1])
