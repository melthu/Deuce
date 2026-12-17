"""The model the site shipped until Dec 2026: the tuned LightGBM from models/best_params.json on
all 31 engineered features plus tier, round and player ids, trained on
mirrored rows (each match seen from both sides), as src/modeling/promote.py
does. At prediction time both orientations are averaged, as the simulator
does. Refit at the start of each season on everything before it.

promote.py re-picks between LightGBM, XGBoost and CatBoost by one season's
AUC; LightGBM is the current pick (models/best_model.pkl) and the only one
reproduced here."""
import numpy as np
import pandas as pd

from src.modeling.dataset import encode_split, fit_preprocessors
from src.modeling.promote import build_model, load_all_params
from src.pipeline import rounds
from src.pipeline.data_loader import SWAP_PAIRS

PAIR_FLIPS = ["player_a_won", "h2h_win_rate_a_vs_b", "h2h_last_winner", "elo_expected"]


def mirror(df: pd.DataFrame) -> pd.DataFrame:
    m = df.copy()
    for a, b in SWAP_PAIRS:
        m[a], m[b] = df[b].values, df[a].values
    for c in PAIR_FLIPS:
        m[c] = 1.0 - m[c]
    m["elo_diff"] = -m["elo_diff"]
    return m


def predict(frame, start_season):
    params = load_all_params()["lgbm"]
    frame = frame.copy()
    frame["round"] = frame["round"].map(rounds.canonical)
    frame["player_a_won"] = frame["player_a_won"].fillna(0)
    out = np.full(len(frame), np.nan)
    season, ok = frame.season.values, frame.scored.values
    flipped = mirror(frame)
    for s in sorted(set(season[season >= start_season])):
        train = frame[ok & (season < s)]
        train = pd.concat([train, mirror(train)], ignore_index=True)
        prep, _ = fit_preprocessors(train)
        cat, cont, y = encode_split(train, prep)
        model = build_model("lgbm", params).fit(np.hstack([cat, cont]), y)
        te = season == s
        p = []
        for df in (frame[te], flipped[te]):
            cat, cont, _ = encode_split(df, prep)
            p.append(model.predict_proba(np.hstack([cat, cont]))[:, 1])
        out[te] = (p[0] + 1 - p[1]) / 2
    return out
