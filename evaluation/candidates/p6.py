"""P6: symmetric logistic regression on the Elo logit plus five A-minus-B
differences (form, point difference, log rest days, seeded, home).
The pick of the December 2026 model review."""
import numpy as np

from evaluation.candidates._common import diff, logit, symmetric_logistic


def features(frame):
    rest = (np.log1p(frame.player_a_days_since_last_match.clip(0, 400))
            - np.log1p(frame.player_b_days_since_last_match.clip(0, 400))).values
    seeded = ((frame.player_a_seed > 0).astype(int) - (frame.player_b_seed > 0).astype(int)).values
    return np.column_stack([diff(frame, "ema_form"), diff(frame, "avg_point_diff"),
                            rest, seeded, diff(frame, "is_home")])


def predict(frame, start_season):
    X = np.column_stack([logit(frame.elo_expected.values), features(frame)])
    return symmetric_logistic(frame, start_season, X)
