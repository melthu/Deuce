"""Elo alone: the pipeline's fitted Elo expectancy, with nothing fitted on top.
The floor any model should clear."""
import numpy as np


def predict(frame, start_season):
    return frame["elo_expected"].values.astype(float)
