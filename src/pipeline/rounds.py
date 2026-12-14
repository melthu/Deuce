"""
The one definition of a draw's rounds.

Round names used to live in four separate lists (the scraper's filter, the
alias map, the ladder ranks and the simulator's order), and a spelling none of
them knew was skipped rather than reported. Hong Kong Open 2026 headed its
semis "Semi finals": the rows reached the raw data, the simulator did not
recognise the round, replayed semi-finals that had already been played, and
losing semi-finalists "won" the title. Everything now derives from the tables
below, and `parse` raises on a name it does not know, so a new spelling stops
the scrape with its name in the error instead of corrupting the forecast.

Standard library only: the scraper imports this and is otherwise kept free of
project dependencies.
"""
import re

GROUP_STAGE = "group stage"

# The knockout ladder, in the order it is played.
KNOCKOUT = ("first round", "second round", "third round",
            "quarter-finals", "semi-finals", "final")

# A round robin feeds its knockout, so it ranks ahead of every rung.
RANK = {GROUP_STAGE: -1, **{name: i for i, name in enumerate(KNOCKOUT)}}

# Spellings Wikipedia uses -> canonical name. Matched after `normalise`, which
# already handles case, surrounding/duplicate whitespace and "Semi finals".
ALIASES = {
    "1st round":      "first round",
    "2nd round":      "second round",
    "3rd round":      "third round",
    "first round[2]": "first round",
    "quarterfinals":  "quarter-finals",
    "semifinals":     "semi-finals",
    # Singular forms: not seen yet, but one editor's typo away.
    "quarter-final":  "quarter-finals",
    "semi-final":     "semi-finals",
    "quarterfinal":   "quarter-finals",
    "semifinal":      "semi-finals",
    "finals":         "final",
}

# Every spelling that is accepted as a round, canonical or not.
SPELLINGS = frozenset(RANK) | frozenset(ALIASES)


class UnknownRound(ValueError):
    """A round name that is not in RANK or ALIASES."""


def normalise(raw) -> str:
    """Lowercase, collapse whitespace and hyphenate "quarter/semi final(s)".

    This is the spelling the scraper stores. It does not apply ALIASES: the raw
    data keeps the page's own wording, and `canonical` maps it onto the ladder.
    """
    text = re.sub(r"\s+", " ", str(raw)).strip().lower()
    return re.sub(r"\b(quarter|semi)\s+final", r"\1-final", text)


def canonical(raw) -> str:
    """Canonical name of a round. Raises UnknownRound for anything else."""
    text = normalise(raw)
    name = ALIASES.get(text, text)
    if name not in RANK:
        raise UnknownRound(
            f"unknown round {raw!r}: add it to ALIASES in src/pipeline/rounds.py "
            "if it is a real round")
    return name


def rank(raw) -> int:
    """Ladder position of a round (group stage -1, first round 0, final 5)."""
    return RANK[canonical(raw)]


def is_known(raw) -> bool:
    try:
        canonical(raw)
    except UnknownRound:
        return False
    return True
