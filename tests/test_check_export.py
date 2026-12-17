"""
The publish gate's shard invariants (src/serving/check_export.py), on small
hand-built shards: each one passes when it should and names the problem when
it should not. The invariants themselves are proved for brackets in
formal/Deuce/Bracket.lean; these tests make sure the gate enforces them.
"""
import copy

import pytest

from src.serving.check_export import check_against_previous, check_shard


def m(rnd, a, b, a_won=None, p=0.5):
    return {"round": rnd, "a": a, "b": b, "p": p,
            "pending": a_won is None, "a_won": a_won}


@pytest.fixture
def live_shard():
    # Four-player knockout; semi-final one played (A beat B), the rest to come.
    return {
        "slug": "test-open", "status": "live", "format": "bracket",
        "matches": [m("semi-finals", "A", "B", True, 0.6),
                    m("semi-finals", "C", "D", None, 0.5),
                    m("final", "A", "TBD", None, None)],
        "adv_rounds": ["final"],
        "leaderboard": [
            {"name": n, "p": 0.25, "adv": [0.5]} for n in "ABCD"],
        "leaderboard_live": [
            {"name": "A", "p": 0.6, "adv": [1.0]},
            {"name": "C", "p": 0.2, "adv": [0.5]},
            {"name": "D", "p": 0.2, "adv": [0.5]},
            {"name": "B", "p": 0.0, "adv": [0.0]}],
    }


def test_consistent_shard_passes(live_shard):
    assert check_shard(live_shard) == []


def test_eliminated_player_with_title_odds_is_caught(live_shard):
    bad = copy.deepcopy(live_shard)
    bad["leaderboard_live"][3]["p"] = 0.1
    bad["leaderboard_live"][0]["p"] = 0.5
    assert any("B already lost" in p for p in check_shard(bad))


def test_group_stage_loss_does_not_eliminate(live_shard):
    rr = copy.deepcopy(live_shard)
    rr["matches"][0]["round"] = "group stage"
    rr["leaderboard_live"] = [
        {"name": n, "p": 0.25, "adv": [0.5]} for n in "ABCD"]
    assert check_shard(rr) == []


def test_odds_must_sum_to_one(live_shard):
    bad = copy.deepcopy(live_shard)
    bad["leaderboard"][0]["p"] = 0.1
    assert any("sum to" in p for p in check_shard(bad))


def test_reaching_later_round_cannot_be_likelier():
    doc = {"slug": "x", "matches": [], "adv_rounds": ["semi-finals", "final"],
           "leaderboard": [{"name": "A", "p": 0.7, "adv": [0.4, 0.6]},
                           {"name": "B", "p": 0.3, "adv": [0.9, 0.6]}]}
    probs = check_shard(doc)
    assert any("A is likelier to reach a later round" in p for p in probs)
    assert any("A wins the title" in p for p in probs)


def test_probability_out_of_range_and_unknown_round():
    doc = {"slug": "x", "matches": [m("Semi finals?", "A", "B", True, 1.3)]}
    probs = check_shard(doc)
    assert any("unknown round" in p for p in probs)
    assert any("p=1.3" in p for p in probs)


def test_played_match_needs_a_winner():
    doc = {"slug": "x", "matches": [{"round": "final", "a": "A", "b": "B",
                                     "p": 0.5, "pending": False, "a_won": None}]}
    assert any("no winner" in p for p in check_shard(doc))


def test_tournament_disappearing_from_live_site_is_caught():
    prev = [{"slug": "a"}, {"slug": "b"}]
    assert check_against_previous([{"slug": "a"}, {"slug": "b"}, {"slug": "c"}], prev) == []
    assert "would disappear: b" in check_against_previous([{"slug": "a"}], prev)[0]
