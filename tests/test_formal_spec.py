"""
The Lean proofs in formal/ are about a model of the round ladder. This keeps
that model and the Python tables the exporter actually uses in step: CI
regenerates formal/spec.json from the proved definitions (`lake exe spec`) and
fails if it changed, and this test fails if the Python disagrees with it.

Change rounds.py or simulate.ladder_names and this fails until the Lean
definitions (and their proofs) are updated to match.
"""
import json
import os

import pytest

from src.pipeline import rounds
from src.serving.simulate import ladder_names

SPEC = os.path.join(os.path.dirname(__file__), "..", "formal", "spec.json")


@pytest.fixture(scope="module")
def spec():
    with open(SPEC) as f:
        return json.load(f)


def test_knockout_matches_proved_ladder(spec):
    assert list(rounds.KNOCKOUT) == spec["knockout"]


def test_ranks_match_proved_ranks(spec):
    assert {k: rounds.RANK[k] for k in rounds.KNOCKOUT} == spec["rank"]


def test_ladder_names_match_proved_ladders(spec):
    for n, names in spec["ladders"].items():
        assert ladder_names(int(n)) == names, n


def test_ladder_beyond_proved_range_is_refused(spec):
    with pytest.raises(ValueError):
        ladder_names(len(spec["ladders"]) + 1)
