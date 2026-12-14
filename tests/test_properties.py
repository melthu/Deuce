"""
Property tests: Hypothesis generates many small inputs and checks a rule that
must hold for every one of them.

The rest of the suite runs on the real corpus, which is how most of Deuce's
bugs were found - but only after the corpus happened to contain the case that
breaks (a group stage, a "Semi finals" header, a lower-cased surname). These
tests go looking for those cases instead of waiting for Wikipedia to supply
them. Each property names the past bug it would have caught.
"""
import math

import pandas as pd
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from src.pipeline import elo, rounds
from src.pipeline.feature_engineering import order_by_round
from src.serving.simulate import ROUND_ORDER, ladder_names, round_sequence

SETTINGS = settings(max_examples=200, deadline=None,
                    suppress_health_check=[HealthCheck.too_slow])

# --------------------------------------------------------------------------
# Rounds
# --------------------------------------------------------------------------

spellings = st.sampled_from(sorted(rounds.SPELLINGS))


@st.composite
def messy(draw, text):
    """The same text with random case and extra whitespace, as pages write it."""
    chars = [c.upper() if draw(st.booleans()) else c for c in text]
    pad = st.text(" \t\n", max_size=2)
    return draw(pad) + "".join(chars).replace(" ", draw(st.sampled_from([" ", "  ", "\t"]))) + draw(pad)


@SETTINGS
@given(st.data())
def test_any_casing_or_spacing_of_a_known_round_parses(data):
    """Header text arrives in whatever case and spacing the editor typed."""
    s = data.draw(spellings)
    raw = data.draw(messy(s))
    assert rounds.canonical(raw) == rounds.canonical(s)


@SETTINGS
@given(st.sampled_from(["quarter", "semi"]), st.sampled_from(["final", "finals"]),
       st.sampled_from([" ", "  ", "-"]))
def test_spaced_quarter_and_semi_finals_parse(stage, suffix, sep):
    """Hong Kong Open 2026 wrote "Semi finals"; nothing downstream knew it."""
    assert rounds.canonical(f"{stage}{sep}{suffix}") == f"{stage}-finals"


@SETTINGS
@given(st.text(max_size=20))
def test_unknown_round_names_raise_instead_of_passing_through(text):
    """A name outside the tables must fail loudly, never be skipped."""
    assume(rounds.normalise(text) not in rounds.SPELLINGS)
    with pytest.raises(rounds.UnknownRound):
        rounds.canonical(text)


@SETTINGS
@given(spellings)
def test_canonical_is_idempotent_and_on_the_ladder(s):
    c = rounds.canonical(s)
    assert rounds.canonical(c) == c
    assert c in rounds.RANK


@SETTINGS
@given(st.integers(min_value=1, max_value=32))   # up to a 64-player draw
def test_round_sequence_is_a_ladder_ending_in_the_final(n_matches):
    seq = round_sequence(n_matches)
    assert seq[-1] == "final"
    assert all(r in ROUND_ORDER for r in seq)
    ranks = [rounds.rank(r) for r in seq]
    assert ranks == sorted(set(ranks)), f"rounds repeat or go backwards: {seq}"
    # Enough rungs to bring every opening slot down to one champion.
    assert 2 ** len(seq) >= 2 * n_matches


@SETTINGS
@given(st.integers(min_value=1, max_value=len(ROUND_ORDER)))
def test_ladder_names_are_distinct_rungs(n):
    names = ladder_names(n)
    assert len(names) == n == len(set(names))


@SETTINGS
@given(st.integers(min_value=len(ROUND_ORDER) + 1, max_value=20))
def test_ladders_longer_than_the_named_rounds_are_refused(n):
    """Hypothesis found this: a 7-round ladder used to come back with
    "quarter-finals" twice."""
    with pytest.raises(ValueError):
        ladder_names(n)


# --------------------------------------------------------------------------
# Draw order and each player's latest state
# --------------------------------------------------------------------------

PLAYERS = ["P1", "P2", "P3", "P4", "P5", "P6"]


@st.composite
def tournaments(draw):
    """
    One or two tournaments, each a few rounds of matches in true playing order,
    then emitted with whole rounds shuffled - the way a Wikipedia page puts its
    Finals table above the earlier rounds. Within a round the emitted order is
    the true order (the scraper preserves it). A group stage puts the same
    player in several matches of one round, as at the World Tour Finals.

    Returns (emitted frame, true order of matches as frame row labels).
    """
    rows = []
    n_events = draw(st.integers(1, 2))
    for e in range(n_events):
        ladder = sorted(rounds.RANK, key=rounds.RANK.get)
        chosen = sorted(draw(st.sets(st.sampled_from(ladder), min_size=1, max_size=4)),
                        key=rounds.RANK.get)
        blocks = []
        for rnd in chosen:
            spelling = draw(st.sampled_from(
                [s for s in sorted(rounds.SPELLINGS) if rounds.canonical(s) == rnd]))
            n = draw(st.integers(1, 4))
            block = []
            for _ in range(n):
                a, b = draw(st.permutations(PLAYERS))[:2]
                block.append({"start_date": pd.Timestamp(f"2026-0{e + 1}-01"),
                              "tournament": f"T{e}", "round": spelling,
                              "player_a": a, "player_b": b})
            blocks.append(block)
        true_order = [m for block in blocks for m in block]
        emitted = draw(st.permutations(blocks))
        rows.append(([m for block in emitted for m in block], true_order))
    # Later tournament may be emitted first as well.
    rows = draw(st.permutations(rows))
    frame_rows = [m for emitted, _ in rows for m in emitted]
    for i, m in enumerate(frame_rows):
        m["id"] = i
    # True chronological order: by date, then the per-event true order.
    by_date = sorted(rows, key=lambda r: r[1][0]["start_date"])
    truth = [m["id"] for _, t in by_date for m in t]
    return pd.DataFrame(frame_rows), truth


@SETTINGS
@given(tournaments())
def test_order_by_round_recovers_true_match_order(case):
    """Before round ordering existed, 217 of 310 tournaments were scanned out
    of order and semi-finals got pre-tournament ratings."""
    frame, truth = case
    out = order_by_round(frame.copy())
    assert sorted(out["id"]) == sorted(frame["id"]), "rows lost or duplicated"
    assert list(out["id"]) == truth
    # Idempotent: ordering an ordered frame changes nothing.
    assert list(order_by_round(out.copy())["id"]) == truth


@SETTINGS
@given(tournaments())
def test_latest_player_state_is_the_players_last_match(case):
    """
    PR 8: at the World Tour Finals several of a player's matches share the
    group-stage round, and the mirrored frame's layout decided which one
    counted as "latest". Here every match stamps a distinct Elo per side, so
    the state picked for each player names exactly which match it came from.
    """
    from src.serving.export_static import latest_player_state

    frame, truth = case
    frame = frame.assign(player_a_elo=1000.0 + frame["id"],
                         player_b_elo=2000.0 + frame["id"])
    mirror = frame.rename(columns={
        "player_a": "player_b", "player_b": "player_a",
        "player_a_elo": "player_b_elo", "player_b_elo": "player_a_elo"})
    mirrored = pd.concat([frame, mirror[frame.columns]], ignore_index=True)

    expect = {}
    by_id = frame.set_index("id")
    for i in truth:
        r = by_id.loc[i]
        expect[r["player_a"]] = 1000.0 + i
        expect[r["player_b"]] = 2000.0 + i

    got = {p: s["elo"] for p, s in latest_player_state(mirrored).items()}
    assert got == expect


# --------------------------------------------------------------------------
# Elo
# --------------------------------------------------------------------------

ratings = st.floats(min_value=800, max_value=2600, allow_nan=False)


@SETTINGS
@given(ratings, ratings)
def test_expected_scores_are_complementary(a, b):
    assert math.isclose(elo.expected(a, b) + elo.expected(b, a), 1.0, abs_tol=1e-12)
    assert 0.0 < elo.expected(a, b) < 1.0


@SETTINGS
@given(ratings, ratings, ratings)
def test_expected_score_rises_with_rating(a, a2, b):
    assume(a < a2)
    assert elo.expected(a, b) <= elo.expected(a2, b)


@SETTINGS
@given(ratings, ratings, st.sampled_from([100, 300, 500, 750, 1000, 1500]),
       st.integers(0, 60), st.booleans(),
       st.one_of(st.none(), st.lists(st.tuples(st.integers(0, 30), st.integers(0, 30)),
                                     min_size=1, max_size=3)))
def test_update_is_zero_sum_between_established_players(a, b, tier, _n, a_won, games):
    """Two established players (same K) exchange exactly the points one wins."""
    score = None if games is None else ", ".join(f"{x}-{y}" for x, y in games)
    k = elo.k_for(tier, elo.PROVISIONAL_N)
    mult = elo.mov_multiplier(score)
    ea = elo.expected(a, b)
    ra, rb = float(a_won), 1.0 - float(a_won)
    da = elo.update(a, k, mult, ra, ea) - a
    db = elo.update(b, k, mult, rb, 1.0 - ea) - b
    assert math.isclose(da + db, 0.0, abs_tol=1e-9)
    assert (da > 0) == bool(a_won), "the winner must gain"


@SETTINGS
@given(ratings, st.floats(min_value=0, max_value=3650))
def test_decay_moves_toward_start_without_overshooting(r, idle):
    d = elo.decayed(r, idle)
    lo, hi = sorted((r, elo.START))
    assert lo - 1e-9 <= d <= hi + 1e-9


# --------------------------------------------------------------------------
# Results conditioning
# --------------------------------------------------------------------------

@SETTINGS
@given(st.lists(st.tuples(st.sampled_from(PLAYERS), st.sampled_from(PLAYERS),
                          st.booleans(), st.booleans()), max_size=12))
def test_fixed_results_hold_only_played_matches_and_a_real_winner(ms):
    from src.serving.simulate import build_fixed_results

    ms = [m for m in ms if m[0] != m[1]]
    day = pd.DataFrame([{"round": "first round", "player_a": a, "player_b": b,
                         "player_a_won": int(w), "is_pending": int(p)}
                        for a, b, w, p in ms],
                       columns=["round", "player_a", "player_b", "player_a_won", "is_pending"])
    fixed = build_fixed_results(day)
    played = {frozenset((a, b)) for a, b, _, p in ms if not p}
    assert {pair for _, pair in fixed} <= played
    for (_, pair), winner in fixed.items():
        assert winner in pair


# --------------------------------------------------------------------------
# Player names
# --------------------------------------------------------------------------

def _frame(rows):
    return pd.DataFrame(rows, columns=["player_a", "player_a_nat", "player_b",
                                       "player_b_nat", "player_a_won", "start_date"])


@st.composite
def variant(draw, name):
    """Same words, different case/hyphenation/order - the 9 aliases of Nov-Dec 2026."""
    words = name.replace("-", " ").split()
    words = draw(st.permutations(words))
    words = [w.lower() if draw(st.booleans()) else w for w in words]
    joiner = draw(st.sampled_from([" ", "-"]))
    out = words[0] + " " + joiner.join(words[1:]) if len(words) > 1 else words[0]
    assume(out != name)
    return out


NAMES = ["Ada Quill", "Lin Tao-yu", "Kova Kova-Ri", "Ana Belle Moro"]


@SETTINGS
@given(st.data())
def test_case_and_order_variants_are_folded_into_the_established_spelling(data):
    from src.pipeline.data_checks import safe_name_folds

    name = data.draw(st.sampled_from(NAMES))
    var = data.draw(variant(name))
    rows = [(name, "X", f"Opp{i}", "Y", 1, "2025-01-01") for i in range(3)]
    rows.append((var, "X", "Opp9", "Y", 0, "2026-12-01"))
    folds = safe_name_folds(_frame(rows))
    assert [(f[0], f[1]) for f in folds] == [(var, name)]


@SETTINGS
@given(st.data())
def test_never_folds_players_who_met_or_differ_in_nationality(data):
    from src.pipeline.data_checks import safe_name_folds

    name = data.draw(st.sampled_from(NAMES))
    var = data.draw(variant(name))
    met = data.draw(st.booleans())
    nat_b = "X" if met else data.draw(st.sampled_from(["Y", None]))
    rows = [(name, "X", "Opp1", "Y", 1, "2025-01-01")]
    if met:
        rows.append((name, "X", var, nat_b, 1, "2026-12-01"))
    else:
        rows.append((var, nat_b, "Opp2", "Y", 1, "2026-12-01"))
    assert safe_name_folds(_frame(rows)) == []


def test_dropped_middle_names_still_need_a_person():
    """Sugi Gopinath Singh: plausible, but a person decided it, not a rule."""
    from src.pipeline.data_checks import find_name_collisions, safe_name_folds

    df = _frame([("Ann Bee Cee Dee", "X", "Opp1", "Y", 1, "2025-01-01"),
                 ("Ann Dee", "X", "Opp2", "Y", 1, "2026-01-01")])
    assert safe_name_folds(df) == []
    assert find_name_collisions(df) == [("Ann Bee Cee Dee", "Ann Dee")]
