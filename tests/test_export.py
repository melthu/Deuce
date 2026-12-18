"""
Point-in-time honesty, and sanity checks on a built payload.

The payload tests skip when `site/data` has not been built, so the suite stays
runnable without a 20-minute export.
"""
import glob
import json
import os

import pandas as pd
import pytest

from src.serving.export_static import (
    EXPORT_VERSION, ROUND_ORDER, fingerprint, is_placeholder, slugify,
)

OUT = "site/data"


def test_point_in_time_model_never_sees_its_own_tournament(fitted, df):
    """
    The whole claim behind a retrospective prediction. Vocabulary, scaler and
    estimator must all be fit on matches that finished strictly before the
    tournament started - not on or after its start date.
    """
    cutoff = pd.Timestamp(fitted["date_key"])
    assert pd.Timestamp(fitted["payload"]["trained_through"]) < cutoff

    eligible = df[(df["start_date"] < cutoff) & (df["is_pending"] == 0)]
    assert fitted["payload"]["n_train_rows"] == len(eligible), (
        "point-in-time training set does not match the pre-cutoff completed rows"
    )
    # The players it knows must also come only from before the cutoff.
    known = set(fitted["pre"]["player_to_id"])
    future = df[df["start_date"] >= cutoff]
    only_future = (set(future["player_a"]) | set(future["player_b"])) - (
        set(eligible["player_a"]) | set(eligible["player_b"]))
    assert not (known & only_future), (
        "vocabulary contains players who had not yet played: "
        f"{sorted(known & only_future)[:5]}"
    )


def test_fingerprint_changes_with_the_export_version(df):
    """
    Forgetting to bump EXPORT_VERSION after changing the payload means every
    fingerprint still matches and reruns silently ship stale files.
    """
    from src.serving import export_static

    day = df.head(40)
    hist = df.head(400)
    before = fingerprint(day, hist)
    export_static.EXPORT_VERSION = EXPORT_VERSION + 1
    try:
        assert fingerprint(day, hist) != before
    finally:
        export_static.EXPORT_VERSION = EXPORT_VERSION


def test_fingerprint_changes_when_a_result_lands(df):
    """What makes a live tournament re-export on its own as rounds complete."""
    day = df.head(40).copy()
    hist = df.head(400)
    before = fingerprint(day, hist)
    day.loc[day.index[0], "player_a_won"] = 1 - day.iloc[0]["player_a_won"]
    assert fingerprint(day, hist) != before


# ----------------------------------------------------------------------
# built payload
# ----------------------------------------------------------------------
def _shards(kind):
    paths = sorted(glob.glob(os.path.join(OUT, kind, "*.json")))
    if not paths:
        pytest.skip(f"{OUT}/{kind} not built - run `make export`")
    return paths


def test_tournament_payloads_are_well_formed():
    for path in _shards("tournament"):
        doc = json.loads(open(path).read())
        assert doc["slug"] == os.path.basename(path)[:-5]
        assert doc["status"] in {"upcoming", "live", "complete"}
        assert doc["matches"], f"{doc['slug']} has an empty bracket"
        for m in doc["matches"]:
            assert 0.0 <= m["p"] <= 1.0, f"{doc['slug']}: p out of range"
            assert m["pending"] or m["a_won"] is not None
            assert abs(sum(g["s"] for g in m["shap"])) < 50, "implausible SHAP magnitude"


def test_retirements_are_marked_and_not_scored():
    """
    A retirement leaves a partial score behind ("18-21, 6-2"). Without a flag
    the frontend renders that as a completed result, and the accuracy figure
    credits the model for a match decided by injury. The rest of the pipeline
    already excludes these rows from Elo, form, h2h and training.
    """
    for path in _shards("tournament"):
        doc = json.loads(open(path).read())
        for m in doc["matches"]:
            assert isinstance(m["wo"], bool), f"{doc['slug']}: `wo` missing"
        judged = [m for m in doc["matches"] if not m["pending"] and not m["wo"]]
        assert doc["accuracy"]["n"] == len(judged), (
            f"{doc['slug']}: accuracy denominator counts uncontested matches")
        assert doc["accuracy"]["hit"] <= doc["accuracy"]["n"]


def test_exported_walkover_flags_match_the_scrape(raw):
    """
    Guards the join, not the rule: `wo` is read off the engineered frame while
    the score beside it comes from the raw scrape, so a shift in either would
    show up as a match labelled retired that never was, or the reverse.
    """
    flagged = raw[raw["is_walkover"] == 1]
    if flagged.empty:
        pytest.skip("no walkovers in the corpus")
    expected = {
        (t, frozenset((r["player_a"], r["player_b"])))
        for t, g in flagged.groupby("tournament") for _, r in g.iterrows()
    }
    found = set()
    for path in _shards("tournament"):
        doc = json.loads(open(path).read())
        for m in doc["matches"]:
            if m["wo"]:
                found.add((doc["tournament"], frozenset((m["a"], m["b"]))))
    # Tournaments before FIRST_YEAR are never exported, so only check the
    # direction that can be checked: nothing is marked that the scrape did not.
    assert not (found - expected), (
        f"matches marked as walkovers that the raw data does not flag: "
        f"{sorted(str(x) for x in (found - expected))[:5]}")


def test_leaderboards_are_distributions_over_real_players():
    placeholder_seen = []
    for path in _shards("tournament"):
        doc = json.loads(open(path).read())
        entrants = {p for m in doc["matches"] for p in (m["a"], m["b"])}
        for key in ("leaderboard", "leaderboard_live"):
            lb = doc.get(key)
            if not lb:
                continue
            total = sum(e["p"] for e in lb)
            assert total == pytest.approx(1.0, abs=0.02), f"{doc['slug']}/{key} sums to {total}"
            for entry in lb:
                assert entry["name"] in entrants, (
                    f"{doc['slug']}/{key}: {entry['name']!r} is not in the draw")
                if is_placeholder(entry["name"]):
                    placeholder_seen.append(f"{doc['slug']}/{key}: {entry['name']}")
    assert not placeholder_seen, (
        "unfilled draw slots reached a championship leaderboard: " + ", ".join(placeholder_seen)
    )


def test_advancement_odds_are_structurally_sound():
    """
    Two checks the numbers cannot pass by accident. A round has a fixed number
    of slots, so "reached it" summed over every player must equal that count,
    16, 8, 4, 2 for a 32-draw. And reaching a later round implies reaching every
    earlier one, so a player's odds can only fall. An off-by-one in which slot
    array gets counted breaks the first; counting winners instead of entrants
    breaks both.
    """
    for path in _shards("tournament"):
        doc = json.loads(open(path).read())
        rounds = doc["adv_rounds"]
        for key in ("leaderboard", "leaderboard_live"):
            lb = doc.get(key)
            if not lb:
                continue
            for entry in lb:
                assert len(entry["adv"]) == len(rounds), (
                    f"{doc['slug']}/{key}: {entry['name']} has "
                    f"{len(entry['adv'])} advancement odds for {len(rounds)} rounds")
                assert all(a >= b - 1e-9 for a, b in zip(entry["adv"], entry["adv"][1:])), (
                    f"{doc['slug']}/{key}: {entry['name']}'s odds rise in a later round")
                assert entry["adv"][-1] >= entry["p"] - 1e-9, (
                    f"{doc['slug']}/{key}: {entry['name']} wins more often than "
                    f"they reach the final")
            # Every slot in a round is filled in every simulation, so summing
            # "reached it" over the board must come out at the round's slot
            # count - a whole number, halving each round.
            #
            # The expected count is taken from the board's own first column
            # rather than from the document's match list: the simulation's
            # topology comes from build_time_zero_state, and on an irregular
            # draw the two disagree. Akita Masters 2019 simulates a 12-player
            # bracket while its page lists 38 names. The chain also stops at
            # the first odd round, where run_monte_carlo hands out a bye and
            # the halving legitimately breaks.
            if key != "leaderboard" or any(
                    is_placeholder(p) for m in doc["matches"] for p in (m["a"], m["b"])):
                continue
            sums = [sum(e["adv"][i] for e in lb) for i in range(len(rounds))]
            assert sums and sums[0] == pytest.approx(round(sums[0]), abs=0.02), (
                f"{doc['slug']}: {rounds[0]} reached by {sums[0]:.2f} players, "
                f"which is not a whole number of slots")
            for i, rnd in enumerate(rounds):
                expect = sums[0] / 2 ** i
                if expect < 2 or abs(expect - round(expect)) > 1e-9:
                    break             # a bye splits the chain; stop here
                assert sums[i] == pytest.approx(expect, abs=0.02), (
                    f"{doc['slug']}: {rnd} reached by {sums[i]:.2f} players, "
                    f"but the round has {expect:g} slots")


def test_every_player_shard_has_a_matchup_shard():
    players = {os.path.basename(p) for p in _shards("player")}
    matchups = {os.path.basename(p) for p in _shards("matchup")}
    assert players == matchups, (
        "player and matchup shards disagree - a stale shard from an old slug, "
        f"or a missing one: {sorted(players ^ matchups)[:5]}"
    )


def test_index_status_agrees_with_the_shard():
    """
    The index and the shard used to derive status independently, and drifted:
    eleven finished tournaments were still labelled "live" in the index after
    the shards had been corrected. The index is what the sidebar renders, so
    that is the one the user actually sees.
    """
    index_path = os.path.join(OUT, "tournaments.json")
    if not os.path.exists(index_path):
        pytest.skip("index not built")
    index = {e["slug"]: e["status"] for e in json.loads(open(index_path).read())}

    mismatches = []
    for path in _shards("tournament"):
        doc = json.loads(open(path).read())
        if doc["slug"] in index and index[doc["slug"]] != doc["status"]:
            mismatches.append(f"{doc['slug']}: index={index[doc['slug']]} shard={doc['status']}")
    assert not mismatches, "index and shard disagree on status: " + ", ".join(mismatches)


def test_only_current_tournaments_are_live():
    """A draw weeks past its start date with an unplayed match is an incomplete
    page, not a live event - and "live" drives the conditioned leaderboard."""
    from src.serving.export_static import STALE_AFTER_DAYS

    index_path = os.path.join(OUT, "tournaments.json")
    if not os.path.exists(index_path):
        pytest.skip("index not built")
    today = pd.Timestamp.today().normalize()
    stale_live = [
        e["slug"] for e in json.loads(open(index_path).read())
        if e["status"] == "live" and (today - pd.Timestamp(e["date"])).days > STALE_AFTER_DAYS
    ]
    assert not stale_live, f"finished tournaments labelled live: {stale_live}"


def test_index_and_shards_are_in_one_to_one_correspondence():
    """
    The index is the only entry point, so a shard missing from it is dead
    weight the site can never open - and an index entry with no shard is worse:
    a link that 404s.

    Both directions, now. This test used to excuse the second one ("a draw
    Wikipedia never filled in is indexed without a shard on purpose"), and that
    exemption hid eight dead links on the live site: every season-ending Finals
    is a round robin, the exporter could not build a bracket for one and wrote
    nothing, and the index went on listing all eight. The publish gate's
    counts could not see it either - index and shard directory were each well
    over their floor.
    """
    index_path = os.path.join(OUT, "tournaments.json")
    if not os.path.exists(index_path):
        pytest.skip("index not built")
    index = json.loads(open(index_path).read())

    slugs = [e["slug"] for e in index]
    assert len(slugs) == len(set(slugs)), "duplicate slugs in the index"
    for entry in index:
        assert entry["slug"] == slugify(entry["name"])

    on_disk = {os.path.basename(p)[:-5] for p in _shards("tournament")}
    orphans = on_disk - set(slugs)
    assert not orphans, f"shards not reachable from the index: {sorted(orphans)[:5]}"

    dangling = set(slugs) - on_disk
    assert not dangling, (
        f"index entries with no shard - these 404: {sorted(dangling)[:5]}")


def test_latest_player_state_is_actually_the_latest_row(df):
    """
    Every row of a tournament shares one `start_date`, so ordering the frame by
    date alone cannot separate a first round from a final - it just keeps the
    frame's layout, which is [originals][mirrors]. "Last row seen" then landed
    on a player's latest match played from slot B, a round or more behind their
    real latest match. 102 of 705 players carried stale form that way, and it
    feeds both the player card and every matchup probability they appear in.
    """
    from src.pipeline.feature_engineering import order_by_round
    from src.serving.export_static import latest_player_state

    got = latest_player_state(df)

    ranked = order_by_round(df.copy())
    truth = {}
    for _, r in ranked.iterrows():
        for side in ("a", "b"):
            truth[r[f"player_{side}"]] = float(r[f"player_{side}_elo"])

    stale = {p: (got[p]["elo"], truth[p]) for p in got
             if p in truth and abs(got[p]["elo"] - truth[p]) > 0.05}
    # One 2014 page lists a player in two different first-round matches, so
    # neither row is "later" and no ordering rule can pick between them.
    assert len(stale) <= 1, f"stale player state for {len(stale)} players: {stale}"


def test_latest_player_state_follows_match_order_within_a_group_stage():
    """
    A round-robin group stage puts several of a player's matches in one round,
    so round order cannot separate them and the frame's [originals][mirrors]
    layout used to decide: the player got the form from their latest match
    played from slot B. At the 2026 World Tour Finals that was Victor Lai's
    second group match instead of his third.
    """
    from src.serving.export_static import latest_player_state

    # X plays Y, then Z, then W, all in the group stage. X is in slot A only
    # for the last one, so the mirror block holds X's two earlier matches.
    orig = pd.DataFrame({
        "start_date": pd.to_datetime(["2026-12-09"] * 3),
        "tournament": ["Finals"] * 3,
        "round": ["group stage"] * 3,
        "player_a": ["Y", "Z", "X"],
        "player_b": ["X", "X", "W"],
        "player_a_elo": [1500.0, 1500.0, 1530.0],
        "player_b_elo": [1500.0, 1515.0, 1500.0],
    })
    mirror = orig.rename(columns={
        "player_a": "player_b", "player_b": "player_a",
        "player_a_elo": "player_b_elo", "player_b_elo": "player_a_elo"})
    frame = pd.concat([orig, mirror[orig.columns]], ignore_index=True)

    assert latest_player_state(frame)["X"]["elo"] == 1530.0


def test_event_kind_separates_the_two_tier_1500_formats():
    """
    Tier alone cannot label an event. The World Championships and the
    season-ending Finals are both tier 1500 - the model is right not to
    separate them, they are the two biggest events of a year - so the site
    labelled every World Championships "Finals".
    """
    from src.serving.export_static import event_kind

    assert event_kind("World Championships 2026") == "worlds"
    assert event_kind("BWF World Tour Finals 2025") == "finals"
    assert event_kind("HSBC BWF World Tour Finals 2023") == "finals"
    assert event_kind("Super Series Masters Finals 2012") == "finals"
    assert event_kind("Malaysia Open 2026") == "tour"


def test_index_carries_a_kind_for_every_entry():
    """The frontend labels off `kind`, falling back to tier; a missing one
    would silently reinstate the "Finals" label on a World Championships."""
    index_path = os.path.join(OUT, "tournaments.json")
    if not os.path.exists(index_path):
        pytest.skip("index not built")
    from src.serving.export_static import event_kind

    for entry in json.loads(open(index_path).read()):
        assert entry.get("kind") == event_kind(entry["name"]), entry["slug"]


def test_round_robin_shards_declare_their_format():
    """
    A group-stage draw is not a bracket and the frontend has to know before it
    draws anything. `format` and `groups` are what tell it.
    """
    shards = _shards("tournament")
    if not shards:
        pytest.skip("shards not built")
    seen_rr = False
    for path in shards:
        doc = json.loads(open(path).read())
        assert doc.get("format") in ("bracket", "groups"), doc["slug"]
        has_group_round = any(m["round"] == "group stage" for m in doc["matches"])
        assert (doc["format"] == "groups") == has_group_round, doc["slug"]
        if doc["format"] != "groups":
            continue
        seen_rr = True
        groups = doc["groups"]
        assert groups and len({len(g["players"]) for g in groups}) == 1, doc["slug"]
        named = [p["name"] for g in groups for p in g["players"]]
        assert len(named) == len(set(named)), f"{doc['slug']}: player in two groups"
        # Every group match is between two members of one group.
        where = {p["name"]: g["name"] for g in groups for p in g["players"]}
        for m in doc["matches"]:
            if m["round"] == "group stage":
                assert where[m["a"]] == where[m["b"]], doc["slug"]
    if not seen_rr:
        pytest.skip("no round-robin shard in this build")


def test_fingerprint_changes_when_the_config_row_changes(df):
    """
    The shard copies name, tier and host straight out of the config row, so a
    correction there has to invalidate it. It did not: cleaning "Thailand[b]"
    to "Thailand" left the 2022 Finals shard on the old value indefinitely,
    because not one match row had changed and the fingerprint only saw those.
    """
    day = df[df["tournament"] == df["tournament"].iloc[0]].head(8)
    hist = df.head(50)
    base = {"tournament_name": "X Open 2026", "tier": 500, "host_country": "Thailand"}

    unchanged = fingerprint(day, hist, base)
    assert fingerprint(day, hist, base) == unchanged
    for field, value in (("host_country", "Thailand[b]"), ("tier", 750),
                         ("tournament_name", "Y Open 2026")):
        assert fingerprint(day, hist, {**base, field: value}) != unchanged, field


def test_host_countries_carry_no_footnote_markers():
    """Wikipedia's "[6]"/"[b]" ride along in cell text, and the host is printed
    verbatim on the site - two World Tour Finals shipped "China[6]" and
    "Thailand[b]" as their host country."""
    index_path = os.path.join(OUT, "tournaments.json")
    if not os.path.exists(index_path):
        pytest.skip("index not built")
    import re as _re

    bad = [e["slug"] for e in json.loads(open(index_path).read())
           if _re.search(r"\[[0-9a-z]{1,3}\]", str(e["host"]), _re.IGNORECASE)]
    assert not bad, f"footnote markers in host country: {bad[:5]}"


def _doc(matches, board):
    return {"accuracy": {"hit": 1, "n": 2}, "matches": matches, "leaderboard": board}


def _m(rnd, a, b, p, a_won=None, pending=False):
    return {"round": rnd, "a": a, "b": b, "p": p, "pending": pending,
            "a_won": a_won, "wo": False, "score": ""}


def test_summary_names_favourite_winner_and_next_round():
    from src.serving.export_static import summarize_shard
    board = [{"name": "A", "p": .4, "adv": []}, {"name": "B", "p": .3, "adv": []}]
    done = summarize_shard(_doc([_m("semi-finals", "A", "C", .7, False),
                                 _m("final", "C", "B", .4, False)], board))
    assert done["fav"] == "A" and done["winner"] == "B"
    assert done["winner_rank"] == 2 and done["winner_p"] == .3
    assert "next" not in done
    live = summarize_shard(_doc([_m("quarter-finals", "A", "C", .7, True),
                                 _m("semi-finals", "A", "B", .5, pending=True),
                                 _m("final", "TBD", "TBD", .5, pending=True)], board))
    assert "winner" not in live and live["next"] == "semi-finals"


def test_index_summaries_agree_with_the_shards():
    """The home page and the tournament list read favourite and winner off the
    index; they must say what the tournament page says."""
    from src.serving.export_static import summarize_shard
    index_path = os.path.join(OUT, "tournaments.json")
    if not os.path.exists(index_path):
        pytest.skip("index not built")
    index = {e["slug"]: e for e in json.loads(open(index_path).read())}
    for path in _shards("tournament"):
        doc = json.loads(open(path).read())
        if doc["slug"] in index:
            assert index[doc["slug"]].get("summary") == summarize_shard(doc), doc["slug"]


def test_record_counts_match_the_shards():
    path = os.path.join(OUT, "record.json")
    if not os.path.exists(path):
        pytest.skip("record not built")
    rec = json.loads(open(path).read())
    index = json.loads(open(os.path.join(OUT, "tournaments.json")).read())
    for season in rec:
        assert season["n"] == sum(b["n"] for b in season["bins"])
        assert season["hit"] == sum(b["fav_won"] for b in season["bins"])
        acc = [e["summary"] for e in index
               if e["date"].startswith(season["season"]) and "summary" in e]
        # Same rule as each shard's accuracy (p > .5, walkovers out); the
        # record also drops the rare placeholder pairing, so it can only be
        # smaller.
        assert season["n"] <= sum(s["n"] for s in acc), season["season"]
        assert season["hit"] <= sum(s["hit"] for s in acc), season["season"]
        assert all(u["p"] < .5 for u in season["upsets"])


def test_player_form_entry_reads_chance_and_score_from_the_shard(tmp_path):
    """A recent match on a player's page carries where it was played, the score
    and that player's own pre-match chance, taken from the tournament shard so
    the two pages never disagree. Seen from slot B, the chance is flipped."""
    from src.serving.export_static import form_entry, slugify
    os.makedirs(tmp_path / "tournament")
    doc = {"matches": [
        {"round": "final", "a": "A", "b": "B", "p": 0.7, "pending": False, "a_won": False,
         "score": "21-9, 21-9", "wo": False},
    ]}
    with open(tmp_path / "tournament" / f"{slugify('Test Open 2026')}.json", "w") as f:
        json.dump(doc, f)
    row = {"player_a": "B", "player_b": "A", "player_a_won": 1,
           "tournament": "Test Open 2026", "round": "final"}
    e = form_entry("B", row, str(tmp_path), {})
    assert e["won"] and e["opp"] == "A" and e["mi"] == 0
    assert e["score"] == "21-9, 21-9" and abs(e["p"] - 0.3) < 1e-9
    # No shard on disk: the entry still says where, just without chance or score.
    e = form_entry("B", {**row, "tournament": "Other Open"}, str(tmp_path), {})
    assert e["t"] == "Other Open" and "p" not in e and "slug" not in e
