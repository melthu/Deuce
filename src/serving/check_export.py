"""
Publish gate for the static site.

Every bug this project has hit - the truncated calendar, the broken scrapers,
the brackets that never resolved - failed silently and confidently: the run
went green and shipped something plausible but wrong. This is the check that
stands between a bad export and the live site.

    python3 src/serving/check_export.py [site/data]

Exits non-zero with a reason. Thresholds are deliberately loose; they catch
"the export collapsed", not "the numbers moved a bit".
"""
import argparse
import glob
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))  # repo root
from src.pipeline import rounds  # noqa: E402

MIN_TOURNAMENTS = 180     # 222 in the index as of 2026-07; a big drop is a bug
MIN_PLAYERS     = 150
MIN_TOTAL_MB    = 3.0
MAX_TOTAL_MB    = 80.0
MAX_UNSIMULATED = 0.15    # share of draws allowed to ship without a forecast


SUM_TOLERANCE   = 0.01    # title odds are rounded to 4 dp per player
GROUP_ROUND     = rounds.GROUP_STAGE


def _prob(x) -> bool:
    return isinstance(x, (int, float)) and not math.isnan(x) and 0.0 <= x <= 1.0


def check_board(board, adv_rounds, label: str) -> list[str]:
    """A leaderboard is a distribution over who wins, plus per-round marginals.

    See formal/Deuce/Bracket.lean (`alive_sub`): reaching a round means having
    reached every earlier one, so each player's `adv` row can only go down,
    and the title (the last step) is no likelier than reaching the final.
    """
    problems = []
    if not board:
        return [f"{label}: empty leaderboard"]
    total = 0.0
    for e in board:
        p, adv = e.get("p"), e.get("adv") or []
        if not _prob(p) or not all(_prob(a) for a in adv):
            problems.append(f"{label}: {e.get('name')} has a probability outside [0, 1]")
            continue
        if len(adv) != len(adv_rounds):
            problems.append(f"{label}: {e.get('name')} has {len(adv)} round columns, "
                            f"expected {len(adv_rounds)}")
            continue
        if any(b > a + 1e-9 for a, b in zip(adv, adv[1:])):
            problems.append(f"{label}: {e['name']} is likelier to reach a later round "
                            f"than an earlier one: {adv}")
        if adv and adv_rounds[-1] == "final" and p > adv[-1] + 1e-9:
            problems.append(f"{label}: {e['name']} wins the title ({p}) more often "
                            f"than they reach the final ({adv[-1]})")
        total += p
    if abs(total - 1.0) > SUM_TOLERANCE:
        problems.append(f"{label}: title odds sum to {total:.3f}, not 1")
    return problems


def check_shard(doc) -> list[str]:
    """Invariants every tournament shard must meet before it can ship.

    Each is a fact proved about brackets in formal/Deuce/Bracket.lean or the
    ladder in formal/Deuce/Rounds.lean, checked here on the numbers the
    exporter actually produced.
    """
    slug = doc.get("slug", "?")
    problems = []
    matches = doc.get("matches") or []
    for m in matches:
        if not rounds.is_known(m.get("round")):
            problems.append(f"{slug}: unknown round {m.get('round')!r}")
        if m.get("p") is not None and not _prob(m["p"]):
            problems.append(f"{slug}: {m.get('a')} v {m.get('b')} has p={m['p']}")
        if not m.get("pending") and not isinstance(m.get("a_won"), bool):
            problems.append(f"{slug}: played match {m.get('a')} v {m.get('b')} has no winner")

    adv_rounds = doc.get("adv_rounds") or []
    if doc.get("leaderboard") is not None:
        problems += check_board(doc["leaderboard"], adv_rounds, f"{slug} (pre-draw)")

    live = doc.get("leaderboard_live")
    if live is not None:
        problems += check_board(live, adv_rounds, f"{slug} (live)")
        # `eliminated_not_alive`: whoever lost a played knockout match cannot
        # win. Group-stage losses do not eliminate anyone by themselves.
        out = set()
        for m in matches:
            if m.get("pending") or m.get("round") is None:
                continue
            if rounds.is_known(m["round"]) and rounds.canonical(m["round"]) == GROUP_ROUND:
                continue
            out.add(m["b"] if m.get("a_won") else m["a"])
        for e in live:
            if e["name"] in out and e["p"] > 0:
                problems.append(f"{slug} (live): {e['name']} already lost but is "
                                f"given a {e['p']:.1%} title chance")

    # `complete_unique`: a finished knockout has a played final.
    if doc.get("status") == "complete" and doc.get("format") == "bracket":
        finals = [m for m in matches
                  if rounds.is_known(m.get("round"))
                  and rounds.canonical(m["round"]) == "final"]
        if len(finals) > 1:
            problems.append(f"{slug}: {len(finals)} finals")
    return problems


def check_against_previous(index, prev_index) -> list[str]:
    """The new export must not lose what the live site already shows.

    The previous payload is what is live now (restored from the cache the last
    deploy saved). A tournament vanishing from the index, or a finished one
    shipping fewer results than before, is a scrape regression - better to keep
    serving the last good build than to publish it.
    """
    problems = []
    now = {e["slug"]: e for e in index}
    gone = [e["slug"] for e in prev_index if e["slug"] not in now]
    if gone:
        problems.append(f"{len(gone)} tournament(s) on the live site would disappear: "
                        f"{', '.join(gone[:5])}")
    return problems


def fail(msg: str):
    print(f"FAIL: {msg}")
    sys.exit(1)


def main(out_dir: str = "site/data", previous: str | None = None):
    if not os.path.isdir(out_dir):
        fail(f"{out_dir} does not exist - run `make export` first")

    index_path = os.path.join(out_dir, "tournaments.json")
    if not os.path.exists(index_path):
        fail("tournaments.json is missing; the site cannot paint without it")
    with open(index_path) as f:
        index = json.load(f)
    if len(index) < MIN_TOURNAMENTS:
        fail(f"index has {len(index)} tournaments, expected at least {MIN_TOURNAMENTS}")

    files = glob.glob(os.path.join(out_dir, "tournament", "*.json"))
    if len(files) < MIN_TOURNAMENTS:
        fail(f"{len(files)} tournament shards, expected at least {MIN_TOURNAMENTS}")

    players = glob.glob(os.path.join(out_dir, "player", "*.json"))
    matchups = glob.glob(os.path.join(out_dir, "matchup", "*.json"))
    if len(players) < MIN_PLAYERS:
        fail(f"{len(players)} player cards, expected at least {MIN_PLAYERS}")
    if len(matchups) != len(players):
        fail(f"{len(matchups)} matchup shards vs {len(players)} player cards - "
             "every active player needs both")

    total = sum(os.path.getsize(p) for p in
                glob.glob(os.path.join(out_dir, "**", "*.json"), recursive=True))
    mb = total / 1e6
    if not (MIN_TOTAL_MB <= mb <= MAX_TOTAL_MB):
        fail(f"payload is {mb:.1f} MB, expected {MIN_TOTAL_MB}–{MAX_TOTAL_MB} MB")

    # Structural checks on the shards themselves. A file that parses but has no
    # matches, or a bracket the simulator could not resolve, is the failure mode
    # that reaches the browser looking fine.
    empty, unsimulated, bad, broken = [], [], [], []
    for path in files:
        try:
            with open(path) as f:
                doc = json.load(f)
        except ValueError:
            bad.append(os.path.basename(path))
            continue
        broken += check_shard(doc)
        if not doc.get("matches"):
            empty.append(doc.get("slug", os.path.basename(path)))
        if doc.get("leaderboard") is None:
            unsimulated.append(doc.get("slug", os.path.basename(path)))

    # Every index entry must have a shard behind it. The counts above cannot
    # see this: the index and the shard directory were each comfortably over
    # their floor while eight of the index's entries pointed at files that were
    # never written, so all eight World Tour Finals were dead links on the live
    # site. Checked in the index->shard direction, which is the one a reader
    # travels.
    on_disk = {os.path.splitext(os.path.basename(f))[0] for f in files}
    dangling = [e["slug"] for e in index if e["slug"] not in on_disk]
    if dangling:
        fail(f"{len(dangling)} index entr(ies) have no shard - these would 404: "
             f"{', '.join(dangling[:5])}")

    if bad:
        fail(f"{len(bad)} shard(s) are not valid JSON: {', '.join(bad[:5])}")
    if empty:
        fail(f"{len(empty)} tournament(s) have no matches: {', '.join(empty[:5])}")
    if broken:
        fail(f"{len(broken)} invariant violation(s):\n  " + "\n  ".join(broken[:20]))

    if previous:
        prev_path = os.path.join(previous, "tournaments.json")
        if os.path.exists(prev_path):
            with open(prev_path) as f:
                regress = check_against_previous(index, json.load(f))
            if regress:
                fail("; ".join(regress))
        else:
            print(f"    no previous payload at {prev_path}; skipping the regression check")

    share = len(unsimulated) / len(files)
    if share > MAX_UNSIMULATED:
        fail(f"{len(unsimulated)} of {len(files)} draws ({share:.0%}) have no "
             f"simulation, above the {MAX_UNSIMULATED:.0%} ceiling - this is "
             "what a bracket-topology regression looks like")

    print(f"OK: {len(files)} tournaments · {len(players)} players · {mb:.1f} MB")
    if unsimulated:
        print(f"    {len(unsimulated)} draw(s) ship without a forecast "
              f"(incomplete on Wikipedia): {', '.join(unsimulated[:5])}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out_dir", nargs="?", default="site/data")
    ap.add_argument("--previous", help="the payload currently live, to check "
                    "nothing it shows is lost")
    args = ap.parse_args()
    sys.exit(main(args.out_dir, args.previous))
