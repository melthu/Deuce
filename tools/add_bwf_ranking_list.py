"""
Add one dated BWF men's singles ranking list to data/external/bwf_ranking_lists.csv.

The site model reads a player's BWF ranking points from the newest list
published before a tournament starts. Lists are not fetched automatically:
pull one when you want the model to see new rankings (once a month is plenty).

1. Open https://bwfbadminton.com/rankings/ in a browser and run this in the
   page's console. It prints the latest men's singles list (top 250):

       const w = await fetch('https://extranet-lv.bwfbadminton.com/api/vue-rankingweek?rankId=2').then(r => r.json());
       const t = await fetch(`https://extranet-lv.bwfbadminton.com/api/vue-rankingtable?rankId=2&catId=6&publicationId=${w[0].id}&doubles=false&searchKey=&pageKey=250&page=1&drawCount=1`).then(r => r.json());
       copy(w[0].date.slice(0, 10) + '\\n' + t.results.data.map(d => [d.rank, d.player1_model.name_display_bold.replace(/<[^>]+>/g, ''), d.p1_country_model?.name, Math.round(+d.points)].join('|')).join('\\n'));

2. Paste the clipboard into a file and run

       python3 tools/add_bwf_ranking_list.py that_file.txt

The first line is the list's publication date, then one `rank|name|nation|points`
line per player. BWF writes names its own way ("CHOU Tien Chen"); each is
matched to the spelling the match data uses ("Chou Tien-chen") by the same
words in any order, ignoring case, accents and hyphens. Unmatched names are
kept as BWF writes them and reported, so a missing alias can be added below.
"""
from __future__ import annotations

import itertools
import os
import re
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.pipeline.player_names import fold_ascii  # noqa: E402

LISTS_PATH = os.path.join(ROOT, "data", "external", "bwf_ranking_lists.csv")
RAW_PATH = os.path.join(ROOT, "data", "raw", "raw_matches.csv")

# BWF spelling -> match-data spelling, where the words differ.
ALIASES = {
    "Jia Heng TEH": "Jason Teh",
    "Joshua NGUYEN": "Josh Nguyen",
    "Moh. Zaki UBAIDILLAH": "Zaki Ubaidillah",
    "S.Sankar Muthusamy SUBRAMANIAN": "Sankar Subramanian",
}


def _key(name: str) -> str:
    return re.sub(r"[^a-z]", "", fold_ascii(name).lower().replace("æ", "ae").replace("ø", "o"))


def match_names(bwf_names, corpus: pd.DataFrame) -> dict:
    """BWF name -> match-data name (or None). `corpus` has columns player, last_seen."""
    by_key: dict = {}
    for r in corpus.sort_values("last_seen").itertuples():
        by_key[_key(r.player)] = r.player          # latest spelling wins
    words = {}
    for r in corpus.sort_values("last_seen").itertuples():
        words[frozenset(_key(w) for w in r.player.replace("-", "").split())] = r.player
    out = {}
    for name in bwf_names:
        if name in ALIASES:
            out[name] = ALIASES[name]
            continue
        toks = [_key(t) for t in name.split() if _key(t)]
        hit = words.get(frozenset(toks))
        if hit is None and len(toks) <= 5:
            hit = next((by_key[k] for k in ("".join(p) for p in itertools.permutations(toks))
                        if k in by_key), None)
        if hit is None:
            # The match data often drops a middle name ("Enrico Asuncion" for
            # "Enrico Keoni ASUNCION"): accept a unique spelling whose words are
            # all in the BWF name, at least two of them, surname included.
            sur = [_key(t) for t in name.split() if t.isupper() and len(t) > 1]
            cand = {v for k, v in words.items()
                    if len(k) >= 2 and k <= set(toks) and (not sur or set(sur) <= k)}
            hit = cand.pop() if len(cand) == 1 else None
        out[name] = hit
    return out


def corpus_players() -> pd.DataFrame:
    raw = pd.read_csv(RAW_PATH, usecols=["player_a", "player_b", "start_date"])
    both = pd.concat([raw[["player_a", "start_date"]].set_axis(["player", "d"], axis=1),
                      raw[["player_b", "start_date"]].set_axis(["player", "d"], axis=1)])
    return both.groupby("player").d.max().rename("last_seen").reset_index()


def main(path: str) -> None:
    lines = [l.strip() for l in open(path, encoding="utf-8") if l.strip()]
    date = pd.Timestamp(lines[0]).strftime("%Y-%m-%d")
    rows = [l.split("|") for l in lines[1:]]
    names = match_names([r[1] for r in rows], corpus_players())
    new = pd.DataFrame({
        "list_date": date,
        "rank": [int(r[0]) for r in rows],
        "player": [names[r[1]] or re.sub(r"\s+", " ", r[1]).strip() for r in rows],
        "bwf_name": [re.sub(r"\s+", " ", r[1]).strip() for r in rows],
        "points": [int(r[3]) for r in rows],
    })
    old = pd.read_csv(LISTS_PATH) if os.path.exists(LISTS_PATH) else new.iloc[:0]
    old = old[old.list_date != date]
    pd.concat([old, new]).sort_values(["list_date", "rank"]).to_csv(LISTS_PATH, index=False)
    miss = [r[1] for r in rows if names[r[1]] is None]
    print(f"{date}: {len(rows)} players, {len(rows) - len(miss)} matched to the match data")
    if miss:
        print("not in the match data (kept as BWF writes them):", ", ".join(miss[:40]))


if __name__ == "__main__":
    main(sys.argv[1])
