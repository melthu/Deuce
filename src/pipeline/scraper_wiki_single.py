import os
import re
import sys
import time

import pandas as pd

import requests
from bs4 import BeautifulSoup

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))  # repo root

from src.pipeline import rounds

# Detects walkover / retirement markers in bracket cells (e.g. "w/o", "Walkover", "retired")
WALKOVER_RE = re.compile(r"w[/.]?o\.?|walkover|retd\.?|retired", re.IGNORECASE)

# Matches a per-game score cell: "21", "15", "7r" (retirement mid-game)
_SCORE_CELL_RE = re.compile(r"^\d{1,2}\s*r?$", re.IGNORECASE)

# Matches a bare seed cell: "1" .. "32"
_SEED_CELL_RE = re.compile(r"^\d{1,2}$")

# A group-stage table writes each game as one shared cell ("21-14"), not as the
# per-player score cells a bracket uses. Matched against the text with all
# whitespace removed, so "13- 21" and "15 r -11" both land here.
_SET_CELL_RE = re.compile(r"^(\d{1,2})r?[-\u2013\u2014](\d{1,2})r?$", re.IGNORECASE)

# BWF annuls every result of a player who withdraws mid-event, and Wikipedia
# marks those "(voided)". They keep a bolded winner, so without this they would
# move Elo for a match that officially never counted - three of the 2024 World
# Tour Finals group matches are voided this way.
_VOIDED_RE = re.compile(r"void", re.IGNORECASE)


# Every spelling of a real round, canonical or not. The scraper stores a
# column's header text lowercased but NOT canonicalised, so a filter written in
# canonical names alone would drop the classic-era "Quarterfinals"/"Semifinals"
# rows (it once deleted every quarter- and semi-final of the 2010-2019 World
# Championships). rounds.py defines the set once for every consumer.
BRACKET_ROUNDS = rounds.SPELLINGS


_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
_RETRY_STATUSES = {429, 500, 502, 503, 504}


def _get(url: str, retries: int = 3, timeout: int = 30) -> requests.Response:
    """GET with backoff. A single Wikipedia timeout used to cost a tournament
    its refresh (the 2026-09-29 calendar run read-timed-out at 15 s)."""
    for attempt in range(retries + 1):
        try:
            resp = requests.get(url, headers=_HEADERS, timeout=timeout)
            if resp.status_code not in _RETRY_STATUSES or attempt == retries:
                return resp
        except (requests.ConnectionError, requests.Timeout):
            if attempt == retries:
                raise
        time.sleep(3 * 2 ** attempt)


def scrape_wiki_single(url: str, tournament_name: str, tier: int) -> pd.DataFrame:
    """
    Scrapes Men's Singles match results from a BWF tournament Wikipedia page.

    Uses the 'Section & Bold' strategy:
    1. Isolates the Men's Singles section by navigating mw-heading2 divs.
    2. Maps each bracket table's columns to round names via <th> header cells.
    3. Tracks true column indices (accounting for rowspan/colspan) to assign rounds.
    4. Extracts player nationality from the <a title> inside each flagicon span.
    5. Determines the winner by checking if the flagicon's parent is a <b> tag.
    """
    resp = _get(url)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    # --- Step 1: Find the mw-heading2 div wrapping the Men's Singles h2 ---
    #
    # Prefer the h2. A page can carry a *subsection* called "Men's singles"
    # before the discipline's own section - the World Tour Finals pages break
    # their "Seeds" section down by discipline that way - and taking the first
    # heading of either level scopes the scrape to that seeds table instead of
    # the draw. The 2025 edition returned zero rows for exactly this reason.
    # h3 remains a fallback for pages whose draw sits under one.
    ms_heading_div = None
    for level in ("h2", "h3"):
        for div in soup.find_all("div", class_="mw-heading"):
            h = div.find(level)
            if h and re.search(r"men.?s singles", h.get_text(), re.IGNORECASE):
                ms_heading_div = div
                break
        if ms_heading_div is not None:
            break

    EMPTY_COLS = ["tournament", "tier", "round", "player_a", "player_a_nat",
                  "player_b", "player_b_nat", "player_a_won", "score",
                  "player_a_seed", "player_b_seed", "is_walkover", "is_pending"]

    # A World Tour page carries all five disciplines, so the men's singles
    # bracket has to be isolated by heading. The majors do not: the World
    # Championships and the Olympics give men's singles a page of its own, whose
    # every table is already the right draw and which therefore has no such
    # heading. Recognise that page by its title rather than falling back
    # whenever a heading is missing - on a five-discipline page that would
    # quietly scrape the women's draw into the men's corpus.
    page_title = soup.find("h1")
    ms_only = bool(page_title and re.search(r"men.?s singles",
                                            page_title.get_text(), re.IGNORECASE))

    if ms_heading_div is None and not ms_only:
        print("ERROR: Could not find a 'Men's Singles' section header on this page.")
        return pd.DataFrame(columns=EMPTY_COLS)

    stop_pattern = re.compile(r"(women|doubles|mixed)", re.IGNORECASE)
    ms_tables = []
    if ms_heading_div is None:
        # Whole page is the draw; there is no heading to walk out from.
        ms_tables = soup.find_all("table")
    for sib in (ms_heading_div.find_next_siblings() if ms_heading_div else []):
        if sib.name == "div" and "mw-heading2" in sib.get("class", []):
            if stop_pattern.search(sib.get_text()):
                break
        if sib.name == "table":
            ms_tables.append(sib)
        elif sib.name == "section":
            # Newer Wikipedia markup wraps each subsection ("Seeds", "Finals",
            # "Top half", …) in its own <section>, so the bracket tables are no
            # longer flat siblings of the heading. Only the discipline's own
            # subsections are siblings here, but check the heading anyway.
            sub_h = sib.find(["h2", "h3", "h4"])
            if sub_h and stop_pattern.search(sub_h.get_text()):
                break
            ms_tables.extend(sib.find_all("table"))

    if not ms_tables:
        print("ERROR: Found the Men's Singles header but no bracket tables beneath it.")
        return pd.DataFrame(columns=EMPTY_COLS)

    # --- Step 2: Build column→round map from the header row ---
    def build_round_ranges(table):
        """
        Parse the first row of a bracket table to produce a list of
        (start_col, end_col, round_name) for every non-empty header cell.
        """
        rows = table.find_all("tr")
        if not rows:
            return []
        col = 0
        ranges = []
        for cell in rows[0].find_all(["th", "td"]):
            cs = int(cell.get("colspan", 1))
            # Lowercased, whitespace collapsed, and "Semi finals" (Hong Kong
            # Open 2026) hyphenated - see rounds.normalise.
            text = rounds.normalise(cell.get_text())
            if text:
                ranges.append((col, col + cs - 1, text))
            col += cs
        return ranges

    # A standings/nations summary table is recognised by these column names.
    # "Pld"/"W"/"L" are a round-robin standings table; "NOCs"/"Nation" a medal
    # or participating-nations summary. Either parses as a plausible bracket of
    # nonsense - the 2025 World Tour Finals shipped "Chinese Taipei vs France"
    # as a match - so they have to be rejected by name.
    SUMMARY_HEADERS = {"Seeds", "Rank", "Rank.", "NOCs", "NOC", "W", "L",
                       "Pld", "Pts", "Nation", "Nations", "Pos", "Team",
                       "GF", "GA", "GD", "PF", "PA", "SF", "SA", "Players"}

    def classify_table(table):
        """Returns 'bracket', 'group_match', or 'skip'."""
        rows = table.find_all("tr")
        if not rows:
            return "skip"

        def header_set(row):
            return {cell.get_text().strip() for cell in row.find_all(["th", "td"])}

        headers = header_set(rows[0])
        # A summary table often opens with a single spanning title cell ("Top
        # Nation", "Group A") and carries its real column names on row two.
        # Reading only row one classified those as brackets, and every column
        # then inherited the title as its round name.
        # Only when that lone cell actually carries a title: a bracket table's
        # header row is often entirely blank, and unioning its first player row
        # in would classify on names rather than on column headings.
        if len(headers) == 1 and headers != {""} and len(rows) > 1:
            headers = headers | header_set(rows[1])

        # Group round-robin match lists. Modern pages name the player columns;
        # 2018-2020 pages leave those two headers blank and are recognised by
        # the per-game "Set n" columns beside a score. Without the second form
        # the group stage fell through to the bracket reader, which found no
        # round header and labelled every one of those matches "Unknown".
        if "Player 1" in headers and "Player 2" in headers:
            return "group_match"
        if "Score" in headers and "Date" in headers and any(
                re.fullmatch(r"Set\s*\d+", h) for h in headers):
            return "group_match"

        if headers & SUMMARY_HEADERS:
            return "skip"
        return "bracket"

    def col_to_round(col_idx, ranges):
        for start, end, name in ranges:
            if start <= col_idx <= end:
                return name
        return "Unknown"

    def parse_player_cell(cell):
        """(name, nationality, is_winner) for a cell naming a player, else None.

        Shared by the bracket reader and the group-stage reader so the two
        cannot disagree about who won a match or how a name is spelled.
        """
        flagicon = cell.find("span", class_="flagicon")
        if not flagicon:
            return None

        # Nationality from the flagicon's <a title>
        flag_link = flagicon.find("a")
        nationality = None
        if flag_link:
            raw_nat = flag_link.get("title") or (flag_link.find("img") or {}).get("alt", "")
            nationality = re.sub(r"national badminton team", "", raw_nat,
                                 flags=re.IGNORECASE).strip() or None

        # Player link = first <a> NOT inside the flagicon, NOT a team link
        player_link = None
        for a in cell.find_all("a"):
            if a.find_parent("span", class_="flagicon"):
                continue
            if "national badminton team" in (a.get("title") or "").lower():
                continue
            player_link = a
            break

        if player_link:
            name = player_link.get("title") or player_link.get_text().strip()
            name = re.sub(r"\s*\(.*?\)", "", name).strip()
        else:
            # No link: either a player without a Wikipedia article (plain text
            # after the flag) or an empty placeholder slot (TBD qualifier /
            # future-round cell). Keep both - dropping cells shifts the pairing
            # and corrupts the bracket.
            name = cell.get_text().strip()
            name = re.sub(r"\[\d+\]", "", name)             # footnote refs
            name = re.sub(r"\s*\(.*?\)", "", name)          # (Q)/(WC) markers
            name = re.sub(r"^\d{1,2}\s+", "", name).strip()  # inline seed
            # name == "" → placeholder slot, resolved to TBD at pairing

        # Winner detection - two Wikipedia formats:
        #   Modern (2018+): <b><span class="flagicon">…</span><a>Name</a></b>
        #                   → flagicon.parent is the <b> tag
        #   Classic (2010-2017): <span class="flagicon">…</span><b><a>Name</a></b>
        #                        → player_link.find_parent("b") is not None
        is_winner = (
            flagicon.parent.name == "b"
            or (player_link is not None and player_link.find_parent("b") is not None)
        )
        return name, nationality, is_winner

    def extract_group_rows(table):
        """Read a group-stage match list: one match per row.

        Laid out as Date | Player 1 | Score | Player 2 | Set 1 | Set 2 | Set 3,
        so unlike a bracket the per-game scores are shared cells after the
        second player rather than per-player cells after each. Reading it with
        the bracket rules left every group match in the corpus with no score at
        all - 192 rows carrying no margin of victory into Elo or point
        differential into the rolling stats.

        Yields (name_a, nat_a, wins_a, name_b, nat_b, wins_b,
                scores_a, scores_b, voided, retired).
        """
        for row in table.find_all("tr"):
            cells = row.find_all(["td", "th"])
            player_pos = [i for i, c in enumerate(cells)
                          if c.find("span", class_="flagicon")]
            if len(player_pos) != 2:
                continue
            ia, ib = player_pos
            pa = parse_player_cell(cells[ia])
            pb = parse_player_cell(cells[ib])
            if pa is None or pb is None:
                continue

            # The cell(s) between the two players hold the match score, and any
            # "(voided)" annotation.
            middle = " ".join(cells[k].get_text(" ", strip=True)
                              for k in range(ia + 1, ib))
            voided  = bool(_VOIDED_RE.search(middle))
            retired = bool(WALKOVER_RE.search(middle))

            scores_a, scores_b = [], []
            for c in cells[ib + 1:]:
                txt = re.sub(r"\s+", "", c.get_text(" ", strip=True))
                if not txt:
                    continue
                m = _SET_CELL_RE.match(txt)
                if not m:
                    break
                scores_a.append(int(m.group(1)))
                scores_b.append(int(m.group(2)))
                if txt.lower().count("r"):
                    retired = True

            yield (pa[0], pa[1], pa[2], pb[0], pb[1], pb[2],
                   scores_a, scores_b, voided, retired)

    # --- Step 3: Walk each table row-by-row, tracking true column positions ---
    def extract_player_cells(table):
        """
        Returns an ordered list of 8-tuples:
        (row_idx, col_idx, player_name, nationality, is_winner, game_scores,
         seed, has_retirement)

        Wikipedia bracket format (modern): each player occupies one row.
          Seed cell (bare int 1-32) immediately precedes the player cell.
          Per-game score cells (bare int, e.g. "21", "15", "7r") follow the player cell.
          'r' suffix on a score cell signals mid-match retirement.

        col_occupancy tracks true visual column indices for round-name mapping.
        """
        rows = table.find_all("tr")
        col_occupancy = {}
        result = []

        for ri, row in enumerate(rows):
            # Build (cell, true_col_idx, stripped_text) for every cell in this row
            row_cells = []
            col_idx = 0
            for cell in row.find_all(["td", "th"]):
                while col_idx in col_occupancy.get(ri, set()):
                    col_idx += 1
                cs = int(cell.get("colspan", 1))
                rs = int(cell.get("rowspan", 1))
                for r in range(ri, ri + rs):
                    for c in range(col_idx, col_idx + cs):
                        col_occupancy.setdefault(r, set()).add(c)
                row_cells.append((cell, col_idx, cell.get_text().strip()))
                col_idx += cs

            # For each cell that contains a flagicon, look at its row neighbours
            for pos, (cell, true_col, _) in enumerate(row_cells):
                parsed = parse_player_cell(cell)
                if parsed is None:
                    continue
                name, nationality, is_winner = parsed

                # Seed: cell immediately before player cell - bare integer 1-32
                seed = 0
                if pos > 0:
                    prev_text = row_cells[pos - 1][2]
                    if _SEED_CELL_RE.match(prev_text):
                        val = int(prev_text)
                        if 1 <= val <= 32:
                            seed = val

                # Game scores: up to 3 cells immediately after player cell
                game_scores = []
                has_retirement = False
                for j in range(pos + 1, min(pos + 4, len(row_cells))):
                    sc_text = row_cells[j][2]
                    if _SCORE_CELL_RE.match(sc_text):
                        digits = re.search(r"\d+", sc_text)
                        if digits:
                            game_scores.append(int(digits.group()))
                        if sc_text.lower().endswith("r"):
                            has_retirement = True
                    elif WALKOVER_RE.fullmatch(sc_text):
                        # "w/o" / "Walkover" in place of a score cell
                        has_retirement = True
                    else:
                        break  # stop at first non-score cell

                result.append((ri, true_col, name, nationality, is_winner,
                               game_scores, seed, has_retirement))

        return result

    # --- Step 4: Pair player cells into matches in TRUE bracket order ---
    # Within a bracket table, one round = one column; the two players of a
    # match occupy vertically adjacent cells of that column. Sorting by
    # (column, row) and pairing within each column therefore yields matches
    # in real bracket order - essential for simulating the right topology
    # (round N winners [::2] must meet in round N+1).
    all_pairs  = []  # (round_name, cell_a, cell_b) - bracket tables
    group_rows = []  # fully-formed match dicts - group-stage tables
    for table in ms_tables:
        table_type = classify_table(table)
        if table_type == "skip":
            continue
        if table_type == "group_match":
            # A group table is one match per row, with its games in shared
            # cells, so it is read whole rather than paired up from cells.
            for (na, nat_a, a_wins, nb, nat_b, b_wins,
                 sc_a, sc_b, voided, retired) in extract_group_rows(table):
                if not na or not nb or na == nb:
                    continue
                paired = sc_a and sc_b and len(sc_a) == len(sc_b)
                # Same fallback as the bracket path: games played but no bolding
                # means the result is on the page and only the markup is missing.
                if not a_wins and not b_wins and paired:
                    ga = sum(1 for x, y in zip(sc_a, sc_b) if x > y)
                    gb = sum(1 for x, y in zip(sc_a, sc_b) if y > x)
                    if ga != gb:
                        a_wins, b_wins = ga > gb, gb > ga
                is_pending = int(not a_wins and not b_wins)
                # Stored winner-first, the convention the whole corpus uses and
                # `_parse_score` relies on.
                if paired:
                    order = zip(sc_a, sc_b) if a_wins else zip(sc_b, sc_a)
                    score = ", ".join(f"{w}-{l}" for w, l in order)
                else:
                    score = ""
                group_rows.append({
                    "tournament": tournament_name,
                    "tier": tier,
                    "round": "group stage",
                    "player_a": na, "player_a_nat": nat_a,
                    "player_b": nb, "player_b_nat": nat_b,
                    "player_a_won": 1 if a_wins else 0,
                    "score": score,
                    "player_a_seed": 0, "player_b_seed": 0,
                    # A voided result officially never happened, so it is
                    # flagged like a walkover: kept visible, but kept out of
                    # Elo, the rolling score stats and training.
                    "is_walkover": int((retired or voided) and not is_pending),
                    "is_pending": is_pending,
                })
            continue
        cells = extract_player_cells(table)
        round_ranges = build_round_ranges(table)
        cells.sort(key=lambda c: (c[1], c[0]))   # (col, row)
        i = 0
        while i < len(cells) - 1:
            a, b = cells[i], cells[i + 1]
            if a[1] != b[1]:
                i += 1   # column boundary - unpaired cell (bye/champion box)
                continue
            all_pairs.append((col_to_round(a[1], round_ranges), a, b))
            i += 2

    matches = list(group_rows)
    tbd_counter = 0
    FIRST_ROUNDS = {"first round", "1st round", "group stage"}
    for round_name, cell_a, cell_b in all_pairs:
        _, _, player_a, nat_a, a_wins, scores_a, seed_a, ret_a = cell_a
        _, _, player_b, nat_b, b_wins, scores_b, seed_b, ret_b = cell_b

        # Empty cells are placeholder slots. Two empties = an unfilled
        # future-round slot pair - skip, EXCEPT in the first round where it's
        # a real upcoming match between two yet-unknown qualifiers (keeping it
        # preserves the power-of-two bracket the simulator needs).
        if not player_a and not player_b and round_name.lower() not in FIRST_ROUNDS:
            continue
        if not player_a:
            tbd_counter += 1
            player_a, nat_a, a_wins = f"TBD (Q{tbd_counter})", None, False
        if not player_b:
            tbd_counter += 1
            player_b, nat_b, b_wins = f"TBD (Q{tbd_counter})", None, False

        if player_a == player_b:
            continue

        # Neither player marked as winner → match is drawn but not yet played
        # (upcoming/live tournaments publish the bracket before results exist).
        #
        # ...unless the page recorded per-game scores for both of them, which a
        # genuinely unplayed match cannot have. Then the match *was* played and
        # only the bolding is missing, so read the winner off the games won.
        # 17 completed matches sat in the corpus marked unplayed this way -
        # excluded from training, Elo, form and H2H - as far back as 2010.
        if not a_wins and not b_wins and scores_a and scores_b \
                and len(scores_a) == len(scores_b):
            games_a = sum(1 for x, y in zip(scores_a, scores_b) if x > y)
            games_b = sum(1 for x, y in zip(scores_a, scores_b) if y > x)
            if games_a != games_b:
                a_wins, b_wins = games_a > games_b, games_b > games_a

        is_pending = int(not a_wins and not b_wins)

        # Reconstruct "W-L" score string from per-game integer arrays
        w_scores = scores_a if a_wins else scores_b
        l_scores = scores_b if a_wins else scores_a
        if w_scores and l_scores and len(w_scores) == len(l_scores):
            match_score = ", ".join(f"{w}-{l}" for w, l in zip(w_scores, l_scores))
        else:
            match_score = ""

        is_walkover = int((ret_a or ret_b) and not is_pending)

        matches.append(
            {
                "tournament": tournament_name,
                "tier": tier,
                "round": round_name,
                "player_a": player_a,
                "player_a_nat": nat_a,
                "player_b": player_b,
                "player_b_nat": nat_b,
                "player_a_won": 1 if a_wins else 0,
                "score": match_score,
                "player_a_seed": seed_a,
                "player_b_seed": seed_b,
                "is_walkover": is_walkover,
                "is_pending": is_pending,
            }
        )

    # Classic-era (2010-2017) pages repeat the semi-finals in both the
    # half-bracket tables and the "Finals" table - dedupe on (round, pair),
    # preferring the later occurrence that has a score (the finals table's
    # scores parse cleanly; the half-bracket copies are often misaligned).
    deduped: dict = {}
    for m in matches:
        key = (m["round"], frozenset((m["player_a"], m["player_b"])))
        prev = deduped.get(key)
        if prev is None or m["score"] or not prev["score"]:
            deduped[key] = m

    out = pd.DataFrame(deduped.values())

    # Whole-page mode took every table on the page, which on a majors draw also
    # picks up the seeds list and the participating-nations table. Both parse
    # into plausible-looking rows - the seeds table pairs players off with no
    # score, the nations table yields "China vs Thailand" - so keep only rows
    # whose round is a real rung of a knockout ladder. In section mode the
    # heading already bounded the tables, and a page there may legitimately
    # carry a qualifying round, so leave that path alone.
    if ms_heading_div is None and not out.empty:
        out = out[out["round"].isin(BRACKET_ROUNDS)].reset_index(drop=True)

    # In section mode every table is a draw table, so a header that is not a
    # known round is a new spelling, not noise. Downstream code would skip the
    # round without a word (the simulator replayed Hong Kong Open 2026's
    # played semi-finals that way), so refuse the page instead: the
    # orchestrator keeps the tournament's existing rows and reports it.
    if ms_heading_div is not None and not out.empty:
        unknown = sorted({r for r in out["round"] if not rounds.is_known(r)})
        if unknown:
            raise rounds.UnknownRound(
                f"{tournament_name}: unknown round header(s) {unknown} - add "
                "them to ALIASES in src/pipeline/rounds.py")

    # Tables were found and none of them yielded a match. That is not an empty
    # draw, it is a page this parser no longer understands - the 2025 World Tour
    # Finals scoped itself to a seeds table and returned nothing for months
    # without a word. Say so; the caller keeps whatever it already had.
    if out.empty:
        print(f"ERROR: {len(ms_tables)} table(s) under the Men's Singles "
              f"heading yielded no matches for {tournament_name!r} - the page "
              f"layout has probably changed: {url}")

    return out


if __name__ == "__main__":
    test_url = "https://en.wikipedia.org/wiki/2026_Malaysia_Open_(badminton)"
    df = scrape_wiki_single(url=test_url, tournament_name="Malaysia Open 2026", tier=1000)

    if df.empty:
        print("Extraction failed or returned empty DataFrame.")
    else:
        print(f"Success! Extracted {len(df)} Men's Singles matches.\n")
        print(df.to_string(index=True))
