# External match data

Results from outside the World Tour corpus, used only to move player ratings
(never scored). Each row is one men's singles match, winner first.

| File | What | Dated by | Used by |
|---|---|---|---|
| `extra_events.csv` | Continental championships and multi-sport Games (Asian, Commonwealth, Pan American, European, SEA Games, Olympics), 2010-2026, 2,511 matches | event start date; applied 14 days later | `kalman_extra`, `kalman_juniors` |
| `junior_events.csv` | World, Asian and European junior championships, boys' singles, 2009-2025, 692 matches with at least one player who later appears on the World Tour | event end date; applied the next day | `kalman_juniors`, `kalman_rankings` |
| `bwf_ranking_points.csv` | BWF men's singles ranking points per World Tour tournament, 2014-2026: each player's points on the last list before the event (top 200; empty = matched to no entry) | lists from Oct 2025 by BWF's date; older lists dated from their contents (a list follows the first event whose semi-finalists it credits), `list_age_days` before the start | `kalman_rankings` (the site model) |
| `bwf_ranking_lists.csv` | Whole BWF men's singles lists (top 250) added since, one per pull | BWF's publication date; a tournament uses the newest list published before it starts | `kalman_rankings` (the site model) |

Source of the two match files: the Wikipedia draw pages in the `source` column (CC BY-SA). Names are
matched to the corpus's canonical names; a player we could not match keeps the
draw's spelling (prefixed `J:` in the junior file, where draws abbreviate names).
A prediction may only use a row once its applied date has passed, so these
files never leak results into the evaluation.

The ranking files come from BWF's public world ranking pages
(bwfbadminton.com/rankings), which are BWF's property. Add a newer list with
`tools/add_bwf_ranking_list.py` (instructions at the top of that file); until
someone does, new tournaments use the newest list on file.
