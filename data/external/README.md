# External match data

Results from outside the World Tour corpus, used only to move player ratings
(never scored). Each row is one men's singles match, winner first.

| File | What | Dated by | Used by |
|---|---|---|---|
| `extra_events.csv` | Continental championships and multi-sport Games (Asian, Commonwealth, Pan American, European, SEA Games, Olympics), 2010-2026, 2,511 matches | event start date; applied 14 days later | `kalman_extra`, `kalman_juniors` |
| `junior_events.csv` | World, Asian and European junior championships, boys' singles, 2009-2025, 692 matches with at least one player who later appears on the World Tour | event end date; applied the next day | `kalman_juniors` |

Source: the Wikipedia draw pages in the `source` column (CC BY-SA). Names are
matched to the corpus's canonical names; a player we could not match keeps the
draw's spelling (prefixed `J:` in the junior file, where draws abbreviate names).
A prediction may only use a row once its applied date has passed, so these
files never leak results into the evaluation.
