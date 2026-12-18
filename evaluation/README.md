# Model evaluation

One fixed score that every model change is judged by, so "make the model
better" has a concrete meaning.

```
make eval                  # score every candidate (about 20 s once features are cached)
make eval MODEL=kalman     # one candidate against the model the site ships
```

Results live in [LEADERBOARD.md](LEADERBOARD.md).

## The score

**Log loss** on the model's pre-match win probabilities, averaged over
every contested match from 2021 to the latest result in the data. Lower is
better. It rewards a model for being right *and* for being honest about how
sure it is: a confident miss costs a lot, a hedged miss less. Accuracy,
Brier score and calibration error are shown beside it but are not the target.

It is a rolling split by season: 2021 is predicted by a model trained on
everything before 2021, 2022 by everything before 2022, and so on. Ratings
may run on all earlier matches, from 2010.

There is no separate locked test season. The window grows as new
tournaments are scraped, and every run re-scores the incumbent on the same
matches, so tournaments played after a change are its fresh check.

Each result is shown against the **incumbent** (`kalman_rankings`, the model
the site ships, served by `src/modeling/kalman_model.py`) as a difference with a 95% interval. The interval comes from a
bootstrap that resamples whole tournaments, because matches inside one event
are not independent. If the interval crosses zero, the change is noise.

## The rules a candidate must follow

A candidate is one file in `candidates/` with
`predict(frame, start_season) -> array of P(player A wins)`, one per row.

The prediction for a match may use only the matches listed before it, plus
that match's own pre-match facts (players, seeds, event, date). Never its
result, and nothing after it.

**This is checked on every run.** The harness cuts the data at a random
match, flips that match's result, deletes everything after it, and predicts
again. If any prediction up to the cut moves, the run fails with `LEAK`.
`--audit-features` runs the same test on the shared engineered features (slow).

## Hillclimbing protocol

1. Copy the best candidate to a new file in `candidates/` and change it.
2. `make eval MODEL=<name>` until the score improves. Keep the leak check on.
3. **Prefer simple.** If a simpler candidate sits inside the new one's interval, the simpler one wins.
4. To ship, the new candidate must beat the incumbent with an interval that
   excludes zero, and stay ahead on tournaments played after it was recorded
   (`make eval MODEL=<name> ARGS="--since <date recorded>"`).
5. Record (`--record`) and commit the leaderboard with the change. The tests in
   `tests/test_eval.py` fail if a candidate's code changed after its score was recorded.
6. Shipping a winner means wiring it into `src/modeling/promote.py` and the
   exporter, then making it the `INCUMBENT` in `harness.py`.

## Current candidates

- `production`: the LightGBM the site shipped until Dec 2026.
- `elo`: the fitted Elo rating alone. The floor.
- `p6`: logistic regression on Elo plus five differences (form, points, rest, seeded, home).
- `kalman`: no Elo. A points-based Kalman rating plus the same five differences.
- `kalman_extra`: `kalman`, with continental championships and multi-sport Games
  (`data/external/extra_events.csv`) also moving the rating.
- `kalman_juniors`: `kalman_extra` plus a junior-championship rating that fades as a
  player builds a World Tour record (`data/external/junior_events.csv`).
- `kalman_rankings`: `kalman_juniors` plus the log of BWF ranking points from the last
  list before the tournament, A minus B (`data/external/bwf_ranking_*.csv`). The site
  model since Dec 2026; mel chose to ship it although its gain over `kalman_juniors`
  (−0.0011) is inside the interval.

Every variant tried while hillclimbing, kept or not, is logged in
[HILLCLIMB.md](HILLCLIMB.md), so a small gain can be weighed against how many
tries it took.
