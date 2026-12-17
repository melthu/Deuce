# Model evaluation

One fixed score that every model change is judged by, so "make the model
better" has a concrete meaning.

```
make eval                  # score every candidate (about 15 s once features are cached)
make eval MODEL=kalman     # one candidate against the model the site ships
make eval-test MODEL=kalman  # one logged look at the locked test season
```

Results live in [LEADERBOARD.md](LEADERBOARD.md).

## The score

**Dev log loss**: the average log loss of the model's pre-match win
probabilities over every contested match of the 2021–2025 seasons (4,364
matches). Lower is better. It rewards a model for being right *and* for being
honest about how sure it is: a confident miss costs a lot, a hedged miss less.
Accuracy, Brier score and calibration error are shown beside it but are not
the target.

Every season is predicted by a model refit on the seasons before it only.
Ratings may run on all earlier matches, from 2010.

Each result is shown against the **incumbent** (`production`, the model the
site ships) as a difference with a 95% interval. The interval comes from a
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

## Splits

| Split | Seasons | Use |
|---|---|---|
| Dev | 2021–2025 | Hillclimb on this. Run it as often as you like. |
| Test | 2026 | Locked. Scored only with `--test`; every look is appended to `test_log.jsonl`, and the leaderboard shows the count. |
| Live | from 2027-01-01 | Matches played after this harness was frozen. Reported with `--test` once any exist. The cleanest hold-out there is. |

2026 was already looked at during the December 2026 model review, so it is
not pristine; the live split is what will be. These boundaries are frozen:
changing them resets every recorded score.

## Hillclimbing protocol

1. Copy the best candidate to a new file in `candidates/` and change it.
2. `make eval MODEL=<name>` until the dev score improves. Keep the leak check on.
3. **Prefer simple.** If a simpler candidate sits inside the new one's interval, the simpler one wins.
4. To ship, the new candidate must beat the incumbent on dev with an interval
   that excludes zero. Then run `make eval-test MODEL=<name>` **once**. It must not
   be worse than the incumbent on test. Never tune on test; a second look at
   the same idea is a red flag in `test_log.jsonl`.
5. Record (`--record`) and commit the leaderboard with the change. The tests in
   `tests/test_eval.py` fail if a candidate's code changed after its score was recorded.
6. Shipping a winner means wiring it into `src/modeling/promote.py` and the
   exporter, then making it the `INCUMBENT` in `harness.py`.

## Current candidates

- `production`: the LightGBM the site ships today.
- `elo`: the fitted Elo rating alone. The floor.
- `p6`: logistic regression on Elo plus five differences (form, points, rest, seeded, home).
- `kalman`: no Elo. A points-based Kalman rating plus the same five differences.
