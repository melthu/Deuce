# Hillclimbing log

Every variant scored on `make eval`'s window (2021 to 2026-12-09, 5,457 matches),
kept or not. Δ is log loss against the variant's reference, with the
tournament-clustered 95% interval. Negative is better. With this many tries,
expect one or two intervals to exclude zero by luck: trust a gain that is
large, comes from new information rather than tuning, and holds on 2024 on.

## Round 1 (2026-12-17): 44 variants

Reference: `kalman` (0.5928) unless noted.

**Kept**

| Variant | Δ [95%] | Δ on 2024+ |
|---|---|---|
| Extra events in the rating (`kalman_extra`; settings fixed in the Dec 14 review, before this window was used) | −0.0036 [−0.0061, −0.0011] | −0.0034 |
| + junior rating × newness (`kalman_juniors`), vs `kalman_extra` | −0.0013 [−0.0023, −0.0004] | −0.0009 |

The junior signal held at fade scales of 10, 20 and 40 matches (−0.0012 to
−0.0014); 20 was the first one tried and is the one kept. Borderline given the
number of tries: confirm it on 2027 tournaments (`--since 2026-12-17`).

**No gain** (all within noise, most slightly worse)

- Rating maths: exact best-of-3 match-win transform of the point gap; rating plus
  `r·|r|`; rating × uncertainty; home advantage inside the filter (0.05, 0.1).
- Kalman constants re-grid (drift 5e-6 and 2e-5, start variance 0.03 and 0.1,
  match noise 0.01 and 0.03): the Dec 14 values remain best.
- A local-trend filter (each player also carries a rate of improvement): 4 settings,
  all worse (+0.007 to +0.023).
- Extra-event settings: lag 14 vs 21 days, newcomer prior −0.5/−0.8/−1.0, variance 0.2/0.4.
- World Tour debutant prior −0.1/−0.2/−0.35, wider start variance.
- Blending with the LightGBM (20%, 35%).
- Fatigue: points or games played earlier in the same tournament.
- Rating × tier, rating × late round.
- Career length, World Tour match count (both worse).
- Junior results fed straight into the rating (4 settings, all much worse,
  +0.005 to +0.014: juniors play on their own scale), junior rating alone,
  a played-juniors flag.
