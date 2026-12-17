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

## Round 2 (2026-12-17): BWF ranking points

mel chose to ship rankings (`kalman_rankings`) although the gain over
`kalman_juniors` is inside the interval: −0.0011 [−0.0042, +0.0018]. Variants on
top of `kalman_rankings`, Δ against it:

**No gain**

- Regularisation C = 0.1 / 0.3 / 3 / 1e6: +0.0058 / +0.0015 / −0.0002 / −0.0002 (the default 1 stays).
- Fill for players off the list 200 / 400 / 1600 / 3200: within ±0.0002.
- Square-root points instead of log, or both: +0.0006, +0.0007.
- Ranking × newness to the World Tour as an extra input: −0.0007 [−0.0019, +0.0005].
- Ranking weighted by list freshness (30 or 60 day scale): +0.0004.
- Ranking × rating (agreement): +0.0001.
- Ranking momentum, change in log points over the previous 1-3, 1.5-4, 3-7 or 5-13
  months: +0.0000 to +0.0002.
- Team-event singles as extra rating data: 711 singles rubbers from the Thomas Cup
  (2010-2026) and Sudirman Cup (2011-2013) Wikipedia pages, each applied 1 or 7 days
  after its tie's date like the extra events: −0.0004 [−0.0016, +0.0008] and
  −0.0001 (2024 on: +0.0003). Not added. Later Sudirman Cups and continental team
  championships (about 700 more rubbers, mostly lower level) were not pulled.
- Recency-weighted training (half-life 2 / 4 / 8 seasons): +0.0005 / +0.0001 / +0.0000.
- Training from 2012 / 2014 / 2018 instead of 2016: −0.0005 / −0.0005 / +0.0001.
- Every input × (tier ≥ 750): +0.0019. Rating, junior and ranking × late round: +0.0002.
- Symmetric neural nets on the same 8 inputs (trained on both orderings, averaged so
  swapping players flips the odds; 3 seeds): hidden (8) +0.0025, (16) +0.0008,
  (16, 8) +0.0011, (16) with more weight decay +0.0006. 50/50 blend with the
  regression: +0.0000. Symmetric gradient boosting (depth 3): +0.0014.
- Ranking points as a noisy reading of the Kalman rating itself (strength ≈ b·(log
  points − log 30,000), noise R, once per player per tournament), keeping the ranking
  input too: b 0.15 / 0.3 × R 0.05 / 0.3 / 1.0 gave +0.0022, −0.0001, −0.0001,
  +0.0034, +0.0000, −0.0001.
