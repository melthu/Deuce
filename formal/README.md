# Proofs

Lean 4 (core only, no Mathlib) proofs about the two pieces of logic that have
shipped wrong numbers before: the round ladder and results-conditioned
brackets. `make proofs` checks them; the "PR checks" workflow does too.

| File | Proves | Enforced on real data by |
|---|---|---|
| `Deuce/Rounds.lean` | For every draw of 1 to 6 rounds the ladder has that many rounds, in strictly increasing rank, ending QF, SF, final; no two rounds share a name or rank. | `tests/test_formal_spec.py` compares `spec.json` with `rounds.py` and `simulate.ladder_names`. |
| `Deuce/Bracket.lean` | A player who lost a played match cannot win; every player is alive or eliminated; reaching a round needs winning the earlier ones; a finished bracket has exactly one winner. | `src/serving/check_export.py` checks each shipped shard: eliminated players have 0% live title odds, odds sum to 1, the per-round chances never rise. |

The proofs are about a model of the code, not the Python itself. What ties
them together: CI regenerates `spec.json` from the proved definitions and fails
if it changed, the Python tests fail if `rounds.py` disagrees with it, and the
publish gate refuses to deploy a payload that breaks a proved property.
