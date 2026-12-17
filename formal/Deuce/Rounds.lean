/-!
# The knockout ladder

The spec behind `src/pipeline/rounds.py` and `simulate.ladder_names`.

Two recurring bugs came from round names: a "Semi finals" spelling nothing
recognised (Hong Kong Open 2026), and a 7-round ladder that repeated
"quarter-finals" (found by a property test). This file pins down what a ladder
must look like for every draw size the site supports, and proves it.

`spec.py` prints the names below as JSON and CI checks them against the Python
tables, so the proofs are about the same ladder the exporter uses.
-/
namespace Deuce

inductive Round where
  | first | second | third | quarter | semi | final
  deriving DecidableEq, Repr

namespace Round

/-- The spelling stored in the data (`rounds.KNOCKOUT`). -/
def name : Round → String
  | first => "first round"
  | second => "second round"
  | third => "third round"
  | quarter => "quarter-finals"
  | semi => "semi-finals"
  | final => "final"

/-- Ladder position (`rounds.RANK`). -/
def rank : Round → Nat
  | first => 0 | second => 1 | third => 2 | quarter => 3 | semi => 4 | final => 5

/-- `rounds.KNOCKOUT`, in the order it is played. -/
def knockout : List Round := [first, second, third, quarter, semi, final]

/-- `simulate.ladder_names`: the last three rungs are always QF, SF, F and
anything earlier is named by position. Defined for 1..6 rounds; the Python
raises above six. -/
def ladder (n : Nat) : List Round :=
  if n ≤ 3 then knockout.drop (knockout.length - n)
  else knockout.take (n - 3) ++ knockout.drop 3

/-- Every supported draw size gets a ladder of exactly that many rounds. -/
theorem ladder_length : ∀ n, n < 7 → 1 ≤ n → (ladder n).length = n := by
  decide

/-- Rounds are played in strictly increasing rank, so no name repeats and
sorting by rank recovers the playing order. -/
theorem ladder_increasing :
    ∀ n, n < 7 → (ladder n).Pairwise (fun a b => a.rank < b.rank) := by
  decide

/-- Every ladder ends in the final. -/
theorem ladder_ends_in_final :
    ∀ n, n < 7 → 1 ≤ n → (ladder n).getLast? = some final := by
  decide

/-- From three rounds up the ladder closes quarter-finals, semi-finals, final -
the rounds the site labels by name. -/
theorem ladder_closes_with_qf_sf_f :
    ∀ n, n < 7 → 3 ≤ n → (ladder n).drop (n - 3) = [quarter, semi, final] := by
  decide

/-- Rank and name both identify a round: neither table has two rounds on one
entry, which is what made "Semi finals" vs "semi-finals" ambiguous. -/
theorem rank_injective : ∀ a b : Round, a.rank = b.rank → a = b := by
  intro a b h; cases a <;> cases b <;> first | rfl | (simp [rank] at h)

theorem name_injective : ∀ a b : Round, a.name = b.name → a = b := by
  intro a b h; cases a <;> cases b <;> first | rfl | (simp [name] at h)

end Round
end Deuce
