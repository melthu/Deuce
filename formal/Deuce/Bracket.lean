/-!
# Knockout brackets conditioned on results

The spec behind the live leaderboard (`simulate.run_monte_carlo` with
`fixed_results`) and the shard checks in `src/serving/check_export.py`.

A bracket is a tree of matches. A match that has been played records which
side won. `alive` is who can still win the (sub-)bracket; `eliminated` is
everyone knocked out by a played match. The theorems below are the facts the
publish gate relies on when it checks a shipped tournament:

* `eliminated_not_alive`: a player who lost a played match has zero live title
  odds (the 2026 Hong Kong Open bug had losing semi-finalists "winning").
* `alive_or_eliminated`: every player is exactly one of the two, so the live
  odds of the alive players carry all the probability mass.
* `alive_sub`: to win a bracket you must win both of its halves' matches you
  are in, so the chance of reaching a later round can never exceed the chance
  of reaching an earlier one (the `adv` columns are non-increasing).
* `complete_unique`: once every match is played exactly one player is alive -
  the winner.
-/
namespace Deuce

inductive Side where
  | left | right
  deriving DecidableEq, Repr

inductive Bracket (α : Type) where
  | leaf : α → Bracket α
  /-- The winners of two sub-brackets meet; `some s` once side `s` has won. -/
  | node : Bracket α → Bracket α → Option Side → Bracket α

namespace Bracket
variable {α : Type}

def players : Bracket α → List α
  | leaf p => [p]
  | node l r _ => l.players ++ r.players

def alive : Bracket α → List α
  | leaf p => [p]
  | node l r none => l.alive ++ r.alive
  | node l _ (some .left) => l.alive
  | node _ r (some .right) => r.alive

def eliminated : Bracket α → List α
  | leaf _ => []
  | node l r none => l.eliminated ++ r.eliminated
  | node l r (some .left) => l.eliminated ++ r.players
  | node l r (some .right) => l.players ++ r.eliminated

def complete : Bracket α → Prop
  | leaf _ => True
  | node l r res => l.complete ∧ r.complete ∧ res.isSome

/-- Someone can always still win: a forecast always has a non-empty board. -/
theorem alive_ne_nil : ∀ b : Bracket α, b.alive ≠ []
  | leaf _ => by simp [alive]
  | node l r none => by simp [alive, alive_ne_nil l]
  | node l _ (some .left) => by simp [alive, alive_ne_nil l]
  | node _ r (some .right) => by simp [alive, alive_ne_nil r]

/-- Only entrants can win. -/
theorem alive_sub_players : ∀ (b : Bracket α) {p}, p ∈ b.alive → p ∈ b.players
  | leaf _, _, h => h
  | node l r none, _, h => by
      simp [alive, players] at *
      rcases h with h | h
      · exact Or.inl (alive_sub_players l h)
      · exact Or.inr (alive_sub_players r h)
  | node l _ (some .left), _, h => by
      simp [alive, players] at *; exact Or.inl (alive_sub_players l h)
  | node _ r (some .right), _, h => by
      simp [alive, players] at *; exact Or.inr (alive_sub_players r h)

theorem eliminated_sub_players :
    ∀ (b : Bracket α) {p}, p ∈ b.eliminated → p ∈ b.players
  | leaf _, _, h => by simp [eliminated] at h
  | node l r none, _, h => by
      simp [eliminated, players] at *
      rcases h with h | h
      · exact Or.inl (eliminated_sub_players l h)
      · exact Or.inr (eliminated_sub_players r h)
  | node l r (some .left), _, h => by
      simp [eliminated, players] at *
      rcases h with h | h
      · exact Or.inl (eliminated_sub_players l h)
      · exact Or.inr h
  | node l r (some .right), _, h => by
      simp [eliminated, players] at *
      rcases h with h | h
      · exact Or.inl h
      · exact Or.inr (eliminated_sub_players r h)

/-- Reaching the top of a bracket means coming through one of its halves. -/
theorem alive_sub (l r : Bracket α) (res : Option Side) {p}
    (h : p ∈ (node l r res).alive) : p ∈ l.alive ∨ p ∈ r.alive := by
  cases res with
  | none => simpa [alive] using h
  | some s => cases s <;> simp_all [alive]

/-- Every entrant is still alive or has been knocked out. -/
theorem alive_or_eliminated :
    ∀ (b : Bracket α) {p}, p ∈ b.players → p ∈ b.alive ∨ p ∈ b.eliminated
  | leaf _, _, h => by simp_all [players, alive]
  | node l r none, _, h => by
      simp [players, alive, eliminated] at *
      rcases h with h | h
      · rcases alive_or_eliminated l h with h | h <;> simp [h]
      · rcases alive_or_eliminated r h with h | h <;> simp [h]
  | node l r (some .left), _, h => by
      simp [players, alive, eliminated] at *
      rcases h with h | h
      · rcases alive_or_eliminated l h with h | h <;> simp [h]
      · simp [h]
  | node l r (some .right), _, h => by
      simp [players, alive, eliminated] at *
      rcases h with h | h
      · simp [h]
      · rcases alive_or_eliminated r h with h | h <;> simp [h]

/-- With every entrant in one slot, a player who lost a played match can no
longer win. Needs distinct entrants: the scraper's duplicate-name checks are
what make that hold for real draws. -/
theorem eliminated_not_alive :
    ∀ (b : Bracket α), b.players.Nodup → ∀ {p}, p ∈ b.eliminated → p ∉ b.alive
  | leaf _, _, _, h => by simp [eliminated] at h
  | node l r res, nd, p, he => by
      simp only [players] at nd
      have hl := List.pairwise_append.mp nd
      have ndl := hl.1
      have ndr := hl.2.1
      have disj : ∀ a ∈ l.players, ∀ b ∈ r.players, a ≠ b := hl.2.2
      cases res with
      | none =>
          simp only [eliminated, alive, List.mem_append] at *
          intro ha
          rcases he with he | he <;> rcases ha with ha | ha
          · exact eliminated_not_alive l ndl he ha
          · exact disj p (eliminated_sub_players l he) p (alive_sub_players r ha) rfl
          · exact disj p (alive_sub_players l ha) p (eliminated_sub_players r he) rfl
          · exact eliminated_not_alive r ndr he ha
      | some s =>
          cases s
          · simp only [eliminated, alive, List.mem_append] at *
            intro ha
            rcases he with he | he
            · exact eliminated_not_alive l ndl he ha
            · exact disj p (alive_sub_players l ha) p he rfl
          · simp only [eliminated, alive, List.mem_append] at *
            intro ha
            rcases he with he | he
            · exact disj p he p (alive_sub_players r ha) rfl
            · exact eliminated_not_alive r ndr he ha

/-- When every match is played, exactly one player is left. -/
theorem complete_unique : ∀ b : Bracket α, b.complete → b.alive.length = 1
  | leaf _, _ => rfl
  | node _ _ none, h => by simp [complete] at h
  | node l _ (some .left), h => by
      simp only [complete] at h; simpa [alive] using complete_unique l h.1
  | node _ r (some .right), h => by
      simp only [complete] at h; simpa [alive] using complete_unique r h.2.1

end Bracket
end Deuce
