/-
  Discrete StateTick frame_rev CAS and JEV decision-mode exclusivity model.
  Models strictly monotonic non-zero frame_rev acceptance, frame_rev = 0 idempotent
  probes, stale frame rejection, and mutual exclusion between `act` and `escalate`.
  Does not formalize HTTP transport, JSON serialization, or floating-point logits.
-/
namespace TVStateTickCAS

structure TickState where
  lastRev : Nat
  rewrites : Nat
deriving DecidableEq, Repr

inductive TickOutcome where
  | accepted (next : TickState)
  | rejectedStale (kept : TickState)
deriving DecidableEq, Repr

/-- CAS transition for incoming `frameRev`:
    - `0` is an idempotent probe (accepted, `lastRev` unchanged, `rewrites` incremented).
    - `incoming < s.lastRev` (for `incoming > 0`) is rejected as stale without mutating state.
    - `incoming ≥ s.lastRev` (for `incoming > 0`) advances `lastRev` monotonically. -/
def stepCAS (s : TickState) (frameRev : Nat) : TickOutcome :=
  if frameRev = 0 then
    TickOutcome.accepted { lastRev := s.lastRev, rewrites := s.rewrites + 1 }
  else if frameRev < s.lastRev then
    TickOutcome.rejectedStale s
  else
    TickOutcome.accepted { lastRev := frameRev, rewrites := s.rewrites + 1 }

theorem zero_probe_preserves_rev (s : TickState) :
    stepCAS s 0 = TickOutcome.accepted { lastRev := s.lastRev, rewrites := s.rewrites + 1 } := by
  simp [stepCAS]

theorem stale_rejected_without_mutation (s : TickState) (rev : Nat)
    (hpos : 0 < rev) (hstale : rev < s.lastRev) :
    stepCAS s rev = TickOutcome.rejectedStale s := by
  have hne : rev ≠ 0 := Nat.ne_of_gt hpos
  simp [stepCAS, hne, hstale]

theorem accepted_rev_monotone (s s' : TickState) (rev : Nat)
    (h : stepCAS s rev = TickOutcome.accepted s') :
    s.lastRev ≤ s'.lastRev ∧ s'.rewrites = s.rewrites + 1 := by
  unfold stepCAS at h
  by_cases h0 : rev = 0
  · simp [h0] at h
    cases h
    exact ⟨Nat.le_refl _, rfl⟩
  · by_cases hlt : rev < s.lastRev
    · simp [h0, hlt] at h
    · simp [h0, hlt] at h
      cases h
      exact ⟨Nat.le_of_not_lt hlt, rfl⟩

inductive DecisionMode where
  | act
  | clarify
  | refuse
  | escalate
deriving DecidableEq, Repr

def isAct (m : DecisionMode) : Prop := m = DecisionMode.act
def isEscalate (m : DecisionMode) : Prop := m = DecisionMode.escalate

theorem act_escalate_exclusive (m : DecisionMode) : ¬ (isAct m ∧ isEscalate m) := by
  rintro ⟨h1, h2⟩
  rw [isAct] at h1
  rw [isEscalate] at h2
  rw [h1] at h2
  cases h2

example : stepCAS { lastRev := 5, rewrites := 2 } 3 =
    TickOutcome.rejectedStale { lastRev := 5, rewrites := 2 } := by decide
example : stepCAS { lastRev := 5, rewrites := 2 } 0 =
    TickOutcome.accepted { lastRev := 5, rewrites := 3 } := by decide
example : stepCAS { lastRev := 5, rewrites := 2 } 6 =
    TickOutcome.accepted { lastRev := 6, rewrites := 3 } := by decide

#print axioms zero_probe_preserves_rev
#print axioms stale_rejected_without_mutation
#print axioms accepted_rev_monotone
#print axioms act_escalate_exclusive

end TVStateTickCAS
