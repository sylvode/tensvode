/-
  Discrete orthogonal sharded + single-counted replicated squared-norm model (D20).
  Proves that summing per-rank disjoint sharded squared norms with a single copy of
  replicated squared norms equals the exact concatenated parameter squared norm, and
  strictly separates correct single-counting from the double-counted replicated bug.
  Does not formalize IEEE-754 floating-point summation rounding or NCCL collectives.
-/
namespace TVGradNorm

def sqSum : List Nat → Nat
  | [] => 0
  | x :: xs => x * x + sqSum xs

theorem sqSum_append (xs ys : List Nat) :
    sqSum (xs ++ ys) = sqSum xs + sqSum ys := by
  induction xs with
  | nil => simp [sqSum]
  | cons h t ih =>
      simp [sqSum, ih, Nat.add_assoc]

/-- Exact global squared norm across two sharded ranks plus replicated parameters counted once. -/
def orthogonalGlobalSqNorm (shard0 shard1 rep : List Nat) : Nat :=
  sqSum shard0 + sqSum shard1 + sqSum rep

/-- Buggy naive all-reduce that sums replicated parameters on both ranks (double-counting). -/
def buggyDoubleCountedSqNorm (shard0 shard1 rep : List Nat) : Nat :=
  (sqSum shard0 + sqSum rep) + (sqSum shard1 + sqSum rep)

theorem orthogonal_eq_concat_sqSum (shard0 shard1 rep : List Nat) :
    orthogonalGlobalSqNorm shard0 shard1 rep = sqSum (shard0 ++ shard1 ++ rep) := by
  unfold orthogonalGlobalSqNorm
  rw [sqSum_append, sqSum_append]

theorem double_count_strictly_inflates (shard0 shard1 rep : List Nat)
    (hrep : 0 < sqSum rep) :
    orthogonalGlobalSqNorm shard0 shard1 rep < buggyDoubleCountedSqNorm shard0 shard1 rep := by
  unfold orthogonalGlobalSqNorm buggyDoubleCountedSqNorm
  omega

/-- Canonical D20 test vector: shard0=[0,2], shard1=[2,2], rep=[2,2] => 4 + 8 + 8 = 20. -/
theorem canonical_d20_exact_20 :
    orthogonalGlobalSqNorm [0, 2] [2, 2] [2, 2] = 20 := by decide

/-- Canonical D20 negative control: buggy double-counting gives 28 ≠ 20. -/
theorem canonical_d20_buggy_28 :
    buggyDoubleCountedSqNorm [0, 2] [2, 2] [2, 2] = 28 := by decide

#print axioms sqSum_append
#print axioms orthogonal_eq_concat_sqSum
#print axioms double_count_strictly_inflates
#print axioms canonical_d20_exact_20
#print axioms canonical_d20_buggy_28

end TVGradNorm
