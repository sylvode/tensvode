/-
TV 数学原型。均匀分配 n 个 token 到 p 个 rank 前，先在 token 坐标计算边界。
全部下标属于无溢出自然数。实际 Rust 分配器仍需检查布局、rank、usize 运算。
-/
namespace TVPartition

def boundary (n p r : Nat) := r * (n / p) + min r (n % p)

theorem start_zero (n p : Nat) : boundary n p 0 = 0 := by
  simp [boundary]

theorem end_exact (n p : Nat) (hp : 0 < p) : boundary n p p = n := by
  have h := Nat.mod_lt n hp
  unfold boundary
  rw [Nat.min_eq_right (by omega)]
  exact Nat.div_add_mod n p

theorem monotone (n p r s : Nat) (hrs : r ≤ s) :
    boundary n p r ≤ boundary n p s := by
  have h := Nat.mul_le_mul_right (n / p) hrs
  unfold boundary
  omega

theorem within_length (n p r : Nat) (hp : 0 < p) (hr : r < p) :
    boundary n p (r + 1) ≤ n := by
  have h := monotone n p (r + 1) p hr
  rw [end_exact n p hp] at h
  exact h

theorem chunk_size (n p r : Nat) :
    boundary n p (r+1) - boundary n p r =
    n / p + (if r < n % p then 1 else 0) := by
  unfold boundary
  rw [Nat.add_mul, Nat.one_mul]
  generalize n / p = q
  generalize n % p = m
  split <;> omega

theorem whole_rows (n p r d : Nat) :
    (boundary n p (r+1) * d - boundary n p r * d) % d = 0 := by
  rw [← Nat.sub_mul, Nat.mul_comm]
  exact Nat.mul_mod_right d _

-- 旧的标量等分方案取 20 个标量除以 3，首块有 7 个标量。4 维时无法整分。
example : ((20 + 2) / 3) % 4 ≠ 0 := by decide
example : [boundary 5 3 0, boundary 5 3 1, boundary 5 3 2, boundary 5 3 3] = [0,2,4,5] := by decide
#print axioms start_zero
#print axioms end_exact
#print axioms monotone
#print axioms within_length
#print axioms chunk_size
#print axioms whole_rows
end TVPartition
