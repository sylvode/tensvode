/-
  单步投机采样的离散质量核算。每个格子 (p,q) 是共同分母下的目标质量和
  实际提议质量。q 必须描述提议器真正抽取的条件分布。这是外部前提。
  这里证明接受质量加纠正质量的代数恒等式。没有形式化伪随机数、浮点
  舍入、Rust 前向或多步提交。拒绝质量为零时不执行二次采样。
-/
namespace TVMass
abbrev Bin := Nat × Nat
def target (x : Bin) := x.1
def actual (x : Bin) := x.2
def keep (x : Bin) := min x.1 x.2
def fixup (x : Bin) := x.1 - x.2
def reject (x : Bin) := x.2 - x.1

theorem target_partition (x : Bin) : keep x + fixup x = target x := by
  unfold keep fixup target
  omega
theorem proposal_partition (x : Bin) : keep x + reject x = actual x := by
  unfold keep reject actual
  omega

def mass (f : Bin → Nat) : List Bin → Nat
  | [] => 0
  | x :: xs => f x + mass f xs

theorem all_target (xs : List Bin) :
    mass keep xs + mass fixup xs = mass target xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [mass]
    have h := target_partition x
    omega

theorem all_proposal (xs : List Bin) :
    mass keep xs + mass reject xs = mass actual xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [mass]
    have h := proposal_partition x
    omega

theorem correction_budget (xs : List Bin) (same : mass target xs = mass actual xs) :
    mass fixup xs = mass reject xs := by
  have hp := all_target xs
  have hq := all_proposal xs
  omega

-- 两个 token 各 2048 单位目标质量。提议器确定性输出第一个 token。
example : mass reject [(2048,4096),(2048,0)] = 2048 := by decide
example : mass fixup [(2048,4096),(2048,0)] = 2048 := by decide
-- 把另一个均匀分布当成提议分布时，公式错误地以为不需要重采样。
example : mass reject [(2048,2048),(2048,2048)] = 0 := by decide

#print axioms target_partition
#print axioms proposal_partition
#print axioms all_target
#print axioms all_proposal
#print axioms correction_budget
end TVMass
