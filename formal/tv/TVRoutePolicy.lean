/-
  对候选 ID 已经按分数排序的单层模型，比较两种 top-k 策略。
  complete 由该版本、该格式、该层的独立资源校验器提供。
  证明不涉及磁盘读取、浮点打分、排序、归一化及 GPU。
-/
namespace TVRoutePolicy
inductive Policy where | strict | shrink
open Policy

def width (p : Policy) (k n : Nat) : Nat :=
  match p with
  | strict => k
  | shrink => min k n

def valid (p : Policy) (k : Nat) (ranked : List Nat) (complete : Nat → Prop) : Prop :=
  0 < k ∧ 0 < ranked.length ∧ width p k ranked.length ≤ ranked.length ∧
  ranked.Nodup ∧ ∀ i ∈ ranked, complete i

def chosen (p : Policy) (k : Nat) (ranked : List Nat) :=
  ranked.take (width p k ranked.length)

variable {k : Nat} {r : List Nat} {p : Policy} {c : Nat → Prop}

theorem count (ok : valid p k r c) :
    (chosen p k r).length = width p k r.length := by
  simp [chosen, List.length_take, Nat.min_eq_left ok.2.2.1]

theorem positive (ok : valid p k r c) : 0 < (chosen p k r).length := by
  rw [count ok]
  have hk := ok.1
  have hn := ok.2.1
  cases p <;> simp only [width] <;> omega

theorem available (ok : valid p k r c) (i : Nat) (hi : i ∈ chosen p k r) : c i :=
  ok.2.2.2.2 i (List.mem_of_mem_take hi)

theorem compatible (ok : valid strict k r c) :
    valid shrink k r c ∧ chosen shrink k r = chosen strict k r := by
  have le : k ≤ r.length := ok.2.2.1
  exact ⟨⟨ok.1, ok.2.1, Nat.min_le_right _ _, ok.2.2.2⟩,
    by simp [chosen, width, Nat.min_eq_left le]⟩

example : ¬valid strict 3 [7,4] (fun _ => True) := by simp [valid, width]
example : valid shrink 3 [7,4] (fun _ => True) := by simp [valid, width]
example : chosen shrink 3 [7,4] = [7,4] := by decide
example : ¬valid shrink 3 [7,4] (fun i => i ≠ 4) := by simp [valid, width]

#print axioms count
#print axioms positive
#print axioms available
#print axioms compatible
end TVRoutePolicy
