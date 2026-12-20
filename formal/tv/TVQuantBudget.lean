/-
  Discrete Group-32 TVQPACK packed-slab byte budget accounting model.
  Models exact byte sizes for Group32Q4 (16 packed bytes + 2 FP16 scale bytes = 18 B/group)
  and Group32Q2 (8 packed bytes + 2 FP16 scale bytes = 10 B/group), mixed slab additivity,
  and strict byte reduction of Q2 relative to Q4 for any non-empty group count.
  Does not formalize IEEE-754 rounding error or GPU memory alignment padding.
-/
namespace TVQuantBudget

def groupSize : Nat := 32
def q4PackedPerGroup : Nat := 16
def q2PackedPerGroup : Nat := 8
def f16ScaleBytesPerGroup : Nat := 2

def q4GroupBytes : Nat := q4PackedPerGroup + f16ScaleBytesPerGroup
def q2GroupBytes : Nat := q2PackedPerGroup + f16ScaleBytesPerGroup

def slabBytesQ4 (groups : Nat) : Nat := groups * q4GroupBytes
def slabBytesQ2 (groups : Nat) : Nat := groups * q2GroupBytes
def mixedSlabBytes (q4Groups q2Groups : Nat) : Nat :=
  slabBytesQ4 q4Groups + slabBytesQ2 q2Groups

theorem q4_group_bytes_exact : q4GroupBytes = 18 := by decide
theorem q2_group_bytes_exact : q2GroupBytes = 10 := by decide

theorem q2_strictly_smaller_than_q4 (g : Nat) (hg : 0 < g) :
    slabBytesQ2 g < slabBytesQ4 g := by
  unfold slabBytesQ2 slabBytesQ4 q2GroupBytes q4GroupBytes
  unfold q2PackedPerGroup q4PackedPerGroup f16ScaleBytesPerGroup
  omega

theorem mixed_slab_bounded_by_all_q4 (g4 g2 : Nat) :
    mixedSlabBytes g4 g2 ≤ slabBytesQ4 (g4 + g2) := by
  unfold mixedSlabBytes slabBytesQ4 slabBytesQ2 q4GroupBytes q2GroupBytes
  unfold q4PackedPerGroup q2PackedPerGroup f16ScaleBytesPerGroup
  omega

theorem mixed_slab_additive (a4 a2 b4 b2 : Nat) :
    mixedSlabBytes (a4 + b4) (a2 + b2) =
      mixedSlabBytes a4 a2 + mixedSlabBytes b4 b2 := by
  unfold mixedSlabBytes slabBytesQ4 slabBytesQ2 q4GroupBytes q2GroupBytes
  unfold q4PackedPerGroup q2PackedPerGroup f16ScaleBytesPerGroup
  omega

theorem q4_packed_bits_per_group : q4PackedPerGroup * 8 = groupSize * 4 := by decide
theorem q2_packed_bits_per_group : q2PackedPerGroup * 8 = groupSize * 2 := by decide

#print axioms q4_group_bytes_exact
#print axioms q2_group_bytes_exact
#print axioms q2_strictly_smaller_than_q4
#print axioms mixed_slab_bounded_by_all_q4
#print axioms mixed_slab_additive
#print axioms q4_packed_bits_per_group
#print axioms q2_packed_bits_per_group

end TVQuantBudget
