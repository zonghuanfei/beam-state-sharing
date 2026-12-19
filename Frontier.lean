import Std
/- Finite-depth ancestor arguments. No assumptions about floating-point
   rounding, time, CUDA execution or the implementation of a warp ballot. -/
namespace Frontier
variable {I : Type}

/-- An equal later node ID implies an equal ancestor at each earlier depth. -/
def Nested (id : I → Nat → Nat) : Prop :=
  ∀ i j a b, a ≤ b → id i b = id j b → id i a = id j a

def Shared (id : I → Nat → Nat) (i : I) (k d : Nat) : Prop :=
  ∀ j, id i k = id j k → id i d = id j d

theorem matchingMasks {id : I → Nat → Nat} (hn : Nested id)
    (i : I) (k d : Nat) (hk : k ≤ d) :
    Shared id i k d ↔ ∀ j, (id i k = id j k ↔ id i d = id j d) := by
  constructor
  · intro h j
    exact ⟨h j, hn i j k d hk⟩
  · intro h j e
    exact (h j).mp e

theorem sharedBefore {id : I → Nat → Nat} (hn : Nested id)
    (i : I) (k d t : Nat) (ht : t ≤ d) (hd : Shared id i k d) :
    Shared id i k t := by
  intro j e
  exact hn i j t d ht (hd j e)

theorem sameChoiceDomain {id : I → Nat → Nat} (i j : I) (k d : Nat)
    (h : id i k = id j k) : Shared id i k d ↔ Shared id j k d := by
  constructor
  · intro f a ha
    exact (f j h).symm.trans (f a (h.trans ha))
  · intro f a ha
    exact (f i h.symm).symm.trans (f a (h.symm.trans ha))

def scan (test : Nat → Bool) : Nat → Nat
  | 0 => 0
  | n+1 => if test (n+1) then n+1 else scan test n

theorem scanIsMax (test : Nat → Bool) (h0 : test 0 = true) (n : Nat) :
    scan test n ≤ n ∧ test (scan test n) = true ∧
    ∀ d, d ≤ n → test d = true → d ≤ scan test n := by
  induction n with
  | zero =>
    simp [scan,h0]
  | succ m ih =>
    cases h : test (m+1) with
    | true =>
      rw [scan, ite_eq_left h]
      exact ⟨Nat.le_refl _, h, fun _ hl _ => hl⟩
    | false =>
      have hne : test (m+1) ≠ true := by simp [h]
      rw [scan, ite_eq_right hne]
      refine ⟨Nat.le.step ih.1, ih.2.1, ?_⟩
      intro d le ok
      have neq : d ≠ m+1 := by
        intro eq
        rw [eq] at ok
        exact hne ok
      exact ih.2.2 d (by omega) ok

/-- Equal-depth groups and one checkpoint per group are fixed. Every
    admissible extension leaves at least as much replay on each descendant. -/
theorem bestExtension (id : I → Nat → Nat) (i : I) (k : Nat)
    (test : Nat → Bool) (ht : ∀ d, test d = true ↔ Shared id i k (k+d))
    (e later : Nat) (he : e ≤ k) (hs : Shared id i k (k+e)) :
    Shared id i k (k+scan test k) ∧
    k+later-scan test k ≤ k+later-e := by
  have h0 : test 0 = true := (ht 0).mpr (by intro j hj; exact hj)
  have h := scanIsMax test h0 k
  have hle := h.2.2 e he ((ht e).mpr hs)
  exact ⟨(ht _).mp h.2.1, by omega⟩

/-- Local grouping identity. Readers arrive from child subtrees, each
    leaving at most one unpaired reader. -/
theorem pairCount (n pairs leftover : Nat)
    (hn : n = 2*pairs + leftover) (hl : leftover ≤ 1) :
    pairs = n/2 ∧ pairs + leftover = (n+1)/2 ∧
    ∀ other, 2*other ≤ n → other ≤ pairs := by
  constructor
  · omega
  constructor
  · omega
  intro other limit
  omega

/-- At each tree edge, pairing removes at most floor(n/2) replays.
    If every edge attains that bound, any nonnegative edge prices agree. -/
theorem weighted (n cost exactPairs other : Nat → Nat) (edges : List Nat)
    (h : ∀ a, exactPairs a = n a / 2) (g : ∀ a, 2*other a ≤ n a) :
    (edges.map (fun a => cost a * (n a - exactPairs a))).sum ≤
    (edges.map (fun a => cost a * (n a - other a))).sum := by
  induction edges with
  | nil => exact Nat.le_refl _
  | cons a tail ih =>
    simp only [List.map_cons,List.sum_cons]
    have x := h a
    have y := g a
    exact Nat.add_le_add (Nat.mul_le_mul_left (cost a) (by omega)) ih

end Frontier
