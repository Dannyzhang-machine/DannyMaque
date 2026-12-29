import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
/-!
# 刻度的反例和等式
主定理在 Curve.lean。
`U a t`：打法 a 坐进第 t 桌（三家对手固定）的期望成绩。
看人成分 `I a b s t`：从 a 换成 b 的好处，在 t 桌比在 s 桌多出多少。
-/
namespace Scale
variable {P T : Type}

def I (U : P → T → ℝ) (a b : P) (s t : T) : ℝ := (U b t - U a t) - (U b s - U a s)

/-- 可加：成绩 = 打法的实力 + 桌子的影响。 -/
def Additive (U : P → T → ℝ) : Prop := ∃ (f : P → ℝ) (c : T → ℝ), ∀ a t, U a t = f a + c t
/-- 次序不变：在一桌不输给对方，在哪桌都不输给对方。 -/
def SameOrder (U : P → T → ℝ) : Prop := ∀ a b s t, U a s ≤ U b s → U a t ≤ U b t
/-- 共同的最优打法。 -/
def CommonBest (U : P → T → ℝ) : Prop := ∃ p, ∀ t a, U a t ≤ U p t

/-! ## 三个性质互不相同 -/

theorem additive_iff [Nonempty P] [Nonempty T] (U : P → T → ℝ) :
    Additive U ↔ ∀ a b s t, I U a b s t = 0 := by
  constructor
  · rintro ⟨f, c, h⟩ a b s t; simp only [I, h]; ring
  · intro h
    obtain ⟨o⟩ := ‹Nonempty P›; obtain ⟨r⟩ := ‹Nonempty T›
    refine ⟨fun a => U a r, fun t => U o t - U o r, fun a t => ?_⟩
    have := h o a r t; unfold I at this; beta_reduce; linarith

/-- 反过来不行：次序不变，但不可加。 -/
theorem order_not_additive : ∃ U : Bool → Bool → ℝ, SameOrder U ∧ ¬ Additive U := by
  refine ⟨fun a t => if a then (if t then 2 else 1) else 0, ?_, ?_⟩
  · intro a b s t; cases a <;> cases b <;> cases s <;> cases t <;> norm_num
  · intro h; have := (additive_iff _).1 h false true false true; norm_num [I] at this

/-- 反过来不行：有共同的最优打法，但较弱的两个打法会互换次序。 -/
theorem best_not_order : ∃ U : Option Bool → Bool → ℝ, CommonBest U ∧ ¬ SameOrder U := by
  refine ⟨fun a t => match a with | none => 2 | some b => if b = t then 1 else 0, ⟨none, ?_⟩, ?_⟩
  · intro t a; rcases a with _ | b
    · exact le_refl _
    · cases b <;> cases t <;> norm_num
  · intro h; have := h (some true) (some false) false true; norm_num at this

/-! ## 针对的好处 -/

/-- **两桌互换**：各桌的最优打法互换桌子，两边亏的加起来正好等于这两个打法之间的看人成分。 -/
theorem swap_loss (U : P → T → ℝ) (p q : P) (s t : T) (hp : ∀ a, U a s ≤ U p s) (hq : ∀ a, U a t ≤ U q t) :
    0 ≤ U q t - U p t ∧ 0 ≤ U p s - U q s ∧ (U q t - U p t) + (U p s - U q s) = I U p q s t := by
  refine ⟨by linarith [hq p], by linarith [hp q], by unfold I; ring⟩

/-- **盲区**：参赛的打法之间完全可加，场外仍可以有针对打法，使任何一个打法都做不到到哪桌都最好。 -/
theorem blind_spot : ∃ U : Bool ⊕ Bool → Bool → ℝ,
    (∀ a b s t, I U (.inl a) (.inl b) s t = 0) ∧ ¬ CommonBest U := by
  refine ⟨fun a t => match a with | .inl b => if b then 1 else 0 | .inr b => if b = t then 5 else 0, ?_, ?_⟩
  · intro a b s t; simp [I]
  · rintro ⟨p, h⟩; have h1 := h true (.inr true); have h2 := h false (.inr false)
    rcases p with p | p <;> cases p <;> norm_num at h1 h2

end Scale
#print axioms Scale.additive_iff
#print axioms Scale.order_not_additive
#print axioms Scale.best_not_order
#print axioms Scale.swap_loss
#print axioms Scale.blind_spot
