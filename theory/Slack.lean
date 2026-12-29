import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
/-!
# 哪些局面才需要看人
同一个局面，我选 a，之后对手应对 x，牌是 θ（我看不见，概率 ν θ，与同桌是谁无关）。
`K t a θ x`：第 t 桌的对手看着自己的牌选 x 的概率。`w a θ x`：我的成绩。
`Good a θ x`：这样应对，对手自己不亏，或只亏一点点。
`S θ`：对手的这些应对之间，对我的影响最多差多少，叫**余地**。
-/
open Finset
namespace Slack
variable {A T Θ X : Type} [Fintype Θ] [Fintype X]

noncomputable def U (ν : Θ → ℝ) (K : T → A → Θ → X → ℝ) (w : A → Θ → X → ℝ) (a : A) (t : T) : ℝ :=
  ∑ θ, ν θ * ∑ x, K t a θ x * w a θ x

/-- 每一桌的对手都只用自己不怎么亏的应对。 -/
structure Sensible (K : T → A → Θ → X → ℝ) (Good : A → Θ → X → Prop) : Prop where
  nonneg : ∀ t a θ x, 0 ≤ K t a θ x
  one : ∀ t a θ, ∑ x, K t a θ x = 1
  good : ∀ t a θ x, K t a θ x ≠ 0 → Good a θ x

/-- 换一桌，同一个选择的成绩至多变"余地"那么多。 -/
theorem shift (ν : Θ → ℝ) (K : T → A → Θ → X → ℝ) (w : A → Θ → X → ℝ) (Good : A → Θ → X → Prop) (S : Θ → ℝ)
    (hν : ∀ θ, 0 ≤ ν θ) (h : Sensible K Good)
    (hS : ∀ a θ x y, Good a θ x → Good a θ y → w a θ x - w a θ y ≤ S θ) (a : A) (s t : T) :
    U ν K w a t - U ν K w a s ≤ ∑ θ, ν θ * S θ := by
  unfold U; rw [← sum_sub_distrib]
  refine sum_le_sum fun θ _ => ?_
  rw [← mul_sub]; refine mul_le_mul_of_nonneg_left ?_ (hν θ)
  have e1 : ∑ x, K t a θ x * w a θ x = ∑ x, ∑ y, K t a θ x * K s a θ y * w a θ x := by
    refine sum_congr rfl fun x _ => ?_
    rw [← sum_mul, ← mul_sum, h.one, mul_one]
  have e2 : ∑ y, K s a θ y * w a θ y = ∑ x, ∑ y, K t a θ x * K s a θ y * w a θ y := by
    rw [sum_comm]; refine sum_congr rfl fun y _ => ?_
    rw [← sum_mul, ← sum_mul, h.one, one_mul]
  have e3 : S θ = ∑ x, ∑ y, K t a θ x * K s a θ y * S θ := by
    simp_rw [← sum_mul, ← mul_sum, h.one, mul_one]; rw [h.one, one_mul]
  rw [e1, e2, e3, ← sum_sub_distrib]
  refine sum_le_sum fun x _ => ?_
  rw [← sum_sub_distrib]; refine sum_le_sum fun y _ => ?_
  rw [← mul_sub]
  by_cases hx : K t a θ x = 0
  · simp [hx]
  by_cases hy : K s a θ y = 0
  · simp [hy]
  exact mul_le_mul_of_nonneg_left (hS a θ x y (h.good _ _ _ _ hx) (h.good _ _ _ _ hy))
    (mul_nonneg (h.nonneg _ _ _ _) (h.nonneg _ _ _ _))

/-- **没有余地的局面不用看人**：在一桌最好的选择，换桌后至多差两倍余地。 -/
theorem regret_le (ν : Θ → ℝ) (K : T → A → Θ → X → ℝ) (w : A → Θ → X → ℝ) (Good : A → Θ → X → Prop) (S : Θ → ℝ)
    (hν : ∀ θ, 0 ≤ ν θ) (h : Sensible K Good)
    (hS : ∀ a θ x y, Good a θ x → Good a θ y → w a θ x - w a θ y ≤ S θ)
    (p : A) (s t : T) (hp : ∀ a, U ν K w a s ≤ U ν K w p s) (a : A) :
    U ν K w a t - U ν K w p t ≤ 2 * ∑ θ, ν θ * S θ := by
  linarith [shift ν K w Good S hν h hS a s t, shift ν K w Good S hν h hS p t s, hp a]

/-- **有余地就可能要看人**：对手不亏的两种应对，一种让 a 比 b 好，一种让 a 比 b 差，
那么存在两桌都不吃亏的对手，使我的最好选择相反。 -/
theorem can_flip (w : A → X → ℝ) (Good : A → X → Prop) [DecidableEq X] [DecidableEq A] (a b : A) (hab : a ≠ b)
    (x y z : X) (gx : Good a x) (gy : Good a y) (gz : Good b z) (h1 : w a y < w b z) (h2 : w b z < w a x) :
    ∃ r : Bool → A → X, (∀ t, Good a (r t a) ∧ Good b (r t b)) ∧
      w b (r true b) < w a (r true a) ∧ w a (r false a) < w b (r false b) := by
  refine ⟨fun t c => if c = a then (if t then x else y) else z, ?_, ?_, ?_⟩
  · intro t; cases t <;> simp [hab.symm, gx, gy, gz]
  · simpa [hab.symm] using h2
  · simpa [hab.symm] using h1
end Slack
#print axioms Slack.regret_le
#print axioms Slack.can_flip
