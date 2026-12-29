import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
/-!
# 暗牌时的看人成分
单轮模型。暗手 θ 的概率为 ν，同桌三家合起来以 `K t θ m` 的概率做出公开行为 m，自己据此行动得 `Y a θ m`。
换桌只通过公开行为影响自己。
-/
open Finset
namespace Signal
variable {P T Θ M : Type} [Fintype Θ] [Fintype M]

noncomputable def U (ν : Θ → ℝ) (K : T → Θ → M → ℝ) (Y : P → Θ → M → ℝ) (a : P) (t : T) : ℝ :=
  ∑ θ, ν θ * ∑ m, K t θ m * Y a θ m

/-- 两桌的公开行为，在相同暗手下平均差多少。 -/
noncomputable def far (ν : Θ → ℝ) (K : T → Θ → M → ℝ) (s t : T) : ℝ := ∑ θ, ν θ * ∑ m, |K t θ m - K s θ m|

/-- **看人成分 ≤ 打法差别 × 公开行为的差别**。同样的暗手下，两桌的公开行为越像，看人成分越小。 -/
theorem nonlinear_le (ν : Θ → ℝ) (K : T → Θ → M → ℝ) (Y : P → Θ → M → ℝ) (hν : ∀ θ, 0 ≤ ν θ)
    (a b : P) (B : ℝ) (hB : ∀ θ m, |Y b θ m - Y a θ m| ≤ B) (s t : T) :
    |(U ν K Y b t - U ν K Y a t) - (U ν K Y b s - U ν K Y a s)| ≤ B * far ν K s t := by
  have e : (U ν K Y b t - U ν K Y a t) - (U ν K Y b s - U ν K Y a s) =
      ∑ θ, ν θ * ∑ m, (K t θ m - K s θ m) * (Y b θ m - Y a θ m) := by
    simp only [U, ← sum_sub_distrib, ← mul_sub]
    refine sum_congr rfl fun θ _ => ?_
    congr 1; refine sum_congr rfl fun m _ => ?_; ring
  rw [e, far, mul_sum]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun θ _ => ?_)
  rw [abs_mul, abs_of_nonneg (hν θ), mul_left_comm]
  refine mul_le_mul_of_nonneg_left ?_ (hν θ)
  rw [mul_sum]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun m _ => ?_)
  rw [abs_mul, mul_comm]
  exact mul_le_mul_of_nonneg_right (hB θ m) (abs_nonneg _)
end Signal
#print axioms Signal.nonlinear_le
