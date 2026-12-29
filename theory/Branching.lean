import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
/-!
# 分叉训练能逼近到哪里
对手固定，至多还有 n 次决策。每一轮在每个局面试遍各种走法，之后照旧打法打完，选出的走法离最好的至多差 d。
-/
open Finset
namespace Branching
variable {S A : Type}

structure Process (S A : Type) where
  k : ℕ
  pr : S → A → Fin k → ℝ
  nx : S → A → Fin k → S
  nonneg : ∀ s a i, 0 ≤ pr s a i
  one : ∀ s a, ∑ i, pr s a i = 1
  pay : S → ℝ

def next (g : Process S A) (v : S → ℝ) (s : S) (a : A) : ℝ := ∑ i, g.pr s a i * v (g.nx s a i)

/-- 还剩 n 次决策时，照 p 打的期望成绩。 -/
def value (g : Process S A) (p : ℕ → S → A) : ℕ → S → ℝ
  | 0, s => g.pay s
  | n + 1, s => next g (value g p n) s (p n s)

/-- 从旧打法 p 分叉一轮得到 u，每处误差至多 d。 -/
def Sweep (g : Process S A) (p u : ℕ → S → A) (d : ℝ) : Prop :=
  ∀ n s a, next g (value g p n) s a ≤ next g (value g p n) s (u n s) + d

theorem next_le (g : Process S A) (v w : S → ℝ) (b : ℝ) (h : ∀ s, v s ≤ w s + b) (s : S) (a : A) :
    next g v s a ≤ next g w s a + b := by
  have : next g w s a + b = ∑ i, g.pr s a i * (w (g.nx s a i) + b) := by
    simp only [next, mul_add, sum_add_distrib, ← sum_mul, g.one, one_mul]
  rw [this]; exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (h _) (g.nonneg s a i)

/-- 一轮分叉至多退步 n·d。 -/
theorem one_sweep (g : Process S A) (p u : ℕ → S → A) (d : ℝ) (h : Sweep g p u d) :
    ∀ n s, value g p n s ≤ value g u n s + n * d
  | 0, s => by simp [value]
  | n + 1, s => by
      have h1 := h n s (p n s); have h2 := next_le g _ _ _ (one_sweep g p u d h n) s (u n s)
      simp only [value]; push_cast; linarith

/-- **逼近定理**：分叉 t ≥ n 轮后，离最优至多 n(n+1)/2 · d。d = 0 时 n 轮就到最优。 -/
theorem after_sweeps (g : Process S A) (p : ℕ → ℕ → S → A) (d : ℝ) (h : ∀ t, Sweep g (p t) (p (t + 1)) d)
    (q : ℕ → S → A) : ∀ n t, n ≤ t → ∀ s, value g q n s ≤ value g (p t) n s + n * (n + 1) / 2 * d
  | 0, _, _, s => by simp [value]
  | n + 1, 0, ht, _ => by omega
  | n + 1, t + 1, ht, s => by
      have h1 := next_le g _ _ _ (after_sweeps g p d h q n t (by omega)) s (q n s)
      have h2 := h t n s (q n s)
      have h3 := next_le g _ _ _ (one_sweep g _ _ d (h t) n) s (p (t + 1) n s)
      simp only [value]; push_cast; linarith
end Branching
#print axioms Branching.after_sweeps
