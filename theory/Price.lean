import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
/-!
# 害人的价格（不用于正文）
L 按最坏局面取，在小游戏里是无穷大，见 README。正文用 Idle.lean。
任意人数、明牌、有限步、可含运气。`f` 是自己，其余各家按这一桌的习惯打。
`val`：大家都照均衡打的成绩。`play f false`：自己照均衡打（圆点）。`play f true`：自己照应对 r 打（三角）。
`err`：同桌其余各家一路上自己亏掉的总和。
-/
open Finset
namespace Price
variable {P : Type}

/-- 决策点：who 行动，均衡选 e，这一桌的习惯为 q，应对打法为 r（只在自己行动时用到）。 -/
inductive Tree (P : Type) where
  | leaf (u : P → ℝ) : Tree P
  | chance (k : ℕ) (p : Fin k → ℝ) (child : Fin k → Tree P) : Tree P
  | node (who : P) (k : ℕ) (q r : Fin k → ℝ) (e : Fin k) (child : Fin k → Tree P) : Tree P

noncomputable def val : Tree P → P → ℝ
  | .leaf u, i => u i
  | .chance _ p c, i => ∑ a, p a * val (c a) i
  | .node _ _ _ _ e c, i => val (c e) i

/-- 实际出手的概率。 -/
def mix [DecidableEq P] {k : ℕ} (f : P) (s : Bool) (w : P) (q r : Fin k → ℝ) (e a : Fin k) : ℝ :=
  if w = f then (if s then r a else if a = e then 1 else 0) else q a

noncomputable def play [DecidableEq P] (f : P) (s : Bool) : Tree P → ℝ
  | .leaf u => u f
  | .chance _ p c => ∑ a, p a * play f s (c a)
  | .node w _ q r e c => ∑ a, mix f s w q r e a * play f s (c a)

noncomputable def err [DecidableEq P] (f : P) (s : Bool) : Tree P → ℝ
  | .leaf _ => 0
  | .chance _ p c => ∑ a, p a * err f s (c a)
  | .node w _ q r e c => ∑ a, mix f s w q r e a *
      ((if w = f then 0 else val (c e) w - val (c a) w) + err f s (c a))

/-- 概率合法，e 对行动者最优，总和为零。别人想让任何一家亏 x，自己至少要亏 x / L。 -/
def Fair [Fintype P] (f : P) (L : ℝ) : Tree P → Prop
  | .leaf u => ∑ i, u i = 0
  | .chance _ p c => (∀ a, 0 ≤ p a) ∧ ∀ a, Fair f L (c a)
  | .node w _ q r e c => (∀ a, 0 ≤ q a) ∧ ∑ a, q a = 1 ∧ (∀ a, 0 ≤ r a) ∧ ∑ a, r a = 1 ∧
      (∀ a, val (c a) w ≤ val (c e) w) ∧
      (w ≠ f → ∀ a j, j ≠ w → val (c e) j - val (c a) j ≤ L * (val (c e) w - val (c a) w)) ∧
      ∀ a, Fair f L (c a)

theorem val_sum [Fintype P] (f : P) (L : ℝ) : ∀ t : Tree P, Fair f L t → ∑ i, val t i = 0
  | .leaf _, h => h
  | .chance _ p c, h => by
      simp only [val]; rw [sum_comm]
      exact sum_eq_zero fun a _ => by rw [← mul_sum, val_sum f L (c a) (h.2 a), mul_zero]
  | .node _ _ _ _ e c, h => val_sum f L (c e) (h.2.2.2.2.2.2 e)

theorem mix_nonneg [DecidableEq P] {k : ℕ} (f w : P) (s : Bool) (q r : Fin k → ℝ) (e a : Fin k)
    (hq : ∀ a, 0 ≤ q a) (hr : ∀ a, 0 ≤ r a) : 0 ≤ mix f s w q r e a := by
  unfold mix; split_ifs <;> first | exact hr a | exact hq a | norm_num

theorem mix_sum [DecidableEq P] {k : ℕ} (f w : P) (s : Bool) (q r : Fin k → ℝ) (e : Fin k)
    (hq : ∑ a, q a = 1) (hr : ∑ a, r a = 1) : ∑ a, mix f s w q r e a = 1 := by
  unfold mix; split_ifs <;> simp [hq, hr]

/-- 圆点：照均衡打，至多亏掉 L × 同桌的失误。 -/
theorem fixed_loss [Fintype P] [DecidableEq P] (f : P) (L : ℝ) : ∀ t : Tree P, Fair f L t →
    val t f - play f false t ≤ L * err f false t
  | .leaf _, _ => by simp [val, play, err]
  | .chance k p c, h => by
      simp only [val, play, err]; rw [← sum_sub_distrib, mul_sum]
      refine sum_le_sum fun a _ => ?_
      have := mul_le_mul_of_nonneg_left (fixed_loss f L (c a) (h.2 a)) (h.1 a); nlinarith
  | .node w k q r e c, h => by
      obtain ⟨hq, hqs, hr, hrs, _, hp, hc⟩ := h
      simp only [val, play, err]
      have e1 : val (c e) f = ∑ a, mix f false w q r e a * val (c e) f := by
        rw [← sum_mul, mix_sum f w false q r e hqs hrs, one_mul]
      rw [e1, ← sum_sub_distrib, mul_sum]
      refine sum_le_sum fun a _ => ?_
      have m := mix_nonneg f w false q r e a hq hr
      have ih := mul_le_mul_of_nonneg_left (fixed_loss f L (c a) (hc a)) m
      by_cases hw : w = f
      · by_cases ha : a = e
        · subst ha; simp only [hw, if_true] at *; nlinarith
        · simp [mix, hw, ha]
      · have := mul_le_mul_of_nonneg_left (hp hw a f (Ne.symm hw)) m
        simp only [hw, if_false]; nlinarith

/-- 三角：最好的应对也至多多赢 (1 + (n−2)L) × 同桌的失误。 -/
theorem response_gain [Fintype P] [DecidableEq P] (f : P) (L : ℝ) : ∀ t : Tree P, Fair f L t →
    play f true t - val t f ≤ (1 + ((Fintype.card P : ℝ) - 2) * L) * err f true t
  | .leaf _, _ => by simp [val, play, err]
  | .chance k p c, h => by
      simp only [val, play, err]; rw [← sum_sub_distrib, mul_sum]
      refine sum_le_sum fun a _ => ?_
      have := mul_le_mul_of_nonneg_left (response_gain f L (c a) (h.2 a)) (h.1 a); nlinarith
  | .node w k q r e c, h => by
      obtain ⟨hq, hqs, hr, hrs, ho, hp, hc⟩ := h
      simp only [val, play, err]
      have e1 : val (c e) f = ∑ a, mix f true w q r e a * val (c e) f := by
        rw [← sum_mul, mix_sum f w true q r e hqs hrs, one_mul]
      rw [e1, ← sum_sub_distrib, mul_sum]
      refine sum_le_sum fun a _ => ?_
      have m := mix_nonneg f w true q r e a hq hr
      have ih := mul_le_mul_of_nonneg_left (response_gain f L (c a) (hc a)) m
      by_cases hw : w = f
      · have := mul_le_mul_of_nonneg_left (ho a) m
        rw [hw] at this; simp only [hw, if_true] at *; nlinarith
      · have s1 := val_sum f L (c e) (hc e); have s2 := val_sum f L (c a) (hc a)
        have key : val (c a) f - val (c e) f ≤
            (1 + ((Fintype.card P : ℝ) - 2) * L) * (val (c e) w - val (c a) w) := by
          have t0 : ∑ i, (val (c e) i - val (c a) i) = 0 := by rw [sum_sub_distrib, s1, s2, sub_zero]
          rw [← add_sum_erase _ _ (mem_univ f), ← add_sum_erase _ _ (mem_erase.2 ⟨hw, mem_univ w⟩)] at t0
          have t1 : ∑ i ∈ (univ.erase f).erase w, (val (c e) i - val (c a) i) ≤
              ∑ _i ∈ (univ.erase f).erase w, L * (val (c e) w - val (c a) w) :=
            sum_le_sum fun i hi => hp hw a i (ne_of_mem_erase hi)
          have cd : (((univ.erase f).erase w).card : ℝ) = (Fintype.card P : ℝ) - 2 := by
            have h1 := card_erase_add_one (mem_erase.2 ⟨hw, mem_univ w⟩ : w ∈ univ.erase f)
            have h2 := card_erase_add_one (mem_univ f)
            have h3 : ((univ.erase f).erase w).card + 2 = Fintype.card P := by
              rw [← card_univ]; omega
            rw [← h3]; push_cast; ring
          rw [sum_const, nsmul_eq_mul, cd] at t1; nlinarith
        have := mul_le_mul_of_nonneg_left key m
        simp only [hw, if_false]; nlinarith

/-- **距离的上界**：圆点到三角 ≤ L × 同桌失误 + (1 + (n−2)L) × 同桌失误。
害人要付代价（L 有限）而且同桌打得好（失误小）时，一个打法到哪桌都接近最好。 -/
theorem distance [Fintype P] [DecidableEq P] (f : P) (L : ℝ) (t : Tree P) (h : Fair f L t) :
    play f true t - play f false t ≤
      L * err f false t + (1 + ((Fintype.card P : ℝ) - 2) * L) * err f true t := by
  linarith [fixed_loss f L t h, response_gain f L t h]

/-- **免费害人的反例**：第三家怎么选自己都不亏，却专打走 0 号路的人。同桌失误为 0，距离却是 1。 -/
noncomputable def king : Tree (Fin 3) :=
  .node 0 2 ![1, 0] ![0, 1] 0
    ![.node 2 2 ![0, 1] ![1, 0] 0 ![.leaf ![0, 0, 0], .leaf ![-1, 1, 0]], .leaf ![0, 0, 0]]

theorem king_free : err 0 false king = 0 ∧ err 0 true king = 0 ∧
    play 0 true king - play 0 false king = 1 := by
  refine ⟨?_, ?_, ?_⟩ <;> simp [king, err, play, val, mix, Fin.sum_univ_two]
end Price
#print axioms Price.distance
#print axioms Price.king_free
