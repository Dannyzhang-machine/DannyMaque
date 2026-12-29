import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Ring
/-!
# 有能力影响，不等于需要看人
第一部分说明对手和圆点为什么照旧，第二部分在它们照旧时比较圆点到三角的距离。两部分的衔接写在 README，没有形式化。
旧世界：谁都不许打人。新世界：多了打人的动作。明牌、有限步、可含运气。
-/
open Finset
namespace Idle

/-! ## 一、认真赢的人不会用不划算的动作 -/
section
variable {P : Type}

/-- e：旧世界均衡的走法；r：某一家想改成的走法。动作里已经包括打人。 -/
inductive Game (P : Type) where
  | leaf (u : P → ℝ) : Game P
  | chance (k : ℕ) (p : Fin k → ℝ) (c : Fin k → Game P) : Game P
  | node (who : P) (k : ℕ) (e r : Fin k) (c : Fin k → Game P) : Game P

noncomputable def val : Game P → P → ℝ
  | .leaf u, i => u i
  | .chance _ p c, i => ∑ a, p a * val (c a) i
  | .node _ _ e _ c, i => val (c e) i

/-- f 改用 r，其余各家不变。 -/
noncomputable def dev [DecidableEq P] (f : P) : Game P → P → ℝ
  | .leaf u, i => u i
  | .chance _ p c, i => ∑ a, p a * dev f (c a) i
  | .node w _ e r c, i => dev f (c (if w = f then r else e)) i

/-- 只检查一手：以后都照旧，这一手换成任何动作（包括打人）自己都不多得。 -/
def NoProfit : Game P → Prop
  | .leaf _ => True
  | .chance _ p c => (∀ a, 0 ≤ p a) ∧ ∀ a, NoProfit (c a)
  | .node w _ e _ c => (∀ a, val (c a) w ≤ val (c e) w) ∧ ∀ a, NoProfit (c a)

/-- **只查一手就够**：打一下不划算，那么怎么安排一连串打人也不划算，旧均衡仍是均衡。 -/
theorem still_equilibrium [DecidableEq P] (f : P) : ∀ g : Game P, NoProfit g → dev f g f ≤ val g f
  | .leaf _, _ => le_rfl
  | .chance _ p c, h => sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (still_equilibrium f (c a) (h.2 a)) (h.1 a)
  | .node w _ e r c, h => by
      simp only [dev, val]
      by_cases hw : w = f
      · rw [if_pos hw]; exact (still_equilibrium f (c r) (h.2 r)).trans (hw ▸ h.1 r)
      · rw [if_neg hw]; exact still_equilibrium f (c e) (h.2 e)

/-- 与能造成多大影响无关：不论 M 多大，都有打一下能让对方亏 M、却没人会打的游戏。 -/
theorem any_power (M : ℝ) : ∃ g : Game Bool, NoProfit g ∧ val g false = 0 ∧ dev true g false = -M := by
  refine ⟨.node true 2 0 1 ![.leaf fun _ => 0, .leaf fun i => if i then -1 else -M], ⟨?_, ?_⟩, ?_, ?_⟩
  · intro a; fin_cases a <;> simp [val]
  · intro a; fin_cases a <;> simp [NoProfit]
  · simp [val]
  · simp [dev]
end

/-! ## 二、固定一张桌子，圆点到三角变了多少 -/

/-- other：运气或对手，旧世界按 q0，新世界按 q。
mine：自己的决策，e0、e 是圆点在两个世界的走法，b0、b 是最优应对在两个世界的走法。 -/
inductive Table where
  | leaf (u : ℝ) : Table
  | other (k : ℕ) (q0 q : Fin k → ℝ) (c : Fin k → Table) : Table
  | mine (k : ℕ) (e0 e b0 b : Fin k) (c : Fin k → Table) : Table

def pick {α : Type} (new dot : Bool) (e0 e b0 b : α) : α :=
  match new, dot with
  | false, true => e0 | true, true => e | false, false => b0 | true, false => b

noncomputable def score (new dot : Bool) : Table → ℝ
  | .leaf u => u
  | .other _ q0 q c => ∑ a, (if new then q a else q0 a) * score new dot (c a)
  | .mine _ e0 e b0 b c => score new dot (c (pick new dot e0 e b0 b))

/-- 圆点到三角。 -/
noncomputable def dist (new : Bool) (t : Table) : ℝ := score new false t - score new true t

/-- 新世界里一路上真正发生的改变，每次按旧世界的后续计价。 -/
noncomputable def change (dot : Bool) : Table → ℝ
  | .leaf _ => 0
  | .other _ q0 q c => ∑ a, (q a * change dot (c a) + (q a - q0 a) * score false dot (c a))
  | .mine _ e0 e b0 b c => change dot (c (pick true dot e0 e b0 b)) +
      (score false dot (c (pick true dot e0 e b0 b)) - score false dot (c (pick false dot e0 e b0 b)))

theorem score_change (dot : Bool) : ∀ t, score true dot t = score false dot t + change dot t
  | .leaf _ => by simp [score, change]
  | .other _ q0 q c => by
      simp only [score, change, if_true, Bool.false_eq_true, if_false]
      rw [← sum_add_distrib]; refine sum_congr rfl fun a _ => ?_
      rw [score_change dot (c a)]; ring
  | .mine _ e0 e b0 b c => by simp only [score, change]; rw [score_change dot (c _)]; ring

/-- **距离的变化是一个等式**，只由真正发生的改变决定。没走到的局面害人再便宜，也不计入。 -/
theorem dist_change (t : Table) : dist true t = dist false t + (change false t - change true t) := by
  unfold dist; rw [score_change false, score_change true]; ring

/-- 对手和圆点都照旧，并且对着这一桌打一下也不划算；b 是新世界的最优应对。 -/
def Quiet : Table → Prop
  | .leaf _ => True
  | .other _ q0 q c => q = q0 ∧ ∀ a, Quiet (c a)
  | .mine _ e0 e b0 b c => e = e0 ∧ (∀ a, score false false (c a) ≤ score false false (c b0)) ∧
      (∀ a, score true false (c a) ≤ score true false (c b)) ∧ ∀ a, Quiet (c a)

/-- **打人不划算，就等于没有打人这个动作**：圆点到三角一点不变。 -/
theorem idle (t : Table) (h : Quiet t) : dist true t = dist false t := by
  have key : ∀ t, Quiet t → score true false t = score false false t ∧ score true true t = score false true t := by
    intro t; induction t with
    | leaf u => intro _; exact ⟨rfl, rfl⟩
    | other k q0 q c ih =>
        rintro ⟨rfl, h⟩; simp only [score, if_true, Bool.false_eq_true, if_false]
        exact ⟨sum_congr rfl fun a _ => by rw [(ih a (h a)).1], sum_congr rfl fun a _ => by rw [(ih a (h a)).2]⟩
    | mine k e0 e b0 b c ih =>
        rintro ⟨rfl, h0, h1, h⟩; simp only [score, pick]
        refine ⟨le_antisymm ?_ ?_, (ih e (h e)).2⟩
        · rw [(ih b (h b)).1]; exact h0 b
        · rw [← (ih b0 (h b0)).1]; exact h1 b0
  unfold dist; rw [(key t h).1, (key t h).2]

end Idle
#print axioms Idle.still_equilibrium
#print axioms Idle.any_power
#print axioms Idle.dist_change
#print axioms Idle.idle
