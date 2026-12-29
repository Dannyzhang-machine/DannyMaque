import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
/-!
# 可行域的形状
四人、座位轮换对称、总和为零。`u a b c d`：自己打 a，下家、对家、上家打 b、c、d 时自己的成绩。
自己换打法时三家对手总是同样变化，在图上就是可行域为一条竖线。
-/
namespace Reach
variable {P : Type}

structure Game (P : Type) where
  u : P → P → P → P → ℝ
  zero : ∀ a b c d, u a b c d + u b c d a + u c d a b + u d a b c = 0

/-- 每一桌都是竖线：自己从 a 换成 a'，下家、对家、上家的变化相同。 -/
def Vertical (g : Game P) : Prop := ∀ a a' b c d,
  g.u b c d a' - g.u b c d a = g.u c d a' b - g.u c d a b ∧
  g.u c d a' b - g.u c d a b = g.u d a' b c - g.u d a b c

/-- 成绩 = 自己的实力 − 三家实力的平均。 -/
def Rated (g : Game P) : Prop := ∃ f : P → ℝ, ∀ a b c d, g.u a b c d = f a - (f b + f c + f d) / 3

theorem rated_vertical (g : Game P) (h : Rated g) : Vertical g := by
  obtain ⟨f, h⟩ := h; intro a a' b c d; simp only [h]; constructor <;> ring

/-- 两家之差与第三家怎么打无关。 -/
theorem pair_free (g : Game P) (h : Vertical g) (a b c d c' d' : P) :
    g.u a b c d - g.u b c d a = g.u a b c' d' - g.u b c' d' a := by
  have h1 := h c c' d a b; have h2 := h d d' a b c'; linarith [h1.1, h1.2, h2.1, h2.2]

theorem opp_free (g : Game P) (h : Vertical g) (a b c d b' d' : P) :
    g.u a b c d - g.u c d a b = g.u a b' c d' - g.u c d' a b' := by
  have h1 := h b b' c d a; have h2 := h d d' a b' c; linarith [h1.1, h1.2, h2.1, h2.2]

/-- **形状定理**：每一桌的可行域都是竖线 ⇔ 一个实力分足以说明所有成绩。 -/
theorem vertical_iff_rated (g : Game P) [Nonempty P] : Vertical g ↔ Rated g := by
  refine ⟨fun h => ?_, rated_vertical g⟩
  obtain ⟨o⟩ := ‹Nonempty P›
  -- 邻座之差 A x y 与隔座之差 B x z，都只由这两家决定
  let A := fun x y => g.u x y o o - g.u y o o x
  let B := fun x y => g.u x o y o - g.u y o x o
  have hA : ∀ a b c d, g.u a b c d - g.u b c d a = A a b := fun a b c d => pair_free g h a b c d o o
  have hB : ∀ a b c d, g.u a b c d - g.u c d a b = B a c := fun a b c d => opp_free g h a b c d o o
  clear_value A B
  have hAA : ∀ a b c, A a b + A b c = B a c := fun a b c => by
    have := hA a b c o; have := hA b c o a; have := hB a b c o; linarith
  have hBB : ∀ a c, B a c = - B c a := fun a c => by
    have := hB a o c o; have := hB c o a o; linarith
  have cyc : ∀ a b c d, A a b + A b c + A c d + A d a = 0 := fun a b c d => by
    have := hA a b c d; have := hA b c d a; have := hA c d a b; have := hA d a b c; linarith
  have e0 : A o o = 0 := by have := cyc o o o o; linarith
  have eA : ∀ a b, A a b = B a o - B b o := fun a b => by
    have h1 := hAA a b o; have h2 := hAA b o o; linarith
  refine ⟨fun x => 3 / 4 * B x o, fun a b c d => ?_⟩
  have z := g.zero a b c d
  have h1 := hA a b c d; have h2 := hA b c d a; have h3 := hA c d a b
  rw [eA] at h1 h2 h3; beta_reduce; linarith
end Reach
#print axioms Reach.vertical_iff_rated
