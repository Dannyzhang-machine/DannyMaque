import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
/-!
# 三个性质合成一条曲线
`U a t`：打法 a 在第 t 桌的期望成绩。
`Within U B δ y`：B 里的打法 b 只要在某桌领先 a 至少 δ，换到任何一桌至多反亏 y。
对每个 δ 取最小的 y，就是**换桌曲线** L(δ)。
-/
namespace Curve
variable {P T : Type}

def Within (U : P → T → ℝ) (B : P → Prop) (δ y : ℝ) : Prop :=
  ∀ a b s t, B b → δ ≤ U b s - U a s → U a t - U b t ≤ y
def All : P → Prop := fun _ => True

def Additive (U : P → T → ℝ) : Prop := ∃ (f : P → ℝ) (c : T → ℝ), ∀ a t, U a t = f a + c t
def SameOrder (U : P → T → ℝ) : Prop := ∀ a b s t, U a s ≤ U b s → U a t ≤ U b t
def CommonBest (U : P → T → ℝ) : Prop := ∃ p, ∀ t a, U a t ≤ U p t

/-! ## 合并 -/

/-- 换桌时打法差距至多变 κ ⇔ 整条曲线不高于 κ − δ。 -/
theorem change_iff (U : P → T → ℝ) (κ : ℝ) :
    (∀ a b s t, (U b s - U a s) - (U b t - U a t) ≤ κ) ↔ ∀ δ, Within U All δ (κ - δ) := by
  constructor
  · intro h δ a b s t _ hd; linarith [h a b s t]
  · intro h a b s t; linarith [h _ a b s t trivial le_rfl]

/-- **三合一**。可加看整条曲线，次序不变看 δ = 0 这一点，共同最优打法看同一点但只问最好的那个打法。 -/
theorem three_in_one [Nonempty P] [Nonempty T] (U : P → T → ℝ) :
    (Additive U ↔ ∀ δ, Within U All δ (-δ)) ∧
    (SameOrder U ↔ Within U All 0 0) ∧
    (CommonBest U ↔ ∃ p s, (∀ a, U a s ≤ U p s) ∧ Within U (· = p) 0 0) := by
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
  · rintro ⟨f, c, h⟩ δ a b s t _ hd; simp only [h] at *; linarith
  · intro h
    obtain ⟨o⟩ := ‹Nonempty P›; obtain ⟨r⟩ := ‹Nonempty T›
    refine ⟨fun a => U a r, fun t => U o t - U o r, fun a t => ?_⟩
    have h1 := h _ o a r t trivial le_rfl; have h2 := h _ a o r t trivial le_rfl
    beta_reduce; linarith
  · intro h a b s t _ hd; linarith [h a b s t (by linarith)]
  · intro h a b s t hd; linarith [h a b s t trivial (by linarith)]
  · rintro ⟨p, h⟩; obtain ⟨r⟩ := ‹Nonempty T›
    exact ⟨p, r, h r, fun a b _ t hb _ => by subst hb; linarith [h t a]⟩
  · rintro ⟨p, s, hp, h⟩; exact ⟨p, fun t a => by linarith [h a p s t rfl (by linarith [hp a])]⟩

/-- **G ≤ F ≤ I**。F = L(0)。在家最好的打法换桌至多亏 F，F 又不超过差距的最大变化 I。 -/
theorem nested (U : P → T → ℝ) :
    (∀ F, Within U All 0 F → ∀ p s, (∀ a, U a s ≤ U p s) → ∀ t a, U a t - U p t ≤ F) ∧
    (∀ I, (∀ a b s t, (U b s - U a s) - (U b t - U a t) ≤ I) → Within U All 0 I) := by
  refine ⟨fun F h p s hp t a => h a p s t trivial (by linarith [hp a]), fun I h => ?_⟩
  have := (change_iff U I).1 h 0; rwa [sub_zero] at this

/-- 训练没到顶也一样读：在家离最优 ε，换桌至多亏 L(−ε)。 -/
theorem trained (U : P → T → ℝ) (ε y : ℝ) (h : Within U All (-ε) y) (p : P) (s : T)
    (near : ∀ a, U a s ≤ U p s + ε) (t : T) (a : P) : U a t - U p t ≤ y :=
  h a p s t trivial (by linarith [near a])

/-! ## 测量误差 -/

/-- **误差界**：每个差距至多测错 η，真曲线就不高于测得的曲线左移 η、上移 η。 -/
theorem measured (U V : P → T → ℝ) (B : P → Prop) (η δ y : ℝ)
    (err : ∀ a b t, |(V b t - V a t) - (U b t - U a t)| ≤ η) (h : Within V B (δ - η) y) :
    Within U B δ (y + η) := by
  intro a b s t hb hd
  have h1 := abs_le.1 (err a b s); have h2 := abs_le.1 (err a b t)
  linarith [h a b s t hb (by linarith [h1.1]), h2.2]

/-- 反方向同样成立，所以真曲线夹在两条之间：L̂(δ+η) − η ≤ L(δ) ≤ L̂(δ−η) + η。 -/
theorem sandwich (U V : P → T → ℝ) (B : P → Prop) (η δ : ℝ)
    (err : ∀ a b t, |(V b t - V a t) - (U b t - U a t)| ≤ η) :
    (∀ y, Within V B (δ - η) y → Within U B δ (y + η)) ∧
    (∀ y, Within U B δ y → Within V B (δ + η) (y + η)) := by
  refine ⟨fun y => measured U V B η δ y err, fun y h => ?_⟩
  refine measured V U B η (δ + η) y (fun a b t => ?_) (by rwa [add_sub_cancel_right])
  rw [abs_sub_comm]; exact err a b t

/-- **漏测的打法**：每个打法都有一个测过的打法，在每桌成绩相差至多 ρ，曲线就再左移、上移 2ρ。 -/
theorem unseen (U : P → T → ℝ) (Q : P → Prop) (ρ δ y : ℝ)
    (cover : ∀ a, ∃ q, Q q ∧ ∀ t, |U a t - U q t| ≤ ρ)
    (h : ∀ a b s t, Q a → Q b → δ - 2 * ρ ≤ U b s - U a s → U a t - U b t ≤ y) :
    Within U All δ (y + 2 * ρ) := by
  intro a b s t _ hd
  obtain ⟨a', qa, ha⟩ := cover a; obtain ⟨b', qb, hb⟩ := cover b
  have h1 := abs_le.1 (ha s); have h2 := abs_le.1 (hb s)
  have h3 := abs_le.1 (ha t); have h4 := abs_le.1 (hb t)
  linarith [h a' b' s t qa qb (by linarith [h1.1, h2.2]), h3.2, h4.1]

/-- **左移去不掉**：误差再小，只读 δ = 0 一点也可能从 0 跳到 1。所以要报曲线，不能只报"翻没翻"。 -/
theorem jump (η : ℝ) (hη : 0 < η) : ∃ U V : Bool → Bool → ℝ,
    (∀ a b t, |(V b t - V a t) - (U b t - U a t)| ≤ η) ∧
    Within U All 0 0 ∧ ∀ y, Within V All 0 y → 1 ≤ y := by
  refine ⟨fun a t => if a then (if t then 1 else η) else 0, fun a t => if a then (if t then 1 else 0) else 0, ?_, ?_, ?_⟩
  · intro a b t; cases a <;> cases b <;> cases t <;> simp [abs_of_pos hη, hη.le]
  · intro a b s t _ hd; cases a <;> cases b <;> cases s <;> cases t <;> simp at hd ⊢ <;> linarith
  · intro y h; have := h true false false true trivial (by simp); simpa using this
end Curve
#print axioms Curve.change_iff
#print axioms Curve.three_in_one
#print axioms Curve.nested
#print axioms Curve.trained
#print axioms Curve.sandwich
#print axioms Curve.unseen
#print axioms Curve.jump
