/-
  Model-count preservation for two optional grounder refinements.

  This module mechanizes the soundness of two of the three optional grounding
  refinements documented in the paper appendix ("Three optional refinements"):

    (i)  domain/range typing -- a role atom that the declared domain/range
         forces false is pruned; and
    (ii) equality-skip -- the equality sub-theory is dropped on an ontology with
         no nominals, number restrictions, or functional roles.

  Both are instances of ONE fact about weighted model counting (`WMC`): the count
  factorizes over a partition of the atoms into independent blocks
  (`wmc_split`), and a block whose sub-theory has a *unique* satisfying
  assignment contributes a single constant factor (`wmc_unique`).  Hence:

    * pruning forced-false atoms (block unique-model = all-false) and
    * skipping an independent, uniquely-satisfiable equality theory
      (block unique-model = the unique-name-default `≈` assignment)

  change the `WMC` only by a positive constant -- leaving the model count
  EXACT (`wmc_card_preserved`) and the training objective `-log WMC` shifted by a
  constant whose gradient is zero (`wmc_log_offset`).

  Nothing here is open-world specific; the lemmas are pure statements about the
  propositional theory the grounder emits and the WMC the circuit computes, so
  they hold for any grounding that prunes entailed-false atoms or drops an
  independent uniquely-satisfiable block.
-/
import Mathlib

open Finset BigOperators

namespace GroundingRefinements

/-- A propositional assignment over an atom set `α` is a map `α → Bool`. -/
abbrev Assignment (α : Type*) := α → Bool

/-- Weighted model count of the theory whose models are `m` (a Boolean predicate
on assignments), under per-atom literal weights `w`.  Equals
`∑_σ [m σ] ∏_a w a (σ a)`; with `w ≡ 1` it is the number of models. -/
def WMC {α : Type*} [Fintype α] [DecidableEq α]
    (m : Assignment α → Bool) (w : α → Bool → ℝ) : ℝ :=
  ∑ σ : Assignment α, if m σ = true then ∏ a, w a (σ a) else 0

/-- Bookkeeping: an `if (p && q)` over a product of weights splits into the
product of the two single-block `if`s. -/
private lemma ite_and_mul (p q : Bool) (A B : ℝ) :
    (if (p && q) = true then A * B else 0)
      = (if p = true then A else 0) * (if q = true then B else 0) := by
  cases p <;> cases q <;> simp

/-- **WMC factorizes over an independent partition of the atoms.**
When the atoms split as `Core ⊕ Extra`, the model predicate is the conjunction
of a `Core`-only predicate and an `Extra`-only predicate, and the weights are
independent, the WMC is the product of the two block WMCs. -/
theorem wmc_split {Core Extra : Type*}
    [Fintype Core] [DecidableEq Core] [Fintype Extra] [DecidableEq Extra]
    (mC : Assignment Core → Bool) (mE : Assignment Extra → Bool)
    (wC : Core → Bool → ℝ) (wE : Extra → Bool → ℝ) :
    WMC (α := Core ⊕ Extra)
        (fun σ => mC (fun c => σ (Sum.inl c)) && mE (fun e => σ (Sum.inr e)))
        (Sum.elim wC wE)
      = WMC mC wC * WMC mE wE := by
  unfold WMC
  rw [Fintype.sum_equiv (Equiv.sumArrowEquivProdArrow Core Extra Bool)
        _
        (fun p : Assignment Core × Assignment Extra =>
          if (mC p.1 && mE p.2) = true
          then (∏ c, wC c (p.1 c)) * (∏ e, wE e (p.2 e)) else 0)
        (by
          intro σ
          have h1 : ((Equiv.sumArrowEquivProdArrow Core Extra Bool) σ).1
              = fun c => σ (Sum.inl c) :=
            funext fun c => Equiv.sumArrowEquivProdArrow_apply_fst σ c
          have h2 : ((Equiv.sumArrowEquivProdArrow Core Extra Bool) σ).2
              = fun e => σ (Sum.inr e) :=
            funext fun e => Equiv.sumArrowEquivProdArrow_apply_snd σ e
          simp only [h1, h2, Fintype.prod_sum_type, Sum.elim_inl, Sum.elim_inr])]
  rw [Fintype.sum_prod_type, Finset.sum_mul_sum]
  refine Finset.sum_congr rfl (fun σc _ => ?_)
  refine Finset.sum_congr rfl (fun σe _ => ?_)
  exact ite_and_mul _ _ _ _

/-- A block whose sub-theory has a UNIQUE satisfying assignment `τ` has WMC equal
to the single weight product `∏ e, wE e (τ e)`. -/
theorem wmc_unique {Extra : Type*} [Fintype Extra] [DecidableEq Extra]
    (mE : Assignment Extra → Bool) (wE : Extra → Bool → ℝ) (τ : Assignment Extra)
    (huniq : ∀ σ, mE σ = true ↔ σ = τ) :
    WMC mE wE = ∏ e, wE e (τ e) := by
  unfold WMC
  rw [Finset.sum_eq_single τ
        (fun b _ hb => by rw [if_neg]; intro h; exact hb ((huniq b).mp h))
        (fun h => absurd (Finset.mem_univ τ) h)]
  rw [if_pos ((huniq τ).mpr rfl)]

/-- **Unifying factor lemma.**  If `Core` and `Extra` are independent and the
`Extra` block has a unique model `τ`, the full WMC is the core WMC times the
constant `∏ e, wE e (τ e)`. -/
theorem wmc_factor {Core Extra : Type*}
    [Fintype Core] [DecidableEq Core] [Fintype Extra] [DecidableEq Extra]
    (mC : Assignment Core → Bool) (mE : Assignment Extra → Bool)
    (wC : Core → Bool → ℝ) (wE : Extra → Bool → ℝ) (τ : Assignment Extra)
    (huniq : ∀ σ, mE σ = true ↔ σ = τ) :
    WMC (α := Core ⊕ Extra)
        (fun σ => mC (fun c => σ (Sum.inl c)) && mE (fun e => σ (Sum.inr e)))
        (Sum.elim wC wE)
      = WMC mC wC * ∏ e, wE e (τ e) := by
  rw [wmc_split mC mE wC wE, wmc_unique mE wE τ huniq]

/-- **Refinement (i): domain/range typing.**
The pruned role atoms (block `Extra`) are entailed false by the declared
domain/range, so the unrefined theory factors with an all-false `Extra` block.
Its WMC is the refined-core WMC times the constant `∏ e, wE e false`. -/
theorem wmc_prune_forcedFalse {Core Extra : Type*}
    [Fintype Core] [DecidableEq Core] [Fintype Extra] [DecidableEq Extra]
    (mC : Assignment Core → Bool) (mE : Assignment Extra → Bool)
    (wC : Core → Bool → ℝ) (wE : Extra → Bool → ℝ)
    (hforced : ∀ σ, mE σ = true ↔ σ = fun _ => false) :
    WMC (α := Core ⊕ Extra)
        (fun σ => mC (fun c => σ (Sum.inl c)) && mE (fun e => σ (Sum.inr e)))
        (Sum.elim wC wE)
      = WMC mC wC * ∏ e : Extra, wE e false :=
  wmc_factor mC mE wC wE (fun _ => false) hforced

/-- **Refinement (ii): equality-skip.**
When the ontology has no nominals/number-restrictions/functional roles, the
equality block (`Extra`) is independent of the core atoms and -- under the
unique-name default -- has a unique satisfying assignment `τ`.  The full WMC is
the equality-free core WMC times the constant `C = ∏ e, wE e (τ e)`. -/
theorem wmc_skip_equality {Core Extra : Type*}
    [Fintype Core] [DecidableEq Core] [Fintype Extra] [DecidableEq Extra]
    (mC : Assignment Core → Bool) (mE : Assignment Extra → Bool)
    (wC : Core → Bool → ℝ) (wE : Extra → Bool → ℝ) (τ : Assignment Extra)
    (huniq : ∀ σ, mE σ = true ↔ σ = τ) :
    WMC (α := Core ⊕ Extra)
        (fun σ => mC (fun c => σ (Sum.inl c)) && mE (fun e => σ (Sum.inr e)))
        (Sum.elim wC wE)
      = WMC mC wC * ∏ e, wE e (τ e) :=
  wmc_factor mC mE wC wE τ huniq

/-- **Exact model-count preservation.**  With unit weights, an independent block
with a unique model leaves the model count unchanged: the refined (core-only)
count equals the unrefined count.  Specializes to both refinements (block
unique-model = all-false for (i), = the UNA `≈` assignment for (ii)). -/
theorem wmc_card_preserved {Core Extra : Type*}
    [Fintype Core] [DecidableEq Core] [Fintype Extra] [DecidableEq Extra]
    (mC : Assignment Core → Bool) (mE : Assignment Extra → Bool)
    (τ : Assignment Extra) (huniq : ∀ σ, mE σ = true ↔ σ = τ) :
    WMC (α := Core ⊕ Extra)
        (fun σ => mC (fun c => σ (Sum.inl c)) && mE (fun e => σ (Sum.inr e)))
        (Sum.elim (fun _ _ => (1 : ℝ)) (fun _ _ => 1))
      = WMC mC (fun _ _ => 1) := by
  rw [wmc_factor mC mE (fun _ _ => (1 : ℝ)) (fun _ _ => 1) τ huniq]
  simp

/-- **Constant offset of the training objective.**  The WMC loss is `-log WMC`.
A constant block factor `C = ∏ e, wE e (τ e) > 0` shifts `log WMC` by the
constant `log C`, whose gradient with respect to the perception weights (which
enter only through `WMC mC wC`) is zero. -/
theorem wmc_log_offset {Core Extra : Type*}
    [Fintype Core] [DecidableEq Core] [Fintype Extra] [DecidableEq Extra]
    (mC : Assignment Core → Bool) (mE : Assignment Extra → Bool)
    (wC : Core → Bool → ℝ) (wE : Extra → Bool → ℝ) (τ : Assignment Extra)
    (huniq : ∀ σ, mE σ = true ↔ σ = τ)
    (hcore : 0 < WMC mC wC) (hconst : 0 < ∏ e, wE e (τ e)) :
    Real.log
        (WMC (α := Core ⊕ Extra)
          (fun σ => mC (fun c => σ (Sum.inl c)) && mE (fun e => σ (Sum.inr e)))
          (Sum.elim wC wE))
      = Real.log (WMC mC wC) + Real.log (∏ e, wE e (τ e)) := by
  rw [wmc_factor mC mE wC wE τ huniq, Real.log_mul hcore.ne' hconst.ne']

end GroundingRefinements
