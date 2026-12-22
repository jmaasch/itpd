import ITPD.Separation

/-!
# SeparationContemporaneous.lean : separation in graphs with contemporaneous edges

Facts about the separation relation `MSep.msep` of `Separation.lean` for graphs that may have
contemporaneous edges (edges inside a time step). No lemma of this file uses the time of a vertex:
the graph is any edge relation, and the local Markov property needs only that it has no directed
cycle.

* `msep_congr`: the answer depends only on the members of the conditioning set, not on their order
  or on duplicates.
* `not_msep_of_edge_rev`: a child of the target is never separated from it. With
  `not_msep_of_edge`, no set separates two adjacent variables.
* `not_msep_of_chain`: `Z → C → Y` is not separated by a set that does not contain `C`.
* `msep_local_markov_acyclic`: a set that contains all parents of `Y` and no descendant of `Y`
  separates `Y` from every other variable that is not a parent and not a descendant of `Y`.
* `msep_contraction_weak_union`: contraction followed by weak union. If `Z ⊥ Y | C` and
  `V ⊥ Y | C ∪ {Z}`, then `Z ⊥ Y | C ∪ {V}`.
-/

set_option autoImplicit false

namespace ITPD

/-- Directed paths compose. -/
theorem Anc.trans {E : Vertex → Vertex → Prop} {u v w : Vertex} (h1 : Anc E u v)
    (h2 : Anc E v w) : Anc E u w := by
  induction h2 with
  | edge h => exact Anc.step h1 h
  | step _ h ih => exact Anc.step ih h

namespace MSep

/-! ## Walks -/

section Walks

variable {R : Vertex → Vertex → Prop}

/-- Walks compose. -/
theorem Walk.trans {u v w : Vertex} (h1 : Walk R u v) (h2 : Walk R v w) : Walk R u w := by
  induction h2 with
  | refl => exact h1
  | tail _ hs ih => exact Walk.tail ih hs

/-- A walk of a symmetric relation can be reversed. -/
theorem Walk.symm (hR : ∀ u v, R u v → R v u) {u v : Vertex} (h : Walk R u v) : Walk R v u := by
  induction h with
  | refl => exact Walk.refl _
  | tail _ hs ih => exact Walk.trans (Walk.tail (Walk.refl _) (hR _ _ hs)) ih

/-- A property that every step carries backward holds at the start of a walk if it holds at the
end. -/
theorem Walk.backward {P : Vertex → Prop} (hP : ∀ u w, R u w → P w → P u) {u v : Vertex}
    (h : Walk R u v) : P v → P u := by
  induction h with
  | refl => exact id
  | tail _ hs ih => exact fun hv => ih (hP _ _ hs hv)

end Walks

variable {E : Vertex → Vertex → Prop}

/-- A step of a walk in the moral graph can be reversed. -/
theorem step_symm {W B : Vertex → Prop} (u v : Vertex) (h : Step E W B u v) : Step E W B v u :=
  ⟨moral_symm h.1, h.2.2, h.2.1⟩

/-! ## The ancestral closure -/

/-- The closure contains the ancestors of its members. -/
theorem InAn.of_anc {z y : Vertex} {S : List Vertex} {u v : Vertex} (hv : InAn E z y S v)
    (h : Anc E u v) : InAn E z y S u := by
  rcases hv with ⟨a, ha, hva | hva⟩
  · exact ⟨a, ha, Or.inr (hva ▸ h)⟩
  · exact ⟨a, ha, Or.inr (h.trans hva)⟩

theorem InAn.of_edge {z y : Vertex} {S : List Vertex} {u v : Vertex} (hv : InAn E z y S v)
    (h : E u v) : InAn E z y S u := hv.of_anc (Anc.edge h)

/-- The closure of `{z, y} ∪ {v} ∪ C` does not depend on which of `z` and `v` is listed as an
endpoint. -/
theorem inAn_swap (z v y : Vertex) (C : List Vertex) :
    InAn E v y (z :: C) = InAn E z y (v :: C) := by
  funext u
  apply propext
  constructor
  · rintro ⟨a, ha, hu⟩
    refine ⟨a, ?_, hu⟩
    simp only [List.mem_cons] at ha ⊢
    rcases ha with h | h | h | h
    · exact Or.inr (Or.inr (Or.inl h))
    · exact Or.inr (Or.inl h)
    · exact Or.inl h
    · exact Or.inr (Or.inr (Or.inr h))
  · rintro ⟨a, ha, hu⟩
    refine ⟨a, ?_, hu⟩
    simp only [List.mem_cons] at ha ⊢
    rcases ha with h | h | h | h
    · exact Or.inr (Or.inr (Or.inl h))
    · exact Or.inr (Or.inl h)
    · exact Or.inl h
    · exact Or.inr (Or.inr (Or.inr h))

/-- A vertex of the closure of `{z, y} ∪ {v} ∪ C` is in the closure of `{z, y} ∪ C`, or it is `v` or
an ancestor of `v`. -/
theorem inAn_cons_cases {z y v : Vertex} {C : List Vertex} {u : Vertex}
    (h : InAn E z y (v :: C) u) : InAn E z y C u ∨ (u = v ∨ Anc E u v) := by
  rcases h with ⟨a, ha, hu⟩
  rcases ha with ha | ha | ha
  · exact Or.inl ⟨a, Or.inl ha, hu⟩
  · exact Or.inl ⟨a, Or.inr (Or.inl ha), hu⟩
  · rcases List.mem_cons.mp ha with ha | ha
    · subst ha
      exact Or.inr hu
    · exact Or.inl ⟨a, Or.inr (Or.inr ha), hu⟩

end MSep

open MSep

variable {E : Vertex → Vertex → Prop}

/-! ## The conditioning set counts by its members only -/

/-- **`msep` depends only on the members of the conditioning set.** -/
theorem msep_congr {z y : Vertex} {S S' : List Vertex} (h : ∀ v, v ∈ S ↔ v ∈ S') :
    msep E z y S ↔ msep E z y S' := by
  have h1 : InAn E z y S = InAn E z y S' := by
    funext v
    simp only [InAn, h]
  have h2 : Blocked z y S = Blocked z y S' := by
    funext v
    simp only [Blocked, h]
  unfold msep
  rw [h1, h2]

/-! ## Adjacent variables and chains are not separated -/

/-- A child of `y` is never separated from `y`, for every conditioning set. -/
theorem not_msep_of_edge_rev {z y : Vertex} (S : List Vertex) (he : E y z) : ¬ msep E z y S := by
  intro hm
  exact hm.2 (Walk.tail (Walk.refl _)
    ⟨⟨⟨z, Or.inl rfl, Or.inl rfl⟩, ⟨y, Or.inr (Or.inl rfl), Or.inl rfl⟩, Or.inr (Or.inl he)⟩,
      fun hb => hb.2.1 rfl, fun hb => hb.2.2 rfl⟩)

/-- The chain `z → c → y` is not separated by a set that does not contain `c`. -/
theorem not_msep_of_chain {z c y : Vertex} (S : List Vertex) (h1 : E z c) (h2 : E c y)
    (hc : c ∉ S) : ¬ msep E z y S := by
  intro hm
  have hWy : InAn E z y S y := ⟨y, Or.inr (Or.inl rfl), Or.inl rfl⟩
  have hWc : InAn E z y S c := hWy.of_edge h2
  have hWz : InAn E z y S z := ⟨z, Or.inl rfl, Or.inl rfl⟩
  have s1 : Step E (InAn E z y S) (Blocked z y S) z c :=
    ⟨⟨hWz, hWc, Or.inl h1⟩, fun hb => hb.2.1 rfl, fun hb => hc hb.1⟩
  have s2 : Step E (InAn E z y S) (Blocked z y S) c y :=
    ⟨⟨hWc, hWy, Or.inl h2⟩, fun hb => hc hb.1, fun hb => hb.2.2 rfl⟩
  exact hm.2 (Walk.tail (Walk.tail (Walk.refl _) s1) s2)

/-! ## The local Markov property -/

/-- **Local Markov property of `y` with weak union, any graph without a directed cycle.** If `z` is
not `y`, not a parent of `y` and not a descendant of `y`, and `S` contains every parent of `y` and
no descendant of `y`, then `S` separates `z` and `y` (a member of `S` equal to `z` or `y` is
ignored, see `MSep.Blocked`).

Proof: no descendant of `y` is in the ancestral closure of `{z, y} ∪ S`. So every moral neighbor of
`y` in the closure is a parent of `y`, which is in `S` and blocked. -/
theorem msep_local_markov_acyclic (hac : ∀ v, ¬ Anc E v v) {z y : Vertex} {S : List Vertex}
    (hzy : z ≠ y) (hzp : ¬ E z y) (hzd : ¬ Anc E y z)
    (hSd : ∀ s, s ∈ S → ¬ Anc E y s) (hpa : ∀ p, E p y → p ∈ S) : msep E z y S := by
  -- no descendant of `y` is in the ancestral closure
  have hnd : ∀ v, InAn E z y S v → ¬ Anc E y v := by
    rintro v ⟨a, ha, hva⟩ hyv
    have hya : Anc E y a := by
      rcases hva with hva | hva
      · exact hva ▸ hyv
      · exact hyv.trans hva
    rcases ha with ha | ha | ha
    · exact hzd (ha ▸ hya)
    · rw [ha] at hya
      exact hac y hya
    · exact hSd a ha hya
  refine ⟨hzy, fun hw => ?_⟩
  rcases Walk.cases_tail hw with e | ⟨w, _, ⟨⟨hWw, _, hm⟩, hbw, _⟩⟩
  · exact hzy e
  · have hwy : E w y := by
      rcases hm with he | he | ⟨c, hWc, _, he⟩
      · exact he
      · exact absurd (Anc.edge he) (hnd w hWw)
      · exact absurd (Anc.edge he) (hnd c hWc)
    refine hbw ⟨hpa w hwy, ?_, ?_⟩
    · intro e
      exact hzp (e ▸ hwy)
    · intro e
      rw [e] at hwy
      exact hac y (Anc.edge hwy)

/-! ## Contraction and weak union -/

/-- **Contraction followed by weak union.** If `C` separates `z` and `y`, and `C ∪ {z}` separates
`v` and `y`, then `C ∪ {v}` separates `z` and `y`.

Proof: let `W` be the ancestral closure of `{z, y, v} ∪ C`, the closure of the second premise and
of the conclusion, and let `W0` be the closure of `{z, y} ∪ C`. Let `K` be the set of vertices
joined to `y` in `W` by a walk that avoids `C ∪ {z}`. The second premise says that `v` is not in
`K`. A vertex of `W` outside `W0` is `v` or an ancestor of `v`, and the directed path from it to
`v` stays outside `W0`, so the path avoids `C ∪ {z}`. So `K` is in `W0`, and a common child in `W`
of a vertex of `K` and another vertex is in `W0`. A walk from `z` to `y` in `W` that avoids
`C ∪ {v}` is then, after its last visit of `z`, a walk in `W0` that avoids `C`, against the first
premise. -/
theorem msep_contraction_weak_union {z v y : Vertex} {C : List Vertex} (h1 : msep E z y C)
    (h2 : msep E v y (z :: C)) : msep E z y (v :: C) := by
  have hv := h2.2
  rw [inAn_swap z v y C] at hv
  have hW0 : ∀ u, u = y ∨ u ∈ z :: C → InAn E z y C u := by
    intro u hu
    rcases hu with hu | hu
    · exact ⟨u, Or.inr (Or.inl hu), Or.inl rfl⟩
    · rcases List.mem_cons.mp hu with hu | hu
      · exact ⟨u, Or.inl hu, Or.inl rfl⟩
      · exact ⟨u, Or.inr (Or.inr hu), Or.inl rfl⟩
  have hWv : InAn E z y (v :: C) v :=
    ⟨v, Or.inr (Or.inr (List.mem_cons.mpr (Or.inl rfl))), Or.inl rfl⟩
  -- a vertex outside `W0` is not blocked
  have hub : ∀ u, ¬ InAn E z y C u → ¬ Blocked v y (z :: C) u :=
    fun u hu hb => hu (hW0 u (Or.inr hb.1))
  -- a directed path that starts outside `W0` is a walk that avoids `C ∪ {z}`
  have hpath : ∀ u w, Anc E u w → ¬ InAn E z y C u → InAn E z y (v :: C) w →
      Walk (Step E (InAn E z y (v :: C)) (Blocked v y (z :: C))) u w := by
    intro u w h hu
    induction h with
    | edge h =>
      intro hw
      exact Walk.tail (Walk.refl _) ⟨⟨hw.of_edge h, hw, Or.inl h⟩, hub _ hu,
        hub _ (fun h0 => hu (h0.of_edge h))⟩
    | step ha h ih =>
      intro hw
      exact Walk.tail (ih (hw.of_edge h)) ⟨⟨hw.of_edge h, hw, Or.inl h⟩,
        hub _ (fun h0 => hu (h0.of_anc ha)),
        hub _ (fun h0 => hu (h0.of_anc (Anc.step ha h)))⟩
  -- a vertex of `W` outside `W0` is joined to `v`, so it is not joined to `y`
  have hout : ∀ u, InAn E z y (v :: C) u → ¬ InAn E z y C u →
      ¬ Walk (Step E (InAn E z y (v :: C)) (Blocked v y (z :: C))) u y := by
    intro u hWu hu hK
    rcases (inAn_cons_cases hWu).resolve_left hu with e | ha
    · exact hv (e ▸ hK)
    · exact hv (((hpath u v ha hu hWv).symm step_symm).trans hK)
  -- a moral edge of `W` into a vertex `w` of `K` is a moral edge of `W0`
  have hmoral : ∀ u w, Moral E (InAn E z y (v :: C)) u w → InAn E z y C u →
      ¬ Blocked v y (z :: C) w →
      Walk (Step E (InAn E z y (v :: C)) (Blocked v y (z :: C))) w y →
      Moral E (InAn E z y C) u w := by
    intro u w hm hu hwb hK
    have hw : InAn E z y C w := Classical.byContradiction fun hn => hout w hm.2.1 hn hK
    refine ⟨hu, hw, ?_⟩
    rcases hm.2.2 with he | he | ⟨c, hWc, he1, he2⟩
    · exact Or.inl he
    · exact Or.inr (Or.inl he)
    · refine Or.inr (Or.inr ⟨c, ?_, he1, he2⟩)
      refine Classical.byContradiction fun hc => hout c hWc hc ?_
      exact (Walk.tail (Walk.refl _)
        ⟨⟨hWc, hm.2.1, Or.inr (Or.inl he2)⟩, hub c hc, hwb⟩ : Walk _ c w).trans hK
  refine ⟨h1.1, fun hw => h1.2 ?_⟩
  -- follow the walk from `y` back to `z`
  have key := Walk.backward (P := fun u =>
      Walk (Step E (InAn E z y C) (Blocked z y C)) z y ∨
        (¬ Blocked v y (z :: C) u ∧
          Walk (Step E (InAn E z y (v :: C)) (Blocked v y (z :: C))) u y ∧
          Walk (Step E (InAn E z y C) (Blocked z y C)) u y)) (by
    intro u w hs hP
    rcases hP with hP | ⟨hwb, hK, h0⟩
    · exact Or.inl hP
    · have hb0 : ∀ a, ¬ Blocked z y (v :: C) a → ¬ Blocked z y C a :=
        fun a ha hb => ha ⟨List.mem_cons.mpr (Or.inr hb.1), hb.2⟩
      by_cases huz : u = z
      · subst huz
        have hm := hmoral u w hs.1 (hW0 u (Or.inr (List.mem_cons.mpr (Or.inl rfl)))) hwb hK
        exact Or.inl ((Walk.tail (Walk.refl _)
          ⟨hm, hb0 _ hs.2.1, hb0 _ hs.2.2⟩ : Walk _ u w).trans h0)
      · have hub1 : ¬ Blocked v y (z :: C) u := by
          intro hb
          rcases List.mem_cons.mp hb.1 with h | h
          · exact huz h
          · exact hs.2.1 ⟨List.mem_cons.mpr (Or.inr h), huz, hb.2.2⟩
        have hKu : Walk (Step E (InAn E z y (v :: C)) (Blocked v y (z :: C))) u y :=
          (Walk.tail (Walk.refl _) ⟨hs.1, hub1, hwb⟩ : Walk _ u w).trans hK
        have hu0 : InAn E z y C u :=
          Classical.byContradiction fun hn => hout u hs.1.1 hn hKu
        have hm := hmoral u w hs.1 hu0 hwb hK
        exact Or.inr ⟨hub1, hKu, (Walk.tail (Walk.refl _)
          ⟨hm, hb0 _ hs.2.1, hb0 _ hs.2.2⟩ : Walk _ u w).trans h0⟩) hw
    (Or.inr ⟨fun hb => hb.2.2 rfl, Walk.refl _, Walk.refl _⟩)
  rcases key with h | ⟨_, _, h⟩
  · exact h
  · exact h

end ITPD
