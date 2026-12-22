import ITPD.Contemporaneous

/-!
# ContemporaneousSteps.lean : Steps (4) and (5) of the procedure are both needed

The procedure is the one of `Contemporaneous.lean`. This file gives one graph of the class
`ContemporaneousDAG` for which the output is wrong without the subset search (Step (4)), and wrong
without the symmetry check (Step (5)).

The graph (`contemporaneousChain`) has three kinds of edges at every time step `s`: the lag-1 self
edge of every series, the contemporaneous edges `V^1_s → V^2_s → V^3_s`, and the cross-lagged edge
`V^2_s → V^3_{s+1}`. So `V^3_{s+1}` has two lagged parents.

* Without Step (4): `V^1_2` is in `R(Y)` for `Y = V^2_3`, and it is not a parent of `Y`. Algorithm 1
  returns it because of the path `V^1_2 → V^1_3 → Y`. Phase II does not remove it, because `R(Y)`
  contains the child `V^3_3` of `Y`, and the path `V^1_2 → V^2_2 ← V^2_1 → V^3_2 → V^3_3 ← Y` is
  open given `R(Y) \ {V^1_2}`. The symmetry check does not test lagged variables.
* Without Step (5): `V^3_2` is in `keep(Y)` for `Y = V^1_2`, and it is not adjacent to `Y`. The path
  `V^3_2 ← V^2_2 ← Y` is open given every set without `V^2_2`. The path `V^3_2 ← V^2_1 → V^2_2 ← Y`
  is open given every set that contains `V^2_2` and not `V^2_1`. No set that Steps (2)-(4) use for
  this pair and the target `Y` contains both `V^2_2` and `V^2_1`.

Main theorems: `mem_phaseIIContemporaneous_chain` and `mem_keepContemporaneous_chain`, for every
order. The theorem for the orders of `itpdPaper` is `itpdContemporaneous_steps_needed`
(`Paper.lean`).
-/

set_option autoImplicit false

namespace ITPD

open MSep

/-! ## Three paths that are open -/

section Paths

variable {E : Vertex → Vertex → Prop}

/-- The chain `z ← c ← y` is not separated by a set that does not contain `c`. -/
theorem not_msep_of_chain_rev {z c y : Vertex} (S : List Vertex) (h1 : E c z) (h2 : E y c)
    (hc : c ∉ S) : ¬ msep E z y S := by
  intro hm
  have hWz : InAn E z y S z := ⟨z, Or.inl rfl, Or.inl rfl⟩
  have hWy : InAn E z y S y := ⟨y, Or.inr (Or.inl rfl), Or.inl rfl⟩
  have hWc : InAn E z y S c := hWz.of_edge h1
  have s1 : Step E (InAn E z y S) (Blocked z y S) z c :=
    ⟨⟨hWz, hWc, Or.inr (Or.inl h1)⟩, fun hb => hb.2.1 rfl, fun hb => hc hb.1⟩
  have s2 : Step E (InAn E z y S) (Blocked z y S) c y :=
    ⟨⟨hWc, hWy, Or.inr (Or.inl h2)⟩, fun hb => hc hb.1, fun hb => hb.2.2 rfl⟩
  exact hm.2 (Walk.tail (Walk.tail (Walk.refl _) s1) s2)

/-- If `u → z`, `u → c ← y` and `c → z`, a set that does not contain `u` does not separate `z` and
`y`. The path `z ← u → c ← y` is open given every such set that contains `c`, and the path
`z ← c ← y` is open given every other set. -/
theorem not_msep_of_shared_child {z u c y : Vertex} (S : List Vertex) (h1 : E u z) (h2 : E u c)
    (h3 : E y c) (h4 : E c z) (hu : u ∉ S) : ¬ msep E z y S := by
  intro hm
  have hWz : InAn E z y S z := ⟨z, Or.inl rfl, Or.inl rfl⟩
  have hWy : InAn E z y S y := ⟨y, Or.inr (Or.inl rfl), Or.inl rfl⟩
  have hWc : InAn E z y S c := hWz.of_edge h4
  have hWu : InAn E z y S u := hWz.of_edge h1
  have s1 : Step E (InAn E z y S) (Blocked z y S) z u :=
    ⟨⟨hWz, hWu, Or.inr (Or.inl h1)⟩, fun hb => hb.2.1 rfl, fun hb => hu hb.1⟩
  have s2 : Step E (InAn E z y S) (Blocked z y S) u y :=
    ⟨⟨hWu, hWy, Or.inr (Or.inr ⟨c, hWc, h2, h3⟩)⟩, fun hb => hu hb.1, fun hb => hb.2.2 rfl⟩
  exact hm.2 (Walk.tail (Walk.tail (Walk.refl _) s1) s2)

/-- If `z → c ← u → w → d ← y` and `c → y`, a set that contains `d` and neither `u` nor `w` does not
separate `z` and `y`. -/
theorem not_msep_of_two_colliders {z c u w d y : Vertex} (S : List Vertex) (h1 : E z c) (h2 : E u c)
    (h3 : E u w) (h4 : E w d) (h5 : E y d) (h6 : E c y) (hd : d ∈ S) (hu : u ∉ S) (hw : w ∉ S) :
    ¬ msep E z y S := by
  intro hm
  have hWz : InAn E z y S z := ⟨z, Or.inl rfl, Or.inl rfl⟩
  have hWy : InAn E z y S y := ⟨y, Or.inr (Or.inl rfl), Or.inl rfl⟩
  have hWd : InAn E z y S d := ⟨d, Or.inr (Or.inr hd), Or.inl rfl⟩
  have hWc : InAn E z y S c := hWy.of_edge h6
  have hWu : InAn E z y S u := hWc.of_edge h2
  have hWw : InAn E z y S w := hWd.of_edge h4
  have s1 : Step E (InAn E z y S) (Blocked z y S) z u :=
    ⟨⟨hWz, hWu, Or.inr (Or.inr ⟨c, hWc, h1, h2⟩)⟩, fun hb => hb.2.1 rfl, fun hb => hu hb.1⟩
  have s2 : Step E (InAn E z y S) (Blocked z y S) u w :=
    ⟨⟨hWu, hWw, Or.inl h3⟩, fun hb => hu hb.1, fun hb => hw hb.1⟩
  have s3 : Step E (InAn E z y S) (Blocked z y S) w y :=
    ⟨⟨hWw, hWy, Or.inr (Or.inr ⟨d, hWd, h4, h5⟩)⟩, fun hb => hw hb.1, fun hb => hb.2.2 rfl⟩
  exact hm.2 (Walk.tail (Walk.tail (Walk.tail (Walk.refl _) s1) s2) s3)

end Paths

/-! ## The graph -/

/-- A graph of the class with the contemporaneous edges `V^1_s → V^2_s → V^3_s` at every time step,
the cross-lagged edges `V^2_s → V^3_{s+1}`, and the lag-1 self edge of every series. -/
def contemporaneousChain (N T H : Nat) : ContemporaneousDAG N T H where
  E u v := (IsSeries N u ∧ IsSeries N v) ∧
    ((v.time = u.time + 1 ∧ (v.series = u.series ∨ (u.series = 2 ∧ v.series = 3))) ∨
      (v.time = u.time ∧ ((u.series = 1 ∧ v.series = 2) ∨ (u.series = 2 ∧ v.series = 3))))
  notBackward := by
    intro u v h
    omega
  acyclic := by
    intro v h
    have := Anc.lt_of_edge_lt (fun w => 4 * w.time + min w.series 3)
      (by
        intro u w huw
        have := huw.2
        show 4 * u.time + min u.series 3 < 4 * w.time + min w.series 3
        omega) h
    exact Nat.lt_irrefl _ this
  series := fun h => h.1
  lag1 := by
    intro t n _ _ hn1 hnN
    simp [IsSeries]
    omega

section Chain

variable {N T H : Nat} {ci : CI}

/-- Edges between two observed variables of the series 1, 2 and 3. -/
theorem contemporaneousChain_edge {u v : Vertex} (hN : 3 ≤ N)
    (h : (1 ≤ u.series ∧ u.series ≤ 3) ∧ (1 ≤ v.series ∧ v.series ≤ 3) ∧
      ((v.time = u.time + 1 ∧ (v.series = u.series ∨ (u.series = 2 ∧ v.series = 3))) ∨
        (v.time = u.time ∧ ((u.series = 1 ∧ v.series = 2) ∨ (u.series = 2 ∧ v.series = 3))))) :
    (contemporaneousChain N T H).E (emb H u) (emb H v) := by
  simp only [contemporaneousChain, emb, IsSeries]
  omega

/-- A dependent answer from a set that does not separate. -/
theorem ci_eq_false_of_not_msep {G : ContemporaneousDAG N T H} (h : ContemporaneousOracle G ci)
    {z y : Vertex} {S : List Vertex} (hm : ¬ msep G.E (emb H z) (emb H y) (S.map (emb H))) :
    ci z y S = false := by
  cases hci : ci z y S with
  | false => rfl
  | true => exact absurd ((h z y S).mp hci) hm

theorem not_mem_map_emb {v : Vertex} {S : List Vertex} (hv : v ∉ S) :
    emb H v ∉ S.map (emb H) := by
  intro hmem
  rcases List.mem_map.mp hmem with ⟨c, hc, e⟩
  exact hv (emb_injective e ▸ hc)

/-- Algorithm 1 returns the lag-1 self parent only for `V^1_2`, for every order. -/
theorem itpdS_chain_series_one (h : ContemporaneousOracle (contemporaneousChain N T H) ci)
    (givenS : Bool) (candOrd ord2 : List Vertex → List Vertex) (hc : IsOrder candOrd)
    (h2 : IsOrder ord2) (serOrd : Nat → List Nat) (hser : IsSeriesOrder N serOrd) (hN : 3 ≤ N)
    (hT : 2 ≤ T) (u : Vertex) :
    u ∈ itpdS ci true givenS candOrd ord2 N T serOrd ⟨2, 1⟩ ↔ u = ⟨1, 1⟩ := by
  have H1 := contemporaneous_hyp (contemporaneousChain N T H) ci h
  -- the parents of `V^1_2`
  have hpar : ∀ p : Vertex, (contemporaneousChain N T H).E (emb H p) (emb H ⟨2, 1⟩) ↔
      p = ⟨1, 1⟩ := by
    rintro ⟨a, b⟩
    simp only [contemporaneousChain, emb, IsSeries, Vertex.mk.injEq]
    omega
  rw [itpdS_correct (fun u v => (contemporaneousChain N T H).E (emb H u) (emb H v)) ci givenS
    candOrd ord2 hc h2 N T serOrd hser 1 1 (by omega) ?_ u, hpar]
  refine ⟨(hpar _).mpr rfl, ?_, ?_, ?_⟩
  · intro p hp
    rw [(hpar p).mp hp]
    exact mem_past.mpr ⟨Nat.le_refl 1, Nat.le_refl 1, Nat.le_refl 1, by simp; omega⟩
  · intro z S hz _ _
    exact H1.adj _ _ S (Or.inl hz)
  · intro z C hz hzp hzC hC hpa
    have hlt : ∀ s, s ∈ past N 1 → ¬ Anc (contemporaneousChain N T H).E (emb H ⟨1 + 1, 1⟩)
        (emb H s) := by
      intro s hs hd
      have h3 := H1.descendant_time _ _ hd
      have h4 := (mem_past.mp hs).2.1
      simp at h3
      omega
    refine contemporaneous_localMarkov (contemporaneousChain N T H) ci h ⟨1 + 1, 1⟩ ?_ z C ?_ hzp
      (hlt z hz) ?_ (fun s hs => hlt s (hC s hs)) hpa
    · intro w hw
      simp only [contemporaneousChain, emb, IsSeries] at hw
      omega
    · intro e
      have := (mem_past.mp hz).2.1
      rw [e] at this
      simp at this
    · intro hy
      have := (mem_past.mp (hC _ hy)).2.1
      simp at this

/-- Algorithm 1 returns `V^2_2` and `V^1_2` for `V^2_3`, for every order. -/
theorem itpdS_chain_series_two (h : ContemporaneousOracle (contemporaneousChain N T H) ci)
    (givenS : Bool) (candOrd ord2 : List Vertex → List Vertex) (hc : IsOrder candOrd)
    (h2 : IsOrder ord2) (serOrd : Nat → List Nat) (hser : IsSeriesOrder N serOrd) (hN : 3 ≤ N)
    (hT : 3 ≤ T) (u : Vertex) :
    u ∈ itpdS ci true givenS candOrd ord2 N T serOrd ⟨3, 2⟩ ↔ u = ⟨2, 2⟩ ∨ u = ⟨2, 1⟩ := by
  have H1 := contemporaneous_hyp (contemporaneousChain N T H) ci h
  apply itpdS_correct (fun u _ => u = ⟨2, 2⟩ ∨ u = ⟨2, 1⟩) ci givenS candOrd ord2 hc h2 N T serOrd
    hser 2 2 (by omega)
  refine ⟨Or.inl rfl, ?_, ?_, ?_⟩
  · rintro p (rfl | rfl) <;> exact mem_past.mpr ⟨by decide, by decide, by decide, by simp; omega⟩
  · rintro z S (rfl | rfl) hS hzS
    · apply H1.adj _ _ S (Or.inl _)
      exact contemporaneousChain_edge hN (by decide)
    · apply ci_eq_false_of_not_msep h
      apply not_msep_of_chain (c := emb H ⟨3, 1⟩)
      · exact contemporaneousChain_edge hN (by decide)
      · exact contemporaneousChain_edge hN (by decide)
      · apply not_mem_map_emb
        intro hmem
        have := (mem_past.mp (hS _ hmem)).2.1
        simp at this
  · intro z C hz hzp hzC hC hpa
    have hz' := mem_past.mp hz
    refine (h _ _ _).mpr ⟨?_, fun hw => ?_⟩
    · intro e
      rw [emb_injective e] at hz'
      simp at hz'
    · -- the ancestral closure has only `V^1_3` and `V^2_3` after time step 2
      have hW : ∀ v, InAn (contemporaneousChain N T H).E (emb H z) (emb H ⟨2 + 1, 2⟩)
          (C.map (emb H)) v → v.time ≤ 2 + H ∨
            (v.time = 3 + H ∧ (v.series = 1 ∨ v.series = 2)) := by
        have hstep : ∀ v w : Vertex, Anc (contemporaneousChain N T H).E v w →
            (w.time ≤ 2 + H ∨ (w.time = 3 + H ∧ (w.series = 1 ∨ w.series = 2))) →
            v.time ≤ 2 + H ∨ (v.time = 3 + H ∧ (v.series = 1 ∨ v.series = 2)) := by
          intro v w hvw
          induction hvw with
          | edge he =>
            intro hw
            simp only [contemporaneousChain] at he
            omega
          | step _ he ih =>
            intro hw
            apply ih
            simp only [contemporaneousChain] at he
            omega
        rintro v ⟨a, ha, hva⟩
        have ha' : a.time ≤ 2 + H ∨ (a.time = 3 + H ∧ (a.series = 1 ∨ a.series = 2)) := by
          rcases ha with ha | ha | ha
          · rw [ha]
            simp only [emb]
            omega
          · rw [ha]
            exact Or.inr ⟨by simp [emb], Or.inr rfl⟩
          · rcases List.mem_map.mp ha with ⟨c, hcC, e⟩
            have := (mem_past.mp (hC c hcC)).2.1
            rw [← e]
            simp only [emb]
            omega
        rcases hva with hva | hva
        · exact hva ▸ ha'
        · exact hstep v a hva ha'
      -- the parents of these two variables at time step 2 are in `C`
      have hB : ∀ v : Vertex, v.time = 2 + H → (v.series = 1 ∨ v.series = 2) →
          Blocked (emb H z) (emb H ⟨2 + 1, 2⟩) (C.map (emb H)) v := by
        intro v hvt hvs
        have hv : v = emb H ⟨2, v.series⟩ := by rw [emb, ← hvt]
        have hP : (⟨2, v.series⟩ : Vertex) = ⟨2, 2⟩ ∨ (⟨2, v.series⟩ : Vertex) = ⟨2, 1⟩ := by
          rcases hvs with e | e <;> rw [e] <;> simp
        refine ⟨?_, ?_, ?_⟩
        · rw [hv]
          exact List.mem_map.mpr ⟨_, hpa _ hP, rfl⟩
        · intro e
          rw [hv] at e
          exact hzp (emb_injective e ▸ hP)
        · intro e
          rw [e] at hvt
          simp only [emb] at hvt
          omega
      -- so no walk leaves `{V^1_3, V^2_3}`
      have key := Walk.backward (P := fun v : Vertex => v.time = 3 + H ∧
          (v.series = 1 ∨ v.series = 2)) (by
        rintro v w ⟨⟨hWv, _, hm⟩, hbv, _⟩ hw
        have h3 := hW v hWv
        rcases hm with he | he | ⟨c, hWc, he1, he2⟩
        · simp only [contemporaneousChain] at he
          have : ¬ (v.time = 2 + H ∧ (v.series = 1 ∨ v.series = 2)) := fun h => hbv (hB v h.1 h.2)
          omega
        · simp only [contemporaneousChain] at he
          omega
        · have h4 := hW c hWc
          simp only [contemporaneousChain] at he1 he2
          have : ¬ (v.time = 2 + H ∧ (v.series = 1 ∨ v.series = 2)) := fun h => hbv (hB v h.1 h.2)
          omega) hw (by simp [emb])
      simp only [emb] at key
      omega

/-- **Step (4) is needed.** `V^1_2` is in `R(Y)` for `Y = V^2_3`. It is not a parent of `Y`. -/
theorem mem_phaseIIContemporaneous_chain
    (h : ContemporaneousOracle (contemporaneousChain N T H) ci)
    (givenS : Bool) (candOrd ord2 : List Vertex → List Vertex) (hc : IsOrder candOrd)
    (h2 : IsOrder ord2) (serOrd : Nat → List Nat) (hser : IsSeriesOrder N serOrd) (hN : 3 ≤ N)
    (hT : 3 ≤ T) :
    (⟨2, 1⟩ : Vertex) ∈ phaseIIContemporaneous ci givenS candOrd ord2 N
      (itpdS ci true givenS candOrd ord2 N T serOrd) 2 2 := by
  have H1 := contemporaneous_hyp (contemporaneousChain N T H) ci h
  have hA := itpdS_chain_series_two h givenS candOrd ord2 hc h2 serOrd hser hN hT
  -- the child `V^3_3` of `Y` is dependent on `Y` given every set
  have hchild : ∀ C : List Vertex, ci ⟨3, 3⟩ ⟨3, 2⟩ C = false := by
    intro C
    exact H1.adj _ _ C (Or.inr (contemporaneousChain_edge hN (by decide)))
  unfold phaseIIContemporaneous
  -- `S'` always contains `V^3_3`, and never `V^2_1` or `V^3_2`
  apply phaseII_keeps (Inv := fun S => (⟨3, 3⟩ : Vertex) ∈ S ∧ (⟨1, 2⟩ : Vertex) ∉ S ∧
    (⟨2, 3⟩ : Vertex) ∉ S) ord2 h2
  · refine ⟨?_, ?_, ?_⟩
    · apply foldIS_keeps (Allowed := fun _ => True) givenS _ _ trivial (hchild _)
        (fun C _ => hchild C) _ _ (fun _ _ => trivial) (fun _ _ => trivial)
      right
      rw [hc.mem_iff]
      exact mem_contemporaneousCandidates.mpr ⟨rfl, ⟨by decide, hN⟩, by simp⟩
    all_goals
      intro hmem
      rcases foldIS_mem ci givenS _ _ _ _ _ _ hmem with hm | hm
      · rcases (mem_insertAll _ _ _).mp hm with hm | hm
        · simp at hm
        · have := (hA _).mp hm
          simp at this
      · rw [hc.mem_iff] at hm
        have := (mem_contemporaneousCandidates.mp hm).1
        simp at this
  · rintro S z ⟨h3, h4, h5⟩ hz
    refine ⟨List.mem_filter.mpr ⟨h3, ?_⟩, fun hm => h4 (List.mem_filter.mp hm).1,
      fun hm => h5 (List.mem_filter.mp hm).1⟩
    simp only [bne_iff_ne]
    intro e
    rw [← e, hchild] at hz
    exact Bool.noConfusion hz
  · rintro S ⟨h3, h4, h5⟩
    apply ci_eq_false_of_not_msep h
    apply not_msep_of_two_colliders (c := emb H ⟨2, 2⟩) (u := emb H ⟨1, 2⟩) (w := emb H ⟨2, 3⟩)
      (d := emb H ⟨3, 3⟩)
    · exact contemporaneousChain_edge hN (by decide)
    · exact contemporaneousChain_edge hN (by decide)
    · exact contemporaneousChain_edge hN (by decide)
    · exact contemporaneousChain_edge hN (by decide)
    · exact contemporaneousChain_edge hN (by decide)
    · exact contemporaneousChain_edge hN (by decide)
    · exact List.mem_map.mpr ⟨_, List.mem_filter.mpr ⟨h3, by simp⟩, rfl⟩
    · exact not_mem_map_emb fun hm => h4 (List.mem_filter.mp hm).1
    · exact not_mem_map_emb fun hm => h5 (List.mem_filter.mp hm).1
  · -- `V^1_2` is in `A[Y]`, and Lines 7-10 only add members
    have hsub : ∀ (cands S : List Vertex) (x y p : Vertex), p ∈ S →
        p ∈ cands.foldl
          (stepIS ci givenS (itpdS ci true givenS candOrd ord2 N T serOrd) x y) S := by
      intro cands
      induction cands with
      | nil => exact fun _ _ _ _ h => h
      | cons z cands ih =>
        intro S x y p h
        rw [List.foldl_cons]
        exact ih _ x y p ((stepIS_sub ci givenS _ x y S z p).mpr (Or.inl h))
    exact hsub _ _ _ _ _ ((mem_insertAll _ _ _).mpr (Or.inr ((hA _).mpr (Or.inr rfl))))

/-- **Step (5) is needed.** `V^3_2` is in `keep(Y)` for `Y = V^1_2`. It is not adjacent to `Y`. -/
theorem mem_keepContemporaneous_chain (h : ContemporaneousOracle (contemporaneousChain N T H) ci)
    (givenS : Bool) (candOrd ord2 : List Vertex → List Vertex) (hc : IsOrder candOrd)
    (h2 : IsOrder ord2) (serOrd : Nat → List Nat) (hser : IsSeriesOrder N serOrd) (hN : 3 ≤ N)
    (hT : 2 ≤ T) :
    (⟨2, 3⟩ : Vertex) ∈ keepContemporaneous ci givenS candOrd ord2 N
      (itpdS ci true givenS candOrd ord2 N T serOrd) 1 1 := by
  have hA := itpdS_chain_series_one h givenS candOrd ord2 hc h2 serOrd hser hN hT
  -- no set without `V^2_1` separates the pair
  have hdep : ∀ C : List Vertex, (∀ c, c ∈ C → c ≠ ⟨1, 2⟩) → ci ⟨2, 3⟩ ⟨2, 1⟩ C = false := by
    intro C hC
    apply ci_eq_false_of_not_msep h
    apply not_msep_of_shared_child (u := emb H ⟨1, 2⟩) (c := emb H ⟨2, 2⟩)
    · exact contemporaneousChain_edge hN (by decide)
    · exact contemporaneousChain_edge hN (by decide)
    · exact contemporaneousChain_edge hN (by decide)
    · exact contemporaneousChain_edge hN (by decide)
    · exact not_mem_map_emb fun hm => hC _ hm rfl
  -- the test of Line 10: the learned parents of `V^3_2` do not contain `V^2_2`
  have h10 : ci ⟨2, 3⟩ ⟨2, 1⟩ (itpdS ci true givenS candOrd ord2 N T serOrd ⟨2, 3⟩) = false := by
    apply ci_eq_false_of_not_msep h
    apply not_msep_of_chain_rev (c := emb H ⟨2, 2⟩)
    · exact contemporaneousChain_edge hN (by decide)
    · exact contemporaneousChain_edge hN (by decide)
    · apply not_mem_map_emb
      intro hm
      have := (itpdS_learnedPast ci true givenS candOrd ord2 hc h2 N T serOrd hser _ _ hm).2.1
      simp at this
  -- the start set and the candidates do not contain `V^2_1`
  have hstart : ∀ s, s ∈ insertAll [(⟨1, 1⟩ : Vertex)]
      (itpdS ci true givenS candOrd ord2 N T serOrd ⟨1 + 1, 1⟩) → s ≠ ⟨1, 2⟩ := by
    rintro s hs rfl
    rcases (mem_insertAll _ _ _).mp hs with hs | hs
    · simp at hs
    · have := (hA _).mp hs
      simp at this
  have hcand : ∀ s, s ∈ candOrd (contemporaneousCandidates N ⟨1 + 1, 1⟩) → s ≠ ⟨1, 2⟩ := by
    rintro s hs rfl
    rw [hc.mem_iff] at hs
    have := (mem_contemporaneousCandidates.mp hs).1
    simp at this
  have hR : (⟨2, 3⟩ : Vertex) ∈ phaseIIContemporaneous ci givenS candOrd ord2 N
      (itpdS ci true givenS candOrd ord2 N T serOrd) 1 1 := by
    unfold phaseIIContemporaneous
    apply phaseII_keeps (Inv := fun S => ∀ s, s ∈ S → s ≠ ⟨1, 2⟩) ord2 h2 _ _ ?_
      (fun S _ hS _ s hs => hS s (List.mem_filter.mp hs).1)
      (fun S hS => hdep _ (fun s hs => hS s (List.mem_filter.mp hs).1))
    · apply foldIS_keeps givenS _ _ (by simp) h10 hdep _ _ hcand hstart
      right
      rw [hc.mem_iff]
      exact mem_contemporaneousCandidates.mpr ⟨rfl, ⟨by decide, hN⟩, by simp⟩
    · intro s hs
      rcases foldIS_mem ci givenS _ _ _ _ _ s hs with hs | hs
      · exact hstart s hs
      · exact hcand s hs
  refine mem_subsetSearch.mpr ⟨hR, Or.inr ?_⟩
  unfold searchSeparates
  rw [List.any_eq_false]
  intro Q _
  rw [hdep]
  · simp
  · rintro s hs rfl
    rcases phaseIIContemporaneous_mem ci givenS candOrd ord2 hc h2 N _ 1 1 _
      (List.mem_filter.mp hs).1 with hs | hs | hs
    · simp at hs
    · exact hstart _ ((mem_insertAll _ _ _).mpr (Or.inr hs)) rfl
    · exact hcand _ ((hc.mem_iff _ _).mpr hs) rfl

end Chain

end ITPD
