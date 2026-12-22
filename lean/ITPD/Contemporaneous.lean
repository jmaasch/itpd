import ITPD.DependentNoise
import ITPD.SeparationContemporaneous

/-!
# Contemporaneous.lean : exactness with contemporaneous variables as candidates

The graph may have contemporaneous edges (edges inside a time step). No causal order of the
variables inside a time step is given. The procedure of this file finds, for every target
`Y = V^n_{t+1}`, the lagged parents of `Y` and the contemporaneous parents and children of `Y`. So
it finds the contemporaneous skeleton of every time step after the first one. It does not find the
direction of a contemporaneous edge.

The procedure, with `X = V^n_t`:

* Step (1): run Algorithm 1 (`itpdS`) for every target. The result is the adjacency list `A`. `A[Y]`
  has lagged variables only.
* Step (2): `S ← {X} ∪ A[Y]`. Visit the contemporaneous variables `Z` of `Y` (the other series at
  time step `t + 1`) with Lines 7-10 of Algorithm 1. The learned parents and ancestors of `Z` are
  read from `A`.
* Step (3): Phase II (Lines 11-15 of Algorithm 1) on that `S`. The result is `R(Y)`.
* Step (4), subset search: for every `Z` in `R(Y)` other than `X`, remove `Z` if
  `CI(Z ⊥ Y | R(Y) \ {Z} \ Q)` for some nonempty set `Q` of contemporaneous members of `R(Y)` other
  than `Z`. Every `Z` is tested against the same `R(Y)`. The result is `keep(Y)`.
* Step (5), symmetry check: a contemporaneous member `Z` of `keep(Y)` stays only if `Y` is in
  `keep(Z)`, so an edge stays only if it is found from both endpoints. The lagged members of
  `keep(Y)` stay.

Outline of the proof.
* No set separates two adjacent variables. So Steps (1)-(4) lose no lagged parent and no
  contemporaneous neighbor (`itpdS_keeps`, `phaseIIContemporaneous_keeps`). With contemporaneous
  edges `A[Y]` may also contain lagged variables that are not parents, so `itpdS_correct` does not
  apply.
* Every member of `R(Y)` other than `X` is dependent on `Y` given the rest of `R(Y)`
  (`phaseII_dependent`). This uses contraction and weak union.
* If `Z` in `R(Y)` is not adjacent to `Y` and not a descendant of `Y`, let `Q` be the descendants
  of `Y` in `R(Y)`. They are contemporaneous. By the local Markov property
  `Z ⊥ Y | R(Y) \ {Z} \ Q`, so `Q` is not empty, and Step (4) removes `Z` (`subsetSearch_removes`).
* If `Z` in `keep(Y)` is contemporaneous and not adjacent to `Y`, it is a descendant of `Y`. Then
  `Y` is not a descendant of `Z`, so Step (4) for the target `Z` removes `Y`, and Step (5) removes
  `Z`.

Results: `discoverContemporaneous_correct` (abstract CI answers, one target),
`itpdContemporaneousS_correct` (separation answers in a graph of the class `ContemporaneousDAG`,
every order), with links of lag at most `L` and with lag-1 links. `ContemporaneousSteps.lean` gives
a graph for which the output is wrong without Step (4), and wrong without Step (5).
-/

set_option autoImplicit false

namespace ITPD

/-! ## The procedure -/

/-- Step (2): the contemporaneous variables of `Y`: the other series at the time step of `Y`, in
increasing series index, before the candidate order is applied. -/
def contemporaneousCandidates (N : Nat) (y : Vertex) : List Vertex :=
  (slice N y.time).filter (fun z => z != y)

/-- Step (2): `S` starts as `{X} ∪ A[Y]`, then Lines 7-10 (`stepIS`) for every contemporaneous
variable in `cands`. Algorithm 1 always returns `X` in `A[Y]` (`mem_itpdS_self`), so for its `A`
the set `S` starts as `A[Y]`. -/
def phaseIContemporaneous (ci : CI) (givenS : Bool) (A : Adj) (x y : Vertex) (cands : List Vertex) :
    List Vertex :=
  cands.foldl (stepIS ci givenS A x y) (insertAll [x] (A y))

/-- Steps (2) and (3) for the target `Y = V^n_{t+1}`: Phase II (Lines 11-15) on the set `S` of
Step (2). `X` is not tested. Returns `R(Y)`. -/
def phaseIIContemporaneous (ci : CI) (givenS : Bool) (candOrd ord2 : List Vertex → List Vertex)
    (N : Nat) (A : Adj) (t n : Nat) : List Vertex :=
  phaseII ci ord2 true ⟨t, n⟩ ⟨t + 1, n⟩
    (phaseIContemporaneous ci givenS A ⟨t, n⟩ ⟨t + 1, n⟩
      (candOrd (contemporaneousCandidates N ⟨t + 1, n⟩)))

/-- All subsets of a list. -/
def subsets : List Vertex → List (List Vertex)
  | [] => [[]]
  | a :: L => subsets L ++ (subsets L).map (fun Q => a :: Q)

/-- Step (4): the contemporaneous members of `R(Y)` other than `Z`. -/
def searchPool (y : Vertex) (R : List Vertex) (z : Vertex) : List Vertex :=
  R.filter (fun w => w.time == y.time && w != z)

/-- Step (4) for one `Z`: is there a nonempty subset `Q` of the pool with
`CI(Z ⊥ Y | R(Y) \ {Z} \ Q)`? -/
def searchSeparates (ci : CI) (y : Vertex) (R : List Vertex) (z : Vertex) : Bool :=
  (subsets (searchPool y R z)).any (fun Q =>
    !Q.isEmpty && ci z y (R.filter (fun w => w != z && decide (w ∉ Q))))

/-- Step (4), subset search: `X` stays, and every other member `Z` of `R(Y)` stays if no nonempty
subset gives independence. Every `Z` is tested against the same `R(Y)`. Returns `keep(Y)`. -/
def subsetSearch (ci : CI) (x y : Vertex) (R : List Vertex) : List Vertex :=
  R.filter (fun z => z == x || !searchSeparates ci y R z)

/-- Steps (2)-(4) for the target `Y = V^n_{t+1}`: `keep(Y)`. -/
def keepContemporaneous (ci : CI) (givenS : Bool) (candOrd ord2 : List Vertex → List Vertex)
    (N : Nat) (A : Adj) (t n : Nat) : List Vertex :=
  subsetSearch ci ⟨t, n⟩ ⟨t + 1, n⟩ (phaseIIContemporaneous ci givenS candOrd ord2 N A t n)

/-- Step (5), symmetry check for the target `Y = V^n_{t+1}`, where `keep m` is `keep(V^m_{t+1})`:
the lagged members of `keep(Y)` stay, and a contemporaneous member `Z` stays only if `Y` is in
`keep(Z)`. -/
def symmetryCheck (keep : Nat → List Vertex) (t n : Nat) : List Vertex :=
  (keep n).filter (fun z => decide (z.time < t + 1) ||
    decide ((⟨t + 1, n⟩ : Vertex) ∈ keep z.series))

/-- Steps (2)-(5) for the target `Y = V^n_{t+1}`, with the adjacency list `A` of Step (1). -/
def discoverContemporaneous (ci : CI) (givenS : Bool) (candOrd ord2 : List Vertex → List Vertex)
    (N : Nat) (A : Adj) (t n : Nat) : List Vertex :=
  symmetryCheck (keepContemporaneous ci givenS candOrd ord2 N A t) t n

/-- Steps (2)-(5) for every target, with a fixed adjacency list `A`. The loops are those of Lines 2
and 3. The first time step has no target, so its entries stay empty. -/
def contemporaneousPass (ci : CI) (givenS : Bool) (candOrd ord2 : List Vertex → List Vertex)
    (N T : Nat) (serOrd : Nat → List Nat) (A : Adj) : Adj :=
  run (fun _ t n => discoverContemporaneous ci givenS candOrd ord2 N A t n) T serOrd

/-- **The procedure with contemporaneous variables as candidates**: Step (1), Algorithm 1 for every
target, then Steps (2)-(5) for every target. `givenS` (Line 9), the candidate order `candOrd`, the
Phase II order `ord2` and the series order `serOrd` are the parameters of `itpdS`. The instance with
the orders of `itpdPaper` is `itpdContemporaneous` (`Paper.lean`). -/
def itpdContemporaneousS (ci : CI) (givenS : Bool) (candOrd ord2 : List Vertex → List Vertex)
    (N T : Nat) (serOrd : Nat → List Nat) : Adj :=
  contemporaneousPass ci givenS candOrd ord2 N T serOrd
    (itpdS ci true givenS candOrd ord2 N T serOrd)

/-! ## Membership lemmas -/

theorem mem_contemporaneousCandidates {N : Nat} {y z : Vertex} :
    z ∈ contemporaneousCandidates N y ↔ z.time = y.time ∧ IsSeries N z ∧ z ≠ y := by
  unfold contemporaneousCandidates IsSeries
  rw [List.mem_filter, mem_slice]
  simp [and_assoc]

/-- `subsets L` lists exactly the sublists of `L`. -/
theorem mem_subsets : ∀ {L Q : List Vertex}, Q ∈ subsets L ↔ Q.Sublist L
  | [], Q => by simp [subsets]
  | a :: L, Q => by
    simp only [subsets, List.mem_append, List.mem_map, mem_subsets, List.sublist_cons_iff]
    constructor
    · rintro (h | ⟨r, hr, e⟩)
      · exact Or.inl h
      · exact Or.inr ⟨r, e.symm, hr⟩
    · rintro (h | ⟨r, e, hr⟩)
      · exact Or.inl h
      · exact Or.inr ⟨r, hr, e.symm⟩

/-- Members of `keep(Y)`. -/
theorem mem_subsetSearch {ci : CI} {x y : Vertex} {R : List Vertex} {z : Vertex} :
    z ∈ subsetSearch ci x y R ↔ z ∈ R ∧ (z = x ∨ searchSeparates ci y R z = false) := by
  unfold subsetSearch
  rw [List.mem_filter]
  simp

/-- Members of the output of the symmetry check. -/
theorem mem_symmetryCheck {keep : Nat → List Vertex} {t n : Nat} {z : Vertex} :
    z ∈ symmetryCheck keep t n ↔
      z ∈ keep n ∧ (z.time < t + 1 ∨ (⟨t + 1, n⟩ : Vertex) ∈ keep z.series) := by
  unfold symmetryCheck
  rw [List.mem_filter]
  simp

/-! ## A variable that no allowed set separates from the target is never lost

`Allowed` marks the variables that may be in a conditioning set, and `Inv` is a property that every
set `S'` of Phase II has. The lemmas are used for Algorithm 1 with the members of `V_{1:t}`, for
Steps (2)-(3) with no restriction, and in `ContemporaneousSteps.lean`. -/

section Keeps

variable {ci : CI} {y p : Vertex} {Allowed : Vertex → Prop} {Inv : List Vertex → Prop}

/-- Phase I (Lines 6-10, any start set `S`) keeps `p`. `hA` is the answer of the Line 10 test. -/
theorem foldIS_keeps (givenS : Bool) (A : Adj) (x : Vertex) (hx : Allowed x)
    (hA : ci p y (A p) = false)
    (hp : ∀ C : List Vertex, (∀ c, c ∈ C → Allowed c) → ci p y C = false) :
    ∀ (cands S : List Vertex), (∀ z, z ∈ cands → Allowed z) → (∀ s, s ∈ S → Allowed s) →
      p ∈ S ∨ p ∈ cands → p ∈ cands.foldl (stepIS ci givenS A x y) S
  | [], _, _, _, h => h.resolve_right List.not_mem_nil
  | z :: cands, S, hc, hS, h => by
    rw [List.foldl_cons]
    refine foldIS_keeps givenS A x hx hA hp cands _
      (fun w hw => hc w (List.mem_cons.mpr (Or.inr hw))) ?_ ?_
    · intro s hs
      rcases (stepIS_sub ci givenS A x y S z s).mp hs with h | ⟨h, _⟩
      · exact hS s h
      · exact h ▸ hc z (List.mem_cons.mpr (Or.inl rfl))
    · rcases h with h | h
      · exact Or.inl ((stepIS_sub ci givenS A x y S z p).mpr (Or.inl h))
      · rcases List.mem_cons.mp h with h | h
        · subst h
          left
          have h8 : ci p y [] = false := hp [] (fun _ h => absurd h List.not_mem_nil)
          have h9 : ci p y S = false := hp S hS
          have h9' : ci p y [x] = false :=
            hp [x] (fun c hc => by rw [List.mem_singleton.mp hc]; exact hx)
          have e : stepIS ci givenS A x y S p = insertAll S [p] := by
            cases givenS <;> simp [stepIS, stepIGivenX, h8, h9, h9', hA]
          rw [e]
          exact (mem_insertAll S [p] p).mpr (Or.inr (List.mem_singleton.mpr rfl))
        · exact Or.inr h

/-- The loop of Lines 13-15 keeps `p`. `hInv`: Line 15 keeps the property `Inv` of `S'`. `hp`: `p`
is dependent on `Y` given the rest of every set with this property. -/
theorem foldII_keeps
    (hInv : ∀ (S : List Vertex) (z : Vertex), Inv S → ci z y (S.filter (fun s => s != z)) = true →
      Inv (S.filter (fun s => s != z)))
    (hp : ∀ S : List Vertex, Inv S → ci p y (S.filter (fun s => s != p)) = false) :
    ∀ (L : List Vertex) (st : List Vertex × List Vertex), Inv st.2 →
      p ∈ st.1 ∨ p ∈ L → p ∈ (L.foldl (stepII ci y) st).1
  | [], _, _, h => h.resolve_right List.not_mem_nil
  | z :: L, st, hS, h => by
    rw [List.foldl_cons]
    by_cases hci : ci z y (st.2.filter (fun s => s != z)) = true
    · have e : stepII ci y st z = (st.1, st.2.filter (fun s => s != z)) := by
        unfold stepII
        rw [if_pos hci]
      rw [e]
      refine foldII_keeps hInv hp L _ (hInv _ _ hS hci) ?_
      rcases h with h | h
      · exact Or.inl h
      · rcases List.mem_cons.mp h with h | h
        · subst h
          rw [hp _ hS] at hci
          exact absurd hci (by simp)
        · exact Or.inr h
    · have e : stepII ci y st z = (st.1 ++ [z], st.2) := by
        unfold stepII
        rw [if_neg hci]
      rw [e]
      refine foldII_keeps hInv hp L _ hS ?_
      rcases h with h | h
      · exact Or.inl (List.mem_append.mpr (Or.inl h))
      · rcases List.mem_cons.mp h with h | h
        · exact Or.inl (List.mem_append.mpr (Or.inr (List.mem_singleton.mpr h)))
        · exact Or.inr h

/-- Phase II (Lines 11-15) keeps `p`. -/
theorem phaseII_keeps (ord2 : List Vertex → List Vertex) (h2 : IsOrder ord2) (x : Vertex)
    (S : List Vertex) (hS : Inv S)
    (hInv : ∀ (S : List Vertex) (z : Vertex), Inv S → ci z y (S.filter (fun s => s != z)) = true →
      Inv (S.filter (fun s => s != z)))
    (hp : ∀ S : List Vertex, Inv S → ci p y (S.filter (fun s => s != p)) = false) (hpS : p ∈ S) :
    p ∈ phaseII ci ord2 true x y S := by
  unfold phaseII
  apply foldII_keeps hInv hp _ _ hS
  by_cases hpx : p = x
  · left
    simp [initPa, hpx]
  · right
    rw [h2.mem_iff]
    simp [candsII, initPa, hpS, hpx]

end Keeps

/-- `X` is in the output of Phase II, for arbitrary CI answers. -/
theorem mem_phaseII_self (ci : CI) (ord2 : List Vertex → List Vertex) (x y : Vertex)
    (S : List Vertex) : x ∈ phaseII ci ord2 true x y S := by
  have key : ∀ (L : List Vertex) (st : List Vertex × List Vertex), x ∈ st.1 →
      x ∈ (L.foldl (stepII ci y) st).1 := by
    intro L
    induction L with
    | nil => exact fun _ h => h
    | cons z L ih =>
      intro st h
      rw [List.foldl_cons]
      apply ih
      unfold stepII
      split
      · exact h
      · exact List.mem_append.mpr (Or.inl h)
  exact key _ _ (by simp [initPa])

/-- The entry `A[Y]` of Algorithm 1 for `Y = V^n_{t+1}` is the output of Lines 4-15 with a learned
graph whose entries are earlier observed variables. -/
theorem itpdS_entry (ci : CI) (givenS : Bool) (candOrd ord2 : List Vertex → List Vertex)
    (hc : IsOrder candOrd) (h2 : IsOrder ord2) (N T : Nat) (serOrd : Nat → List Nat)
    (hser : IsSeriesOrder N serOrd) (t n : Nat) (ht : 1 ≤ t) (htT : t < T) (hn1 : 1 ≤ n)
    (hnN : n ≤ N) :
    ∃ A', LearnedPast N A' ∧ itpdS ci true givenS candOrd ord2 N T serOrd ⟨t + 1, n⟩ =
      discoverS ci true givenS candOrd ord2 N A' t n := by
  rcases foldTime_last _ serOrd t n (LearnedPast N) (timeSteps T) emptyAdj
      (fun B s m hs hm hB => runSeriesS_learnedPast ci true givenS candOrd ord2 hc h2 N B s m
        (mem_timeSteps.mp hs).1 ((mem_serOrd hser s m).mp hm) hB)
      (learnedPast_empty N) (mem_timeSteps.mpr ⟨ht, htT⟩)
      ((mem_serOrd hser t n).mpr ⟨hn1, hnN⟩) with ⟨A', hA', he⟩
  exact ⟨A', hA', he⟩

/-- Algorithm 1 returns `X` in `A[Y]`, for arbitrary CI answers. -/
theorem mem_itpdS_self (ci : CI) (givenS : Bool) (candOrd ord2 : List Vertex → List Vertex)
    (hc : IsOrder candOrd) (h2 : IsOrder ord2) (N T : Nat) (serOrd : Nat → List Nat)
    (hser : IsSeriesOrder N serOrd) (t n : Nat) (ht : 1 ≤ t) (htT : t < T) (hn1 : 1 ≤ n)
    (hnN : n ≤ N) :
    (⟨t, n⟩ : Vertex) ∈ itpdS ci true givenS candOrd ord2 N T serOrd ⟨t + 1, n⟩ := by
  rcases itpdS_entry ci givenS candOrd ord2 hc h2 N T serOrd hser t n ht htT hn1 hnN with
    ⟨A', _, he⟩
  rw [he]
  exact mem_phaseII_self ci ord2 _ _ _

/-- **Algorithm 1 returns every variable of `V_{1:t}` that no subset of `V_{1:t}` separates from
`Y`.** The lagged parents of `Y` have this property. A lagged variable that is not a parent can also
have it, because of a path through a contemporaneous variable of `Y`. -/
theorem itpdS_keeps (ci : CI) (givenS : Bool) (candOrd ord2 : List Vertex → List Vertex)
    (hc : IsOrder candOrd) (h2 : IsOrder ord2) (N T : Nat) (serOrd : Nat → List Nat)
    (hser : IsSeriesOrder N serOrd) (t n : Nat) (ht : 1 ≤ t) (htT : t < T) (hn1 : 1 ≤ n)
    (hnN : n ≤ N) (p : Vertex) (hpp : p ∈ past N t)
    (hp : ∀ C : List Vertex, (∀ c, c ∈ C → c ∈ past N t) → ci p ⟨t + 1, n⟩ C = false) :
    p ∈ itpdS ci true givenS candOrd ord2 N T serOrd ⟨t + 1, n⟩ := by
  rcases itpdS_entry ci givenS candOrd ord2 hc h2 N T serOrd hser t n ht htT hn1 hnN with
    ⟨A', hA', he⟩
  rw [he]
  have hx : (⟨t, n⟩ : Vertex) ∈ past N t := mem_past.mpr ⟨ht, Nat.le_refl _, hn1, hnN⟩
  have hcand : ∀ z, z ∈ candOrd (candidates N t ⟨t, n⟩) ↔ z ∈ past N t ∧ z ≠ ⟨t, n⟩ := by
    intro z
    rw [hc.mem_iff]
    exact mem_candidates N t _ z
  have hstart : ∀ s, s ∈ [(⟨t, n⟩ : Vertex)] → s ∈ past N t :=
    fun s hs => by rw [List.mem_singleton.mp hs]; exact hx
  unfold discoverS
  apply phaseII_keeps (Inv := fun S => ∀ s, s ∈ S → s ∈ past N t) ord2 h2 _ _ ?_
    (fun S _ hS _ s hs => hS s (List.mem_filter.mp hs).1)
    (fun S hS => hp _ (fun s hs => hS s (List.mem_filter.mp hs).1))
  · unfold phaseIS
    apply foldIS_keeps givenS A' ⟨t, n⟩ hx (hp _ (fun u hu => (hA'.past_of_mem hpp hu).1)) hp _ _
      (fun z hz => ((hcand z).mp hz).1) hstart
    by_cases hpx : p = ⟨t, n⟩
    · exact Or.inl (List.mem_singleton.mpr hpx)
    · exact Or.inr ((hcand p).mpr ⟨hpp, hpx⟩)
  · intro s hs
    unfold phaseIS at hs
    rcases foldIS_mem ci givenS A' _ _ _ _ s hs with h | h
    · exact hstart s h
    · exact ((hcand s).mp h).1

/-! ## The hypotheses for abstract CI answers -/

/-- The properties of the CI answers that the proof uses, for the edge relation `E` and the strict
descendant relation `D` (`D u v`: `v` is a descendant of `u`) on the observed variables.
* `series`: every edge joins two of the `N` series.
* `descendant_of_edge`, `descendant_time`, `descendant_asymm`: a child is a descendant, a
  descendant is never earlier, and two variables are not descendants of each other.
* `set_eq`: the answer depends only on the members of the conditioning set.
* `adj`: two adjacent variables are reported dependent given every set.
* `contraction`: contraction followed by weak union. If `Z ⊥ Y | C` and `V ⊥ Y | C ∪ {Z}`, then
  `Z ⊥ Y | C ∪ {V}`. -/
structure ContemporaneousHyp (E D : Vertex → Vertex → Prop) (ci : CI) (N : Nat) : Prop where
  series : ∀ u v, E u v → IsSeries N u ∧ IsSeries N v
  descendant_of_edge : ∀ u v, E u v → D u v
  descendant_time : ∀ u v, D u v → u.time ≤ v.time
  descendant_asymm : ∀ u v, D u v → ¬ D v u
  set_eq : ∀ (z y : Vertex) (S S' : List Vertex), (∀ v, v ∈ S ↔ v ∈ S') → ci z y S = ci z y S'
  adj : ∀ (z y : Vertex) (S : List Vertex), E z y ∨ E y z → ci z y S = false
  contraction : ∀ (z v y : Vertex) (C : List Vertex), ci z y C = true → ci v y (z :: C) = true →
    ci z y (v :: C) = true

/-- The local Markov property of `y` with weak union: a set that contains every parent of `y`, no
descendant of `y` and not `y` separates `y` from every other variable that is not a parent and not a
descendant of `y`. -/
def LocalMarkovAt (E D : Vertex → Vertex → Prop) (ci : CI) (y : Vertex) : Prop :=
  ∀ (z : Vertex) (S : List Vertex), z ≠ y → ¬ E z y → ¬ D y z → y ∉ S → (∀ s, s ∈ S → ¬ D y s) →
    (∀ p, E p y → p ∈ S) → ci z y S = true

/-! ## Every member of `R(Y)` other than `X` is dependent on `Y` given the others -/

/-- `S ∪ L` has no duplicate if `S` has none. -/
theorem insertAll_nodup : ∀ (L S : List Vertex), S.Nodup → (insertAll S L).Nodup
  | [], _, h => h
  | a :: L, S, h => by
    unfold insertAll
    rw [List.foldl_cons]
    apply insertAll_nodup L
    by_cases ha : a ∈ S
    · rw [List.insert_of_mem ha]
      exact h
    · rw [List.insert_of_not_mem ha]
      exact List.nodup_cons.mpr ⟨ha, h⟩

/-- Lines 7-10 create no duplicate. -/
theorem foldIS_nodup (ci : CI) (givenS : Bool) (A : Adj) (x y : Vertex) :
    ∀ (cands S : List Vertex), S.Nodup → (cands.foldl (stepIS ci givenS A x y) S).Nodup
  | [], _, h => h
  | z :: cands, S, h => by
    rw [List.foldl_cons]
    apply foldIS_nodup ci givenS A x y cands
    rcases stepIS_cases ci givenS A x y S z with e | ⟨e, _⟩
    · rw [e]
      exact h
    · rw [e]
      exact insertAll_nodup [z] S h

section Procedure

variable {E D : Vertex → Vertex → Prop} {ci : CI} {N : Nat}

/-- The loop of Lines 13-15 keeps this property of the state (`pa`, `S'`): every member of `pa`
other than `X` is dependent on `Y` given the rest of `S'`. If a later step removes `V` from `S'`,
then `V ⊥ Y | S' \ {V}`. An independence `U ⊥ Y | S' \ {U, V}` would give `U ⊥ Y | S' \ {U}` by
contraction and weak union, so there is none. At the end `S'` and `pa` have the same members. -/
theorem foldII_dependent (H : ContemporaneousHyp E D ci N) (x y : Vertex) :
    ∀ (L : List Vertex) (st : List Vertex × List Vertex), L.Nodup → (∀ u, u ∈ st.1 → u ∉ L) →
      (∀ u, u ∈ st.2 ↔ u ∈ st.1 ∨ u ∈ L) →
      (∀ u, u ∈ st.1 → u = x ∨ ci u y (st.2.filter (fun s => s != u)) = false) →
      ∀ u, u ∈ (L.foldl (stepII ci y) st).1 → u = x ∨
        ci u y ((L.foldl (stepII ci y) st).1.filter (fun s => s != u)) = false
  | [], st, _, _, hmem, hdep, u, hu => by
    rcases hdep u hu with h | h
    · exact Or.inl h
    · right
      rw [← h]
      apply H.set_eq
      intro v
      simp [List.mem_filter, hmem]
  | z :: L, st, hnd, hdisj, hmem, hdep, u, hu => by
    rw [List.foldl_cons] at hu ⊢
    have hzL : z ∉ L := (List.nodup_cons.mp hnd).1
    have hz2 : z ∈ st.2 := (hmem z).mpr (Or.inr (List.mem_cons.mpr (Or.inl rfl)))
    by_cases hci : ci z y (st.2.filter (fun s => s != z)) = true
    · -- Line 15: `z` is removed from `S'`
      have e : stepII ci y st z = (st.1, st.2.filter (fun s => s != z)) := by
        unfold stepII
        rw [if_pos hci]
      rw [e] at hu ⊢
      refine foldII_dependent H x y L (st.1, st.2.filter (fun s => s != z))
        (List.nodup_cons.mp hnd).2
        (fun w hw hwL => hdisj w hw (List.mem_cons.mpr (Or.inr hwL))) ?_ ?_ u hu
      · intro w
        have hz1 : z ∉ st.1 := fun h => hdisj z h (List.mem_cons.mpr (Or.inl rfl))
        simp only [List.mem_filter, hmem, List.mem_cons, bne_iff_ne]
        constructor
        · rintro ⟨h | h | h, hne⟩
          · exact Or.inl h
          · exact absurd h hne
          · exact Or.inr h
        · rintro (h | h)
          · exact ⟨Or.inl h, fun e => hz1 (e ▸ h)⟩
          · exact ⟨Or.inr (Or.inr h), fun e => hzL (e ▸ h)⟩
      · intro w hw
        rcases hdep w hw with h | h
        · exact Or.inl h
        · right
          have hwz : w ≠ z := fun e => hdisj w hw (List.mem_cons.mpr (Or.inl e))
          have hw2 : w ∈ st.2 := (hmem w).mpr (Or.inl hw)
          cases hc : ci w y ((st.2.filter (fun s => s != z)).filter (fun s => s != w)) with
          | false => rfl
          | true =>
            have h1 : ci z y
                (w :: (st.2.filter (fun s => s != z)).filter (fun s => s != w)) = true := by
              rw [← hci]
              apply H.set_eq
              intro v
              simp only [List.mem_cons, List.mem_filter, bne_iff_ne]
              constructor
              · rintro (h | h)
                · subst h
                  exact ⟨hw2, hwz⟩
                · exact h.1
              · intro h
                by_cases hvw : v = w
                · exact Or.inl hvw
                · exact Or.inr ⟨h, hvw⟩
            have h2 := H.contraction w z y _ hc h1
            rw [← h2, ← h]
            apply H.set_eq
            intro v
            simp only [List.mem_cons, List.mem_filter, bne_iff_ne]
            constructor
            · rintro (h | h)
              · subst h
                exact ⟨hz2, fun e => hwz e.symm⟩
              · exact ⟨h.1.1, h.2⟩
            · intro h
              by_cases hvz : v = z
              · exact Or.inl hvz
              · exact Or.inr ⟨⟨h.1, hvz⟩, h.2⟩
    · -- Line 14: `z` is added to `pa`
      have e : stepII ci y st z = (st.1 ++ [z], st.2) := by
        unfold stepII
        rw [if_neg hci]
      rw [e] at hu ⊢
      refine foldII_dependent H x y L (st.1 ++ [z], st.2) (List.nodup_cons.mp hnd).2 ?_ ?_ ?_ u hu
      · intro w hw hwL
        rcases List.mem_append.mp hw with h | h
        · exact hdisj w h (List.mem_cons.mpr (Or.inr hwL))
        · exact hzL (List.mem_singleton.mp h ▸ hwL)
      · intro w
        simp only [hmem, List.mem_cons, List.mem_append, List.not_mem_nil, or_false, or_assoc]
      · intro w hw
        rcases List.mem_append.mp hw with h | h
        · exact hdep w h
        · right
          rw [List.mem_singleton.mp h]
          exact Bool.eq_false_iff.mpr hci

/-- **Every member of the output of Phase II other than `X` is dependent on `Y` given the rest of
the output**, for every start set `S` that contains `X`. -/
theorem phaseII_dependent (H : ContemporaneousHyp E D ci N) (ord2 : List Vertex → List Vertex)
    (h2 : IsOrder ord2) (x y : Vertex) (S : List Vertex) (hnd : S.Nodup) (hx : x ∈ S) :
    ∀ u, u ∈ phaseII ci ord2 true x y S → u = x ∨
      ci u y ((phaseII ci ord2 true x y S).filter (fun s => s != u)) = false := by
  have hL : ∀ z, z ∈ ord2 (candsII true x S) ↔ z ∈ S ∧ z ≠ x := by
    intro z
    rw [h2.mem_iff]
    simp [candsII, initPa]
  unfold phaseII
  apply foldII_dependent H x y
  · exact (h2 _).nodup_iff.mpr (hnd.filter _)
  · intro u hu hu2
    simp [initPa] at hu
    exact ((hL u).mp hu2).2 hu
  · intro u
    rw [hL]
    simp only [initPa, if_true, List.mem_singleton]
    constructor
    · intro h
      by_cases hux : u = x
      · exact Or.inl hux
      · exact Or.inr ⟨h, hux⟩
    · rintro (h | h)
      · exact h ▸ hx
      · exact h.1
  · intro u hu
    simp [initPa] at hu
    exact Or.inl hu

/-! ## The members of `R(Y)` -/

/-- Every member of `R(Y)` is `X`, a member of `A[Y]` or a contemporaneous variable of `Y`, for
arbitrary CI answers. -/
theorem phaseIIContemporaneous_mem (ci : CI) (givenS : Bool)
    (candOrd ord2 : List Vertex → List Vertex) (hc : IsOrder candOrd) (h2 : IsOrder ord2) (N : Nat)
    (A : Adj) (t n : Nat) (u : Vertex)
    (hu : u ∈ phaseIIContemporaneous ci givenS candOrd ord2 N A t n) :
    u = ⟨t, n⟩ ∨ u ∈ A ⟨t + 1, n⟩ ∨ u ∈ contemporaneousCandidates N ⟨t + 1, n⟩ := by
  unfold phaseIIContemporaneous phaseII at hu
  rcases foldII_mem ci _ _ _ u hu with h | h
  · left
    simpa [initPa] using h
  · rw [h2.mem_iff] at h
    have hS := (List.mem_filter.mp h).1
    unfold phaseIContemporaneous at hS
    rcases foldIS_mem ci givenS A _ _ _ _ u hS with h | h
    · rcases (mem_insertAll _ _ u).mp h with h | h
      · exact Or.inl (List.mem_singleton.mp h)
      · exact Or.inr (Or.inl h)
    · exact Or.inr (Or.inr ((hc.mem_iff _ u).mp h))

/-- Steps (2) and (3) keep every variable of the start set or of the candidates that no set
separates from `Y`. -/
theorem phaseIIContemporaneous_keeps (ci : CI) (givenS : Bool)
    (candOrd ord2 : List Vertex → List Vertex) (hc : IsOrder candOrd) (h2 : IsOrder ord2) (N : Nat)
    (A : Adj) (t n : Nat) (p : Vertex) (hp : ∀ C : List Vertex, ci p ⟨t + 1, n⟩ C = false)
    (h : p = ⟨t, n⟩ ∨ p ∈ A ⟨t + 1, n⟩ ∨ p ∈ contemporaneousCandidates N ⟨t + 1, n⟩) :
    p ∈ phaseIIContemporaneous ci givenS candOrd ord2 N A t n := by
  have hp' : ∀ C : List Vertex, (∀ c, c ∈ C → True) → ci p ⟨t + 1, n⟩ C = false :=
    fun C _ => hp C
  unfold phaseIIContemporaneous
  apply phaseII_keeps (Inv := fun _ => True) ord2 h2 _ _ trivial (fun _ _ _ _ => trivial)
    (fun _ _ => hp _)
  unfold phaseIContemporaneous
  apply foldIS_keeps (Allowed := fun _ => True) givenS A _ trivial (hp _) hp' _ _
    (fun _ _ => trivial) (fun _ _ => trivial)
  rw [mem_insertAll, hc.mem_iff, List.mem_singleton, or_assoc]
  exact h

/-- Every member of `R(Y)` other than `X` is dependent on `Y` given the rest of `R(Y)`. -/
theorem phaseIIContemporaneous_dependent (H : ContemporaneousHyp E D ci N) (givenS : Bool)
    (candOrd ord2 : List Vertex → List Vertex) (h2 : IsOrder ord2) (A : Adj) (t n : Nat) :
    ∀ u, u ∈ phaseIIContemporaneous ci givenS candOrd ord2 N A t n → u = ⟨t, n⟩ ∨
      ci u ⟨t + 1, n⟩ ((phaseIIContemporaneous ci givenS candOrd ord2 N A t n).filter
        (fun s => s != u)) = false := by
  have hnd : (insertAll [(⟨t, n⟩ : Vertex)] (A ⟨t + 1, n⟩)).Nodup :=
    insertAll_nodup _ _ (by simp)
  have hx : ∀ (cands S : List Vertex) (x y : Vertex), x ∈ S →
      x ∈ cands.foldl (stepIS ci givenS A x y) S := by
    intro cands
    induction cands with
    | nil => exact fun _ _ _ h => h
    | cons z cands ih =>
      intro S x y h
      rw [List.foldl_cons]
      exact ih _ x y ((stepIS_sub ci givenS A x y S z x).mpr (Or.inl h))
  exact phaseII_dependent H ord2 h2 _ _ _ (foldIS_nodup ci givenS A _ _ _ _ hnd)
    (hx _ _ _ _ ((mem_insertAll _ _ _).mpr (Or.inl (List.mem_singleton.mpr rfl))))

/-! ## The subset search -/

/-- The subset search keeps every variable that no set separates from `Y`. -/
theorem subsetSearch_keeps (x y p : Vertex) (R : List Vertex)
    (hp : ∀ C : List Vertex, ci p y C = false) (h : p ∈ R) : p ∈ subsetSearch ci x y R := by
  refine mem_subsetSearch.mpr ⟨h, Or.inr ?_⟩
  unfold searchSeparates
  simp [hp]

/-- **The subset search removes every member `Z` of `R(Y)` that is not adjacent to `Y` and not a
descendant of `Y`.** `R` has no variable later than `Y`, does not contain `Y`, contains every
parent of `Y`, and `Z` is dependent on `Y` given the rest of `R`. The set `Q` that the search finds
at the latest is the set of descendants of `Y` in `R`. -/
theorem subsetSearch_removes (H : ContemporaneousHyp E D ci N) (x y z : Vertex) (R : List Vertex)
    (hM : LocalMarkovAt E D ci y) (htime : ∀ w, w ∈ R → w.time ≤ y.time) (hyR : y ∉ R)
    (hpa : ∀ p, E p y → p ∈ R) (hdep : ci z y (R.filter (fun s => s != z)) = false) (hzx : z ≠ x)
    (hzy : z ≠ y) (hzp : ¬ E z y) (hzd : ¬ D y z) : z ∉ subsetSearch ci x y R := by
  classical
  intro hz
  have hno := (mem_subsetSearch.mp hz).2.resolve_left hzx
  -- `Q`: the descendants of `y` in the pool
  let Q := (searchPool y R z).filter (fun w => decide (D y w))
  have hQmem : ∀ w, w ∈ Q ↔ w ∈ R ∧ w.time = y.time ∧ w ≠ z ∧ D y w := by
    intro w
    simp only [Q, searchPool, List.mem_filter, Bool.and_eq_true, beq_iff_eq, bne_iff_ne,
      decide_eq_true_eq, and_assoc]
  -- the rest of `R` separates `z` and `y`
  have hsep : ci z y (R.filter (fun w => w != z && decide (w ∉ Q))) = true := by
    apply hM z _ hzy hzp hzd
    · intro h
      exact hyR (List.mem_filter.mp h).1
    · intro w hw hd
      rw [List.mem_filter] at hw
      simp only [Bool.and_eq_true, bne_iff_ne, decide_eq_true_eq] at hw
      exact hw.2.2 ((hQmem w).mpr ⟨hw.1, Nat.le_antisymm (htime w hw.1) (H.descendant_time _ _ hd),
        hw.2.1, hd⟩)
    · intro p hp
      rw [List.mem_filter]
      simp only [Bool.and_eq_true, bne_iff_ne, decide_eq_true_eq]
      refine ⟨hpa p hp, fun e => hzp (e ▸ hp), fun h => ?_⟩
      exact H.descendant_asymm _ _ (H.descendant_of_edge _ _ hp) ((hQmem p).mp h).2.2.2
  -- `Q` is not empty: otherwise `z` would be independent of `y` given the rest of `R`
  have hQne : Q ≠ [] := by
    intro hQ
    rw [hQ] at hsep
    simp only [List.not_mem_nil, not_false_eq_true, decide_true, Bool.and_true] at hsep
    rw [hdep] at hsep
    exact Bool.noConfusion hsep
  have : searchSeparates ci y R z = true := by
    unfold searchSeparates
    rw [List.any_eq_true]
    refine ⟨Q, mem_subsets.mpr List.filter_sublist, ?_⟩
    rw [hsep]
    simp [hQne]
  rw [this] at hno
  exact Bool.noConfusion hno

/-! ## Exactness for one target -/

/-- Step (4) for the target `V^m_{t+1}`: a member of `keep` other than `X` that is not adjacent to
the target is a descendant of the target. `hpa`: every lagged parent of the target is in its entry
of `A`. -/
theorem keepContemporaneous_descendant (H : ContemporaneousHyp E D ci N) (givenS : Bool)
    (candOrd ord2 : List Vertex → List Vertex) (hc : IsOrder candOrd) (h2 : IsOrder ord2)
    (A : Adj) (hA : LearnedPast N A) (t m : Nat)
    (hpa : ∀ p, E p ⟨t + 1, m⟩ → p.time < t + 1 → p ∈ A ⟨t + 1, m⟩)
    (hM : LocalMarkovAt E D ci ⟨t + 1, m⟩) (z : Vertex)
    (hz : z ∈ keepContemporaneous ci givenS candOrd ord2 N A t m) (hzx : z ≠ ⟨t, m⟩)
    (hzp : ¬ E z ⟨t + 1, m⟩) : D ⟨t + 1, m⟩ z := by
  refine Classical.byContradiction fun hzd => ?_
  have hmem := phaseIIContemporaneous_mem ci givenS candOrd ord2 hc h2 N A t m
  have hbound : ∀ w, w ∈ phaseIIContemporaneous ci givenS candOrd ord2 N A t m →
      w.time ≤ t + 1 ∧ w ≠ ⟨t + 1, m⟩ := by
    intro w hw
    rcases hmem w hw with h | h | h
    · subst h
      simp
    · have := hA _ _ h
      refine ⟨by simp at this; omega, fun e => ?_⟩
      rw [e] at this
      simp at this
    · have := mem_contemporaneousCandidates.mp h
      exact ⟨Nat.le_of_eq this.1, this.2.2⟩
  have hzR := (mem_subsetSearch.mp hz).1
  refine subsetSearch_removes H ⟨t, m⟩ ⟨t + 1, m⟩ z _ hM (fun w hw => (hbound w hw).1)
    (fun h => (hbound _ h).2 rfl) ?_ ?_ hzx (hbound z hzR).2 hzp hzd hz
  · intro p hp
    apply phaseIIContemporaneous_keeps ci givenS candOrd ord2 hc h2 N A t m p
      (fun C => H.adj _ _ C (Or.inl hp))
    have ht := H.descendant_time _ _ (H.descendant_of_edge _ _ hp)
    rcases Nat.lt_or_eq_of_le ht with h | h
    · exact Or.inr (Or.inl (hpa p hp h))
    · refine Or.inr (Or.inr (mem_contemporaneousCandidates.mpr ⟨h, (H.series _ _ hp).1, ?_⟩))
      intro e
      rw [e] at hp
      have hd := H.descendant_of_edge _ _ hp
      exact H.descendant_asymm _ _ hd hd
  · exact (phaseIIContemporaneous_dependent H givenS candOrd ord2 h2 A t m z hzR).resolve_left hzx

/-- Steps (2)-(4) for the target `V^m_{t+1}` keep every contemporaneous parent and child of the
target. -/
theorem keepContemporaneous_neighbor (H : ContemporaneousHyp E D ci N) (givenS : Bool)
    (candOrd ord2 : List Vertex → List Vertex) (hc : IsOrder candOrd) (h2 : IsOrder ord2)
    (A : Adj) (t m : Nat) (z : Vertex) (hzt : z.time = t + 1)
    (hz : E z ⟨t + 1, m⟩ ∨ E ⟨t + 1, m⟩ z) :
    z ∈ keepContemporaneous ci givenS candOrd ord2 N A t m := by
  have hadj : ∀ C : List Vertex, ci z ⟨t + 1, m⟩ C = false := fun C => H.adj _ _ C hz
  apply subsetSearch_keeps _ _ _ _ hadj
  apply phaseIIContemporaneous_keeps ci givenS candOrd ord2 hc h2 N A t m z hadj
  have hs : IsSeries N z := by
    rcases hz with h | h
    · exact (H.series _ _ h).1
    · exact (H.series _ _ h).2
  refine Or.inr (Or.inr (mem_contemporaneousCandidates.mpr ⟨hzt, hs, ?_⟩))
  intro e
  rw [e, or_self] at hz
  have hd := H.descendant_of_edge _ _ hz
  exact H.descendant_asymm _ _ hd hd

/-- **One target, abstract CI answers.** Let `A` be any adjacency list whose entries are earlier
observed variables. Let `Y = V^n_{t+1}` have its lag-1 self edge. Suppose that for `Y` and for
every contemporaneous descendant `V` of `Y`, `A[V]` contains every lagged parent of `V` (`hpa`) and
`V` has the local Markov property (`hM`). Then Steps (2)-(5) return the lagged parents of `Y` and
the contemporaneous parents and children of `Y`, for every candidate order and every Phase II
order. -/
theorem discoverContemporaneous_correct (H : ContemporaneousHyp E D ci N) (givenS : Bool)
    (candOrd ord2 : List Vertex → List Vertex) (hc : IsOrder candOrd) (h2 : IsOrder ord2)
    (A : Adj) (hA : LearnedPast N A) (t n : Nat) (hlag1 : E ⟨t, n⟩ ⟨t + 1, n⟩)
    (hpa : ∀ v : Vertex, v = ⟨t + 1, n⟩ ∨ (v.time = t + 1 ∧ D ⟨t + 1, n⟩ v) →
      ∀ p, E p v → p.time < t + 1 → p ∈ A v)
    (hM : ∀ v : Vertex, v = ⟨t + 1, n⟩ ∨ (v.time = t + 1 ∧ D ⟨t + 1, n⟩ v) →
      LocalMarkovAt E D ci v) :
    ∀ u, u ∈ discoverContemporaneous ci givenS candOrd ord2 N A t n ↔
      (u.time < t + 1 ∧ E u ⟨t + 1, n⟩) ∨
        (u.time = t + 1 ∧ (E u ⟨t + 1, n⟩ ∨ E ⟨t + 1, n⟩ u)) := by
  intro u
  unfold discoverContemporaneous
  rw [mem_symmetryCheck]
  constructor
  · rintro ⟨hu, hsym⟩
    refine Classical.byContradiction fun hnot => ?_
    have hup : ¬ E u ⟨t + 1, n⟩ := by
      intro h
      have ht := H.descendant_time _ _ (H.descendant_of_edge _ _ h)
      rcases Nat.lt_or_eq_of_le ht with ht | ht
      · exact hnot (Or.inl ⟨ht, h⟩)
      · exact hnot (Or.inr ⟨ht, Or.inl h⟩)
    -- `u` is a descendant of `Y`, so it is contemporaneous
    have hd : D ⟨t + 1, n⟩ u := keepContemporaneous_descendant H givenS candOrd ord2 hc h2 A hA t n
      (hpa _ (Or.inl rfl)) (hM _ (Or.inl rfl)) u hu (fun e => hup (e ▸ hlag1)) hup
    have hge : t + 1 ≤ u.time := H.descendant_time _ _ hd
    have hut : u.time = t + 1 := by
      rcases phaseIIContemporaneous_mem ci givenS candOrd ord2 hc h2 N A t n u
        (mem_subsetSearch.mp hu).1 with h | h | h
      · rw [h] at hge
        simp at hge
        omega
      · have := (hA _ _ h).2.1
        simp at this
        omega
      · exact (mem_contemporaneousCandidates.mp h).1
    -- Step (5): `Y` is in `keep(u)`, so `Y` is a descendant of `u`
    have hsym' := hsym.resolve_left (by omega)
    have hue : u = ⟨t + 1, u.series⟩ := by rw [← hut]
    have hdu : D ⟨t + 1, u.series⟩ ⟨t + 1, n⟩ := by
      have hv : u = ⟨t + 1, n⟩ ∨ (u.time = t + 1 ∧ D ⟨t + 1, n⟩ u) := Or.inr ⟨hut, hd⟩
      refine keepContemporaneous_descendant H givenS candOrd ord2 hc h2 A hA t u.series
        ?_ ?_ ⟨t + 1, n⟩ hsym' ?_ ?_
      · rw [← hue]
        exact hpa u hv
      · rw [← hue]
        exact hM u hv
      · intro e
        simp at e
      · rw [← hue]
        exact fun h => hnot (Or.inr ⟨hut, Or.inr h⟩)
    rw [← hue] at hdu
    exact H.descendant_asymm _ _ hd hdu
  · rintro (⟨hut, h⟩ | ⟨hut, h⟩)
    · have hadj : ∀ C : List Vertex, ci u ⟨t + 1, n⟩ C = false := fun C => H.adj _ _ C (Or.inl h)
      refine ⟨?_, Or.inl hut⟩
      apply subsetSearch_keeps _ _ _ _ hadj
      exact phaseIIContemporaneous_keeps ci givenS candOrd ord2 hc h2 N A t n u hadj
        (Or.inr (Or.inl (hpa _ (Or.inl rfl) u h hut)))
    · refine ⟨keepContemporaneous_neighbor H givenS candOrd ord2 hc h2 A t n u hut h, Or.inr ?_⟩
      have hue : u = ⟨t + 1, u.series⟩ := by rw [← hut]
      apply keepContemporaneous_neighbor H givenS candOrd ord2 hc h2 A t u.series _ rfl
      rw [← hue]
      exact h.symm

end Procedure

/-! ## The graph class -/

/-- An ancestor is never later, for every relation whose edges do not point backward in time. -/
theorem Anc.time_le_of_edge_le {E : Vertex → Vertex → Prop} (hf : ∀ u v, E u v → u.time ≤ v.time)
    {u v : Vertex} (h : Anc E u v) : u.time ≤ v.time := by
  induction h with
  | edge h => exact hf _ _ h
  | step _ h ih => exact Nat.le_trans ih (hf _ _ h)

/-- The process graph with the latent steps `0, …, H` before the `T` observed steps, `N` series, and
contemporaneous edges allowed at every time step. Links of any lag are allowed, and the edges may
change from one time step to the next. -/
structure ContemporaneousDAG (N T H : Nat) where
  /-- `E u v`: `u → v` is an edge of the full graph (latent steps included). -/
  E : Vertex → Vertex → Prop
  /-- No edge points backward in time. An edge inside a time step is allowed. -/
  notBackward : ∀ {u v : Vertex}, E u v → u.time ≤ v.time
  /-- No directed cycle. -/
  acyclic : ∀ v : Vertex, ¬ Anc E v v
  /-- Every edge joins two of the `N` series. So there is no contemporaneous latent variable. -/
  series : ∀ {u v : Vertex}, E u v → IsSeries N u ∧ IsSeries N v
  /-- A1 on the observed steps: `V^n_t → V^n_{t+1}`. -/
  lag1 : ∀ {t n : Nat}, 1 ≤ t → t < T → 1 ≤ n → n ≤ N → E ⟨t + H, n⟩ ⟨t + 1 + H, n⟩

/-- `u` is a lagged parent of `v`: a parent of `v` in an earlier time step. -/
def laggedParent {N T H : Nat} (G : ContemporaneousDAG N T H) (u v : Vertex) : Prop :=
  u.time < v.time ∧ G.E (emb H u) (emb H v)

/-- `u` is a contemporaneous neighbor of `v`: a parent or a child of `v` in the time step of `v`. -/
def contemporaneousNeighbor {N T H : Nat} (G : ContemporaneousDAG N T H) (u v : Vertex) : Prop :=
  u.time = v.time ∧ (G.E (emb H u) (emb H v) ∨ G.E (emb H v) (emb H u))

/-- The CI answers about observed variables are moral-ancestral separation in the full graph, latent
time steps included. -/
def ContemporaneousOracle {N T H : Nat} (G : ContemporaneousDAG N T H) (ci : CI) : Prop :=
  ∀ (z y : Vertex) (S : List Vertex),
    ci z y S = true ↔ MSep.msep G.E (emb H z) (emb H y) (S.map (emb H))

/-- All parents of `Y = V^n_{t+1}` and all parents of every contemporaneous descendant of `Y` are
observed variables (time `> H`). The descendants are needed for the symmetry check, which reads
`keep(Z)` for the contemporaneous variables `Z` in `keep(Y)`. The other contemporaneous variables
may have latent parents in the latent time steps. -/
def DescendantParentsObserved {N T H : Nat} (G : ContemporaneousDAG N T H) (t n : Nat) : Prop :=
  ∀ v : Vertex, v = emb H ⟨t + 1, n⟩ ∨ (v.time = t + 1 + H ∧ Anc G.E (emb H ⟨t + 1, n⟩) v) →
    ∀ w : Vertex, G.E w v → H + 1 ≤ w.time

section Model

variable {N T H : Nat} (G : ContemporaneousDAG N T H)

/-- A descendant belongs to a series. -/
theorem ContemporaneousDAG.series_of_anc {u v : Vertex} (h : Anc G.E u v) : IsSeries N v := by
  cases h with
  | edge h => exact (G.series h).2
  | step _ h => exact (G.series h).2

/-- An observed vertex of the full graph is the image of an observed variable. -/
theorem eq_emb_of_le {H : Nat} {w : Vertex} (hw : H ≤ w.time) :
    w = emb H ⟨w.time - H, w.series⟩ := by
  rcases w with ⟨wt, ws⟩
  simp only at hw
  simp [emb]
  omega

theorem emb_injective {H : Nat} {u v : Vertex} (h : emb H u = emb H v) : u = v := by
  rcases u with ⟨ut, us⟩
  rcases v with ⟨vt, vs⟩
  simp [emb] at h ⊢
  exact h

/-- **Separation in the full graph has the properties of `ContemporaneousHyp`.** -/
theorem contemporaneous_hyp (ci : CI) (h : ContemporaneousOracle G ci) :
    ContemporaneousHyp (fun u v => G.E (emb H u) (emb H v))
      (fun u v => Anc G.E (emb H u) (emb H v)) ci N where
  series := fun u v hE => G.series (u := emb H u) (v := emb H v) hE
  descendant_of_edge := fun _ _ hE => Anc.edge hE
  descendant_time := by
    intro u v hD
    have := Anc.time_le_of_edge_le (fun _ _ hE => G.notBackward hE) hD
    simp [emb] at this
    exact this
  descendant_asymm := fun _ _ h1 h2 => G.acyclic _ (h1.trans h2)
  set_eq := by
    intro z y S S' hS
    rw [Bool.eq_iff_iff, h, h]
    apply msep_congr
    intro v
    simp only [List.mem_map, hS]
  adj := by
    intro z y S hE
    cases hci : ci z y S with
    | false => rfl
    | true =>
      rcases hE with hE | hE
      · exact absurd ((h z y S).mp hci) (not_msep_of_edge _ hE)
      · exact absurd ((h z y S).mp hci) (not_msep_of_edge_rev _ hE)
  contraction := by
    intro z v y C h1 h2
    rw [h] at h1 h2 ⊢
    exact msep_contraction_weak_union h1 h2

/-- A variable whose parents are all observed has the local Markov property, for separation in the
full graph. -/
theorem contemporaneous_localMarkov (ci : CI) (h : ContemporaneousOracle G ci) (y : Vertex)
    (hobs : ∀ w, G.E w (emb H y) → H + 1 ≤ w.time) :
    LocalMarkovAt (fun u v => G.E (emb H u) (emb H v))
      (fun u v => Anc G.E (emb H u) (emb H v)) ci y := by
  intro z S hzy hzp hzd _ hSd hpa
  apply (h z y S).mpr
  apply msep_local_markov_acyclic G.acyclic (fun e => hzy (emb_injective e)) hzp hzd
  · intro s hs
    rcases List.mem_map.mp hs with ⟨c, hc, e⟩
    exact e ▸ hSd c hc
  · intro w hw
    have hew := eq_emb_of_le (Nat.le_of_succ_le (hobs w hw))
    rw [hew] at hw ⊢
    exact List.mem_map.mpr ⟨_, hpa _ hw, rfl⟩

/-- **Links of lag at most `L`**: for every target after step `L`, all parents of the target and of
its contemporaneous descendants are observed. -/
theorem descendantParentsObserved_of_lag (L : Nat) (hlag : ∀ u v, G.E u v → v.time ≤ u.time + L)
    (t n : Nat) (htL : L ≤ t) : DescendantParentsObserved G t n := by
  intro v hv w hw
  have h1 := hlag _ _ hw
  have h2 : v.time = t + 1 + H := by
    rcases hv with hv | hv
    · rw [hv]
      rfl
    · exact hv.1
  omega

/-- **Exactness with contemporaneous variables as candidates**
(`itpdContemporaneousS ci givenS candOrd ord2 N T serOrd`, both values of `givenS`, every order).
Under `ContemporaneousOracle G ci` (separation in the full graph), for `Y = V^n_{t+1}` with
`1 ≤ t < T`, `1 ≤ n ≤ N` and `DescendantParentsObserved G t n`, the output for `Y` is the set of
lagged parents and of contemporaneous parents and children of `Y`. -/
theorem itpdContemporaneousS_correct (ci : CI) (h : ContemporaneousOracle G ci) (givenS : Bool)
    (candOrd ord2 : List Vertex → List Vertex) (hc : IsOrder candOrd) (h2 : IsOrder ord2)
    (serOrd : Nat → List Nat) (hser : IsSeriesOrder N serOrd) (t n : Nat) (ht : 1 ≤ t)
    (htT : t < T) (hn1 : 1 ≤ n) (hnN : n ≤ N) (hobs : DescendantParentsObserved G t n) :
    ∀ u, u ∈ itpdContemporaneousS ci givenS candOrd ord2 N T serOrd ⟨t + 1, n⟩ ↔
      laggedParent G u ⟨t + 1, n⟩ ∨ contemporaneousNeighbor G u ⟨t + 1, n⟩ := by
  have H1 := contemporaneous_hyp G ci h
  -- the parents of `Y` and of its contemporaneous descendants are observed
  have hobs' : ∀ v : Vertex, v = ⟨t + 1, n⟩ ∨
      (v.time = t + 1 ∧ Anc G.E (emb H ⟨t + 1, n⟩) (emb H v)) →
      ∀ w, G.E w (emb H v) → H + 1 ≤ w.time := by
    intro v hv
    apply hobs (emb H v)
    rcases hv with hv | ⟨hvt, hv⟩
    · exact Or.inl (by rw [hv])
    · exact Or.inr ⟨by simp [emb, hvt], hv⟩
  have hentry : itpdContemporaneousS ci givenS candOrd ord2 N T serOrd ⟨t + 1, n⟩ =
      discoverContemporaneous ci givenS candOrd ord2 N
        (itpdS ci true givenS candOrd ord2 N T serOrd) t n := by
    rcases foldTime_last (fun _ t n => discoverContemporaneous ci givenS candOrd ord2 N
        (itpdS ci true givenS candOrd ord2 N T serOrd) t n) serOrd t n (fun _ => True) (timeSteps T)
        emptyAdj (fun _ _ _ _ _ _ => trivial) trivial (mem_timeSteps.mpr ⟨ht, htT⟩)
        ((mem_serOrd hser t n).mpr ⟨hn1, hnN⟩) with ⟨_, _, he⟩
    exact he
  intro u
  rw [hentry]
  refine discoverContemporaneous_correct H1 givenS candOrd ord2 hc h2 _
    (itpdS_learnedPast ci true givenS candOrd ord2 hc h2 N T serOrd hser) t n ?_ ?_ ?_ u
  · have := G.lag1 ht htT hn1 hnN
    simpa [emb] using this
  · -- Step (1) loses no lagged parent
    intro v hv p hp hpt
    have hvt : v.time = t + 1 := by
      rcases hv with hv | hv
      · rw [hv]
      · exact hv.1
    have hvs : IsSeries N v := (G.series hp).2
    have hps : IsSeries N p := (G.series hp).1
    have hp1 := hobs' v hv _ hp
    simp [emb] at hp1
    have hve : v = ⟨t + 1, v.series⟩ := by rw [← hvt]
    rw [hve]
    apply itpdS_keeps ci givenS candOrd ord2 hc h2 N T serOrd hser t v.series ht htT hvs.1 hvs.2 p
      (mem_past.mpr ⟨by omega, by omega, hps.1, hps.2⟩)
    intro C _
    rw [← hve]
    exact H1.adj p v C (Or.inl hp)
  · intro v hv
    exact contemporaneous_localMarkov G ci h v (hobs' v hv)

/-- **Links of lag at most `L`**: exact at every target after step `L`. -/
theorem itpdContemporaneousS_correct_lag (ci : CI) (h : ContemporaneousOracle G ci) (givenS : Bool)
    (L : Nat) (hlag : ∀ u v, G.E u v → v.time ≤ u.time + L)
    (candOrd ord2 : List Vertex → List Vertex) (hc : IsOrder candOrd) (h2 : IsOrder ord2)
    (serOrd : Nat → List Nat) (hser : IsSeriesOrder N serOrd) (t n : Nat) (htL : L ≤ t)
    (ht : 1 ≤ t) (htT : t < T) (hn1 : 1 ≤ n) (hnN : n ≤ N) :
    ∀ u, u ∈ itpdContemporaneousS ci givenS candOrd ord2 N T serOrd ⟨t + 1, n⟩ ↔
      laggedParent G u ⟨t + 1, n⟩ ∨ contemporaneousNeighbor G u ⟨t + 1, n⟩ :=
  itpdContemporaneousS_correct G ci h givenS candOrd ord2 hc h2 serOrd hser t n ht htT hn1 hnN
    (descendantParentsObserved_of_lag G L hlag t n htL)

/-- **Links of lag at most 1**: exact at every target `V^n_{t+1}`, `1 ≤ t < T`, `1 ≤ n ≤ N`. -/
theorem itpdContemporaneousS_correct_lag1 (ci : CI) (h : ContemporaneousOracle G ci) (givenS : Bool)
    (hlag : ∀ u v, G.E u v → v.time ≤ u.time + 1)
    (candOrd ord2 : List Vertex → List Vertex) (hc : IsOrder candOrd) (h2 : IsOrder ord2)
    (serOrd : Nat → List Nat) (hser : IsSeriesOrder N serOrd) (t n : Nat)
    (ht : 1 ≤ t) (htT : t < T) (hn1 : 1 ≤ n) (hnN : n ≤ N) :
    ∀ u, u ∈ itpdContemporaneousS ci givenS candOrd ord2 N T serOrd ⟨t + 1, n⟩ ↔
      laggedParent G u ⟨t + 1, n⟩ ∨ contemporaneousNeighbor G u ⟨t + 1, n⟩ :=
  itpdContemporaneousS_correct_lag G ci h givenS 1 hlag candOrd ord2 hc h2 serOrd hser t n ht ht
    htT hn1 hnN

/-- **A lagged variable that Algorithm 1 returns and that need not be a parent.** If
`U_t → W_{t+1} → Y_{t+1}`, no set of variables of the time steps `1, …, t` separates `U_t` from
`Y_{t+1}`, because the path goes through the contemporaneous variable `W_{t+1}`. So Algorithm 1
returns `U_t` in `A[Y]`, also when `U_t → Y_{t+1}` is not an edge. -/
theorem itpdS_mem_of_contemporaneous_chain (ci : CI) (h : ContemporaneousOracle G ci)
    (givenS : Bool) (candOrd ord2 : List Vertex → List Vertex) (hc : IsOrder candOrd)
    (h2 : IsOrder ord2)
    (serOrd : Nat → List Nat) (hser : IsSeriesOrder N serOrd) (t n : Nat) (ht : 1 ≤ t)
    (htT : t < T) (u w : Vertex) (hu : u ∈ past N t) (hw : w.time = t + 1)
    (h1 : G.E (emb H u) (emb H w)) (h3 : G.E (emb H w) (emb H ⟨t + 1, n⟩)) :
    u ∈ itpdS ci true givenS candOrd ord2 N T serOrd ⟨t + 1, n⟩ := by
  have hn := (G.series h3).2
  apply itpdS_keeps ci givenS candOrd ord2 hc h2 N T serOrd hser t n ht htT hn.1 hn.2 u hu
  intro C hC
  cases hci : ci u ⟨t + 1, n⟩ C with
  | false => rfl
  | true =>
    refine absurd ((h _ _ C).mp hci) (not_msep_of_chain _ h1 h3 ?_)
    intro hmem
    rcases List.mem_map.mp hmem with ⟨c, hc, e⟩
    have h4 := (mem_past.mp (hC c hc)).2.1
    rw [emb_injective e, hw] at h4
    omega

end Model

/-! ## The hypotheses can be met -/

/-- A graph of the class with a contemporaneous collider at every time step: every series has its
lag-1 self edge, and series 1 and series 2 are parents of series 3 at the same time step. -/
def contemporaneousCollider (N T H : Nat) : ContemporaneousDAG N T H where
  E u v := (IsSeries N u ∧ IsSeries N v) ∧ ((v.time = u.time + 1 ∧ v.series = u.series) ∨
    (v.time = u.time ∧ v.series = 3 ∧ (u.series = 1 ∨ u.series = 2)))
  notBackward := by
    intro u v h
    omega
  acyclic := by
    intro v h
    have := Anc.lt_of_edge_lt (fun w => 2 * w.time + if w.series = 3 then 1 else 0)
      (by
        intro u w huw
        have := huw.2
        split <;> split <;> omega) h
    exact Nat.lt_irrefl _ this
  series := fun h => h.1
  lag1 := by
    intro t n _ _ hn1 hnN
    simp [IsSeries]
    omega

/-- Separation answers exist for every graph (classical choice of the truth value). -/
theorem exists_contemporaneousOracle {N T H : Nat} (G : ContemporaneousDAG N T H) :
    ∃ ci : CI, ContemporaneousOracle G ci := by
  refine ⟨fun z y S =>
    @decide (MSep.msep G.E (emb H z) (emb H y) (S.map (emb H))) (Classical.propDecidable _), ?_⟩
  intro z y S
  exact @decide_eq_true_iff _ (Classical.propDecidable _)

end ITPD
