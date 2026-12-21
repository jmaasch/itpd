import ITPD.Latent

/-!
# DependentNoise.lean : exactness with dependent noise terms within a time step

The noise terms of one time step may be dependent; noise is independent across time steps. In the
graph, the dependence within one time step is a set of latent variables of that step: latent
confounders within one time step, called contemporaneous latent variables below. A vertex whose
series index is not one of `1, …, N` is a contemporaneous latent variable of its time step
(`IsSeries N v` says that `v` belongs to one of the `N` series). The graph
`DependentNoiseDAG N T H` keeps the latent time steps `0, …, H` of `Latent.lean` and adds
contemporaneous latent variables at every time step, with two conditions:

* N1 (`DependentNoiseDAG.forward`): an edge that starts at a variable of a series points strictly
  forward in time and ends at a variable of a series. So a contemporaneous latent variable has no
  observed parent and no parent in a latent time step; its parents are contemporaneous latent
  variables.
* N2 (`DependentNoiseDAG.withinStep`): an edge that starts at a contemporaneous latent variable
  ends in the time step of that variable. So its parents are contemporaneous latent variables of
  its own time step, and the observed variables that it reaches through latent variables only
  are all in its own time step.

The CI answers are the moral-ancestral separation of `Separation.lean` in the full graph, latent
variables included (`DependentNoiseOracle`). A contemporaneous latent variable is never a
candidate and never a member of a conditioning set, because Algorithm 1 only reads variables of
the `N` series.

Results:
* `msep_local_markov_within_step`: the local Markov property of a target with weak union, for
  the parents that belong to a series. A walk from an earlier variable into the time step of the
  target must enter it through a parent of the target that belongs to a series.
* `dependentNoise_targetHyp`: every target whose parents in the series are all observed
  (`SeriesParentsObserved`) satisfies `TargetHyp`, with the relation `obsPa` (parents among the
  observed variables of the `N` series).
* `itpdS_correct_dependent_noise`, `itpdS_correct_dependent_noise_lag`,
  `itpdS_correct_dependent_noise_lag1`: Algorithm 1 returns the observed parents of every such
  target. These are instances of `itpdS_correct`.
* `LatentDAG.toDependentNoise`: a graph of `Latent.lean` is a `DependentNoiseDAG` (one without
  contemporaneous latent variables that have an edge), with the same separation answers and the
  same parents.
* `commonLatent`: a graph of the class in which one latent variable of every time step is a
  parent of every series at that step.

Graphs that the two conditions exclude, and for which Algorithm 1 returns a variable that is not a
parent: a latent variable with an observed parent in the time step of the target
(`W_t → U → Y_t`, excluded by N1), a latent variable with an observed parent in an earlier time
step (`X_{t-1} → U → Y_t`, excluded by N1), and a latent variable with a child in an earlier time
step (`Y_t → U → A_{t-1}`, excluded by N1 and N2).
-/

set_option autoImplicit false

namespace ITPD

/-- `v` is a variable of one of the `N` series. A vertex without this property is a
contemporaneous latent variable: a latent variable within its time step. -/
def IsSeries (N : Nat) (v : Vertex) : Prop := 1 ≤ v.series ∧ v.series ≤ N

/-- A function that strictly increases along every edge strictly increases along every directed
path. -/
theorem Anc.lt_of_edge_lt {E : Vertex → Vertex → Prop} (m : Vertex → Nat)
    (hm : ∀ u v, E u v → m u < m v) {u v : Vertex} (h : Anc E u v) : m u < m v := by
  induction h with
  | edge h => exact hm _ _ h
  | step _ h ih => exact Nat.lt_trans ih (hm _ _ h)

/-! ## Separation with contemporaneous latent variables -/

section Separation

open MSep

variable {E : Vertex → Vertex → Prop} {Lat : Vertex → Prop}

/-- An edge never points backward in time. -/
theorem time_le_of_edge (hobs : ∀ u v, E u v → ¬ Lat u → u.time < v.time ∧ ¬ Lat v)
    (hlat : ∀ u v, E u v → Lat u → v.time = u.time) {u v : Vertex} (h : E u v) :
    u.time ≤ v.time := by
  by_cases hu : Lat u
  · exact Nat.le_of_eq (hlat _ _ h hu).symm
  · exact Nat.le_of_lt (hobs _ _ h hu).1

/-- An ancestor is never later. -/
theorem Anc.time_le (hobs : ∀ u v, E u v → ¬ Lat u → u.time < v.time ∧ ¬ Lat v)
    (hlat : ∀ u v, E u v → Lat u → v.time = u.time) {u v : Vertex} (h : Anc E u v) :
    u.time ≤ v.time := by
  induction h with
  | edge h => exact time_le_of_edge hobs hlat h
  | step _ h ih => exact Nat.le_trans ih (time_le_of_edge hobs hlat h)

/-- An ancestor that is not a contemporaneous latent variable is strictly earlier. -/
theorem Anc.time_lt_of_not_latent (hobs : ∀ u v, E u v → ¬ Lat u → u.time < v.time ∧ ¬ Lat v)
    (hlat : ∀ u v, E u v → Lat u → v.time = u.time) {u v : Vertex} (h : Anc E u v)
    (hu : ¬ Lat u) : u.time < v.time := by
  induction h with
  | edge h => exact (hobs _ _ h hu).1
  | step _ h ih => exact Nat.lt_of_lt_of_le ih (time_le_of_edge hobs hlat h)

/-- The ancestral closure of `{z, y} ∪ S` with `z` and `S` earlier than `y` has no vertex later
than `y`, and at the time of `y` it has only `y` and contemporaneous
latent variables. -/
theorem inAn_time_le_of_within_step (hobs : ∀ u v, E u v → ¬ Lat u → u.time < v.time ∧ ¬ Lat v)
    (hlat : ∀ u v, E u v → Lat u → v.time = u.time) {z y : Vertex} {S : List Vertex}
    (hz : z.time < y.time) (hS : ∀ s, s ∈ S → s.time < y.time) {v : Vertex}
    (hv : InAn E z y S v) : v.time < y.time ∨ (v.time = y.time ∧ (v = y ∨ Lat v)) := by
  rcases hv with ⟨a, ha, hva⟩
  have hat : a = y ∨ a.time < y.time := by
    rcases ha with ha | ha | ha
    · subst ha
      exact Or.inr hz
    · exact Or.inl ha
    · exact Or.inr (hS _ ha)
  rcases hva with hva | hva
  · subst hva
    rcases hat with hat | hat
    · exact Or.inr ⟨by rw [hat], Or.inl hat⟩
    · exact Or.inl hat
  · have hay : a.time ≤ y.time := by
      rcases hat with hat | hat
      · rw [hat]
        exact Nat.le_refl _
      · exact Nat.le_of_lt hat
    by_cases hn : Lat v
    · have h1 := Nat.le_trans (Anc.time_le hobs hlat hva) hay
      rcases Nat.lt_or_eq_of_le h1 with h2 | h2
      · exact Or.inl h2
      · exact Or.inr ⟨h2, Or.inr hn⟩
    · exact Or.inl (Nat.lt_of_lt_of_le (Anc.time_lt_of_not_latent hobs hlat hva hn) hay)

/-- **Local Markov property of `y` with weak union, with contemporaneous latent variables.** `Lat`
marks the contemporaneous latent variables. An edge that starts outside `Lat` points strictly
forward in time and ends outside `Lat` (`hobs`); an edge that starts in `Lat` stays in its time
step (`hlat`). If `z` and the members of `S` are earlier than `y`, every parent of `y` outside
`Lat` is in `S`, and `z` is not a parent of `y`, then `S` separates `z` and `y`. The parents of
`y` in `Lat` are not in `S`.

Proof: every vertex of a walk that starts at `z` is earlier than `y`. A step from an earlier
vertex `w` to a vertex `v` of the time step of `y` is impossible: `v` is `y` or a member of `Lat`
at that step, a member of `Lat` has no earlier parent and no earlier child, and a common child of
`w` and `v` in the ancestral closure is `y` itself, because every other vertex of that step in the
closure is in `Lat`. So `w` is a parent of `y` outside `Lat`, which is in `S` and blocked. -/
theorem msep_local_markov_within_step (hobs : ∀ u v, E u v → ¬ Lat u → u.time < v.time ∧ ¬ Lat v)
    (hlat : ∀ u v, E u v → Lat u → v.time = u.time) {z y : Vertex} {S : List Vertex}
    (hz : z.time < y.time) (hzp : ¬ E z y) (hS : ∀ s, s ∈ S → s.time < y.time)
    (hpa : ∀ p, E p y → ¬ Lat p → p ∈ S) : msep E z y S := by
  have hzy : z ≠ y := by
    intro e
    rw [e] at hz
    exact Nat.lt_irrefl _ hz
  -- an unblocked earlier vertex is not a parent of `y`
  have hpar : ∀ w, w.time < y.time → ¬ Blocked z y S w → ¬ E w y := by
    intro w hwt hwb hwy
    by_cases hn : Lat w
    · have := hlat _ _ hwy hn
      omega
    · by_cases hwz : w = z
      · rw [hwz] at hwy
        exact hzp hwy
      · refine hwb ⟨hpa w hwy hn, hwz, ?_⟩
        intro e
        rw [e] at hwt
        exact Nat.lt_irrefl _ hwt
  -- an earlier vertex is not a parent of a member of `Lat` at the time step of `y`
  have hnz : ∀ w v, w.time < y.time → v.time = y.time → Lat v → ¬ E w v := by
    intro w v hwt hvt hv hwv
    by_cases hn : Lat w
    · have := hlat _ _ hwv hn
      omega
    · exact (hobs _ _ hwv hn).2 hv
  -- a step of a walk never leaves the earlier time steps
  have hstep : ∀ w v, w.time < y.time → Step E (InAn E z y S) (Blocked z y S) w v →
      v.time < y.time := by
    intro w v ih hs
    rcases hs with ⟨⟨_, hWv, hm⟩, hwb, _⟩
    rcases inAn_time_le_of_within_step hobs hlat hz hS hWv with hv | ⟨hvt, hv⟩
    · exact hv
    · exfalso
      rcases hm with he | he | ⟨c, hWc, h1, h2⟩
      · rcases hv with hv | hv
        · rw [hv] at he
          exact hpar w ih hwb he
        · exact hnz w v ih hvt hv he
      · have := time_le_of_edge hobs hlat he
        omega
      · have h3 := time_le_of_edge hobs hlat h2
        rcases inAn_time_le_of_within_step hobs hlat hz hS hWc with hc | ⟨hct, hc⟩
        · omega
        · rcases hc with hc | hc
          · rw [hc] at h1
            exact hpar w ih hwb h1
          · exact hnz w c ih hct hc h1
  have hinv : ∀ v, Walk (Step E (InAn E z y S) (Blocked z y S)) z v → v.time < y.time := by
    intro v hw
    induction hw with
    | refl => exact hz
    | tail _ hs ih => exact hstep _ _ ih hs
  exact ⟨hzy, fun hw => Nat.lt_irrefl _ (hinv y hw)⟩

end Separation

/-! ## The graph class -/

/-- The process graph with the latent steps `0, …, H` before the `T` observed steps, `N` series,
and contemporaneous latent variables (the vertices that do not satisfy `IsSeries N`) at every time
step. -/
structure DependentNoiseDAG (N T H : Nat) where
  /-- `E u v`: `u → v` is an edge of the full graph (all latent variables included). -/
  E : Vertex → Vertex → Prop
  /-- N1 and A2: an edge that starts at a variable of a series points strictly forward in time
  and ends at a variable of a series. A contemporaneous latent variable has no parent in the
  series. -/
  forward : ∀ {u v : Vertex}, E u v → IsSeries N u → u.time < v.time ∧ IsSeries N v
  /-- N2: an edge that starts at a contemporaneous latent variable ends in the time step of that
  variable. -/
  withinStep : ∀ {u v : Vertex}, E u v → ¬ IsSeries N u → v.time = u.time
  /-- No directed cycle. Between two series this follows from `forward`; the field is needed for
  the edges between the latent variables of one time step. No proof reads it. -/
  acyclic : ∀ v : Vertex, ¬ Anc E v v
  /-- A1 on the observed steps: `V^n_t → V^n_{t+1}`. -/
  lag1 : ∀ {t n : Nat}, 1 ≤ t → t < T → 1 ≤ n → n ≤ N → E ⟨t + H, n⟩ ⟨t + 1 + H, n⟩

/-- The parent relation among the observed variables of the `N` series: `u` is a variable of a
series and `u → v` is an edge. A latent variable is not a parent in this
relation. -/
def obsPa {N T H : Nat} (G : DependentNoiseDAG N T H) (u v : Vertex) : Prop :=
  IsSeries N u ∧ G.E (emb H u) (emb H v)

/-- The CI answers about observed variables are moral-ancestral separation in the full graph,
latent variables included. -/
def DependentNoiseOracle {N T H : Nat} (G : DependentNoiseDAG N T H) (ci : CI) : Prop :=
  ∀ (z y : Vertex) (S : List Vertex),
    ci z y S = true ↔ MSep.msep G.E (emb H z) (emb H y) (S.map (emb H))

/-- All parents of `Y = V^n_{t+1}` that belong to a series are observed variables (time `> H`).
The other parents of `Y` are latent variables of the time step of `Y`. -/
def SeriesParentsObserved {N T H : Nat} (G : DependentNoiseDAG N T H) (t n : Nat) : Prop :=
  ∀ w : Vertex, G.E w (emb H ⟨t + 1, n⟩) → IsSeries N w → H + 1 ≤ w.time

section Model

variable {N T H : Nat} (G : DependentNoiseDAG N T H)

theorem DependentNoiseDAG.forward' :
    ∀ u v, G.E u v → ¬ ¬ IsSeries N u → u.time < v.time ∧ ¬ ¬ IsSeries N v :=
  fun _ _ h hu =>
    have h1 := G.forward h (Classical.not_not.mp hu)
    ⟨h1.1, fun hn => hn h1.2⟩

theorem DependentNoiseDAG.withinStep' : ∀ u v, G.E u v → ¬ IsSeries N u → v.time = u.time :=
  fun _ _ h hu => G.withinStep h hu

/-- The parents of a contemporaneous latent variable are contemporaneous latent variables of its
own time step. -/
theorem DependentNoiseDAG.parent_of_latent {u v : Vertex} (h : G.E u v) (hv : ¬ IsSeries N v) :
    ¬ IsSeries N u ∧ u.time = v.time := by
  have hu : ¬ IsSeries N u := fun hu => hv (G.forward h hu).2
  exact ⟨hu, (G.withinStep h hu).symm⟩

/-- **The hypotheses of `TargetHyp` hold for separation in the full graph with dependent noise
terms within a time step**,
for every target `Y = V^n_{t+1}` whose parents in the series are observed. Adjacency: one edge is
a walk that no conditioning set blocks. Local Markov: `msep_local_markov_within_step`. -/
theorem dependentNoise_targetHyp (ci : CI) (h : DependentNoiseOracle G ci) (t n : Nat)
    (ht : 1 ≤ t) (htT : t < T) (hn1 : 1 ≤ n) (hnN : n ≤ N) (hobs : SeriesParentsObserved G t n) :
    TargetHyp (obsPa G) ci N t n where
  lag1 := by
    have := G.lag1 ht htT hn1 hnN
    exact ⟨⟨hn1, hnN⟩, by simpa [emb] using this⟩
  observed := by
    intro p hp
    have h1 := hobs _ hp.2 hp.1
    have h2 := (G.forward hp.2 hp.1).1
    have h3 := hp.1
    simp [emb] at h1 h2
    exact mem_past.mpr ⟨by omega, by omega, h3.1, h3.2⟩
  adj := by
    intro z S hz _ _
    cases hci : ci z ⟨t + 1, n⟩ S with
    | false => rfl
    | true => exact absurd ((h z _ S).mp hci) (not_msep_of_edge _ hz.2)
  markov := by
    intro z C hz hzp hzC hC hpa
    have hzm := mem_past.mp hz
    apply (h z _ C).mpr
    apply msep_local_markov_within_step G.forward' G.withinStep'
    · simp [emb]
      omega
    · exact fun he => hzp ⟨⟨hzm.2.2.1, hzm.2.2.2⟩, he⟩
    · intro s hs
      rcases List.mem_map.mp hs with ⟨c, hc, e⟩
      have := (mem_past.mp (hC c hc)).2.1
      rw [← e]
      simp [emb]
      omega
    · intro w hw hwn
      have hws : IsSeries N w := Classical.not_not.mp hwn
      have hwt := hobs w hw hws
      have hew : w = emb H ⟨w.time - H, w.series⟩ := by
        rcases w with ⟨wt, ws⟩
        simp only at hwt
        simp [emb]
        omega
      rw [hew] at hw ⊢
      exact List.mem_map.mpr ⟨_, hpa ⟨w.time - H, w.series⟩ ⟨hws, hw⟩, rfl⟩

/-- **Links of lag at most `L`**: every target after step `L` has only observed parents in the
series. An edge that starts at a contemporaneous latent variable has lag 0. -/
theorem seriesParentsObserved_of_lag (L : Nat) (hlag : ∀ u v, G.E u v → v.time ≤ u.time + L)
    (t n : Nat) (htL : L ≤ t) : SeriesParentsObserved G t n := by
  intro w hw _
  have := hlag _ _ hw
  simp [emb] at this
  omega

/-- **Exactness with dependent noise terms within a time step**
(`itpdS ci true givenS candOrd ord2 N T serOrd`: `onlyX = true`, Line 11 of Algorithm 1, both
values of `givenS`, every order). Under `DependentNoiseOracle G ci` (separation in the full graph,
latent variables included), for `Y = V^n_{t+1}` with `1 ≤ t < T`, `1 ≤ n ≤ N` and
`SeriesParentsObserved G t n`, `A[Y]` is the set of observed parents of `Y` (`obsPa G`). -/
theorem itpdS_correct_dependent_noise (ci : CI) (h : DependentNoiseOracle G ci) (givenS : Bool)
    (candOrd ord2 : List Vertex → List Vertex) (hc : IsOrder candOrd) (h2 : IsOrder ord2)
    (serOrd : Nat → List Nat) (hser : IsSeriesOrder N serOrd) (t n : Nat) (ht : 1 ≤ t)
    (htT : t < T) (hn1 : 1 ≤ n) (hnN : n ≤ N) (hobs : SeriesParentsObserved G t n) :
    ∀ u, u ∈ itpdS ci true givenS candOrd ord2 N T serOrd ⟨t + 1, n⟩ ↔ obsPa G u ⟨t + 1, n⟩ :=
  itpdS_correct (obsPa G) ci givenS candOrd ord2 hc h2 N T serOrd hser t n htT
    (dependentNoise_targetHyp G ci h t n ht htT hn1 hnN hobs)

/-- **Links of lag at most `L`**: exact at every target after step `L`. -/
theorem itpdS_correct_dependent_noise_lag (ci : CI) (h : DependentNoiseOracle G ci) (givenS : Bool)
    (L : Nat) (hlag : ∀ u v, G.E u v → v.time ≤ u.time + L)
    (candOrd ord2 : List Vertex → List Vertex) (hc : IsOrder candOrd) (h2 : IsOrder ord2)
    (serOrd : Nat → List Nat) (hser : IsSeriesOrder N serOrd) (t n : Nat) (htL : L ≤ t)
    (ht : 1 ≤ t) (htT : t < T) (hn1 : 1 ≤ n) (hnN : n ≤ N) :
    ∀ u, u ∈ itpdS ci true givenS candOrd ord2 N T serOrd ⟨t + 1, n⟩ ↔ obsPa G u ⟨t + 1, n⟩ :=
  itpdS_correct_dependent_noise G ci h givenS candOrd ord2 hc h2 serOrd hser t n ht htT hn1 hnN
    (seriesParentsObserved_of_lag G L hlag t n htL)

/-- **Lag-1 links**: exact at every target `V^n_{t+1}`, `1 ≤ t < T`, `1 ≤ n ≤ N`. -/
theorem itpdS_correct_dependent_noise_lag1 (ci : CI) (h : DependentNoiseOracle G ci)
    (givenS : Bool) (hlag : ∀ u v, G.E u v → v.time ≤ u.time + 1)
    (candOrd ord2 : List Vertex → List Vertex) (hc : IsOrder candOrd) (h2 : IsOrder ord2)
    (serOrd : Nat → List Nat) (hser : IsSeriesOrder N serOrd) (t n : Nat)
    (ht : 1 ≤ t) (htT : t < T) (hn1 : 1 ≤ n) (hnN : n ≤ N) :
    ∀ u, u ∈ itpdS ci true givenS candOrd ord2 N T serOrd ⟨t + 1, n⟩ ↔ obsPa G u ⟨t + 1, n⟩ :=
  itpdS_correct_dependent_noise_lag G ci h givenS 1 hlag candOrd ord2 hc h2 serOrd hser t n ht ht
    htT hn1 hnN

end Model

/-! ## The graphs of `Latent.lean` are in the class -/

/-- A graph with latent time steps and no contemporaneous latent variable is a
`DependentNoiseDAG` with the same edges. -/
def LatentDAG.toDependentNoise {N T H : Nat} (G : LatentDAG N T H) : DependentNoiseDAG N T H where
  E := G.E
  forward := fun h _ => ⟨G.forward h, (G.series h).2⟩
  withinStep := fun h hu => absurd (G.series h).1 hu
  acyclic := fun _ h => Nat.lt_irrefl _ (Anc.time_lt G.forward' h)
  lag1 := G.lag1

/-- The separation answers are the same. -/
theorem LatentDAG.toDependentNoise_oracle {N T H : Nat} (G : LatentDAG N T H) (ci : CI) :
    DependentNoiseOracle G.toDependentNoise ci ↔ LatentOracle G ci := Iff.rfl

/-- The parents are the same. -/
theorem LatentDAG.toDependentNoise_obsPa {N T H : Nat} (G : LatentDAG N T H) (u v : Vertex) :
    obsPa G.toDependentNoise u v ↔ obsE G u v :=
  ⟨fun h => h.2, fun h => ⟨(G.series h).1, h⟩⟩

/-- The hypothesis on the target is the same. -/
theorem LatentDAG.toDependentNoise_parentsObserved {N T H : Nat} (G : LatentDAG N T H) (t n : Nat) :
    SeriesParentsObserved G.toDependentNoise t n ↔ ParentsObserved G t n :=
  ⟨fun h w hw => h w hw (G.series hw).1, fun h w hw _ => h w hw⟩

/-! ## The hypotheses can be met -/

/-- The full lag-1 graph on all steps of the process, with one latent variable `⟨s, N + 1⟩` at every
time step `s` that is a parent of every series at step `s`. -/
def commonLatent (N T H : Nat) : DependentNoiseDAG N T H where
  E u v := (v.time = u.time + 1 ∧ IsSeries N u ∧ IsSeries N v) ∨
    (v.time = u.time ∧ u.series = N + 1 ∧ IsSeries N v)
  forward := by
    intro u v h hu
    simp only [IsSeries] at h hu ⊢
    omega
  withinStep := by
    intro u v h hu
    simp only [IsSeries] at h hu
    omega
  acyclic := by
    intro v h
    have := Anc.lt_of_edge_lt (fun w => 2 * w.time + if w.series = N + 1 then 0 else 1)
      (by
        intro u w huw
        simp only [IsSeries] at huw
        split <;> split <;> omega) h
    exact Nat.lt_irrefl _ this
  lag1 := by
    intro t n _ _ hn1 hnN
    simp [IsSeries]
    omega

/-- Separation answers exist for every graph (classical choice of the truth value). -/
theorem exists_dependentNoiseOracle {N T H : Nat} (G : DependentNoiseDAG N T H) :
    ∃ ci : CI, DependentNoiseOracle G ci := by
  refine ⟨fun z y S =>
    @decide (MSep.msep G.E (emb H z) (emb H y) (S.map (emb H))) (Classical.propDecidable _), ?_⟩
  intro z y S
  exact @decide_eq_true_iff _ (Classical.propDecidable _)

end ITPD
