import ITPD.DependentNoise
import ITPD.ContemporaneousSteps

/-!
# Paper.lean : Algorithm 1 of the paper (`itpdPaper`) and its exactness theorems

`itpdPaper` is Algorithm 1 (ITPD): `itpdS` with `onlyX = true`, `givenS = true`, the candidate order
`descTime` (Line 6, descending time), the Phase II order `ascNode` (Line 13, ascending time) and the
series order `1, …, N` (Line 3). So the test of Line 9 is given `S`, and Line 11 is
`pa_hat(Y) ← {X}`. Inside a time step `descTime` and `ascNode` visit the series in increasing index;
Algorithm 1 states no order inside a time step, and `itpdS_correct` (`Exact.lean`) and
`itpdS_correct_latent` (`Latent.lean`) hold for every order.

The seven lemmas `itpdPaper_loops` to `itpdPaper_lines_14_15` hold by `rfl` and show which CI tests
one step of Algorithm 1 asks. The main theorems below are stated for `itpdPaper ci N T`, whose
arguments are `ci`, `N` and `T` only. The first five:

* `itpd_exact`: for CI answers with the two properties of `TargetHyp` for the target `Y`,
  `A[Y] = pa(Y)`.
* `itpd_exact_latent`: for CI answers given by separation in a graph that may have latent time
  steps before the first observed one, `A[Y] = pa(Y)` for every target `Y` whose parents are all
  observed.
* `itpd_exact_latent_lag`, `itpd_exact_latent_lag1`: with links of lag at most `L`, every target
  after step `L`; with lag-1 links, every target.
* `itpd_exact_nonvacuous`: the hypotheses of `itpd_exact_latent_lag1` can be met, with latent
  parents of every variable of the first observed step.

Four more main theorems allow dependent noise terms at each time step (`DependentNoise.lean`):
the graph may also have latent variables at every time step that have no parent in the series and
whose children are all in their own time step.

* `itpd_exact_dependent_noise`: `A[Y]` is the set of observed parents of `Y`, for every target `Y`
  whose parents in the series are all observed.
* `itpd_exact_dependent_noise_lag`, `itpd_exact_dependent_noise_lag1`: with links of lag at most
  `L`, every target after step `L`; with lag-1 links, every target.
* `itpd_exact_dependent_noise_nonvacuous`: the hypotheses of `itpd_exact_dependent_noise_lag1` can
  be met, with a latent variable at every observed time step that is a parent of every series at
  that step.

Six more main theorems allow contemporaneous edges between the series (`Contemporaneous.lean`).
They are about a procedure that runs Algorithm 1 and then adds the contemporaneous variables as
candidates (`itpdContemporaneous`):

* `itpd_exact_contemporaneous`: the output for `Y` is the set of the lagged parents of `Y` and the
  contemporaneous parents and children of `Y`, for every target `Y` such that all parents of `Y`
  and of its contemporaneous descendants are observed.
* `itpd_exact_contemporaneous_lag`, `itpd_exact_contemporaneous_lag1`: with links of lag at most
  `L`, every target after step `L`; with links of lag at most 1, every target.
* `itpd_exact_contemporaneous_no_latent`: with links of any lag, every target, if no edge starts in
  a latent time step.
* `itpd_exact_contemporaneous_nonvacuous`: the hypotheses of `itpd_exact_contemporaneous_lag1` can
  be met, with a contemporaneous collider at every observed time step, in a graph for which
  Algorithm 1 alone returns a lagged variable that is not a parent.
* `itpdContemporaneous_steps_needed`: a graph with a cross-lagged parent for which the output is
  wrong without Step (4) (the subset search), and wrong without Step (5) (the symmetry check).
-/

set_option autoImplicit false

namespace ITPD

/-- **Algorithm 1 (ITPD) of the paper** (`itpdPaper ci N T`). Returns the adjacency list `A`. -/
def itpdPaper (ci : CI) (N T : Nat) : Adj :=
  itpdS ci true true descTime ascNode N T (natSeries N)

/-! ## What Algorithm 1 computes (line by line, all by `rfl`) -/

/-- Lines 1-3 and 16: `itpdPaper ci N T` is the loop over the time steps `1, …, T - 1` (Line 2) and
the series `1, …, N` (Line 3), with Lines 4-15 as the body and the update of Line 16. -/
theorem itpdPaper_loops (ci : CI) (N T : Nat) :
    itpdPaper ci N T =
      run (fun A t n => discoverS ci true true descTime ascNode N A t n) T (natSeries N) := rfl

/-- Lines 4-15 for the target `Y = V^n_{t+1}`: Phase I over the candidates in descending time,
then Phase II. -/
theorem itpdPaper_target (ci : CI) (N : Nat) (A : Adj) (t n : Nat) :
    discoverS ci true true descTime ascNode N A t n =
      phaseII ci ascNode true ⟨t, n⟩ ⟨t + 1, n⟩
        (phaseIS ci true A ⟨t, n⟩ ⟨t + 1, n⟩ (descTime (candidates N t ⟨t, n⟩))) := rfl

/-- Lines 5-6: Phase I starts from `S = {X}` and visits the candidates one at a time. -/
theorem itpdPaper_lines_5_6 (ci : CI) (A : Adj) (x y : Vertex) (cands : List Vertex) :
    phaseIS ci true A x y cands = cands.foldl (stepIS ci true A x y) [x] := rfl

/-- Lines 7-10 for one candidate `Z`: the zero-order test of Line 8 (asked when `Z` is not a
learned ancestor of a member of `S`, Line 7), the test given `S` of Line 9, and the local Markov
test given the learned parents of `Z` of Line 10. `Z` enters `S` only when Line 10 reports
dependence. -/
theorem itpdPaper_lines_7_10 (ci : CI) (A : Adj) (x y : Vertex) (S : List Vertex) (z : Vertex) :
    stepIS ci true A x y S z =
      if (!(inAnHatOfSet A S z) && ci z y []) = true then S
      else if ci z y S = true then S
      else if ci z y (A z) = false then insertAll S [z]
      else S := rfl

/-- Line 11: `pa_hat(Y) ← {X}`. -/
theorem itpdPaper_line_11 (x : Vertex) (S : List Vertex) : initPa true x S = [x] := rfl

/-- Lines 12-13: Phase II starts from the state (`pa_hat(Y) = {X}`, `S' = S`) and visits
`Z' = S \ pa_hat(Y)` in ascending time. -/
theorem itpdPaper_lines_12_13 (ci : CI) (x y : Vertex) (S : List Vertex) :
    phaseII ci ascNode true x y S =
      ((ascNode (S.filter (fun z => decide (z ∉ [x])))).foldl (stepII ci y) ([x], S)).1 := rfl

/-- Lines 14-15 for one `Z`: the test given `S' \ {Z}`; dependent: `Z` is a parent; independent:
`Z` is removed from `S'`. -/
theorem itpdPaper_lines_14_15 (ci : CI) (y : Vertex) (pa S' : List Vertex) (z : Vertex) :
    stepII ci y (pa, S') z =
      if ci z y (S'.filter (fun s => s != z)) = true
      then (pa, S'.filter (fun s => s != z))
      else (pa ++ [z], S') := rfl

/-! ## Exactness of Algorithm 1 -/

/-- **Exactness of Algorithm 1 for one target, abstract CI answers.** If the CI answers have the
two properties of `TargetHyp` for the target `Y = V^n_{t+1}` (`t < T`) and the parent relation
`P`, the returned entry `A[Y]` is `pa(Y)`. -/
theorem itpd_exact (P : Vertex → Vertex → Prop) (ci : CI) (N T t n : Nat) (htT : t < T)
    (H : TargetHyp P ci N t n) :
    ∀ u, u ∈ itpdPaper ci N T ⟨t + 1, n⟩ ↔ P u ⟨t + 1, n⟩ :=
  itpdS_correct P ci true descTime ascNode isOrder_descTime isOrder_ascNode N T (natSeries N)
    (isSeriesOrder_natSeries N) t n htT H

/-- **Exactness of Algorithm 1 with latent time steps.** Let `G` be a graph with the latent time
steps `0, …, H` (`H ≥ 0`) before the `T` observed ones, with edges forward in time and the lag-1
self edge of every series on the observed steps (A1), and let the CI answers be separation in the
full graph `G`. For every target `Y = V^n_{t+1}` (`1 ≤ t < T`, `1 ≤ n ≤ N`) whose parents are all
observed, the returned entry `A[Y]` is the parent set of `Y`. -/
theorem itpd_exact_latent {N T H : Nat} (G : LatentDAG N T H) (ci : CI) (h : LatentOracle G ci)
    (t n : Nat) (ht : 1 ≤ t) (htT : t < T) (hn1 : 1 ≤ n) (hnN : n ≤ N)
    (hobs : ParentsObserved G t n) :
    ∀ u, u ∈ itpdPaper ci N T ⟨t + 1, n⟩ ↔ obsE G u ⟨t + 1, n⟩ :=
  itpdS_correct_latent G ci h true descTime ascNode isOrder_descTime isOrder_ascNode
    (natSeries N) (isSeriesOrder_natSeries N) t n ht htT hn1 hnN hobs

/-- **Links of lag at most `L`**: Algorithm 1 is exact at every target after step `L`. -/
theorem itpd_exact_latent_lag {N T H : Nat} (G : LatentDAG N T H) (ci : CI)
    (h : LatentOracle G ci) (L : Nat) (hlag : ∀ u v, G.E u v → v.time ≤ u.time + L)
    (t n : Nat) (htL : L ≤ t) (ht : 1 ≤ t) (htT : t < T) (hn1 : 1 ≤ n) (hnN : n ≤ N) :
    ∀ u, u ∈ itpdPaper ci N T ⟨t + 1, n⟩ ↔ obsE G u ⟨t + 1, n⟩ :=
  itpdS_correct_latent_lag G ci h true L hlag descTime ascNode isOrder_descTime isOrder_ascNode
    (natSeries N) (isSeriesOrder_natSeries N) t n htL ht htT hn1 hnN

/-- **Lag-1 links**: Algorithm 1 is exact at every target `V^n_{t+1}`, `1 ≤ t < T`,
`1 ≤ n ≤ N`. -/
theorem itpd_exact_latent_lag1 {N T H : Nat} (G : LatentDAG N T H) (ci : CI)
    (h : LatentOracle G ci) (hlag : ∀ u v, G.E u v → v.time ≤ u.time + 1)
    (t n : Nat) (ht : 1 ≤ t) (htT : t < T) (hn1 : 1 ≤ n) (hnN : n ≤ N) :
    ∀ u, u ∈ itpdPaper ci N T ⟨t + 1, n⟩ ↔ obsE G u ⟨t + 1, n⟩ :=
  itpdS_correct_latent_lag1 G ci h true hlag descTime ascNode isOrder_descTime isOrder_ascNode
    (natSeries N) (isSeriesOrder_natSeries N) t n ht htT hn1 hnN

/-- **The hypotheses can be met with latent parents at the first observed step.** For every `N`,
`T` and `H` there are a graph with the latent steps `0, …, H` and lag-1 links, and separation
answers for it, such that (1) every variable of the first observed step has a parent in every
series one step earlier, which is a latent vertex and not an observed variable, and (2) Algorithm 1
returns the parent set of every target `V^n_{t+1}`, `1 ≤ t < T`, `1 ≤ n ≤ N`. -/
theorem itpd_exact_nonvacuous (N T H : Nat) :
    ∃ (G : LatentDAG N T H) (ci : CI), LatentOracle G ci ∧
      (∀ u v, G.E u v → v.time ≤ u.time + 1) ∧
      (∀ n m, 1 ≤ n → n ≤ N → 1 ≤ m → m ≤ N →
        G.E ⟨H, m⟩ (emb H ⟨1, n⟩) ∧ ∀ u : Vertex, 1 ≤ u.time → emb H u ≠ ⟨H, m⟩) ∧
      (∀ t n, 1 ≤ t → t < T → 1 ≤ n → n ≤ N →
        ∀ u, u ∈ itpdPaper ci N T ⟨t + 1, n⟩ ↔ obsE G u ⟨t + 1, n⟩) := by
  rcases exists_latentOracle (fullLatent N T H) with ⟨ci, h⟩
  have hlag : ∀ u v, (fullLatent N T H).E u v → v.time ≤ u.time + 1 := by
    intro u v hv
    simp [fullLatent] at hv
    omega
  refine ⟨fullLatent N T H, ci, h, hlag, ?_, ?_⟩
  · intro n m hn1 hnN hm1 hmN
    refine ⟨?_, ?_⟩
    · simp [fullLatent, emb]
      omega
    · intro u hu e
      simp [emb] at e
      omega
  · intro t n ht htT hn1 hnN
    exact itpd_exact_latent_lag1 (fullLatent N T H) ci h hlag t n ht htT hn1 hnN

/-! ## Exactness of Algorithm 1 with dependent noise terms at each time step -/

/-- **Exactness of Algorithm 1 with dependent noise terms at each time step.** Let `G` be a graph
with the latent time steps `0, …, H` before the `T` observed ones and with latent variables at
every time step (the vertices outside the `N` series) such that (N1) every edge that starts in a
series points strictly forward in time and ends in a series, so such a latent variable has no
observed parent, and (N2) every edge that starts at such a latent variable ends in its own time
step. Every series has its lag-1 self edge on the observed steps (A1). Let the CI answers be
separation in the full graph `G`, all latent variables included. For every target `Y = V^n_{t+1}`
(`1 ≤ t < T`, `1 ≤ n ≤ N`) whose parents in the series are all observed, the returned entry `A[Y]`
is the set of observed parents of `Y`. -/
theorem itpd_exact_dependent_noise {N T H : Nat} (G : DependentNoiseDAG N T H) (ci : CI)
    (h : DependentNoiseOracle G ci) (t n : Nat) (ht : 1 ≤ t) (htT : t < T) (hn1 : 1 ≤ n)
    (hnN : n ≤ N) (hobs : SeriesParentsObserved G t n) :
    ∀ u, u ∈ itpdPaper ci N T ⟨t + 1, n⟩ ↔ obsPa G u ⟨t + 1, n⟩ :=
  itpdS_correct_dependent_noise G ci h true descTime ascNode isOrder_descTime isOrder_ascNode
    (natSeries N) (isSeriesOrder_natSeries N) t n ht htT hn1 hnN hobs

/-- **Links of lag at most `L`, dependent noise terms at each time step**: Algorithm 1 is exact
at every target after step `L`. -/
theorem itpd_exact_dependent_noise_lag {N T H : Nat} (G : DependentNoiseDAG N T H) (ci : CI)
    (h : DependentNoiseOracle G ci) (L : Nat) (hlag : ∀ u v, G.E u v → v.time ≤ u.time + L)
    (t n : Nat) (htL : L ≤ t) (ht : 1 ≤ t) (htT : t < T) (hn1 : 1 ≤ n) (hnN : n ≤ N) :
    ∀ u, u ∈ itpdPaper ci N T ⟨t + 1, n⟩ ↔ obsPa G u ⟨t + 1, n⟩ :=
  itpdS_correct_dependent_noise_lag G ci h true L hlag descTime ascNode isOrder_descTime
    isOrder_ascNode (natSeries N) (isSeriesOrder_natSeries N) t n htL ht htT hn1 hnN

/-- **Lag-1 links, dependent noise terms at each time step**: Algorithm 1 is exact at every
target `V^n_{t+1}`, `1 ≤ t < T`, `1 ≤ n ≤ N`. -/
theorem itpd_exact_dependent_noise_lag1 {N T H : Nat} (G : DependentNoiseDAG N T H) (ci : CI)
    (h : DependentNoiseOracle G ci) (hlag : ∀ u v, G.E u v → v.time ≤ u.time + 1)
    (t n : Nat) (ht : 1 ≤ t) (htT : t < T) (hn1 : 1 ≤ n) (hnN : n ≤ N) :
    ∀ u, u ∈ itpdPaper ci N T ⟨t + 1, n⟩ ↔ obsPa G u ⟨t + 1, n⟩ :=
  itpdS_correct_dependent_noise_lag1 G ci h true hlag descTime ascNode isOrder_descTime
    isOrder_ascNode (natSeries N) (isSeriesOrder_natSeries N) t n ht htT hn1 hnN

/-- **The hypotheses can be met with a latent common parent within every time step.** For every
`N`, `T` and `H` there are a graph of the class with links of lag at most 1, and separation answers
for it, such that (1) at every observed time step `s` (`1 ≤ s ≤ T`) the vertex `⟨s + H, N + 1⟩` is
a parent of every series at step `s`, and it is not an observed variable of the `N` series,
(2) for `2 ≤ N` and `2 ≤ T` this latent variable is a common parent of two different series at the
observed step 2, and (3) Algorithm 1 returns the set of observed parents of every target
`V^n_{t+1}`, `1 ≤ t < T`, `1 ≤ n ≤ N`. -/
theorem itpd_exact_dependent_noise_nonvacuous (N T H : Nat) :
    ∃ (G : DependentNoiseDAG N T H) (ci : CI), DependentNoiseOracle G ci ∧
      (∀ u v, G.E u v → v.time ≤ u.time + 1) ∧
      (∀ s n, 1 ≤ s → s ≤ T → 1 ≤ n → n ≤ N →
        G.E ⟨s + H, N + 1⟩ (emb H ⟨s, n⟩) ∧ ¬ IsSeries N ⟨s + H, N + 1⟩) ∧
      (2 ≤ N → 2 ≤ T →
        G.E ⟨2 + H, N + 1⟩ (emb H ⟨2, 1⟩) ∧ G.E ⟨2 + H, N + 1⟩ (emb H ⟨2, 2⟩)) ∧
      (∀ t n, 1 ≤ t → t < T → 1 ≤ n → n ≤ N →
        ∀ u, u ∈ itpdPaper ci N T ⟨t + 1, n⟩ ↔ obsPa G u ⟨t + 1, n⟩) := by
  rcases exists_dependentNoiseOracle (commonLatent N T H) with ⟨ci, h⟩
  have hlag : ∀ u v, (commonLatent N T H).E u v → v.time ≤ u.time + 1 := by
    intro u v hv
    simp [commonLatent] at hv
    omega
  refine ⟨commonLatent N T H, ci, h, hlag, ?_, ?_, ?_⟩
  · intro s n _ _ hn1 hnN
    simp [commonLatent, emb, IsSeries]
    omega
  · intro hN _
    simp [commonLatent, emb, IsSeries]
    omega
  · intro t n ht htT hn1 hnN
    exact itpd_exact_dependent_noise_lag1 (commonLatent N T H) ci h hlag t n ht htT hn1 hnN

/-! ## Contemporaneous variables as candidates -/

/-- **The procedure with contemporaneous variables as candidates** (`itpdContemporaneous ci N T`).
Step (1) is Algorithm 1 for every target (`itpdPaper`). Steps (2)-(5) are Phase I over the
contemporaneous variables, Phase II, the subset search and the symmetry check
(`Contemporaneous.lean`). The orders are those of `itpdPaper`: the contemporaneous candidates are
visited in increasing series index, and Phase II visits its candidates in ascending time. -/
def itpdContemporaneous (ci : CI) (N T : Nat) : Adj :=
  itpdContemporaneousS ci true descTime ascNode N T (natSeries N)

/-- Step (1): Steps (2)-(5) read the adjacency list that Algorithm 1 returns. -/
theorem itpdContemporaneous_step_1 (ci : CI) (N T : Nat) :
    itpdContemporaneous ci N T =
      contemporaneousPass ci true descTime ascNode N T (natSeries N) (itpdPaper ci N T) := rfl

/-- Steps (2)-(5) are done for the time steps `1, …, T - 1` (Line 2) and the series `1, …, N` (Line
3), with the same adjacency list `A` for every target. -/
theorem itpdContemporaneous_loops (ci : CI) (N T : Nat) (A : Adj) :
    contemporaneousPass ci true descTime ascNode N T (natSeries N) A =
      run (fun _ t n => discoverContemporaneous ci true descTime ascNode N A t n) T
        (natSeries N) := rfl

/-- Steps (2)-(5) for the target `Y = V^n_{t+1}`: `R(V^m_{t+1})` is the result of Steps (2) and (3),
Step (4) runs on it and gives `keep(V^m_{t+1})`, and Step (5) compares `keep(Y)` with the lists
`keep(V^m_{t+1})` of the same time step. -/
theorem itpdContemporaneous_target (ci : CI) (N : Nat) (A : Adj) (t n : Nat) :
    discoverContemporaneous ci true descTime ascNode N A t n =
      symmetryCheck (fun m => subsetSearch ci ⟨t, m⟩ ⟨t + 1, m⟩
        (phaseIIContemporaneous ci true descTime ascNode N A t m)) t n := rfl

/-- Steps (2) and (3) for the target `Y = V^n_{t+1}`: `S` starts as `{X} ∪ A[Y]`, Lines 7-10 visit
the contemporaneous variables of `Y`, and Phase II (Lines 11-15) runs on the result. -/
theorem itpdContemporaneous_steps_2_3 (ci : CI) (N : Nat) (A : Adj) (t n : Nat) :
    phaseIIContemporaneous ci true descTime ascNode N A t n =
      phaseII ci ascNode true ⟨t, n⟩ ⟨t + 1, n⟩
        ((descTime (contemporaneousCandidates N ⟨t + 1, n⟩)).foldl
          (stepIS ci true A ⟨t, n⟩ ⟨t + 1, n⟩) (insertAll [⟨t, n⟩] (A ⟨t + 1, n⟩))) := rfl

/-- Step (4): `Z` stays in `keep(Y)` iff `Z` is in `R(Y)` and either `Z` is `X`, or for every
nonempty sublist `Q` of the contemporaneous members of `R(Y)` other than `Z`, `Z` is reported
dependent on `Y` given `R(Y) \ {Z} \ Q`. -/
theorem itpdContemporaneous_step_4 (ci : CI) (x y : Vertex) (R : List Vertex) (z : Vertex) :
    z ∈ subsetSearch ci x y R ↔ z ∈ R ∧ (z = x ∨
      ∀ Q : List Vertex, Q.Sublist (R.filter (fun w => w.time == y.time && w != z)) → Q ≠ [] →
        ci z y (R.filter (fun w => w != z && decide (w ∉ Q))) = false) := by
  rw [mem_subsetSearch]
  simp [searchSeparates, searchPool, mem_subsets]

/-- Step (5): a member `Z` of `keep(Y)` is in the output for `Y = V^n_{t+1}` iff `Z` is lagged or
`Y` is in `keep(Z)`. -/
theorem itpdContemporaneous_step_5 (keep : Nat → List Vertex) (t n : Nat) (z : Vertex) :
    z ∈ symmetryCheck keep t n ↔
      z ∈ keep n ∧ (z.time < t + 1 ∨ (⟨t + 1, n⟩ : Vertex) ∈ keep z.series) :=
  mem_symmetryCheck

/-- **Exactness with contemporaneous variables as candidates.** Let `G` be a graph with the latent
time steps `0, …, H` before the `T` observed ones. Every edge joins two of the `N` series and
points to the same time step or to a later one, at any lag, and `G` has no directed cycle. Every
series has its lag-1 self edge on the observed steps (A1). Let the CI answers be separation in the
full graph `G`. For every target `Y = V^n_{t+1}` (`1 ≤ t < T`, `1 ≤ n ≤ N`) such that all parents
of `Y` and all parents of the contemporaneous descendants of `Y` are observed, `u` is in the output
for `Y` iff `u` is a lagged parent of `Y` or a contemporaneous parent or child of `Y`. -/
theorem itpd_exact_contemporaneous {N T H : Nat} (G : ContemporaneousDAG N T H) (ci : CI)
    (h : ContemporaneousOracle G ci) (t n : Nat) (ht : 1 ≤ t) (htT : t < T) (hn1 : 1 ≤ n)
    (hnN : n ≤ N) (hobs : DescendantParentsObserved G t n) :
    ∀ u, u ∈ itpdContemporaneous ci N T ⟨t + 1, n⟩ ↔
      laggedParent G u ⟨t + 1, n⟩ ∨ contemporaneousNeighbor G u ⟨t + 1, n⟩ :=
  itpdContemporaneousS_correct G ci h true descTime ascNode isOrder_descTime isOrder_ascNode
    (natSeries N) (isSeriesOrder_natSeries N) t n ht htT hn1 hnN hobs

/-- **Links of lag at most `L`, contemporaneous variables as candidates**: exact at every target
after step `L`. -/
theorem itpd_exact_contemporaneous_lag {N T H : Nat} (G : ContemporaneousDAG N T H) (ci : CI)
    (h : ContemporaneousOracle G ci) (L : Nat) (hlag : ∀ u v, G.E u v → v.time ≤ u.time + L)
    (t n : Nat) (htL : L ≤ t) (ht : 1 ≤ t) (htT : t < T) (hn1 : 1 ≤ n) (hnN : n ≤ N) :
    ∀ u, u ∈ itpdContemporaneous ci N T ⟨t + 1, n⟩ ↔
      laggedParent G u ⟨t + 1, n⟩ ∨ contemporaneousNeighbor G u ⟨t + 1, n⟩ :=
  itpdContemporaneousS_correct_lag G ci h true L hlag descTime ascNode isOrder_descTime
    isOrder_ascNode (natSeries N) (isSeriesOrder_natSeries N) t n htL ht htT hn1 hnN

/-- **Links of lag at most 1, contemporaneous variables as candidates**: exact at every target
`V^n_{t+1}`, `1 ≤ t < T`, `1 ≤ n ≤ N`. -/
theorem itpd_exact_contemporaneous_lag1 {N T H : Nat} (G : ContemporaneousDAG N T H) (ci : CI)
    (h : ContemporaneousOracle G ci) (hlag : ∀ u v, G.E u v → v.time ≤ u.time + 1)
    (t n : Nat) (ht : 1 ≤ t) (htT : t < T) (hn1 : 1 ≤ n) (hnN : n ≤ N) :
    ∀ u, u ∈ itpdContemporaneous ci N T ⟨t + 1, n⟩ ↔
      laggedParent G u ⟨t + 1, n⟩ ∨ contemporaneousNeighbor G u ⟨t + 1, n⟩ :=
  itpdContemporaneousS_correct_lag1 G ci h true hlag descTime ascNode isOrder_descTime
    isOrder_ascNode (natSeries N) (isSeriesOrder_natSeries N) t n ht htT hn1 hnN

/-- **No latent parent, contemporaneous variables as candidates**: if no edge starts in a latent
time step, the procedure is exact at every target `V^n_{t+1}`, `1 ≤ t < T`, `1 ≤ n ≤ N`, with links
of any lag. -/
theorem itpd_exact_contemporaneous_no_latent {N T H : Nat} (G : ContemporaneousDAG N T H) (ci : CI)
    (h : ContemporaneousOracle G ci) (hobs : ∀ u v, G.E u v → H + 1 ≤ u.time)
    (t n : Nat) (ht : 1 ≤ t) (htT : t < T) (hn1 : 1 ≤ n) (hnN : n ≤ N) :
    ∀ u, u ∈ itpdContemporaneous ci N T ⟨t + 1, n⟩ ↔
      laggedParent G u ⟨t + 1, n⟩ ∨ contemporaneousNeighbor G u ⟨t + 1, n⟩ :=
  itpd_exact_contemporaneous G ci h t n ht htT hn1 hnN (fun _ _ w hw => hobs w _ hw)

/-- **The hypotheses can be met with a contemporaneous collider, in a graph where Algorithm 1 alone
is not exact.** For every `N ≥ 3`, `T ≥ 2` and `H` there are a graph of the class with links of lag
at most 1, and separation answers for it, such that (1) at every observed time step `s` series 1
and series 2 are parents of series 3, and series 1 and series 2 are not adjacent, (2) the procedure
returns the lagged parents and the contemporaneous parents and children of every target
`V^n_{t+1}`, `1 ≤ t < T`, `1 ≤ n ≤ N`, and (3) for the target `V^3_2` Algorithm 1 alone returns
`V^1_1`, which is not a parent of `V^3_2`. -/
theorem itpd_exact_contemporaneous_nonvacuous (N T H : Nat) (hN : 3 ≤ N) (hT : 2 ≤ T) :
    ∃ (G : ContemporaneousDAG N T H) (ci : CI), ContemporaneousOracle G ci ∧
      (∀ u v, G.E u v → v.time ≤ u.time + 1) ∧
      (∀ s, 1 ≤ s → s ≤ T →
        G.E (emb H ⟨s, 1⟩) (emb H ⟨s, 3⟩) ∧ G.E (emb H ⟨s, 2⟩) (emb H ⟨s, 3⟩) ∧
        ¬ G.E (emb H ⟨s, 1⟩) (emb H ⟨s, 2⟩) ∧ ¬ G.E (emb H ⟨s, 2⟩) (emb H ⟨s, 1⟩)) ∧
      (∀ t n, 1 ≤ t → t < T → 1 ≤ n → n ≤ N →
        ∀ u, u ∈ itpdContemporaneous ci N T ⟨t + 1, n⟩ ↔
          laggedParent G u ⟨t + 1, n⟩ ∨ contemporaneousNeighbor G u ⟨t + 1, n⟩) ∧
      ((⟨1, 1⟩ : Vertex) ∈ itpdPaper ci N T ⟨2, 3⟩ ∧ ¬ G.E (emb H ⟨1, 1⟩) (emb H ⟨2, 3⟩)) := by
  rcases exists_contemporaneousOracle (contemporaneousCollider N T H) with ⟨ci, h⟩
  have hlag : ∀ u v, (contemporaneousCollider N T H).E u v → v.time ≤ u.time + 1 := by
    intro u v hv
    simp [contemporaneousCollider] at hv
    omega
  refine ⟨contemporaneousCollider N T H, ci, h, hlag, ?_, ?_, ?_, ?_⟩
  · intro s _ _
    simp [contemporaneousCollider, emb, IsSeries]
    omega
  · intro t n ht htT hn1 hnN
    exact itpd_exact_contemporaneous_lag1 (contemporaneousCollider N T H) ci h hlag t n ht htT
      hn1 hnN
  · apply itpdS_mem_of_contemporaneous_chain (contemporaneousCollider N T H) ci h true descTime
      ascNode isOrder_descTime isOrder_ascNode (natSeries N) (isSeriesOrder_natSeries N) 1 3
      (Nat.le_refl 1) hT ⟨1, 1⟩ ⟨2, 1⟩
      (mem_past.mpr ⟨Nat.le_refl 1, Nat.le_refl 1, Nat.le_refl 1, by simp; omega⟩) rfl
    · simp [contemporaneousCollider, emb, IsSeries]
      omega
    · simp [contemporaneousCollider, emb, IsSeries]
      omega
  · simp [contemporaneousCollider, emb]

/-- **Steps (4) and (5) are both needed.** For every `N ≥ 3`, `T ≥ 3` and `H` there are a graph of
the class with links of lag at most 1, and separation answers for it, with these properties:
* Every target `V^3_{t+1}` has the two lagged parents `V^3_t` and `V^2_t`.
* The procedure returns the lagged parents and the contemporaneous parents and children of every
  target `V^n_{t+1}`, `1 ≤ t < T`, `1 ≤ n ≤ N`.
* Without Step (4), the symmetry check runs on the lists `R(V^m_{t+1})`. The output for `V^2_3` then
  contains `V^1_2`, which is not a parent of `V^2_3`.
* Without Step (5), the output is `keep(Y)`. The output for `V^1_2` then contains `V^3_2`, which is
  not a parent or a child of `V^1_2`.

The graph is `contemporaneousChain` (`ContemporaneousSteps.lean`). -/
theorem itpdContemporaneous_steps_needed (N T H : Nat) (hN : 3 ≤ N) (hT : 3 ≤ T) :
    ∃ (G : ContemporaneousDAG N T H) (ci : CI), ContemporaneousOracle G ci ∧
      (∀ u v, G.E u v → v.time ≤ u.time + 1) ∧
      (∀ t, 1 ≤ t → t < T →
        laggedParent G ⟨t, 3⟩ ⟨t + 1, 3⟩ ∧ laggedParent G ⟨t, 2⟩ ⟨t + 1, 3⟩) ∧
      (∀ t n, 1 ≤ t → t < T → 1 ≤ n → n ≤ N →
        ∀ u, u ∈ itpdContemporaneous ci N T ⟨t + 1, n⟩ ↔
          laggedParent G u ⟨t + 1, n⟩ ∨ contemporaneousNeighbor G u ⟨t + 1, n⟩) ∧
      ((⟨2, 1⟩ : Vertex) ∈ symmetryCheck (fun m =>
          phaseIIContemporaneous ci true descTime ascNode N (itpdPaper ci N T) 2 m) 2 2 ∧
        ¬ (laggedParent G ⟨2, 1⟩ ⟨3, 2⟩ ∨ contemporaneousNeighbor G ⟨2, 1⟩ ⟨3, 2⟩)) ∧
      ((⟨2, 3⟩ : Vertex) ∈ subsetSearch ci ⟨1, 1⟩ ⟨2, 1⟩
          (phaseIIContemporaneous ci true descTime ascNode N (itpdPaper ci N T) 1 1) ∧
        ¬ (laggedParent G ⟨2, 3⟩ ⟨2, 1⟩ ∨ contemporaneousNeighbor G ⟨2, 3⟩ ⟨2, 1⟩)) := by
  rcases exists_contemporaneousOracle (contemporaneousChain N T H) with ⟨ci, h⟩
  have hlag : ∀ u v, (contemporaneousChain N T H).E u v → v.time ≤ u.time + 1 := by
    intro u v hv
    simp only [contemporaneousChain] at hv
    omega
  refine ⟨contemporaneousChain N T H, ci, h, hlag, ?_, ?_, ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
  · intro t _ _
    exact ⟨⟨Nat.lt_succ_self t, contemporaneousChain_edge hN (by simp)⟩,
      ⟨Nat.lt_succ_self t, contemporaneousChain_edge hN (by simp)⟩⟩
  · intro t n ht htT hn1 hnN
    exact itpd_exact_contemporaneous_lag1 (contemporaneousChain N T H) ci h hlag t n ht htT hn1 hnN
  · refine mem_symmetryCheck.mpr ⟨?_, Or.inl (by simp)⟩
    exact mem_phaseIIContemporaneous_chain h true descTime ascNode isOrder_descTime isOrder_ascNode
      (natSeries N) (isSeriesOrder_natSeries N) hN hT
  · simp [laggedParent, contemporaneousNeighbor, contemporaneousChain, emb]
  · exact mem_keepContemporaneous_chain h true descTime ascNode isOrder_descTime isOrder_ascNode
      (natSeries N) (isSeriesOrder_natSeries N) hN (by omega)
  · simp [laggedParent, contemporaneousNeighbor, contemporaneousChain, emb]

end ITPD
