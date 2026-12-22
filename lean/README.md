# Lean 4 proof that ITPD returns the parent set

This folder holds a machine-checked proof for Algorithm 1 (ITPD). It proves that Algorithm 1 returns `A[Y] = pa(Y)` for every target `Y` whose parents are all observed, when the CI answers match the separation statements of the graph. It also proves the result when the noise terms within a time step are dependent: Algorithm 1 then returns the observed parents of `Y`. A third result allows contemporaneous edges (edges inside a time step), with no causal order assumed within a time step: a procedure that runs Algorithm 1 and then adds the contemporaneous variables as candidates returns the lagged parents of `Y` and the contemporaneous parents and children of `Y`, for every target `Y` such that all parents of `Y` and of its contemporaneous descendants are observed.

- Lean 4.33.1, core library only. No Mathlib, no other dependency.
- 11 modules, 154 theorem declarations (supporting lemmas included). Every proof is complete: no `sorry`. The library declares no axiom.
- The graph for Algorithm 1: every edge points strictly forward in time. Every series has its lag-1 self edge on the observed time steps (A1). For any `H ≥ 0`, the latent time steps `0, …, H` come before the first observed one.
- The CI answers are separation in the full graph, latent time steps included.
- With links of lag at most `L`, the result holds for every target after time step `L`. With lag-1 links, it holds for every target.
- No initial condition is assumed. Variables of the first observed time step may have latent parents.
- Dependent noise terms at each time step: the graph may also have contemporaneous latent variables (latent variables within a time step) at every time step. Such a latent variable has no observed parent (N1), and all its children are in its own time step (N2). The CI answers are separation in the full graph with these latent variables. Algorithm 1 returns the observed parents of every target in the scope above.
- Contemporaneous variables as candidates: the graph may have contemporaneous edges between the series at every time step, and no contemporaneous latent variable. The CI answers are separation in the full graph. The procedure `itpdContemporaneous` finds the lagged parents and the contemporaneous neighbors (parents and children) of every target in the scope above, so it finds the contemporaneous skeleton of every such time step. If no edge starts in a latent time step, this holds for every target after the first time step, at any lag. It does not find the direction of a contemporaneous edge.

## Main theorems

All names are in the namespace `ITPD`, and in `ITPD/Paper.lean` unless a file is given.

- `itpdPaper ci N T`: Algorithm 1. It returns the adjacency list `A`. `u ∈ itpdPaper ci N T ⟨t + 1, n⟩` says that `u` is in the returned `A[Y]` for the target `Y = V^n_{t+1}`.
- `itpd_exact`: abstract CI answers with `TargetHyp` for the target. `A[Y]` is `pa(Y)`.
- `itpd_exact_latent`: separation answers in a graph with latent time steps (`LatentOracle`), and a target with `ParentsObserved`. `A[Y]` is the set of parents of `Y` among the observed variables (`obsE G`).
- `itpd_exact_latent_lag`: links of lag at most `L`. Every target `V^n_{t+1}` with `L ≤ t`.
- `itpd_exact_latent_lag1`: lag-1 links. Every target `V^n_{t+1}` with `1 ≤ t < T` and `1 ≤ n ≤ N`.
- `itpd_exact_nonvacuous`: for every `N`, `T` and `H` there are a graph with the latent time steps `0, …, H` and lag-1 links, and separation answers for it, such that every variable of the first observed time step has a latent parent in every series, and Algorithm 1 returns the parent set of every target.
- `itpd_exact_dependent_noise`: separation answers in a graph with latent time steps and contemporaneous latent variables (`DependentNoiseDAG`, `DependentNoiseOracle`), and a target with `SeriesParentsObserved`. `A[Y]` is the set of observed parents of `Y` (`obsPa G`).
- `itpd_exact_dependent_noise_lag`, `itpd_exact_dependent_noise_lag1`: the same graphs with links of lag at most `L`, and with lag-1 links. The targets are those of `itpd_exact_latent_lag` and `itpd_exact_latent_lag1`.
- `itpd_exact_dependent_noise_nonvacuous`: for every `N`, `T` and `H` there are a graph of this class and separation answers for it, such that a latent variable of every observed time step is a parent of every series at that step, and Algorithm 1 returns the observed parents of every target. For `N ≥ 2` and `T ≥ 2`, the latent variable of observed step 2 is a common parent of series 1 and 2.
- `itpdContemporaneous ci N T`: the procedure with contemporaneous variables as candidates. It runs `itpdPaper ci N T` and then Steps (2)-(5) below for every target.
- `itpd_exact_contemporaneous`: separation answers in a graph with latent time steps and contemporaneous edges (`ContemporaneousDAG`, `ContemporaneousOracle`), and a target with `DescendantParentsObserved`. The output for `Y` is the set of the lagged parents (`laggedParent G`) and the contemporaneous parents and children (`contemporaneousNeighbor G`) of `Y`.
- `itpd_exact_contemporaneous_lag`, `itpd_exact_contemporaneous_lag1`: the same graphs with links of lag at most `L`, and with links of lag at most 1. The targets are those of `itpd_exact_latent_lag` and `itpd_exact_latent_lag1`.
- `itpd_exact_contemporaneous_no_latent`: the same graphs with links of any lag, if no edge starts in a latent time step. Every target `V^n_{t+1}` with `1 ≤ t < T` and `1 ≤ n ≤ N`.
- `itpd_exact_contemporaneous_nonvacuous`: for every `N ≥ 3`, `T ≥ 2` and `H` there are a graph of this class and separation answers for it, such that series 1 and series 2 are parents of series 3 at every observed time step (a collider), and the procedure is exact at every target. In the same graph Algorithm 1 alone is not exact: for the target `V^3_2` it returns `V^1_1`, which is not a parent.
- `itpdContemporaneous_steps_needed`: Steps (4) and (5) are both needed. For every `N ≥ 3`, `T ≥ 3` and `H` there are a graph of this class and separation answers for it, such that every target `V^3_{t+1}` has two lagged parents and the procedure is exact at every target. In the same graph the output for `V^2_3` contains `V^1_2` without Step (4), and the output for `V^1_2` contains `V^3_2` without Step (5). Neither variable is adjacent to its target.
- The paper's local result is `itpd_exact` and `itpd_exact_latent`. The paper's global result is `itpd_exact_latent_lag1` and `itpd_exact_latent_lag`.
- Seven lemmas hold by `rfl` and show which tests one step of Algorithm 1 asks: `itpdPaper_loops`, `itpdPaper_target`, `itpdPaper_lines_5_6`, `itpdPaper_lines_7_10`, `itpdPaper_line_11`, `itpdPaper_lines_12_13`, `itpdPaper_lines_14_15`. Six lemmas do the same for the procedure with contemporaneous variables as candidates: `itpdContemporaneous_step_1`, `itpdContemporaneous_loops`, `itpdContemporaneous_target`, `itpdContemporaneous_steps_2_3` (these four by `rfl`), `itpdContemporaneous_step_4`, `itpdContemporaneous_step_5`. `itpdContemporaneous_target` shows how the steps are joined: Step (4) runs on `R(Y)`, and Step (5) reads the lists `keep(Z)` of the same time step.
- The theorems for Algorithm 1 are instances of `itpdS_correct` (`ITPD/Exact.lean`), `itpdS_correct_latent` (`ITPD/Latent.lean`) and `itpdS_correct_dependent_noise` (`ITPD/DependentNoise.lean`). These three hold for every order of the candidates in Phase I (Line 6), every order in Phase II (Line 13) and every order of the series (Line 3). The theorems for the procedure with contemporaneous variables as candidates are instances of `itpdContemporaneousS_correct` (`ITPD/Contemporaneous.lean`), which holds for every such order too.

## Assumptions

- A1, lag-1 self edge: the field `LatentDAG.lag1` on the observed time steps. For abstract CI answers: the field `TargetHyp.lag1`.
- A2, no edge inside a time step: the field `LatentDAG.forward` (every edge points strictly forward in time). The theorems for contemporaneous variables as candidates do not need A2.
- A3, no latent confounding after the first time step: the hypothesis `ParentsObserved G t n` for each target (all parents of the target are observed). `LatentDAG N T H` has the latent time steps `0, …, H` before the `T` observed ones.
- Markov property and faithfulness: not modeled as probability. The CI answers are separation in the graph (`LatentOracle G ci`). The separation relation is `MSep.msep` (`ITPD/Separation.lean`).
- `TargetHyp P ci N t n` (`ITPD/Exact.lean`): all that the proof uses about one target `Y = V^n_{t+1}`. Fields `lag1` (`X → Y`) and `observed` (every parent of `Y` is in `V_{1:t}`) are about the parents. Fields `adj` and `markov` are the two properties of the CI answers that the paper names.
- `adj`: a parent of `Y` is reported dependent on `Y` given every subset of `V_{1:t}` that does not contain it. `markov`: if `pa(Y) ⊆ C ⊆ V_{1:t}`, every `Z` in `V_{1:t}` that is not a parent of `Y` and not in `C` is reported independent of `Y` given `C`.
- `latent_targetHyp` (`ITPD/Latent.lean`): `TargetHyp` follows from `LatentOracle` for every target with `ParentsObserved`.

## Dependent noise terms at each time step

All names are in `ITPD/DependentNoise.lean`.

- `DependentNoiseDAG N T H`: the graph of `LatentDAG` with more latent variables. A vertex whose series index is not one of `1, …, N` is a contemporaneous latent variable: a latent variable within its time step. Every time step may have any number of them, the latent time steps `0, …, H` included.
- N1, the field `forward`: an edge that starts at a variable of a series points strictly forward in time and ends at a variable of a series. So a contemporaneous latent variable has no observed parent and no parent in a latent time step. This field contains A2.
- N2, the field `withinStep`: an edge that starts at a contemporaneous latent variable ends in the same time step. So its parents are contemporaneous latent variables of its own time step, and the observed variables that it reaches through latent variables only are in its own time step.
- The field `acyclic`: the graph has no directed cycle. No proof reads this field. The field `lag1` is A1.
- `DependentNoiseOracle G ci`: the CI answers are `MSep.msep` in the full graph. Algorithm 1 never tests a latent variable and never conditions on one, because it reads the variables of the `N` series only.
- `SeriesParentsObserved G t n`: all parents of the target that belong to a series are observed. This replaces `ParentsObserved`. The other parents of the target are contemporaneous latent variables of the time step of the target.
- `obsPa G u v`: `u` belongs to a series and `u → v` is an edge. The theorems say that `A[Y]` is this set. A latent parent of `Y` is not in `A[Y]`.
- `msep_local_markov_within_step`: the separation fact that replaces `msep_local_markov`. A set of earlier variables that contains the observed parents of `Y` separates `Y` from every other earlier variable. `dependentNoise_targetHyp`: `TargetHyp` follows from `DependentNoiseOracle` for every target with `SeriesParentsObserved`.
- `LatentDAG.toDependentNoise`, with `toDependentNoise_oracle`, `toDependentNoise_obsPa` and `toDependentNoise_parentsObserved`: every graph of `ITPD/Latent.lean` is in the class, with the same CI answers, parents and hypothesis on the target.
- Not covered: a latent variable with an observed parent, in its own time step or in an earlier one. A latent variable with children in two time steps (for example a latent series). A latent variable that is a child of latent variables of two time steps. For the first two kinds there are graphs for which Algorithm 1 returns a variable that is not a parent: `W_t → U → Y_t` and `X_{t-1} → U → Y_t` for the first kind, and `U → X_{t-1}`, `U → Y_t` without the edge `X_{t-1} → Y_t` for the second.
- N2 is stated for each edge. A latent variable with a latent child in another time step is not in the class, also when all the observed variables that it reaches are in one time step.

## Contemporaneous variables as candidates

The definitions and the proof are in `ITPD/Contemporaneous.lean`, the separation facts in `ITPD/SeparationContemporaneous.lean`, and the graph that needs Steps (4) and (5) in `ITPD/ContemporaneousSteps.lean`. No causal order of the variables within a time step is assumed or given.

The procedure for the target `Y = V^n_{t+1}`, with `X = V^n_t`:

- Step (1), `itpdPaper`: run Algorithm 1 for every target. `A` is the result. `A[Y]` has lagged variables only.
- Step (2), `phaseIContemporaneous`: `S` starts as `{X} ∪ A[Y]`. Lines 7-10 of Algorithm 1 visit the contemporaneous variables of `Y` (`contemporaneousCandidates`). The learned parents and ancestors are read from `A`.
- Step (3), `phaseIIContemporaneous`: Phase II (Lines 11-15) on that `S`. The result is `R(Y)`.
- Step (4), `subsetSearch`: remove `Z` (not `X`) from `R(Y)` if `Z` is reported independent of `Y` given `R(Y) \ {Z} \ Q` for some nonempty set `Q` of contemporaneous members of `R(Y)` other than `Z`. Every `Z` is tested against the same `R(Y)`. The result is `keep(Y)`.
- Step (5), `symmetryCheck`: a contemporaneous member `Z` of `keep(Y)` stays only if `Y` is in `keep(Z)` (an edge stays only if it is found from both endpoints). The lagged members of `keep(Y)` stay.

Hypotheses:

- `ContemporaneousDAG N T H`: the graph. The field `notBackward`: every edge points to the same time step or to a later one. Links of any lag are allowed, and the edges may change from one time step to the next. The field `acyclic`: no directed cycle. The field `series`: every edge joins two of the `N` series, so there is no contemporaneous latent variable. The field `lag1` is A1. The latent time steps `0, …, H` come before the first observed one and may have contemporaneous edges too.
- `ContemporaneousOracle G ci`: the CI answers are `MSep.msep` in the full graph.
- `DescendantParentsObserved G t n`: all parents of the target, and all parents of every contemporaneous descendant of the target, are observed. The descendants are needed because the symmetry check reads `keep(Z)` for the contemporaneous variables `Z` in `keep(Y)`. With links of lag at most `L` this holds for every target after time step `L` (`descendantParentsObserved_of_lag`). It also holds for every target, at any lag, when no edge starts in a latent time step.

Facts that the proof uses:

- `not_msep_of_edge`, `not_msep_of_edge_rev`: no set separates two adjacent variables. So no step loses a lagged parent or a contemporaneous neighbor.
- `msep_local_markov_acyclic`: a set that contains all parents of `Y` and no descendant of `Y` separates `Y` from every other variable that is not a parent and not a descendant of `Y`.
- `msep_contraction_weak_union`: contraction followed by weak union. It gives `phaseII_dependent`: every member of `R(Y)` other than `X` is dependent on `Y` given the rest of `R(Y)`.
- `itpdS_correct` does not apply here: with contemporaneous edges `A[Y]` may contain lagged variables that are not parents (`itpdS_mem_of_contemporaneous_chain`). Steps (3) and (4) remove them.
- `discoverContemporaneous_correct`: the result for one target and abstract CI answers (`ContemporaneousHyp`, `LocalMarkovAt`), for every adjacency list `A` that contains the lagged parents and whose entries are earlier observed variables.

Not covered:

- The direction of a contemporaneous edge. The output says that `u` is a parent or a child of `Y`, not which one.
- Contemporaneous latent variables together with contemporaneous edges. The class `DependentNoiseDAG` has the first and not the second, the class `ContemporaneousDAG` has the second and not the first.
- Edges inside the first observed time step. They are allowed in the graph, but no variable of that step is a target, so the procedure does not return them.
- A subset search with a maximum size of `Q`. The theorems need every nonempty subset.
- That Step (3) is needed. `itpdContemporaneous_steps_needed` is about Steps (4) and (5) only.

## Not formalized

- Significance levels and the test statistic. A CI test is its Boolean answer.
- The link from data to CI answers: the Markov property and faithfulness for a probability distribution.
- The equivalence of `MSep.msep` (separation in the moral graph of the ancestral set) with path-based d-separation (Lauritzen, Dawid, Larsen and Leimer, 1990).
- The link from dependent noise terms to the graph. The theorems are about graphs with contemporaneous latent variables; that dependent noise terms at each time step act as such latent variables is a modeling step.
- The Python implementation. The proof is about the Lean functions of `ITPD/Algorithm.lean` and `ITPD/Contemporaneous.lean`. The Python package of this repository (`src/itpd`) implements Algorithm 1. It does not implement the procedure with contemporaneous variables as candidates.
- Line 7 reads `an_hat(S)` from the learned adjacency list `A`. The theorems hold for every learned `A` whose entries are earlier observed variables (`LearnedPast`), so they do not depend on how the learned ancestors at Line 7 are obtained.

## Algorithm 1 line by line

All definitions are in `ITPD/Algorithm.lean`. Its header lists Lines 1-16, and each definition names its lines.

- Line 1: `emptyAdj`, the start of `run`.
- Line 2: `timeSteps T` in `run`.
- Line 3: `runTime`, with the series order `natSeries N`.
- Line 4: `candidates N t ⟨t, n⟩` in `discoverS`.
- Line 5: the start `[x]` of the fold in `phaseIS`.
- Line 6: `descTime`.
- Line 7: `!(inAnHatOfSet A S z)` in `stepIS`.
- Line 8: `ci z y []` in `stepIS`.
- Line 9: `ci z y S` in `stepIS`.
- Line 10: `ci z y (A z) = false` and `insertAll S [z]` in `stepIS`.
- Line 11: `initPa true x S = [x]`.
- Line 12: the start state and `candsII` in `phaseII`.
- Line 13: `ascNode`.
- Line 14: the `else` branch of `stepII`.
- Line 15: the `then` branch of `stepII`.
- Line 16: `update` in `runSeries`.

## Parameters of `itpdS`

- `itpdS ci onlyX givenS candOrd ord2 N T serOrd` (`ITPD/Algorithm.lean`): a more general statement of Algorithm 1, with two Boolean parameters and three orders. Algorithm 1 is one instance of it: `itpdPaper ci N T` is `itpdS ci true true descTime ascNode N T (natSeries N)`.
- `givenS` sets the conditioning set of the Line 9 test. `true` sets `S` (Line 9 of Algorithm 1), and `false` sets `{X}` (`stepIGivenX`, counted only when `Z` and `X` are reported dependent given the empty set). The exactness theorems are proved for both values of `givenS`.
- `onlyX` sets the start of `pa_hat(Y)` in Line 11. `true` sets `{X}` (Line 11 of Algorithm 1), and `false` sets `{X} ∪ (S ∩ V_t)` for the time step `V_t` of `X` (`promote`). The exactness theorems are proved for `onlyX = true` only.
- `discoverS_mem`, `runSeriesS_learnedPast` and `itpdS_learnedPast` (`ITPD/Exact.lean`) hold for both values of `onlyX` and of `givenS`. They say that learned parents are earlier observed variables. They are not exactness theorems.
- `candOrd` (Line 6) and `ord2` (Line 13) are any functions that permute their input (`IsOrder`). `serOrd` (Line 3) is any function with `IsSeriesOrder`.
- `descTime`: descending time, then increasing series index. `ascNode`: ascending time, then increasing series index. `natSeries N`: the series `1, …, N` at every time step. Algorithm 1 states no order inside a time step.

## Axioms

- `#print axioms` on each of the 15 main theorems gives `propext`, `Classical.choice` and `Quot.sound`. These are the three standard axioms of Lean 4.
- To print them, write a file `Axioms.lean` in this folder with the 17 lines below. Run `lake env lean Axioms.lean` after the build. `Axioms.lean` is not a file of the repository.

```lean
import ITPD
open ITPD
#print axioms itpd_exact
#print axioms itpd_exact_latent
#print axioms itpd_exact_latent_lag
#print axioms itpd_exact_latent_lag1
#print axioms itpd_exact_nonvacuous
#print axioms itpd_exact_dependent_noise
#print axioms itpd_exact_dependent_noise_lag
#print axioms itpd_exact_dependent_noise_lag1
#print axioms itpd_exact_dependent_noise_nonvacuous
#print axioms itpd_exact_contemporaneous
#print axioms itpd_exact_contemporaneous_lag
#print axioms itpd_exact_contemporaneous_lag1
#print axioms itpd_exact_contemporaneous_no_latent
#print axioms itpd_exact_contemporaneous_nonvacuous
#print axioms itpdContemporaneous_steps_needed
```

## Build

- Install Lean with elan. The file `lean-toolchain` pins Lean 4.33.1.
- Run the build command in this folder to compile the 11 modules and the root file `ITPD.lean`:

```
lake build
```

- There is no package dependency. The build downloads nothing once the toolchain is installed.

## Files

- `ITPD/Graph.lean`: vertices, ancestors, the observed past `V_{1:t}`.
- `ITPD/Separation.lean`: the separation relation `MSep.msep`. An edge is never separated. The local Markov property of a target.
- `ITPD/Algorithm.lean`: Algorithm 1 as Lean functions. Definitions only, no theorem.
- `ITPD/Basic.lean`: list facts, the orders of Lines 6 and 13 (`descTime_sorted`, `ascNode_sorted`), the loops of Lines 2-3.
- `ITPD/Exact.lean`: `TargetHyp`. Exactness for abstract CI answers.
- `ITPD/Latent.lean`: graphs with latent time steps (`LatentDAG`). Exactness for separation answers.
- `ITPD/DependentNoise.lean`: graphs with contemporaneous latent variables (`DependentNoiseDAG`). Exactness for separation answers with dependent noise terms at each time step.
- `ITPD/SeparationContemporaneous.lean`: the separation facts for graphs with contemporaneous edges.
- `ITPD/Contemporaneous.lean`: the procedure with contemporaneous variables as candidates, graphs with contemporaneous edges (`ContemporaneousDAG`), and exactness for separation answers.
- `ITPD/ContemporaneousSteps.lean`: a graph with contemporaneous edges for which the output is wrong without Step (4), and wrong without Step (5).
- `ITPD/Paper.lean`: `itpdPaper`, `itpdContemporaneous` and the main theorems. Start here.
- `ITPD.lean`: the root file. It imports the 11 modules.
- `lakefile.lean`, `lean-toolchain`, `lake-manifest.json`: build configuration.
