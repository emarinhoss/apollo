# The seven actions of Gate G4, closed before T501

What was asked: `tasks.md`, "From the review at Gate G4". Results: `gates/G4/results/`. Nothing here changes what a run
computes or a stored result. No GPU was used.

**1. A test for each defect the review planted and no test saw.** The 21 in the modules `planted.py` names. In `test_edge`:
`Fitting.test_the_score`, on numbers that can be checked by hand (six defects, a value that does not agree among them); the
bracketing search from a start whose first least has runs on both sides and none at it; a last run a sigma and a half away;
a step 0.3 G off; an axial field that leans across the axis (`Column`); a driven edge with no density (`Column`). In
`test_grad.Names`: two numbers of one block, three tags of one boundary, a part that holds another number than its block,
`gamma` at the corner. In `test_fit`: atan from 2, where the full step overshoots; the limiter's count and the refusals of
a model's runs; frames whose steps differ fourfold; the order between two rows of known errors. In `test_estimate`: frames
of two numbers of steps. `planted.py` whole, on `5de5396`, in four clean clones at once (`planted-of-G4.json`): 79 of 80
seen, each by an assertion, the control not, and not the one that only a card can see, which is T503's.

**2. The bracketing mutation is seen by an assertion.** `test_the_bracketing_search` asks first that a search that converged
has a run at its last least and a sigma: "1 not greater than 1", and no `TypeError`.

**3. The withdrawn clause is gone.** `column_fit.mutated` counts a value only if its search converged. The first assertion of
`test_when_the_mutation_is_seen` is turned round, as asked, and now for both kinds of search; its other cases start from a
search that converged, so that each still fails for its own reason. The clause put back: seen. No stored verdict changed.

**4. The heading says what the cell computes**, that the two refinements agree to within half the larger shift. The larger
shift over the sigma stands at the end of the table: 0.70 and 0.89 for the two rounds; and over the sigma without its part
for the mesh, 0.98 and 1.94, which the owner asked for beside it. At the end, so that `traced.py` finds its columns.

**5. The stored defects apply.** Two of `gates/G3/mutate.py` and one of `gates/G4/mutate.py` are written for the lines as they
are. `test_stored` holds that the text of every defect in `gates/G*/mutate.py` from G3 on occurs once; a text changed by a
character: seen. It reads each program's source: an import took an older list from Python's cache when I first tried it.
Every record names its commit: the 31 were made again at `26338c0` (`mutations.json`), all seen and the control not, and so
were the two of G3 (`mutations-of-G3-rewritten.json`).

**6. CI makes the evidence again**, in a job of its own, so CI has nine jobs. There G2 took 2 s, G3 9 s and G4 16 s. With
the interval that 1.7 allows made wider, `gate_g4 --check` exits 1. G1's is not in CI: it computes with the solver, and took
49 minutes on the review's machine. It is run by hand.

**7. `notes/T405.md` has its dated paragraph.** T405 stays closed; `setup.sound_to` still has no bar for the edge.

The core's suite has 302 tests, seven more than at the gate; CI's two counts say so.
