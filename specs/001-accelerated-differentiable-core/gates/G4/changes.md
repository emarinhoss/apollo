# Milestone 4: what changed, what is open, what was spent

Written by hand for the review; the measurements are in `gates/G4-evidence.md`.

## Tests, tolerances and references

What a result is held to changed in the first three rows only. The first two are rulings the owner accepted after runs had failed; the third was asked for at Gate G3.

| what | before | now | why |
| --- | --- | --- | --- |
| what T404's value is held to | 5.2e-5 ohm m within its uncertainty | 4.86e-5 to 5.47e-5, what rounds to the report's 1.7 | ruled on 2026-12-28, **after** the first fit; the second fit is 2.7 of its sigmas from 5.2e-5 (`tasks.md`, "T404, amended") |
| T404's start and mutation | rise 0.1 us; the mutation at 160 G | 1 us; at 15 G | same ruling: the sudden start breaks 160 G |
| FR-009's bound | twice the smallest measure of rounding | ten times the largest of three | an action of Gate G3 (`notes/G3-actions.md`) |
| `test_estimate`, the seconds of a run | one compilation for each number of steps | one in all | T401: the loop is compiled once |
| `test_runs`, a stand-in for the step | two arguments | three | T401: the same |
| `test_problem`, every number goes where it is named | single numbers | tables too | T405: `CoilEdge` has them |
| `test_independence`, positions in a batch | one check | also with one state in every position | a defect the G3 review planted |
| the counts CI expects | 228 | 295 | 67 tests added, none removed |

References added, none changed: Figs. 4 and 5 of LA-8516-MS and Figs. 5.2 and 5.6 of the STX thesis, each digitized twice.

## Not established

1. **A resistivity for STX.** T405's acceptance is not met: the start of its runs is unstable in the model's own equations.
   The second try of the accepted proposal was not made, on the owner's word of 2026-12-30.
2. That a fit past the ripple is useless is an argument: no derivative was taken through one. Whether STX had the ripple is not known. That it
   is the lower-hybrid drift instability rests on its cause and frequency; the literature on it was read as abstracts and a search engine's account.
3. The core follows the linear problem for one ripple, 40 waves, over 0.75 us, to 9 % at P3 on 10 mm. The shorter ones, which grow faster, were not run.
4. T404: the difference from 5.2e-5 is not traced to a term. The 160 G prediction was not blind, and its electrons are not sound by 4 us. No curve
   of the report's model stands beside Fig. 5.
5. T405's new edge is right only while the normal field at the wall is small; on its one run it was 0.18 of what is held, over the bar of 0.05.
6. T401: a derivative over T404's 58,320 steps was checked at one step of the difference only.

## Graphics cards

Three jobs on Hugging Face's L4 at $0.80 an hour, list price; the bill itself was not read.

| job | time | cost |
| --- | --- | --- |
| T401: horizon and memory | 46 min | $0.61 |
| T404, first round | 3.9 h | $3.08 |
| T404, second round | 3.8 h | $3.07 |
| all | | **$6.76** |

T402, T403 and T405 used none.
