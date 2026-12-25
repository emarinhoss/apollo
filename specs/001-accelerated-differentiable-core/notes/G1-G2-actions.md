# The open actions of Gates G1 and G2, closed before T301

Outputs: `gates/G3/results/actions/`. Programs: `gates/G2/runs.py`,
`expressions.py`, `mistakes.py`, `mutate.py`, and `gates/G3/mutate.py`, which
has the mutations of the new code (24, all seen; its control is not).

| action | done as | acceptance |
| --- | --- | --- |
| G1: each boundary edge has its own line's tag | `test_mesh`, against the file read by coordinates, 4 tags | mutation of `tasks.md`: seen |
| G1: a refused frame is redone below the bound by the safety factor | `test_driver` | mutation of `tasks.md`: seen |
| G1: `src_tree_clean: false` | taken again from a clean checkout: see `notes/T305.md` | |
| G2-1: a refused run leaves the folder as it was | `runs._new_folder` looks before it opens the lock, opens it without emptying it, and leaves a lock it did not make | `runs.py` exits 0 |
| G2-2: refusals of expressions, the sentence on the three formulas | `expressions.py`, `Problem.differences` | `expressions.py` exits 0; 23 of 23 cases still read alike |
| G2-3: a mistyped constant, `PerStep`, `SubSolvers`, `Simulation` | `deck._constants`, `deck.nearest` | `mistakes.py`: 0 `later` (250), 0 names `refused` (143) |
| G2-4: a test for each of the eleven defects, a round trip off the defaults | `test_problem`, `test_config`, `test_runs` | 14 defects of `gates/G2/mutate.py`: seen |
| G2-5: each difference names its section | `problem._differences` | seven mutations seen; the headings are checked too |
| the sentence in `notes/T203.md` | added | |

**A shipped deck is itself the mistake of G2-3.** `collisonalRadiative.pin`
reads `pn` and declares `p2`, which nothing reads. T201 asks that all 50 decks
convert. So the converter refuses only where the two names are alike (difflib
ratio 0.6, one letter dropped from a name of two or more), and otherwise says
the same in a note. `pn` and `p2` are at 0.5: a note. One letter *exchanged* in
a name of two is therefore a note too, and is refused when the initial state is
evaluated, as before.

**What still has no right word.** 47 `progn` with a letter missing, taken for a
constant and refused as "expected a number", and 82 keys the solver does not
read: `gates/G2.md` §3.2 has them and asks for nothing.

**For the next task.** `compare` is now shown to deny `identical` to two runs
that differ in the last bit of one value, or by 1e-300 in one (T302).
