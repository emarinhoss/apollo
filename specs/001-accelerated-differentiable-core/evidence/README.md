# Evidence for specification 001

Everything `../research.md` states as measured was produced by a script in this
folder, and the output it was read from is kept next to the script. Nothing
here is product code: it is the investigation that decides what the product
should be built from, kept so that any number can be re-measured.

**Status: investigation prototype.** The operator under `probe/` covers one
equation system (perfectly-hyperbolic Maxwell) at one polynomial order (P1).
It was written to answer "can the frozen solver be matched to round-off, and
how does the candidate stack behave", not to be extended in place.

| folder | what it is | needs |
| --- | --- | --- |
| `baseline/` | times the unmodified C++ solver on three shipped decks, one rank, one thread | the built solver |
| `oracle/` | gets one right-hand-side evaluation out of the unmodified C++ binary | the built solver, `mpicc`, PETSc headers |
| `probe/` | the prototype operator, its parity test against the solver, and its benchmark | numpy; jax for the JAX parts; the solver only for `parity.py` |
| `calibration/` | arithmetic on published RMF numbers and the formation deck's preamble: the penetration parameter of `../research.md` §9 | nothing beyond Python |

Nothing under `src/` is edited by any of it. `git diff --stat -- src` is empty.

## Reproducing

```bash
# once: the solver (see CLAUDE.md), then
pip install numpy "jax==0.12.2"

E=specs/001-accelerated-differentiable-core/evidence      # from the repository root
W=/some/scratch/dir                                        # not inside the repository

# 1. the "before" number: ~15 minutes, wants an otherwise idle machine
python3 $E/baseline/run_baseline.py --work $W/baseline --out $W/baseline.json

# 2. the probe against the solver, to round-off: ~4 minutes
PETSC_DIR=/usr/lib/petsc python3 $E/probe/parity.py --work $W/parity \
        --out $W/parity.json --whole-run

# 3. the probe's own speed, gradients and batching on this machine's device: ~15 minutes on 4 cores
python3 $E/probe/bench.py --out $W/bench.json

# 4. where the C++ solver's time goes (needs gdb): ~2 minutes per deck
python3 $E/baseline/sample_stacks.py $W/baseline/formation_short/formation.inp \
        --work $W/stacks --out $W/stacks-formation.json

# 5. what each integrator does to an undamped oscillation: seconds
python3 $E/probe/stability.py

# 6. the RMF penetration parameter, published cases and shipped deck: instant
python3 $E/calibration/penetration_parameter.py
```

On a GPU, open `probe/gpu_probe.ipynb` in Colab (it clones this branch and runs
step 3 with larger sizes), or on a cluster node run step 3 with
`--refine 0 1 2 3 4 --steps 400 --grad 40 25 --batch 1 4 16 64 --batch-level 1
--batch-steps 100`. The JSON it writes names the device, driver and versions,
and is rewritten after every section; commit it under `probe/results/`.
`../research.md` §6 states, in advance, what result would count as a pass.

Where there is no browser, `python3 probe/colab_probe.py` on the GPU machine
does the notebook's steps and ends with `PROBE DONE` and the two files it
wrote, or `PROBE FAILED` and why. `python3 probe/judge.py results/gpu-<card>.json
[results/gpu-<card>-core-estimate.json]` reads the bars off a result file; it
refuses one from a CPU or one that did not finish.

Three more programs run on any device, a CPU included, and have no bar.
`python3 probe/core_pieces.py --out results/<device>-core-pieces.json` times
one right-hand side of the real core piece by piece, the whole of it in
several forms, and a step of the driver's own loop with the leading forms in
the place of the core's; every form is first checked against `Cubature.rhs`.
`python3 probe/judge.py --pieces results/<device>-core-pieces.json` prints
such a file, and as a third argument after a GPU's two files it is printed
with them. `python3 probe/timed_runs.py --out results/<device>-pulse-runs.json`
runs the pulse deck to its end three times with `python3 -m apollo run` and
keeps what each run says of its estimate. `python3 probe/compile_reuse.py
--out results/<device>-compile-reuse.json` times the first call of a run's
loop after an estimate and without one, which says whether the run pays
again for what its estimate compiled.

## The parity hook in one paragraph

The solver calls PETSc's `TSSolve` through the dynamic linker. `oracle/oracle_shim.c`
is loaded with `LD_PRELOAD`, so its `TSSolve` is found first; on the chosen call
it asks PETSc for the right-hand side at the current state, which runs the
solver's own production callback, writes state and residual as raw float64, and
exits. `oracle/oracle.py` drives it and also recovers where every degree of
freedom is by running the deck with the initial conditions `x`, `y` and
"component index" - the solver's ordering is measured, not read out of the C++.
The caller may substitute any state and any time, so the comparison is not
limited to states a deck happens to reach.

## What the result files are

| file | produced by | on |
| --- | --- | --- |
| `baseline/results/container-4core-xeon.json` | `baseline/run_baseline.py` | the development container, one core |
| `baseline/results/container-4core-xeon-2.3GHz.json` | `baseline/run_baseline.py --repeats 2` | the machine Gate G1 was timed on, one core |
| `costs/container-4core-xeon-2.3GHz.json` | `python3 -m apollo.verify.costs --out` | the estimate of a run against the run, four decks |
| `baseline/results/stacks-maxwell.json`, `stacks-formation.json` | `baseline/sample_stacks.py` | same |
| `probe/results/parity-container.json` | `probe/parity.py --whole-run` | same |
| `probe/results/cpu-container-4threads.json` | `probe/bench.py` | same, JAX free to use four cores |
| `probe/results/cpu-container-1thread.json` | `taskset -c 0 probe/bench.py --skip gradient batch` | same, pinned to one core |
| `probe/results/stability.json` | `probe/stability.py` | anywhere; it is arithmetic |
| `calibration/results/penetration.json` | `calibration/penetration_parameter.py` | anywhere; it is arithmetic |
| `probe/results/gpu-Tesla-T4.json` | `probe/colab_probe.py`, which runs `probe/bench.py` with the sizes of `../research.md` §6 | a Colab T4, driver 580.82.07, JAX 0.11.1, on 2026-12-24 |
| `probe/results/gpu-Tesla-T4-core-estimate.json` | the same run: `python3 -m apollo estimate`, three times for each of two decks | same |
| `probe/results/colab-requests-2026-12-24.txt` | read from the log of the Colab command-line tool | which machine types Colab granted and refused that day |
| `probe/results/gpu-NVIDIA-L4.json`, `gpu-NVIDIA-L4-core-estimate.json` | `probe/colab_probe.py`, as for the T4 | a Colab L4, driver 580.82.07, JAX 0.11.1, on 2026-12-24 |
| `probe/results/gpu-NVIDIA-L4-core-pieces.json`, `gpu-Tesla-T4-core-pieces.json`, `cpu-container-core-pieces-1.json` to `-3.json` | `probe/core_pieces.py` | a Colab L4, a Colab T4 and, three times within forty minutes, the development container's four threads, on 2026-12-24 |
| `probe/results/gpu-NVIDIA-L4-hf-jax0.11.1-core-pieces.json`, `gpu-NVIDIA-L4-hf-jax0.12.2-core-pieces.json` | `probe/core_pieces.py` at commit 607d97a, in an environment made for each: `pip install "jax[cuda13]==0.11.1" "numpy==2.4.6" "scipy>=1.14" "pydantic>=2.0"`, then the same with `0.12.2` and `2.5.3` | a Hugging Face L4 (flavor `l4x1`, driver 620.73.04, Python 3.12.16) on 2026-12-25: one job, one run with each JAX, twelve minutes apart (`.claude/skills/hf-runtime/`) |
| `probe/results/gpu-NVIDIA-L4-pulse-runs.json`, `gpu-Tesla-T4-pulse-runs.json`, `cpu-container-pulse-runs.json` | `probe/timed_runs.py` | the L4, the T4 and the development container: three runs of the pulse deck against their estimates |
| `probe/results/cpu-container-compile-reuse.json` | `probe/compile_reuse.py` | the development container |
| `probe/results/gpu-NVIDIA-L4-batch-4304.json` | `probe/bench.py --refine 0 --steps 400 --batch 1 4 16 64 --batch-level 0 --batch-steps 100 --skip rhs gradient` | the L4: the batch section with the smallest mesh as the member. `judge.py` does not score it: the bars name 17,216 triangles |
| `probe/results/gpu-NVIDIA-A100-SXM4-80GB-hf-562522e-jax0.12.2.json`, `-hf-607d97a-jax0.11.1.json` and `-hf-607d97a-jax0.12.2.json`, each with its `-core-estimate.json` | `probe/colab_probe.py --here`, three times in one job: at commit 562522e in an environment made with `pip install "jax[cuda13]==0.12.2" "numpy==2.5.3" "scipy>=1.14" "pydantic>=2.0"`, at 607d97a in one made the same way with `0.11.1` and `2.4.6`, and at 607d97a in the first again | a Hugging Face A100 (flavor `a100-large`: an A100-SXM4-80GB, driver 595.112.13, Python 3.12.16) on 2026-12-26: one job, 27.6 minutes (`.claude/skills/hf-runtime/`). Colab refused an A100 every time it was asked for on 2026-12-24 |
| `probe/results/gpu-NVIDIA-A100-SXM4-80GB-hf-jax0.11.1-packages.txt`, `-hf-jax0.12.2-packages.txt` | `pip freeze` in each of the two environments of that job, after its run | same |

Timings on a shared container move by several percent between runs; the
baseline file keeps all three repeats so the spread can be read off it.
