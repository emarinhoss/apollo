/*
 * oracle_shim.c - make the UNMODIFIED apollo binary evaluate its right-hand
 * side once and write the state and the residual to disk.
 *
 * Why this exists: the C++ solver is frozen as the reference ("the oracle"),
 * so nothing under src/ may change, and it has no way to print one residual
 * evaluation. A new implementation can only be compared with it to round-off
 * at the level of a single RHS call - whole runs differ by design, because the
 * oracle's time-step and integrator defects are not reproduced.
 *
 * How: apollo calls PETSc's TSSolve() once per output interval, through the
 * dynamic linker. Loaded with LD_PRELOAD, this file's TSSolve() is found first.
 * On the chosen call it asks PETSc for the RHS at the current state - which
 * runs apollo's own callback, i.e. the production code path - writes both
 * vectors as raw little-endian float64, and exits. Every other call is passed
 * straight through to the real TSSolve().
 *
 * Environment (all optional except the first):
 *   APOLLO_ORACLE_DIR    directory to write into. Unset: the shim is inert.
 *   APOLLO_ORACLE_AT     which TSSolve call to act on, 0-based (default 0, the
 *                        initial condition; k means "after k output frames").
 *   APOLLO_ORACLE_STATE  file of raw float64, exactly the vector's length, to
 *                        load into the state before evaluating. Lets the
 *                        caller probe states the deck never reaches.
 *   APOLLO_ORACLE_TIME   evaluate at this time instead of the solver's own
 *                        (time-dependent sources and boundary conditions).
 *
 * Written files: state.f64, rhs.f64, meta.txt.
 *
 * Build:  mpicc -shared -fPIC -O2 -I$PETSC_DIR/include oracle_shim.c \
 *               -o liboracle_shim.so -ldl
 * Use:    LD_PRELOAD=$PWD/liboracle_shim.so APOLLO_ORACLE_DIR=out \
 *               apollo -i deck.inp
 *
 * It refuses rather than guesses: a state file of the wrong length, an
 * unwritable directory or a failed PETSc call ends the run with exit code 3
 * and a message, never with a partial dump that looks complete.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <petscts.h>

static int ncall = 0;

static void die(const char *what)
{
    fprintf(stderr, "oracle_shim: %s\n", what);
    exit(3);
}

#define CHK(call) do { PetscErrorCode e_ = (call); if (e_) die(#call " failed"); } while (0)

static void write_vec(const char *dir, const char *name, Vec v)
{
    char path[4096];
    const PetscScalar *a;
    PetscInt n;
    FILE *fh;

    snprintf(path, sizeof path, "%s/%s", dir, name);
    CHK(VecGetLocalSize(v, &n));
    CHK(VecGetArrayRead(v, &a));
    fh = fopen(path, "wb");
    if (!fh) die("cannot open an output file in APOLLO_ORACLE_DIR");
    if (fwrite(a, sizeof(PetscScalar), (size_t)n, fh) != (size_t)n) die("short write");
    if (fclose(fh)) die("close failed");
    CHK(VecRestoreArrayRead(v, &a));
}

static void load_state(const char *path, Vec u)
{
    PetscScalar *a;
    PetscInt n;
    long bytes;
    FILE *fh = fopen(path, "rb");

    if (!fh) die("cannot open APOLLO_ORACLE_STATE");
    CHK(VecGetLocalSize(u, &n));
    fseek(fh, 0, SEEK_END);
    bytes = ftell(fh);
    fseek(fh, 0, SEEK_SET);
    if (bytes != (long)n * (long)sizeof(PetscScalar)) {
        fprintf(stderr, "oracle_shim: APOLLO_ORACLE_STATE holds %ld bytes, the "
                "state vector needs %ld\n", bytes, (long)n * (long)sizeof(PetscScalar));
        exit(3);
    }
    CHK(VecGetArray(u, &a));
    if (fread(a, sizeof(PetscScalar), (size_t)n, fh) != (size_t)n) die("short read");
    fclose(fh);
    CHK(VecRestoreArray(u, &a));
}

PetscErrorCode TSSolve(TS ts, Vec u)
{
    static PetscErrorCode (*real_TSSolve)(TS, Vec) = NULL;
    const char *dir = getenv("APOLLO_ORACLE_DIR");
    const char *at = getenv("APOLLO_ORACLE_AT");
    int want = at ? atoi(at) : 0;

    if (!real_TSSolve) {
        real_TSSolve = (PetscErrorCode (*)(TS, Vec))dlsym(RTLD_NEXT, "TSSolve");
        if (!real_TSSolve) die("the real TSSolve was not found");
    }

    if (dir && ncall == want) {
        const char *state = getenv("APOLLO_ORACLE_STATE");
        const char *tover = getenv("APOLLO_ORACLE_TIME");
        PetscMPIInt size;
        MPI_Comm comm;
        PetscReal t, dt;
        PetscInt n, bs;
        Vec f;
        char path[4096];
        FILE *fh;

        /* The communicator comes from the TS object, not from PETSC_COMM_WORLD:
         * that is a DATA symbol, which the loader resolves at load time in
         * every process that inherits LD_PRELOAD - including Open MPI's helper
         * daemon, which does not link PETSc and dies on it before MPI_Init.
         * Function symbols bind lazily, so this file may only reference
         * PETSc functions. */
        CHK(PetscObjectGetComm((PetscObject)ts, &comm));
        MPI_Comm_size(comm, &size);
        if (size != 1) die("one rank only: the dump is one process's local vector");

        if (state) load_state(state, u);
        CHK(TSGetTime(ts, &t));
        CHK(TSGetTimeStep(ts, &dt));
        if (tover) t = strtod(tover, NULL);
        CHK(VecDuplicate(u, &f));
        CHK(TSComputeRHSFunction(ts, t, u, f));
        CHK(VecGetLocalSize(u, &n));
        CHK(VecGetBlockSize(u, &bs));

        write_vec(dir, "state.f64", u);
        write_vec(dir, "rhs.f64", f);

        snprintf(path, sizeof path, "%s/meta.txt", dir);
        fh = fopen(path, "w");
        if (!fh) die("cannot write meta.txt");
        fprintf(fh, "size %ld\nblock %ld\ncall %d\ntime %.17e\ndt %.17e\n"
                    "state_loaded %d\npetsc %d.%d.%d\n",
                (long)n, (long)bs, ncall, (double)t, (double)dt, state ? 1 : 0,
                PETSC_VERSION_MAJOR, PETSC_VERSION_MINOR, PETSC_VERSION_SUBMINOR);
        if (fclose(fh)) die("close failed");

        CHK(VecDestroy(&f));
        fprintf(stderr, "oracle_shim: wrote %ld values at t = %.17e to %s, exiting\n",
                (long)n, (double)t, dir);
        PetscFinalize();
        exit(0);
    }
    ncall++;
    return real_TSSolve(ts, u);
}
