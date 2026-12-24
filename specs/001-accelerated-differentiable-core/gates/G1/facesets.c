/* Gate G1 review. Does PETSc's Gmsh reader label the boundary faces when it is
 * called the way src/solvers/apsolver.cc:344 calls it (interpolate = PETSC_FALSE,
 * then DMPlexInterpolate), and when it is asked to interpolate itself? */
#include <petscdmplex.h>

static PetscErrorCode report(MPI_Comm comm, const char *file, PetscBool interpolate)
{
  PetscViewer viewer;
  DM          dm, idm;
  DMLabel     label;
  PetscBool   has;
  PetscInt    fStart, fEnd, f, value, tagged = 0, nvalues = 0, boundary = 0, support, seen[8] = {0};

  PetscFunctionBeginUser;
  PetscCall(PetscViewerCreate(comm, &viewer));
  PetscCall(PetscViewerSetType(viewer, PETSCVIEWERASCII));
  PetscCall(PetscViewerFileSetMode(viewer, FILE_MODE_READ));
  PetscCall(PetscViewerFileSetName(viewer, file));
  PetscCall(DMPlexCreateGmsh(comm, viewer, interpolate, &dm));
  PetscCall(PetscViewerDestroy(&viewer));
  PetscCall(DMPlexInterpolate(dm, &idm));       /* as apsolver.cc does next */
  PetscCall(DMDestroy(&dm));
  dm = idm;
  PetscCall(DMHasLabel(dm, "Face Sets", &has));
  PetscCall(PetscPrintf(comm, "interpolate=%s: after reading and DMPlexInterpolate the label "
                        "\"Face Sets\" %s\n", interpolate ? "TRUE " : "FALSE",
                        has ? "exists" : "is absent"));
  {                                             /* and then, at apsolver.cc:377 */
    DM gdm;
    PetscCall(DMPlexConstructGhostCells(dm, NULL, NULL, &gdm));
    PetscCall(DMDestroy(&dm));
    dm = gdm;
  }
  PetscCall(DMHasLabel(dm, "Face Sets", &has));
  if (has) {
    PetscCall(DMGetLabel(dm, "Face Sets", &label));
    PetscCall(DMLabelGetNumValues(label, &nvalues));
  }
  PetscCall(DMPlexGetHeightStratum(dm, 1, &fStart, &fEnd));
  for (f = fStart; f < fEnd; f++) {
    PetscCall(DMPlexGetSupportSize(dm, f, &support));
    if (support == 1) boundary++;
    if (has) {
      PetscCall(DMGetLabelValue(dm, "Face Sets", f, &value));
      if (value != -1) { tagged++; if (value >= 0 && value < 8) seen[value]++; }
    }
  }
  PetscCall(PetscPrintf(comm, "              after DMPlexConstructGhostCells it %s, with %d distinct values; "
                        "%d faces, %d with one cell, %d tagged\n",
                        has ? "exists" : "is absent",
                        (int)nvalues, (int)(fEnd - fStart), (int)boundary, (int)tagged));
  PetscCall(PetscPrintf(comm, "              faces carrying the value 1, 2, 3, 4: %d, %d, %d, %d\n",
                        (int)seen[1], (int)seen[2], (int)seen[3], (int)seen[4]));
  PetscCall(DMDestroy(&dm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, NULL));
  if (argc < 2) SETERRQ(PETSC_COMM_WORLD, PETSC_ERR_USER, "usage: facesets <file.msh>");
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "PETSc %d.%d.%d, %s\n", PETSC_VERSION_MAJOR,
                        PETSC_VERSION_MINOR, PETSC_VERSION_SUBMINOR, argv[1]));
  PetscCall(report(PETSC_COMM_WORLD, argv[1], PETSC_FALSE));
  PetscCall(report(PETSC_COMM_WORLD, argv[1], PETSC_TRUE));
  PetscCall(PetscFinalize());
  return 0;
}
