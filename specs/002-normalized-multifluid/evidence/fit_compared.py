"""The fit of T404 as stored, made in SI, against the same fit with `references` (N07).

    python3 specs/002-normalized-multifluid/evidence/fit_compared.py > results/fit-with-references.txt

Reads specification 001's gates/G4/results/T404/fit-1us/ and results/fit-with-references.json,
which `python3 -m apollo.verify.column_fit fit OUT --cfl 2 --device gpu --references` wrote.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, *['..'] * 3))
sys.path.insert(0, ROOT)
from apollo.config import schema                    # noqa: E402
from apollo.verify import column, column_fit        # noqa: E402

STORED = os.path.join(ROOT, 'specs', '001-accelerated-differentiable-core', 'gates', 'G4', 'results', 'T404', 'fit-1us')


def hash_of(references):
    _, end, frames = column_fit.CASES[30.0]
    c = column.configuration(30.0, end=end, frames=frames, order=2, cfl=2.0, rise_time=column_fit.RISE)
    if references:
        c = c.model_copy(update=dict(references=schema.References(
            n0=column.DENSITY, B0=30.0 * column.GAUSS, L=column.RADIUS)))
    return c.hash()


a = column_fit.Folder(STORED).read('fit')
with open(os.path.join(HERE, 'results', 'fit-with-references.json')) as fh:
    b = json.load(fh)
whole = column_fit.score(column_fit.Folder(STORED))         # with the parts of the digitization and of the mesh
print('The fitted resistivity of the column at 30 G, in SI and with `references`: specs/002-normalized-multifluid, N07')
for name, f, references in (('stored', a, False), ('with references', b, True)):
    p = f['provenance']
    if p['configuration_hash'] != hash_of(references) or not f['converged']:
        raise SystemExit(f'{name}: not the configuration this is for, or not converged')
    print(f'{name:16s} {p["device"]}, commit {p["commit"][:7]}, jax {p["versions"]["jax"]}, {p["date"]}, configuration {p["configuration_hash"][:12]}')
print(f'\n{"":38s} {"stored":>24s} {"with references":>24s}')
for key in ('resistivity', 'sigma', 'chi2', 'freedom', 'evaluations', 'steps', 'refusals', 'limited', 'slope_off_the_difference'):
    print(f'{key:38s} {a[key]!r:>24} {b[key]!r:>24}')
frames = [sum(sum(r['limited']) for r in f['runs']) for f in (a, b)]
print(f'{"limited, in every run behind it":38s} {frames[0]!r:>24} {frames[1]!r:>24}')
print(f'\nthe values tried, ohm m: {a["path"]}\n        with references: {b["path"]}')
apart = b['resistivity'] - a['resistivity']
print(f'\nthe wells are at most {np.abs(np.subtract(a["well_G"], b["well_G"])).max():.1e} G apart, the slopes '
      f'{np.abs(np.subtract(a["slope_G_per_ohm_m"], b["slope_G_per_ohm_m"])).max() / np.abs(a["slope_G_per_ohm_m"]).max():.1e} of the largest')
print(f'\nstored:          {a["resistivity"] * 1e5:.4f}e-5 +- {whole["sigma"] * 1e5:.3f}e-5 ohm m, all parts of the uncertainty')
print(f'with references: {b["resistivity"] * 1e5:.4f}e-5 ohm m; its part from the residuals alone is {b["sigma"] * 1e5:.4f}e-5, as the stored '
      f'one\'s is {a["sigma"] * 1e5:.4f}e-5.\n                 The parts of the mesh and of the digitization were not made again.')
print(f'difference:      {apart:.1e} ohm m, {abs(apart) / a["resistivity"]:.1e} of the value, {abs(apart) / whole["sigma"]:.1e} of the stored sigma'
      f'\n                 (above 0.1 of it would be a finding for both specifications)')
