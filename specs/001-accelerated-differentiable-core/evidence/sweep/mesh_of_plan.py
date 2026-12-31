"""Write the mesh a sweep's plan was made with, which the plan names but does not hold.

    python3 mesh_of_plan.py FOLDER H     (from the repository's root, or with it on PYTHONPATH)

dataset.run refuses the folder if the file written here is not the one of the plan.
"""
import shutil
import sys
import tempfile

from apollo.config import schema
from apollo.io import provenance
from apollo.sweep import dataset
from apollo.verify import column

folder, h = sys.argv[1], float(sys.argv[2])
plan = dataset.read_plan(folder)
c = schema.Configuration.model_validate(plan['configuration'])
with tempfile.TemporaryDirectory() as work:
    column.write(work, c, h)
    shutil.copy(f'{work}/{c.mesh}', f'{folder}/{c.mesh}')
same = provenance.sha256(f'{folder}/{c.mesh}') == plan['mesh_sha256']
print('mesh', 'is the plan\'s' if same else 'IS NOT the plan\'s')
sys.exit(0 if same else 1)
