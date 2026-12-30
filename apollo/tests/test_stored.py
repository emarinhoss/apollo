"""The defects that the milestones' programs plant can still be planted (gates/G*/mutate.py)."""

import glob
import os
import unittest

from apollo.verify.oracle import REPO

GATES = os.path.join(REPO, 'specs', '001-accelerated-differentiable-core', 'gates')
# those of the first two gates were the reviews', and are records of the commits they name
PROGRAMS = sorted(p for p in glob.glob(os.path.join(GATES, 'G*', 'mutate.py'))
                  if os.path.basename(os.path.dirname(p)) not in ('G1', 'G2'))


def defects(path):
    """The list in a program as the file is now: an import may take an older one from its cache."""
    names = {'__file__': path, '__name__': 'stored'}
    with open(path) as fh:
        exec(compile(fh.read(), path, 'exec'), names)
    return names['DEFECTS']


class Stored(unittest.TestCase):
    def test_the_text_of_every_defect_occurs_once(self):
        self.assertGreaterEqual(len(PROGRAMS), 2)
        for path in PROGRAMS:
            listed = defects(path)
            self.assertEqual(len({d[0] for d in listed}), len(listed), 'two of one name')
            self.assertGreater(len(listed), 1)
            for name, file, old, *_ in listed:
                with self.subTest(name, program=os.path.relpath(path, GATES)), open(os.path.join(REPO, file)) as fh:
                    self.assertEqual(fh.read().count(old), 1, f'the text to replace, in {file}')


if __name__ == '__main__':
    unittest.main()
