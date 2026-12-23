"""The runner refuses a run that did not execute what it was told to expect."""

import io
import unittest

from apollo.tests import run


def result_of(*bodies):
    class Case(unittest.TestCase):
        pass
    for i, body in enumerate(bodies):
        setattr(Case, f'test_{i}', body)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Case)
    return unittest.TextTestRunner(stream=io.StringIO()).run(suite)


def passes(self):
    pass


def fails(self):
    self.fail('on purpose')


def skips(self):
    self.skipTest('on purpose')


class Runner(unittest.TestCase):
    def test_exact_counts_pass(self):
        self.assertEqual(run.problems(result_of(passes, skips), 2, 1), [])

    def test_nothing_ran(self):
        self.assertTrue(run.problems(result_of(), 1, 0))

    def test_unexpected_skip(self):
        self.assertIn('1 tests skipped, expected 0',
                      run.problems(result_of(passes, skips), 2, 0))

    def test_failure(self):
        self.assertTrue(run.problems(result_of(passes, fails), 2, 0))


if __name__ == '__main__':
    unittest.main()
