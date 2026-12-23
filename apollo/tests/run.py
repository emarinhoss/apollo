#!/usr/bin/env python3
"""Run the core's tests and prove that they ran.

    python3 apollo/tests/run.py --expect-tests N --expect-skips M

Exits non-zero unless everything passed AND exactly N tests ran AND exactly M
of them were skipped. A discovery that finds nothing prints "Ran 0 tests" / "OK"
and exits 0; so does a suite whose tests all skipped themselves. The two counts
are what tells those apart from a pass. N includes the skipped tests.

`--pattern` restricts discovery while working; the counts are then those of the
selected files.
"""

import argparse
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def problems(result, expect_tests, expect_skips):
    """Every reason this run does not count as a pass."""
    found = []
    if not result.wasSuccessful():
        found.append(f'{len(result.failures)} failure(s), {len(result.errors)} '
                     f'error(s), {len(result.unexpectedSuccesses)} unexpected success(es)')
    if result.testsRun != expect_tests:
        found.append(f'{result.testsRun} tests ran, expected {expect_tests}')
    if len(result.skipped) != expect_skips:
        found.append(f'{len(result.skipped)} tests skipped, expected {expect_skips}')
    return found


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--expect-tests', type=int, required=True)
    ap.add_argument('--expect-skips', type=int, required=True)
    ap.add_argument('--pattern', default='test*.py')
    ap.add_argument('-v', '--verbose', action='store_true')
    a = ap.parse_args(argv)

    # This file's own directory is sys.path[0]; the package must come from the
    # repository root instead.
    sys.path[0] = REPO
    suite = unittest.defaultTestLoader.discover(HERE, pattern=a.pattern, top_level_dir=REPO)
    result = unittest.TextTestRunner(verbosity=2 if a.verbose else 1).run(suite)
    for test, reason in result.skipped:
        print(f'skipped: {test}: {reason}')
    found = problems(result, a.expect_tests, a.expect_skips)
    for p in found:
        print(f'run.py: NOT A PASS: {p}', file=sys.stderr)
    if not found:
        print(f'run.py: {result.testsRun} ran, {len(result.skipped)} skipped, as expected')
    return 1 if found else 0


if __name__ == '__main__':
    sys.exit(main())
