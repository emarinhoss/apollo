#!/usr/bin/env python3
"""Score one GPU result of bench.py against the bars of research.md section 6.

    python3 judge.py results/gpu-<card>.json [results/gpu-<card>-core-estimate.json
                                              [results/gpu-<card>-core-pieces.json]]
    python3 judge.py --pieces results/<device>-core-pieces.json [a core-estimate file]

The bars were fixed before any GPU result existed. This file only reads them
off a result, so that the verdict is a command and not a reading of a table:

  (a) correct on the device   JAX equals NumPy to 1e-12 at every mesh size; a
                              batched member equals itself alone to 1e-12;
                              reverse and forward gradients agree to 1e-9 and
                              with finite differences to 1e-6
  (b) fast, one run           inside the compiled loop at 17,216 triangles one
                              right-hand side takes at most 2.4 ms
  (c) fast, batched           at 17,216 triangles sixteen members together take
                              at most four times as long as one

(a) with (b) and (c): go. (a) with one of them: go, and the one that failed
becomes a measured-optimisation task. (a) with neither: the fallback in
plan.md. Without (a) nothing else counts.

It refuses, with exit status 2, a result it cannot score: one from a CPU, one
whose sections did not all finish, one without the rows a bar names. A missing
row is not a pass.

After the verdict it prints two things that have no bar. The cost of one
right-hand side per triangle at each mesh size: where that is the same from the
smallest mesh to the largest, one run already fills the card, and members run
together can only share it. And, given the second file, the seconds per step
of the real core on each deck (`python3 -m apollo estimate`), the middle one of
the runs. Given the third file as well, the time of one right-hand side of the
real core in each form that `core_pieces.py` timed, over the time of the form
the core has, and what a step would take at that proportion. That last figure
is an estimate, and says so. Where the file has them, the steps that were
timed in the driver's own loop with a form in the place of the core's are
printed after it, and those are measurements. The third file is refused if its own checks did
not pass, if it is not finished, or if it is from another device. `--pieces`
reads such a file alone, from a CPU as well, and scores nothing.

Exit status: 0 go, 1 no go, 2 not scored.
"""
import json
import math
import sys

TRIANGLES = 17216
RHS_MS = 2.4
BATCH = 16
BATCH_FACTOR = 4.0


class NotScored(Exception):
    pass


def need(condition, why):
    if not condition:
        raise NotScored(why)


def worst(values):
    """The largest of `values`, or NaN if any of them is not a finite number.

    max() alone keeps or drops a NaN by its position in the list, so a row
    that measured nothing could pass by standing second. NaN fails every bar.
    """
    values = [float(v) for v in values]
    return max(values) if all(math.isfinite(v) for v in values) else float('nan')


def judge(result):
    """[(bar, passed, what was measured)] for bars a, b and c, in that order."""
    prov = result.get('provenance', {})
    need(prov.get('backend') == 'gpu',
         'this is not a GPU result: backend is %r' % prov.get('backend'))
    missing = [s for s in ('rhs', 'loop', 'gradient', 'batch')
               if s not in result.get('sections_completed', [])]
    need(not missing, 'sections that did not finish: %s' % ', '.join(missing))
    for section in ('rhs', 'loop', 'batch'):
        for row in result[section]:
            if 'error' in row:
                raise NotScored('a %s row was not run: %s' % (section, str(row['error'])[:120]))

    # (a) correct on the device, at every mesh size the file holds
    need(any(r['triangles'] == TRIANGLES for r in result['rhs']),
         'no right-hand-side row at %d triangles' % TRIANGLES)
    rhs = worst(r['jax_vs_numpy'] for r in result['rhs'])
    member = worst(r['last_member_vs_alone'] for r in result['batch'])
    g = result['gradient']
    a = (rhs <= 1e-12 and member <= 1e-12
         and worst([g['reverse_vs_forward']]) <= 1e-9 and worst([g['reverse_vs_fd']]) <= 1e-6)
    a_text = ('JAX vs NumPy %.1e over %d mesh sizes (bar 1e-12); batched member vs alone %.1e (1e-12); '
              'reverse vs forward gradient %.1e (1e-9); reverse vs differences %.1e (1e-6)'
              % (rhs, len(result['rhs']), member, g['reverse_vs_forward'], g['reverse_vs_fd']))

    # (b) fast, one run: every integrator's row at the named size
    loop = [r for r in result['loop'] if r['triangles'] == TRIANGLES]
    need(loop, 'no compiled-loop row at %d triangles' % TRIANGLES)
    slowest = worst(r['ms_per_rhs'] for r in loop)
    b = slowest <= RHS_MS
    b_text = ('%.3f ms per right-hand side at %d triangles, the slower of %d integrators (bar %.1f ms)'
              % (slowest, TRIANGLES, len(loop), RHS_MS))

    # (c) fast, batched
    rows = {r['batch']: r for r in result['batch'] if r['triangles'] == TRIANGLES}
    need(1 in rows and BATCH in rows, 'no batch rows for 1 and %d members at %d triangles' % (BATCH, TRIANGLES))
    factor = worst([rows[BATCH]['wall_s']]) / worst([rows[1]['wall_s']])
    c = factor <= BATCH_FACTOR
    c_text = ('%d members take %.1f times as long as one, so throughput is multiplied by %.2f (bar: at most %.0f '
              'times as long, throughput by at least %.0f)'
              % (BATCH, factor, BATCH / factor, BATCH_FACTOR, BATCH / BATCH_FACTOR))
    return [('a', a, a_text), ('b', b, b_text), ('c', c, c_text)]


def verdict(bars):
    a, b, c = [passed for _, passed, _ in bars]
    if not a:
        return False, 'NO GO: without (a) nothing else counts'
    if b and c:
        return True, 'GO: (a) with (b) and (c)'
    if b or c:
        failed = 'c' if b else 'b'
        task = 'T503, batched throughput' if b else 'T306, a single run'
        return True, 'GO: (a) with (%s) only; (%s) becomes a measured-optimisation task (%s)' % (
            'b' if b else 'c', failed, task)
    return False, 'NO GO: (a) with neither (b) nor (c): the fallback in plan.md'


def per_triangle(result):
    """Lines: nanoseconds per triangle for one right-hand side inside the loop, by mesh size."""
    sizes = sorted({r['triangles'] for r in result['loop']})
    cells = ['%d: %.0f' % (k, 1e6 * worst(r['ms_per_rhs'] for r in result['loop'] if r['triangles'] == k) / k)
             for k in sizes]
    return ['no bar: ns per triangle for one right-hand side inside the loop, by triangles (the slower integrator)',
            '        ' + ' | '.join(cells)]


def step_seconds(estimate, deck):
    """(the sorted seconds per step of a deck's runs, the middle one), or None if a run failed."""
    runs = estimate[deck]
    if not runs or any('seconds_per_step' not in r for r in runs):
        return None
    per_step = sorted(float(r['seconds_per_step']) for r in runs)
    need(all(math.isfinite(v) for v in per_step), 'a %s run has no finite seconds per step' % deck)
    n = len(per_step)
    return per_step, per_step[n // 2] if n % 2 else 0.5 * (per_step[n // 2 - 1] + per_step[n // 2])


def core_estimate(estimate):
    """Lines: the middle seconds per step of each deck in a core-estimate file."""
    lines = ['no bar: the real core, seconds per step (commit %s)' % str(estimate.get('commit'))[:7]]
    for deck in sorted(k for k in estimate if k != 'commit'):
        runs, found = estimate[deck], step_seconds(estimate, deck)
        if found is None:
            bad = [r for r in runs if 'seconds_per_step' not in r]
            lines.append('        %s: NOT MEASURED, %d of %d runs failed' % (deck, len(bad), len(runs)))
            continue
        per_step, middle = found
        lines.append('        %s: %.4f (of %d runs, %.4f to %.4f), %d steps for the whole deck, on %s'
                     % (deck, middle, len(per_step), per_step[0], per_step[-1], runs[0]['steps'], runs[0]['device']))
    return lines


# rows whose piece ends in the timing loop's sum and not, as in the operator, in a product
UNLIKE_THE_OPERATOR = ('volume fluxes', 'numerical flux', 'the sources added up, no product')


def core_pieces(pieces, estimate, result=None):
    """Lines: one right-hand side of the real core in each form that was timed.
    With `result`, the pieces have to be from the device the result is from."""
    prov = pieces['provenance']
    need(pieces.get('finished') is True, 'the pieces file is not finished')
    if result is not None:
        card = str(result['provenance'].get('nvidia_smi'))
        need(str(prov.get('nvidia_smi')).split(',')[0] == card.split(',')[0],
             'the pieces are from %s, the result from %s' % (prov.get('nvidia_smi'), card))
    lines = ['no bar: one right-hand side of the real core, ms inside a compiled loop, on %s (commit %s, '
             'core_pieces.py %s)' % (prov.get('nvidia_smi') or '%s, %s cores' % (prov.get('cpu'), prov.get('cores')),
                                     str(prov.get('repo_commit'))[:7], str(prov.get('this_file_sha256'))[:8])]
    for deck in sorted(pieces['decks']):
        d = pieces['decks'][deck]
        checks = d['pieces_against_rhs']
        need(checks and worst(checks.values()) <= float(pieces['bound']),
             'a form of %s is not the operator: %s' % (deck, checks))
        whole = [r for r in d['rows'] if r['kind'] == 'whole']
        base = [r['ms'] for r in whole if r['what'] == 'Cubature.rhs' and r['form'] == 'core']
        need(len(base) == 1 and math.isfinite(base[0]) and base[0] > 0,
             '%s has no time for Cubature.rhs as the core has it' % deck)
        need(all(math.isfinite(float(r['ms'])) for r in d['rows']), 'a row of %s has no finite time' % deck)
        step = step_seconds(estimate, deck) if deck in estimate else None
        lines.append('        %s: %d triangles, %d components; every form is the operator to %.1e of the size of its terms'
                     % (deck, d['triangles'], d['components'], worst(checks.values())))
        for r in whole:
            text = '          %-20s %-54s %8.3f' % (r['what'], r['form'], r['ms'])
            if not (r['what'] == 'Cubature.rhs' and r['form'] == 'core'):
                text += '   %.2f of the core\'s' % (r['ms'] / base[0])
                if step is not None:
                    text += '; at that proportion a step of %.4f s (estimated)' % (step[1] * r['ms'] / base[0])
            lines.append(text)
        steps = [r for r in d['rows'] if r['kind'] == 'step']
        if steps:
            own = [r['ms'] for r in steps if r['form'] == 'core']
            need(len(own) == 1 and own[0] > 0, '%s has no step timed with the core\'s own form' % deck)
            lines.append('          a step in the driver\'s own loop, seconds, measured')
            for r in steps:
                text = '            %-64s %8.4f' % (r['form'], r['ms'] / 1e3)
                if r['form'] != 'core':
                    text += '   %.2f of the core\'s' % (r['ms'] / own[0])
                elif step is not None:
                    text += '   (the estimate file: %.4f)' % step[1]
                lines.append(text)
        for kind, title in (('piece', 'pieces'), ('source', 'the sources')):
            rows = [r for r in d['rows'] if r['kind'] == kind]
            if rows:
                lines.append('          %s, alone; ~ marks a row that does not end as in the operator and '
                             'can read low or high' % title)
            for r in rows:
                lines.append('            %-48s %-18s %s%7.3f' % (r['what'], r['form'],
                             '~' if r['what'] in UNLIKE_THE_OPERATOR else ' ', r['ms']))
    return lines


def main(argv):
    if len(argv) in (3, 4) and argv[1] == '--pieces':
        try:
            with open(argv[2]) as fh:
                pieces = json.load(fh)
            estimate = {}
            if len(argv) == 4:
                with open(argv[3]) as fh:
                    estimate = json.load(fh)
            lines = core_pieces(pieces, estimate)
        except (OSError, ValueError, KeyError, TypeError, NotScored) as err:
            print('NOT READ: %s: %s' % (type(err).__name__, err))
            return 2
        print('\n'.join(lines))
        return 0
    if len(argv) not in (2, 3, 4):
        print(__doc__.split('\n\n')[1])
        return 2
    try:
        with open(argv[1]) as fh:
            result = json.load(fh)
        bars = judge(result)
        extra = per_triangle(result)
        if len(argv) >= 3:
            with open(argv[2]) as fh:
                estimate = json.load(fh)
            extra += core_estimate(estimate)
        if len(argv) == 4:
            with open(argv[3]) as fh:
                extra += core_pieces(json.load(fh), estimate, result)
    except (OSError, ValueError, KeyError, TypeError, NotScored) as err:
        print('NOT SCORED: %s: %s' % (type(err).__name__, err))
        return 2
    prov = result['provenance']
    print('%s | jax %s | commit %s | %s' % (prov.get('nvidia_smi') or prov.get('device_kind'), prov.get('jax'),
                                         str(prov.get('repo_commit'))[:7], prov.get('date_utc')))
    for name, passed, text in bars:
        print('(%s) %s  %s' % (name, 'pass' if passed else 'FAIL', text))
    go, line = verdict(bars)
    print(line)
    for text in extra:
        print(text)
    return 0 if go else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
