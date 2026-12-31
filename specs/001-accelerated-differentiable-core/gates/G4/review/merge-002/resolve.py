"""Gate G4 review, 2026-12-31: a TRIAL resolution of the conflicts of merging
claude/normalized-multifluid (03fcb2e) into claude/confident-ptolemy-3rpz92 (b24d3b1),
for the review's measurements. Not a merge of record: whoever merges resolves the
conflicts for themselves, and this is no part of what they are reviewed against.

    git merge --no-ff --no-edit <the other branch>      # stops with three conflicts
    python3 -I resolve.py . [COUNT]                     # in the root of that tree

Three files conflict. In `core/driver.py` both branches rewrote `run`: Milestone 5
took its decisions apart into functions that `sweep/batch.py` calls too, and
specification 002 gave it `outside`, the units its frames are in. Here Milestone
5's functions stay and `run` gets `outside` as specification 002 has it. In
`config/parameters.py` both imports stay. In CI's workflow Milestone 5's side
stays, with COUNT tests if it is given.
"""
import re
import sys

tree = sys.argv[1]
count = sys.argv[2] if len(sys.argv) > 2 else None
BLOCK = re.compile(r'<<<<<<< HEAD\n(.*?)=======\n(.*?)>>>>>>> [^\n]*\n', re.S)


def resolve(path, choose):
    text = open(f'{tree}/{path}').read()
    found = BLOCK.findall(text)
    seen = iter(range(len(found)))
    out = BLOCK.sub(lambda m: choose(next(seen), m.group(1), m.group(2)), text)
    assert '<<<<<<<' not in out and '>>>>>>>' not in out, path
    open(f'{tree}/{path}', 'w').write(out)
    return len(found)


def driver(k, ours, theirs):
    if k == 0:      # Milestone 5's functions stay; run() takes `outside`
        assert ours.rstrip().endswith('def run(disc, system, u0, loop, first=0):'), ours[-200:]
        return ours.replace('def run(disc, system, u0, loop, first=0):', theirs.rstrip('\n'))
    if k == 1:
        return '''    def frame(index, u, **k):
        t = times[index]
        if outside:
            t = float(outside.times[index])
            k.update({n: k[n] * outside.time for n in ('dt', 'last_dt', 'bound')})
        return Frame(u=u, t=t, index=index, integrator=loop.integrator, cfl=cfl, safety=loop.safety,
                     fixed_dt=loop.fixed_dt, positivity=loop.positivity, **k)

    def refused(why):
        return RunFailure(why if not outside else f'{why} (all this in the units of the references, in which one '
                                                  f'of time is {outside.time:g} s)')

    held, times = jnp.asarray(u0), [float(t) for t in loop.times]
    unit = jnp.asarray(outside.state) if outside else None
    u = held / unit if outside else held
    allowed = allowed_step(disc, system, loop, cfl, u, times[first])
    if not (finite(u) and allowed > 0):
        raise refused(start_failure(disc, system, times[first], allowed, u))
    yield frame(first, held, steps=0, dt=0.0, last_dt=0.0, refusals=0,
'''
    if k == 2:
        assert 'after = limit(new, t1)' in theirs
        return theirs.replace('after = limit(new, t1)', 'after = allowed_step(disc, system, loop, cfl, new, t1)')
    if k == 3:
        assert 'raise RunFailure(failure(' in ours
        return ours.replace('raise RunFailure(failure(', 'raise refused(failure(').replace(
            '                                         refusals, sound, after))',
            '                                       refusals, sound, after))')
    raise AssertionError(k)


def both(k, ours, theirs):
    return ours + theirs


def counts(k, ours, theirs):
    return ours if count is None else re.sub(r'--expect-tests \d+', f'--expect-tests {count}', ours)


print('core/driver.py:', resolve('apollo/core/driver.py', driver), 'conflicts')
print('config/parameters.py:', resolve('apollo/config/parameters.py', both), 'conflict')
print('.github/workflows/ci.yml:', resolve('.github/workflows/ci.yml', counts), 'conflicts')
