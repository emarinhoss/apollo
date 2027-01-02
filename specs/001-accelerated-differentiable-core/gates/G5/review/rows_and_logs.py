"""Gate G5 review: a sweep's rows beside its members run alone, and beside another sweep's rows.

    python3 specs/001-accelerated-differentiable-core/gates/G5/review/rows_and_logs.py SWEEP OUT.json \
        [LOG ...] [--beside OTHER]

SWEEP is a folder with plan.json and batch_*.jsonl. Each LOG is what
gates/G5/results/T503/batch-2-alone-cpu/alone.py printed for one member: a line
`member N [values]`, then a line a frame with its steps, its count of the limiter,
its refusals and the observer's numbers to four digits. For every frame that the
member's row has, each of those numbers is written with the log's digits and held
to the log, and the three counts are held exactly. A row may have fewer frames
than its log: a sweep ends a member at its first frame outside the rule, and a
member run alone goes on.

--beside OTHER does the same between two sweeps, for the members both have rows
for: what each row says of its member, and for each number the largest difference
over the frames both have.

Nothing is run here. The exit status is 1 if a number or a count differs from a
log, or two rows say different things of one member.
"""
import json
import os
import re
import sys

MEMBER = re.compile(r'^member (\d+) (\[.*\])$')
FRAME = re.compile(r'^frame (\d+) steps (\d+) limited (\d+) refusals (\d+) (.*) at (\d+) s$')
COUNTS = ('steps', 'limited', 'refusals')
SAID = ('status', 'sound_to', 'unsound_from', 'broke', 'steps', 'limited', 'refusals')


def rows_of(folder):
    with open(os.path.join(folder, 'plan.json')) as fh:
        plan = json.load(fh)
    rows = {}
    for name in sorted(n for n in os.listdir(folder) if re.fullmatch(r'batch_\d+\.jsonl', n)):
        with open(os.path.join(folder, name)) as fh:
            for line in fh:
                row = json.loads(line)
                rows[row['member']] = row
    return plan, rows


def log_of(path):
    member, values, frames = None, None, {}
    with open(path) as fh:
        for line in fh:
            line = line.rstrip('\n')
            if MEMBER.match(line):
                member, values = int(MEMBER.match(line).group(1)), json.loads(MEMBER.match(line).group(2))
            elif FRAME.match(line):
                g = FRAME.match(line)
                words = g.group(5).split()
                frames[int(g.group(1))] = dict(zip(COUNTS, map(int, g.groups()[1:4])), **dict(zip(words[::2], words[1::2])))
    if member is None or not frames:
        sys.exit(f'{path}: no member line, or no frame')
    return member, values, frames


def against_a_log(plan, rows, path):
    member, values, log = log_of(path)
    if plan['members'][member] != values:
        sys.exit(f'{path}: member {member} is {values} there and {plan["members"][member]} in the plan')
    if member not in rows:
        return dict(log=os.path.basename(path), member=member, row=None)
    by_frame = rows[member]['frames']
    count, differ, held = len(by_frame['t']), [], 0
    for i in range(count):
        if i not in log:
            differ.append(dict(frame=i, what='the log has no such frame'))
            continue
        for name, value in log[i].items():
            mine = by_frame[name][i]
            same = mine == value if name in COUNTS else format(mine, '.4g') == value
            held += 1
            if not same:
                differ.append(dict(frame=i, what=name, row=mine, log=value))
    return dict(log=os.path.basename(path), member=member, values=values, status=rows[member]['status'],
                sound_to=rows[member]['sound_to'], unsound_from=rows[member]['unsound_from'],
                broke=rows[member]['broke'], steps=rows[member]['steps'], frames_of_the_row_after_the_start=count - 1,
                frames_of_the_log_after_the_start=max(log), numbers_held_to_the_log=held, differ=differ)


def against_a_sweep(rows, other):
    out = []
    for member in sorted(set(rows) & set(other)):
        a, b = rows[member], other[member]
        both = min(len(a['frames']['t']), len(b['frames']['t']))
        largest = {}
        for name in a['frames']:
            if name == 't' or name not in b['frames']:
                continue
            pairs = [(x, y) for x, y in zip(a['frames'][name][:both], b['frames'][name][:both])
                     if x is not None and y is not None]
            largest[name] = max((abs(x - y) for x, y in pairs), default=None)
        out.append(dict(member=member, frames_both_have=both,
                        says_the_same={k: a[k] == b[k] for k in SAID},
                        device=[a['provenance']['device'], b['provenance']['device']],
                        commit=[a['provenance']['commit'], b['provenance']['commit']],
                        largest_difference=largest))
    return out


def main():
    args = sys.argv[1:]
    beside = None
    if '--beside' in args:
        at = args.index('--beside')
        beside, args = args[at + 1], args[:at] + args[at + 2:]
    folder, out, logs = args[0], args[1], args[2:]
    plan, rows = rows_of(folder)
    said = dict(sweep=dict(members=sorted(rows), rule=plan['rule'], commit=plan['provenance']['commit'],
                           device=plan['provenance']['device']),
                against_the_logs=[against_a_log(plan, rows, path) for path in logs])
    wrong = sum(bool(r.get('differ')) or r.get('row', 0) is None for r in said['against_the_logs'])
    for r in said['against_the_logs']:
        if r.get('row', 0) is None:
            print(f'member {r["member"]}: no row')
            continue
        print(f'member {r["member"]}: {r["status"]}, sound to {r["sound_to"]}, not sound from {r["unsound_from"]}, '
              f'{r["steps"]} steps; {r["frames_of_the_row_after_the_start"]} frames in the row and '
              f'{r["frames_of_the_log_after_the_start"]} in the log; {r["numbers_held_to_the_log"]} numbers held, '
              f'{len(r["differ"])} differ')
    if beside:
        other_plan, other = rows_of(beside)
        same_plan = {k: plan[k] == other_plan[k] for k in ('configuration', 'members', 'batches', 'rule', 'mesh_sha256',
                                                           'names', 'observer')}
        said['beside'] = dict(the_plans_agree_in=same_plan, members=against_a_sweep(rows, other))
        wrong += sum(not all(m['says_the_same'].values()) for m in said['beside']['members'])
        for m in said['beside']['members']:
            worst = max((v for v in m['largest_difference'].values() if v is not None), default=None)
            print(f'member {m["member"]} beside the other sweep: says the same {all(m["says_the_same"].values())}, '
                  f'{m["frames_both_have"]} frames, largest difference of any number {worst:.2g}')
        print('the two plans agree in', same_plan)
    with open(out, 'w') as fh:
        json.dump(said, fh, indent=1)
    sys.exit(1 if wrong else 0)


if __name__ == '__main__':
    main()
