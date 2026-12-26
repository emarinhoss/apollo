"""Gate G3 review: the first frames of the plasma-edge run, made again, against the record.

    python3 .../evidence/edge/edge.py deck WORK
    python3 .../evidence/edge/edge.py core WORK limited --device cpu     # stopped once frame 7 is there
    python3 .../evidence/edge/edge.py table WORK limited --out MINE.json
    python3 .../gates/G3/review/edge_again.py MINE.json OUT.json

`gates/G3/results/T304/limited.json` is the table of the milestone's run with
the limiter, and it names neither the commit nor the machine it was made with.
This holds the frames of a run made here to the frames of that table that have
the same number: the steps, the refused frames, how often the limiter acted,
and each least and greatest value. It exits 1 unless every count is the same.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RECORD = os.path.join(HERE, '..', 'results', 'T304', 'limited.json')


def numbers(row, prefix=''):
    for k, v in row.items():
        if isinstance(v, dict):
            yield from numbers(v, prefix + k + '.')
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            yield prefix + k, v


def main():
    mine_path, out = sys.argv[1:]
    with open(mine_path) as fh:
        mine = json.load(fh)
    with open(RECORD) as fh:
        record = json.load(fh)
    theirs = {r['frame']: r for r in record['frames']}
    rows, same_counts = [], True
    for r in mine['frames']:
        t = theirs[r['frame']]
        a, b = dict(numbers(r)), dict(numbers(t))
        if set(a) != set(b):
            sys.exit(f"frame {r['frame']}: the two tables do not have the same entries")
        counts = {k: (a[k], b[k]) for k in ('steps', 'refusals', 'limited')}
        worst = max(((abs(a[k] - b[k]) / abs(b[k]) if b[k] else abs(a[k] - b[k])), k)
                    for k in a if k not in counts)
        row = {'frame': r['frame'], 't': r['t'],
               **{k: v[0] for k, v in counts.items()},
               **{k + '_in_the_record': v[1] for k, v in counts.items()},
               'counts_same': all(v[0] == v[1] for v in counts.values()),
               'largest_relative_difference_of_a_value': worst[0], 'in': worst[1],
               'least_electron_pressure': r['electrons']['min_pressure'],
               'greatest_electron_speed_over_c0': r['electrons']['max_speed_over_c0']}
        same_counts = same_counts and row['counts_same']
        rows.append(row)
        print(json.dumps(row), flush=True)
    said = {'frames_here': len(rows), 'frames_in_the_record': len(theirs), 'every_count_the_same': same_counts,
            'largest_relative_difference_of_a_value': max(r['largest_relative_difference_of_a_value'] for r in rows),
            'rows': rows}
    with open(out, 'w') as fh:
        json.dump(said, fh, indent=1)
    print('every count the same:', same_counts, '; largest relative difference of a value:',
          said['largest_relative_difference_of_a_value'])
    return int(not same_counts)


if __name__ == '__main__':
    sys.exit(main())
