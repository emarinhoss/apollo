"""The first digitization of LA-8516-MS, Figs. 4 and 5: the well's depth against time.

    curl -L -o FOLDER/la8516.pdf https://www.osti.gov/servlets/purl/5041035
    pdfimages -f 15 -l 17 -png FOLDER/la8516.pdf FOLDER/im       # 300 dpi, black and white
    python3 .../evidence/column/digitize.py FOLDER OUT           # writes fig4.csv, fig5.csv, first.json

Pages 13 and 15 of the report are pages 15 and 17 of the file. Neither they nor the
report go into this repository. An axis is a straight line through all its ticks,
each tick being the middle of the ink that sticks out of the axis on its inner side;
a small rotation of the scan is taken out by letting the zero of B depend on x, from
the time axis itself. The curve is followed from its left end, from each column to
the ink nearest to where the last ones were heading, and its middle is taken; where
an annotation's arrow or the dashed line meets it the columns are left out.
"""
import csv
import json
import os
import sys

import numpy as np
from PIL import Image

# figure: image, the corner of the graph, rows and columns (of the graph) that hold the ticks'
# search, the ticks' values, the columns and the rows left out, the times asked for
FIGURES = {
    'fig4': dict(image='im-000.png', corner=(800, 1740), size=(880, 520), axis_row=380, axis_column=115,
                 x_ticks={2: 178, 4: 244, 6: 310, 8: 377, 10: 443, 12: 509, 14: 575},
                 y_ticks={50: 330, 100: 282, 150: 231, 200: 181, 250: 131, 300: 83},
                 out=[(405, 422), (602, 618)], last=645, times=np.arange(0.5, 15.01, 0.5)),
    'fig5': dict(image='im-002.png', corner=(800, 1240), size=(900, 460), axis_row=386, axis_column=121,
                 x_ticks={1: 232, 2: 347, 3: 461, 4: 573},
                 y_ticks={50: 338, 100: 288, 150: 238, 200: 189, 250: 139, 300: 90},
                 out=[(355, 374), (580, 604)], last=606, times=np.arange(0.1, 4.21, 0.1))}


def middle(ink):
    at = np.flatnonzero(ink)
    return at.mean() if len(at) else np.nan


def ticks(a, f):
    """(columns of the time ticks, rows of the field ticks), measured near where they are."""
    row, column = f['axis_row'], f['axis_column']
    xs = {t: c - 6 + middle(a[row - 9:row - 4, c - 6:c + 7].sum(axis=0) >= 3) for t, c in f['x_ticks'].items()}
    ys = {b: r - 6 + middle(a[r - 6:r + 7, column + 4:column + 8].sum(axis=1) >= 2) for b, r in f['y_ticks'].items()}
    return xs, ys


def follow(a, f, start):
    """[column, middle of the curve's ink] for every column that is not left out."""
    points, row, slope, reach = [], start, 0.0, 6
    for c in range(f['axis_column'] + 8, f['last']):
        if any(lo <= c <= hi for lo, hi in f['out']):
            slope, reach = 0.0, 14              # beyond the arrow it is looked for in a wider band
            continue
        at = np.flatnonzero(a[:, c])
        runs = np.split(at, np.flatnonzero(np.diff(at) > 1) + 1) if len(at) else []
        # the run that comes nearest to where the curve was heading
        guess = row + slope
        run = min(runs, key=lambda r: max(r[0] - guess, guess - r[-1], 0), default=None)
        if run is None or max(run[0] - guess, guess - run[-1]) > reach:
            row = guess
            continue
        reach = 6
        new = run.mean()
        points.append((c, new))
        slope, row = 0.7 * slope + 0.3 * (new - row), new
    return np.array(points)


def main():
    folder, out = sys.argv[1:]
    os.makedirs(out, exist_ok=True)
    said = {}
    for name, f in FIGURES.items():
        x0, y0 = f['corner']
        image = Image.open(os.path.join(folder, f['image'])).convert('L').crop((x0, y0, x0 + f['size'][0], y0 + f['size'][1]))
        a = np.asarray(image) < 128
        xs, ys = ticks(a, f)
        per_us, zero_t = np.polyfit(list(xs), list(xs.values()), 1)
        per_gauss, zero_b = np.polyfit(list(ys), list(ys.values()), 1)
        # the time axis: the ink around its row, clear of the ticks
        row = f['axis_row']
        columns = [c for c in range(f['axis_column'] + 60, f['last']) if min(abs(c - v) for v in xs.values()) > 6
                   and not any(lo - 4 <= c <= hi + 4 for lo, hi in f['out'])]
        axis = np.array([(c, row - 3 + middle(a[row - 3:row + 6, c])) for c in columns])
        tilt, at_0 = np.polyfit(*axis[np.isfinite(axis[:, 1])].T, 1)
        points = follow(a, f, at_0 + tilt * f['axis_column'])
        t = (points[:, 0] - zero_t) / per_us
        b = (points[:, 1] - (at_0 + tilt * points[:, 0])) / per_gauss
        order = np.argsort(t)
        values = np.interp(f['times'], t[order], b[order])
        with open(os.path.join(out, name + '.csv'), 'w', newline='') as fh:
            w = csv.writer(fh, lineterminator='\n')
            w.writerow(['t_us', 'dBz_G'])
            w.writerows([f'{u:.1f}', f'{v:.2f}'] for u, v in zip(f['times'], values))
        said[name] = dict(
            pixels_per_us=per_us, zero_of_t=zero_t, pixels_per_gauss=per_gauss, zero_of_B_from_the_ticks=zero_b,
            zero_of_B_from_the_time_axis_at_the_first_tick=at_0 + tilt * min(xs.values()), tilt=tilt,
            x_ticks=xs, y_ticks=ys,
            worst_tick_us=float(np.abs((np.polyval([per_us, zero_t], list(xs)) - list(xs.values())) / per_us).max()),
            worst_tick_G=float(np.abs((np.polyval([per_gauss, zero_b], list(ys)) - list(ys.values())) / per_gauss).max()),
            left_out_us=[[(v - zero_t) / per_us for v in o] for o in f['out']], ends_at_us=float(t.max()),
            pixel=dict(us=1 / per_us, G=abs(1 / per_gauss)))
        print(name, json.dumps(said[name]))
        print('  ', ' '.join(f'{u:.1f}:{v:.0f}' for u, v in zip(f['times'], values)))
    with open(os.path.join(out, 'first.json'), 'w') as fh:
        json.dump(said, fh, indent=1)


if __name__ == '__main__':
    main()
