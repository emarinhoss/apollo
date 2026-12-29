"""The two fields that drive STX's column, read twice from the thesis: traces.json.

    pdftoppm -r 300 -f 102 -l 105 -png thesis.pdf PAGES/q
    python3 .../evidence/stx/traces.py PAGES .../evidence/stx/traces.json

Shot 4957. `vacuum`: the black trace of Fig. 5.6, p. 88 (page 105 of the file), the rotating
field the coils make with no plasma. `edge`: the axial field at the edge, the black trace of
Fig. 5.2, p. 85 (page 102). The first reading follows the ink, column by column; the second
was made by eye from an enlargement, before the first was looked at. No image is kept here.
"""
import json
import os
import sys

import numpy as np

# pixels of the 300 dpi page: x of 0 us and of a second time, y of 0 G and of a second field
FIGURES = dict(
    vacuum=dict(page=105, x=(570.5, 921.5, 200.0), y=(2649.0, 1978.5, 80.0), seed=(200.0, 26.0), reach=(0.8, 2.0), slope=1.2),
    edge=dict(page=102, x=(591.0, 2054.0, 800.0), y=(2097.0, 1381.0, 120.0), seed=(200.0, 88.0), reach=(3.0, 3.0), slope=1.2))
BY_EYE = dict(
    vacuum=[(89.5, 0), (96.6, 2.0), (102.3, 5.9), (110.8, 12.1), (117.4, 16.9), (120.8, 18.4), (125, 20.6), (135, 22.8), (148, 23.7),
            (165, 25.0), (179, 25.7), (204, 26.1), (245, 25.6), (300, 25.0)],
    edge=[(78, 89.5), (88, 89.7), (96.8, 84.1), (104.4, 80.4), (112.6, 81.6), (126, 79.1), (133, 82.8), (140.5, 89.2), (146, 90.0),
          (158, 87.5), (174, 88.8), (192, 86.5), (204, 89.2), (225, 89.8), (247, 88.7), (254, 89.7), (278, 91.3), (290, 90.7), (300, 91.7)])
TIMES = np.arange(90.0, 301.0, 2.0)


def follow(image, x, y, seed, reach, slope, **_):
    """The middle of the ink nearest to where the trace was, from the seed both ways to 88 and
    to 302 us. A column with no ink within `reach` G of there (to
    the right, to the left: a label stands close above) is a gap, filled by a straight
    line; so is what is nearer than half a gauss to the axis, whose own line it runs into."""
    us, gauss = (x[1] - x[0]) / x[2], (y[1] - y[0]) / y[2]          # pixels per unit
    start, found = int(x[0] + us * seed[0]), []
    for way, stop, near_by in ((1, int(x[0] + us * 302), reach[0]), (-1, int(x[0] + us * 88), reach[1])):
        last, trend = seed[1], 0.0
        for column in range(start, stop, way):
            ink = (np.flatnonzero(image[:, column] < 128) - y[0]) / gauss
            near = ink[(np.abs(ink - last - trend) < near_by) & (ink > 0.5)]
            if len(near):
                here = float(np.median(near))
                trend, last = float(np.clip(0.7 * trend + 0.3 * (here - last), -slope, slope)), here
                found.append(((column - x[0]) / us, here))
            else:
                last = max(last + trend, 0.0)
    return np.array(sorted(found))


def main(pages, out):
    from PIL import Image
    said = dict(times_us=TIMES.tolist(), shot=4957)
    for name, f in FIGURES.items():
        page = np.asarray(Image.open(os.path.join(pages, f"q-{f['page']}.png")).convert('L'))
        seen, eye = follow(page, **f), np.array(BY_EYE[name], dtype=float)
        first, second = np.interp(TIMES, *seen.T), np.interp(TIMES, *eye.T)
        said[name] = dict(ink_G=np.round(first, 2).tolist(), eye_G=np.round(second, 2).tolist(),
                          rms_apart_G=float(np.sqrt(np.mean((first - second) ** 2))), most_apart_G=float(np.abs(first - second).max()))
        print(name, said[name]['rms_apart_G'], said[name]['most_apart_G'], [(int(t), float(round(v, 1))) for t, v in zip(TIMES[::8], first[::8])])
    with open(out, 'w') as fh:
        json.dump(said, fh, indent=1)


if __name__ == '__main__':
    main(*sys.argv[1:])
