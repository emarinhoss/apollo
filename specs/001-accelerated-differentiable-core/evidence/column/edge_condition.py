"""What the computation in LA-8516-MS held fixed at the edge, read from its Fig. 5.

    python3 .../evidence/column/edge_condition.py [OUT.json]

The report does not say. Two readings are possible: the flux function at the edge is
that of the applied field, whatever the plasma answers; or the applied field is that
of distant coils, and the answer changes the edge too. The four pictures of field
lines tell them apart. The line through the middle is where the flux function is zero.
With the first reading it meets the edge at an angle that turns by omega t and does
nothing else. With the second it lags behind that while the field is kept out: outside
the column A = B r + c/r, so that at the edge A = 2 B R/(1 + z), z = R F'(R)/F(R) and F
the field's profile, which for a skin much thinner than the column has the phase of
sqrt(-i): 45 degrees less what the 1 takes off.

The end points were read by eye from the 300 dpi image of the page (digitize.py says
where it comes from), in pixels of the page, x to the right and y down, to 4 pixels
or so on a radius of 187: about 2 degrees.
"""
import json
import sys

import numpy as np

OMEGA, RADIUS, ETA, MU0 = 5e6, 0.025, 5.2e-5, 4e-7 * np.pi
LINES = {0.5: ((890, 645), (1125, 362)), 1.5: ((1255, 443), (1602, 565)),
         2.5: ((985, 1108), (1012, 749)), 3.5: ((1255, 968), (1605, 890))}


def main():
    angle = {t: np.degrees(np.arctan2(y0 - y1, x1 - x0)) for t, ((x0, y0), (x1, y1)) in LINES.items()}
    z = RADIUS * np.sqrt(-1j * OMEGA * MU0 / ETA)
    said = dict(lag_expected_of_distant_coils_deg=float(abs(np.degrees(np.angle(1 / (1 + z))))), rows=[])
    for sense, name in ((1, 'anticlockwise'), (-1, 'clockwise')):
        behind = {t: sense * np.degrees(OMEGA * (t - 3.5) * 1e-6) - (a - angle[3.5]) for t, a in angle.items()}
        said['rows'].append(dict(turning=name, behind_the_applied_field_deg={
            t: round(float((v + 90) % 180 - 90), 1) for t, v in behind.items()}))
    print(json.dumps(said, indent=1))
    if len(sys.argv) > 1:
        with open(sys.argv[1], 'w') as fh:
            json.dump(said, fh, indent=1)


if __name__ == '__main__':
    main()
