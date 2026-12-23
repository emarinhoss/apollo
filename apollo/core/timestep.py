"""The explicit bound on dt, from the fastest wave of the whole system.

    dt <= 2/3 * cfl * (smallest inscribed radius) * (node spacing) / (fastest wave)

The formula and the meaning of `cfl` are the C++ solver's
(wxnodaldg2dmethod.cc:553), so a deck's cfl can be carried over. The speed is
not: the C++ takes that of the equation its deck lists last
(docs/known-issues.md, section 16); here it is the maximum over every equation
set and every point at which the scheme evaluates a flux.
"""


def default_cfl(order):
    """1/(2P+1), the value the two-fluid decks use."""
    return 1 / (2 * order + 1)


def bound(disc, u, t, system, cfl):
    """The largest allowed dt at state u and time t; NaN if a speed is NaN."""
    return 2 / 3 * cfl * disc.size / disc.fastest_wave(u, t, system)
