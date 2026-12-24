"""PROTOTYPE. The operations of apollo.tools.runs as an MCP server on stdio.

    python3 -m apollo.tools.server --root FOLDER [--limit SECONDS]

Every path a client gives has to lie under `--root`. Even so, start it only for
clients you trust with this machine: converting a .pin deck runs its preamble as
Python, so whoever can write a deck there can run code.

`run` and `resume` need a budget, and none above `--limit` is accepted. A refusal is a
normal answer with its code under "refused"; `codes` lists them all.
"""

import argparse
import math
import os

from mcp.server import MCPServer

from apollo.tools import runs

def _under(root, path):
    try:
        full = os.path.realpath(os.path.join(root, path))
    except ValueError as e:             # a null byte
        raise runs.Refusal('outside_root', f'{path!r} is not a path: {e}') from None
    if os.path.commonpath([root, full]) != root:
        raise runs.Refusal('outside_root', f'{path} is not in {root}')
    return full


def build(root, limit):
    """The server. `limit`, in seconds, is for the estimate of any one run."""
    root = os.path.realpath(root)
    server = MCPServer('apollo', instructions=(
        'PROTOTYPE. A discontinuous Galerkin solver for hyperbolic equations in two dimensions. '
        'Validate a deck, estimate its cost, run it within a budget, then diagnose or compare. '
        f'Paths are relative to {root}. No run may be estimated above {limit:g} s.'))

    def answer(operation, *paths):
        try:
            return operation(*(_under(root, p) for p in paths))
        except runs.Refusal as e:
            return e.as_dict()

    def meshes_in(meshes, source):
        """The mesh's folder, the mesh itself being under the root too."""
        folder = os.path.dirname(source) if meshes is None else _under(root, meshes)
        _under(root, os.path.join(folder, runs.mesh_of(source)))
        return folder

    def run_in(folder):
        """A run folder, no file of which is a link out of the root."""
        for name in os.listdir(folder) if os.path.isdir(folder) else ():
            _under(root, os.path.join(folder, name))
        return folder

    def within_limit(budget_seconds):
        if budget_seconds > limit:
            raise runs.Refusal('over_limit', f'a budget of {budget_seconds:g} s is above this '
                               f"server's limit of {limit:g} s", limit_seconds=limit)
        return budget_seconds

    @server.tool()
    def codes() -> dict:
        """What each refusal code means."""
        return runs.CODES

    @server.tool()
    def validate(source: str, meshes: str | None = None) -> dict:
        """Check a deck (.pin, .inp) or configuration (.json), its mesh and initial state.
        Returns the configuration, its hash and size, and what the C++ solver does
        differently. `meshes` is the mesh's folder if not the source's own."""
        return answer(lambda s: runs.validate(s, meshes_in(meshes, s)), source)

    @server.tool()
    def estimate(source: str, meshes: str | None = None) -> dict:
        """Steps, memory and seconds a run would take on this device. Takes a few steps."""
        return answer(lambda s: runs.estimate(s, meshes_in(meshes, s)), source)

    @server.tool()
    def run(source: str, folder: str, budget_seconds: float, meshes: str | None = None) -> dict:
        """Run a source into a new folder; answers when it is finished. Refused if the
        estimate is above budget_seconds."""
        return answer(lambda s, f: runs.run(s, f, meshes_in(meshes, s),
                                            within_limit(budget_seconds), vtu=False),
                      source, folder)

    @server.tool()
    def resume(folder: str, budget_seconds: float) -> dict:
        """Go on with an interrupted run from its last frame. Refused if what is left is
        estimated above budget_seconds."""
        return answer(lambda f: runs.resume(run_in(f), within_limit(budget_seconds)), folder)

    @server.tool()
    def compare(first: str, second: str, frame: int | None = None) -> dict:
        """Two runs on one mesh, component by component, at their last frames or `frame`."""
        return answer(lambda a, b: runs.compare(run_in(a), run_in(b), frame), first, second)

    @server.tool()
    def diagnose(folder: str) -> dict:
        """Range, integral and peak of every component in every frame of a run, and the
        lowest density and pressure of each fluid."""
        return answer(lambda f: runs.diagnose(run_in(f)), folder)

    return server


def _seconds(text):
    value = float(text)
    if not (value > 0 and math.isfinite(value)):
        raise argparse.ArgumentTypeError('a positive number of seconds is needed')
    return value


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root', required=True)
    ap.add_argument('--limit', type=_seconds, default=600.0)
    a = ap.parse_args()
    if not os.path.isdir(a.root):
        ap.error(f'{a.root} is not a folder')
    build(a.root, a.limit).run()


if __name__ == '__main__':
    main()
