"""Input decks (.pin, or preprocessed .inp) to configurations.

    python3 -m apollo.config.deck DECK            # its configuration as JSON

Preprocessing runs the deck's preamble as Python, as the C++ solver's own tool
does: convert only decks that you would run.
"""

import argparse
import ast
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import NamedTuple, Tuple

from pydantic import ValidationError

from apollo.config import schema

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class DeckError(ValueError):
    """A deck that has no configuration; the message names the file, the block
    and the key."""


class Converted(NamedTuple):
    configuration: schema.Configuration
    notes: Tuple[str, ...]       # what the deck says and the configuration does not


class Block:
    def __init__(self, name, line):
        self.name, self.line, self.values, self.children = name, line, {}, []

    def child(self, name):
        return next((c for c in self.children if c.name == name), None)


def preprocess(pin, workdir):
    """Run scripts/wxinpparse.py on a copy of `pin` in `workdir`; the path of
    the .inp file it writes."""
    os.makedirs(workdir, exist_ok=True)
    name = os.path.basename(pin)
    copy = os.path.join(workdir, name)
    if os.path.abspath(copy) != os.path.abspath(pin):
        shutil.copy(pin, copy)
    scripts = os.path.join(REPO, 'scripts')
    r = subprocess.run([sys.executable, os.path.join(scripts, 'wxinpparse.py'), '-i', name],
                       cwd=workdir, env=dict(os.environ, PYTHONPATH=scripts),
                       capture_output=True, text=True)
    inp = os.path.join(workdir, os.path.splitext(name)[0] + '.inp')
    if r.returncode != 0 or not os.path.exists(inp):
        raise DeckError(f'preprocessing {pin} failed:\n{r.stdout}{r.stderr}')
    return inp


def _scalar(text):
    if re.fullmatch(r'[-+]?\d+', text):
        return int(text)
    try:
        return float(text)
    except ValueError:
        return text


def _value(text):
    """A number, a word, a quoted string, or a list of these."""
    if not text.startswith('['):
        return ast.literal_eval(text) if text[:1] in '"\'' else _scalar(text)
    if not text.endswith(']'):
        raise ValueError('a list without its closing bracket')
    items = re.findall(r'\s*("[^"]*"|[^,"\s][^,"]*?)\s*(?:,|$)', text[1:-1])
    if re.sub(r'\s', '', ','.join(items)) != re.sub(r'\s', '', text[1:-1]):
        raise ValueError('a list that cannot be read')
    return [i[1:-1] if i.startswith('"') else _scalar(i) for i in items]


def parse(text, where):
    """(the outermost block of a preprocessed deck, notes)."""
    top, notes = Block('', 0), []
    stack = [top]

    def fail(n, why):
        raise DeckError(f'{where}, line {n} of the preprocessed deck: {why}')
    for n, line in enumerate(text.split('\n'), 1):
        line = line.strip()
        tag = re.fullmatch(r'<(/?)([\w-]+)>', line)
        if not line:
            continue
        if tag and not tag[1]:
            block = Block(tag[2], n)
            if stack[-1].child(tag[2]):             # std::map::insert keeps the first
                notes.append(f'there is a second block <{tag[2]}>, line {n} of the preprocessed '
                             'deck; the C++ solver uses the first')
            else:
                stack[-1].children.append(block)
            stack.append(block)
        elif tag:
            if len(stack) == 1 or stack[-1].name != tag[2]:
                fail(n, f'</{tag[2]}> does not close <{stack[-1].name}>')
            stack.pop()
        else:
            key, equals, value = (p.strip() for p in line.partition('='))
            if not equals or not re.fullmatch(r'[\w-]+', key) or not value:
                fail(n, f'not a block and not key = value: {line[:60]!r}')
            if len(stack) == 1:
                fail(n, f'{key} stands outside every block')
            if key in stack[-1].values:
                fail(n, f'{key} is set twice in <{stack[-1].name}>')
            try:
                stack[-1].values[key] = _value(value)
            except (ValueError, SyntaxError) as e:
                fail(n, f'{key}: {e}')
    if len(stack) > 1:
        fail(stack[-1].line, f'<{stack[-1].name}> is never closed')
    if len(top.children) != 1:
        fail(1, f'expected one outermost block, found {len(top.children)}')
    return top.children[0], notes


def nearest(word, valid):
    """'; did you mean ...' and the list of what is valid."""
    close = difflib.get_close_matches(str(word), valid, 1, 0.5)
    return (f"; did you mean '{close[0]}'?" if close else '.') + f" Valid: {', '.join(valid)}"


class _Reader:
    """One deck being converted: where it lies and what was noticed."""

    def __init__(self, where, notes):
        self.where, self.notes = where, notes

    def fail(self, block, why):
        raise DeckError(f'{self.where}, block <{block.name}>: {why}')

    def take(self, block, required, optional=(), unread=()):
        """The values of a block whose keys are all known."""
        valid = [*required, *optional]
        for key in block.values:
            if key in unread:
                self.notes.append(f'<{block.name}> sets {key}, which the C++ solver does not read')
            elif key not in valid:
                self.fail(block, f"unknown key '{key}'{nearest(key, valid)}")
        for key in required:
            if key not in block.values:
                self.fail(block, f"the key '{key}' is missing")
        return {k: v for k, v in block.values.items() if k not in unread}

    def is_a(self, block, kind, type_):
        for key, want in (('Type', type_), ('Kind', kind)):
            got = block.values.get(key)
            if want is not None and got != want:
                self.fail(block, f"{key} is {got!r}, expected '{want}'")

    def one(self, scopes, name, table, type_, asked_by):
        """The block `name`, looked for in `scopes`, as a model of `table`."""
        block = next((b for s in scopes for b in s.children if b.name == name), None)
        if block is None:
            found = [b.name for s in scopes for b in s.children if b.values.get('Kind') in table]
            self.fail(asked_by, f"names '{name}', but there is no block <{name}>"
                      + nearest(name, found))
        self.is_a(block, None, type_)
        kind = block.values.get('Kind')
        if kind not in table:
            self.fail(block, f"unknown Kind '{kind}'{nearest(kind, list(table))}")
        entry = table[kind]
        fields = entry.model.model_fields
        keys = [k for k in fields if k not in ('kind', 'name')]
        values = self.take(block, ['Type', 'Kind'] + [k for k in keys if fields[k].is_required()],
                           [k for k in keys if not fields[k].is_required()], entry.unread)
        for key in entry.missed:
            if key not in values:
                self.notes.append(f'<{name}> does not set {key}, without which the C++ solver stops')
        del values['Type'], values['Kind']
        nested = values.get('Equations', []) if kind == 'tuAliabadiLimiter' else []
        if nested:
            names = _names(self, block, 'Equations')
            values['Equations'] = [self.one((block,), n, schema.EQUATIONS, 'WxHyperbolicEqn', block)
                                   for n in names]
        for child in block.children:
            if child.name not in nested:
                self.fail(block, f'holds a block <{child.name}> that nothing reads')
        return self.build(block, entry.model, dict(kind=kind, name=name, **values))

    def build(self, block, model, values):
        try:
            return model(**values)
        except ValidationError as e:
            first = e.errors()[0]
            key = '.'.join(str(p) for p in first['loc']) or 'the values together'
            why = first['msg'].removeprefix('Value error, ')
            self.fail(block, f"key '{key}': {why} (it is {first['input']!r})"
                      if first['loc'] else why)


def _names(reader, block, key):
    """A name may come twice: one wall for several tags, one equation for two fluids."""
    v = block.values.get(key, [])
    if not isinstance(v, list) or not all(isinstance(n, str) for n in v):
        reader.fail(block, f"key '{key}': expected a list of block names, got {v!r}")
    return v


def from_text(text, where):
    """The configuration of a preprocessed deck. `where` is named in errors."""
    root, notes = parse(text, where)
    r = _Reader(where, notes)
    named = r.take(root, ['Simulation'], ['Verbosity', 'GlobalVerbosity'])['Simulation']
    run = root.child(str(named))
    if run is None:
        r.fail(root, f"Simulation names '{named}', but there is no such block")
    r.is_a(run, 'comboSolver', 'WxSolver')
    v = r.take(run, ['Type', 'Kind', 'Time', 'Output_files', 'Dt', 'Dimensions', 'Gridname',
                     'NumFields'])
    for key, only in (('Dimensions', 2), ('NumFields', 1)):
        if v[key] != only:
            r.fail(run, f"key '{key}': only {only} is supported, got {v[key]!r}")
    if not isinstance(v['Time'], list) or len(v['Time']) != 2:
        r.fail(run, f"key 'Time': expected [start, end], got {v['Time']!r}")

    # which scheme runs: SolverSequence -> its steps -> their subsolvers
    sequence = run.child('SolverSequence')
    if sequence is None:
        r.fail(run, 'there is no block <SolverSequence>')
    r.take(sequence, ['Type', 'PerStep'])
    used, schemes = {'SolverSequence'}, []
    for step in _names(r, sequence, 'PerStep'):
        block = run.child(step)
        if block is None:
            r.fail(sequence, f"PerStep names '{step}', but there is no such block")
        r.take(block, ['Type', 'SubSolvers'])
        used.add(step)
        schemes += _names(r, block, 'SubSolvers')
    if len(schemes) != 1:
        r.fail(sequence, f'expected one subsolver in all, found {schemes}')
    dg = run.child(schemes[0])
    if dg is None:
        r.fail(sequence, f"the subsolver '{schemes[0]}' has no block")
    r.is_a(dg, 'nodalDG2d', 'ApSubSolver')
    w = r.take(dg, ['Type', 'Kind', 'Equations', 'boundaryConditions', 'polynomialOrder', 'cfl',
                    'DataStructure'], ['Sources', 'Limiter', 'AreaIntegrals'],
               ['filterOrder', 'filterCutoff'])
    used.add(dg.name)

    lists = {}
    for field, key, table, type_ in (
            ('equations', 'Equations', schema.EQUATIONS, 'WxHyperbolicEqn'),
            ('boundaries', 'boundaryConditions', schema.BOUNDARIES, 'ApSubSolver'),
            ('sources', 'Sources', schema.SOURCES, 'WxHyperbolicSrc'),
            ('limiters', 'Limiter', schema.LIMITERS, 'ApSubSolver'),
            ('integrals', 'AreaIntegrals', schema.INTEGRALS, 'ApAreaIntegral')):
        lists[field] = [r.one((dg, run), n, table, type_, dg) for n in _names(r, dg, key)]
        used.update(_names(r, dg, key))

    start = dg.child('InitialCondition')
    if start is None:
        r.fail(dg, 'there is no block <InitialCondition>')
    used.add('InitialCondition')
    r.is_a(start, 'exprFunc', 'WxFunction')
    for key in ('Type', 'Kind', 'exprList'):
        if key not in start.values:
            r.fail(start, f"the key '{key}' is missing")
    initial = r.build(start, schema.Initial, dict(
        constants={k: x for k, x in start.values.items()
                   if k not in ('Type', 'Kind', 'exprList', 'progn')},
        statements=start.values.get('progn', []), expressions=start.values['exprList']))

    order = w['polynomialOrder']
    size = w['DataStructure']
    nodes = (order + 1) * (order + 2) // 2 if isinstance(order, int) else 0
    if size != [0, 'dg', nodes * len(initial.expressions)]:
        r.fail(dg, f"key 'DataStructure': {size} does not fit order {order} and "
                   f'{len(initial.expressions)} initial expressions')
    for name in (b.name for s in (run, dg) for b in s.children):
        if name not in used:
            r.notes.append(f'<{name}> is in the deck, but no list names it')
    configuration = r.build(run, schema.Configuration, dict(
        name=named, mesh=v['Gridname'], order=order, start=v['Time'][0], end=v['Time'][1],
        frames=v['Output_files'], dt=v['Dt'], cfl=w['cfl'], initial=initial, **lists))
    return Converted(configuration, tuple(r.notes))


def convert(path):
    """The configuration of a .pin or .inp deck."""
    if path.endswith('.inp'):
        with open(path) as fh:
            return from_text(fh.read(), path)
    with tempfile.TemporaryDirectory() as work:
        with open(preprocess(path, work)) as fh:
            return from_text(fh.read(), path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('deck')
    try:
        done = convert(ap.parse_args().deck)
    except (DeckError, OSError) as e:
        print(e, file=sys.stderr)
        return 1
    for note in done.notes:
        print(f'note: {note}', file=sys.stderr)
    print(json.dumps(done.configuration.canonical(), indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
