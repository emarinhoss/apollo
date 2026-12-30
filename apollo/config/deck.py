"""Input decks (.pin, or preprocessed .inp) to configurations.

    python3 -m apollo.config.deck DECK            # its configuration as JSON

A file `references.json` in the deck's folder gives every deck there its reference values,
{"n0": 1e20, "B0": 50e-4, "L": 0.030, "proton_mass": 1.67e-27, "elementary_charge": 1.6e-19}
in SI, the last two optional (schema.References).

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

from apollo.config import expressions, schema

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REFERENCES = 'references.json'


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


def _read(path):
    try:
        with open(path, encoding='utf-8') as fh:
            return fh.read()
    except UnicodeDecodeError as e:
        raise DeckError(f'{path}: not UTF-8 text: {e}') from None


def _check_lines(text, where):
    """Refuse a line below the preamble that is neither a tag nor key = value.
    The preprocessor would leave it out without a word."""
    start = text.find('<apollo>') if '<apollo>' in text else text.find('<warpx>')
    if start < 0:
        raise DeckError(f'{where}: there is no block <warpx>')
    whole, n = '', text[:start].count('\n')
    for line in text[start:].split('\n'):
        n += 1
        whole += re.sub('#.*', '', line).rstrip()
        if whole.endswith('\\'):
            whole = whole[:-1] + ' '
            continue
        if whole.strip() and not re.fullmatch(r'\s*(</?[\w-]+>|[A-Za-z_][\w-]*\s*=.*)\s*', whole):
            raise DeckError(f'{where}, line {n}: not a block and not key = value: '
                            f'{whole.strip()[:60]!r}')
        whole = ''


def preprocess(pin, workdir):
    """Run scripts/wxinpparse.py on a copy of `pin` in `workdir`; the path of
    the .inp file it writes."""
    _check_lines(_read(pin), pin)
    os.makedirs(workdir, exist_ok=True)
    name = os.path.basename(pin)
    copy = os.path.join(workdir, name)
    if os.path.abspath(copy) != os.path.abspath(pin):
        shutil.copy(pin, copy)
    scripts = os.path.join(REPO, 'scripts')
    inp = os.path.splitext(name)[0] + '.inp'
    r = subprocess.run([sys.executable, os.path.join(scripts, 'wxinpparse.py'), '-i', name, '-o', inp],
                       cwd=workdir, env=dict(os.environ, PYTHONPATH=scripts),
                       capture_output=True, text=True)
    inp = os.path.join(workdir, inp)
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
    valid = list(valid)
    close = difflib.get_close_matches(str(word), valid, 1, 0.5)
    return (f"; did you mean '{close[0]}'?" if close else '.') + f" Valid: {', '.join(valid) or 'none'}"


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

    def one(self, scope, name, table, type_, asked_by):
        """The block `name` in the block `scope`, as a model of `table`."""
        block = scope.child(name)
        if block is None:
            found = [b.name for b in scope.children if b.values.get('Kind') in list(table)]
            self.fail(asked_by, f"names '{name}', but there is no block <{name}>"
                      + nearest(name, found))
        self.is_a(block, None, type_)
        kind = block.values.get('Kind')
        if kind not in list(table):         # it may be a list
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
            values['Equations'] = [self.one(block, n, schema.EQUATIONS, 'WxHyperbolicEqn', block)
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


def _constants(reader, block, initial):
    """Every key of an initial condition is a constant, so a mistyped one is only
    another constant. It shows as a name that is read and nothing defines beside
    a constant that nothing reads. Refused where the two are alike; otherwise a
    note, since the expressions may never be reached."""
    undefined, unused = expressions.loose_ends(initial)
    if not undefined or not unused:
        return
    alike = any(difflib.get_close_matches(n, unused, 1, 0.6) for n in undefined)
    said = '; '.join(f"an expression reads '{n}', which nothing defines"
                     + nearest(n, unused).replace(' Valid:', ' Constants that nothing reads:')
                     for n in undefined)
    if alike:
        reader.fail(block, said)
    reader.notes.append(f'<{block.name}>: {said}')


def from_text(text, where):
    """The configuration of a preprocessed deck. `where` is named in errors."""
    root, notes = parse(text, where)
    r = _Reader(where, notes)
    named = r.take(root, ['Simulation'], ['Verbosity', 'GlobalVerbosity'])['Simulation']
    run = root.child(str(named))
    if run is None:
        r.fail(root, f"Simulation names '{named}', but there is no such block"
               + nearest(named, [b.name for b in root.children]))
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
    used, schemes = [sequence], []
    for step in _names(r, sequence, 'PerStep'):
        block = run.child(step)
        if block is None:
            r.fail(sequence, f"PerStep names '{step}', but there is no such block" + nearest(
                step, [b.name for b in run.children if 'SubSolvers' in b.values]))
        r.take(block, ['Type', 'SubSolvers'])
        used.append(block)
        schemes += _names(r, block, 'SubSolvers')
    if len(schemes) != 1:
        r.fail(sequence, f'expected one subsolver in all, found {schemes}')
    dg = run.child(schemes[0])
    if dg is None:
        r.fail(sequence, f"SubSolvers names '{schemes[0]}', but there is no such block" + nearest(
            schemes[0], [b.name for b in run.children if b.values.get('Kind') == 'nodalDG2d']))
    r.is_a(dg, 'nodalDG2d', 'ApSubSolver')
    w = r.take(dg, ['Type', 'Kind', 'Equations', 'boundaryConditions', 'polynomialOrder', 'cfl',
                    'DataStructure'], ['Sources', 'Limiter', 'AreaIntegrals'],
               ['filterOrder', 'filterCutoff'])
    used += [run, dg]
    containers = [root, *used]
    order = w['polynomialOrder']
    if isinstance(order, float) and order.is_integer():
        order = int(order)
    if not isinstance(order, int) or order < 1:
        r.fail(dg, f"key 'polynomialOrder': expected a whole number above 0, got {order!r}")

    lists = {}
    for field, key, scope, table, type_ in (
            ('equations', 'Equations', dg, schema.EQUATIONS, 'WxHyperbolicEqn'),
            ('boundaries', 'boundaryConditions', run, schema.BOUNDARIES, 'ApSubSolver'),
            ('sources', 'Sources', dg, schema.SOURCES, 'WxHyperbolicSrc'),
            ('limiters', 'Limiter', run, schema.LIMITERS, 'ApSubSolver'),
            ('integrals', 'AreaIntegrals', dg, schema.INTEGRALS, 'ApAreaIntegral')):
        lists[field] = [r.one(scope, n, table, type_, dg) for n in _names(r, dg, key)]
        used += [scope.child(n) for n in _names(r, dg, key)]
    for limiter in lists['limiters']:
        for n in limiter.boundaryConditions:
            r.one(run, n, schema.BOUNDARIES, 'ApSubSolver', run.child(limiter.name))
            used.append(run.child(n))

    start = dg.child('InitialCondition')
    if start is None:
        r.fail(dg, 'there is no block <InitialCondition>')
    used.append(start)
    containers.append(start)
    r.is_a(start, 'exprFunc', 'WxFunction')
    for key in ('Type', 'Kind', 'exprList'):
        if key not in start.values:
            r.fail(start, f"the key '{key}' is missing")
    initial = r.build(start, schema.Initial, dict(
        constants={k: x for k, x in start.values.items()
                   if k not in ('Type', 'Kind', 'exprList', 'progn')},
        statements=start.values.get('progn', []), expressions=start.values['exprList']))

    _constants(r, start, initial)

    size = w['DataStructure']
    nodes = (order + 1) * (order + 2) // 2
    if size != [0, 'dg', nodes * len(initial.expressions)]:
        r.fail(dg, f"key 'DataStructure': {size} does not fit order {order} and "
                   f'{len(initial.expressions)} initial expressions')
    for scope in containers:
        for block in scope.children:
            if not any(block is u for u in used):
                r.notes.append(f'<{block.name}> is in <{scope.name}>, but nothing names it')
    configuration = r.build(run, schema.Configuration, dict(
        name=named, mesh=v['Gridname'], order=order, start=v['Time'][0], end=v['Time'][1],
        frames=v['Output_files'], dt=v['Dt'], cfl=w['cfl'], initial=initial, **lists))
    return Converted(configuration, tuple(r.notes))


def references(folder):
    """The schema.References of the decks in `folder`, or None where there is no file."""
    path = os.path.join(folder, REFERENCES)
    if not os.path.exists(path):
        return None
    try:
        given = json.loads(_read(path))
    except json.JSONDecodeError as e:
        raise DeckError(f'{path}: not JSON: {e}') from None
    known = schema.References.model_fields
    if not isinstance(given, dict):
        raise DeckError(f'{path}: expected one object with the keys {", ".join(known)}')
    for key in given:
        if key not in known:
            raise DeckError(f"{path}: unknown key '{key}'{nearest(key, known)}")
    for key, field in known.items():
        if field.is_required() and key not in given:
            raise DeckError(f"{path}: the key '{key}' is missing")
    try:
        return schema.References.model_validate(given)
    except ValidationError as e:
        raise DeckError('; '.join(f"{path}: key '{d['loc'][0]}': {d['msg']}" for d in e.errors())) from None


def convert(path):
    """The configuration of a .pin or .inp deck, with the reference values of its folder."""
    if path.endswith('.inp'):
        done = from_text(_read(path), path)
    else:
        with tempfile.TemporaryDirectory() as work:
            done = from_text(_read(preprocess(path, work)), path)
    r = references(os.path.dirname(path))
    return done if r is None else done._replace(configuration=done.configuration.model_copy(update=dict(references=r)))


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
