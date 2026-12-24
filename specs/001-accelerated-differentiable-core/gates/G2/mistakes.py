#!/usr/bin/env python3
"""Gate G2 review: every key, kind and name of every shipped deck, mistyped once.

    python3 specs/001-accelerated-differentiable-core/gates/G2/mistakes.py OUT.json

The gate asks that "a mistyped key produces an error naming key, file and fix".
The milestone's evidence shows four mistakes in one deck. This program makes
each mistake that can be made mechanically in all 50 decks, one at a time:

  key        one letter of a key left out            (in the preprocessed deck)
  kind       one letter of the value of Kind left out
  name       one letter left out of a name in a list of block names, or of the
             name that Simulation gives
  equals     the = of a line left out                (in the .pin as shipped)

and sorts what the converter answers:

  named      refused, and the message has the file, the mistyped word and the
             word it should have been
  refused    refused, and the message has the file and the mistyped word
  missing    refused, and the message has the file and the word that is now
             missing, not the mistyped one
  REFUSED ELSEWHERE   refused with a message that has neither word
  later      accepted by the converter; the initial condition then cannot be
             evaluated, and the message has the name that nothing defines
  unused     accepted: a constant of <InitialCondition> that no expression uses
  no change  accepted, and the configuration is the deck's own: the mistake is
             in a block that nothing names, in a block inside one, or in the
             second block of a name, none of which the C++ solver reads either
             (the converter says each of them in a note)
  UNNOTICED  accepted, and none of the above

A constant of <InitialCondition> has no list of valid names: any key there is a
constant. So those are judged by evaluating the initial condition afterwards.
"""

import argparse
import collections
import json
import os
import re
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, REPO)

from apollo.config import deck, expressions      # noqa: E402
from apollo.verify import decks                  # noqa: E402

ROOT = os.path.join(REPO, 'examples', 'unstructuredDG')
NAMES = ('Equations', 'boundaryConditions', 'Sources', 'Limiter', 'AreaIntegrals', 'PerStep',
         'SubSolvers', 'Simulation')
POINT = np.array([0.011]), np.array([0.007])


def mistyped(word, taken=()):
    """`word` with one letter left out; never another word of `taken`."""
    for at in (len(word) // 2, len(word) - 1, 0):
        new = word[:at] + word[at + 1:]
        if new and new != word and new not in taken and re.fullmatch(r'[A-Za-z_]\w*', new):
            return new
    return word + word[-1]


def blocks(text):
    """[(line number, block the line is in, key, value)] of a preprocessed deck."""
    stack, found = [], []
    for n, line in enumerate(text.split('\n')):
        tag = re.fullmatch(r'\s*<(/?)([\w-]+)>\s*', line)
        if tag:
            if tag[1]:
                stack.pop()
            else:
                stack.append(tag[2])
        elif '=' in line:
            key, _, value = (p.strip() for p in line.partition('='))
            found.append((n, stack[-1], key, value))
    return found


def unread(text, notes):
    """The lines of a preprocessed deck in blocks that the converter says it
    does not read."""
    spans, stack = [], []           # (first line, last line, name, name of the block around it)
    for n, line in enumerate(text.split('\n')):
        tag = re.fullmatch(r'\s*<(/?)([\w-]+)>\s*', line)
        if tag and tag[1]:
            first, name = stack.pop()
            spans.append((first, n, name, stack[-1][1] if stack else ''))
        elif tag:
            stack.append((n, tag[2]))
    lines = set()
    for note in notes:
        m = re.fullmatch(r'<([\w-]+)> is in <([\w-]+)>, but nothing names it', note)
        second = re.match(r'there is a second block <([\w-]+)>, line (\d+) ', note)
        for first, last, name, around in spans:
            if (m and (name, around) == (m[1], m[2])) or \
                    (second and (name, first + 1) == (second[1], int(second[2]))):
                lines.update(range(first, last + 1))
    return lines


def mistakes(text):
    """[(sort, block, the word as it was, the mistyped word, the deck with it,
    the line)]"""
    lines = text.split('\n')
    keys = collections.defaultdict(set)
    for _, block, key, _ in blocks(text):
        keys[block].add(key)

    def with_line(n, new):
        return '\n'.join([*lines[:n], new, *lines[n + 1:]])
    made = []
    for n, block, key, value in blocks(text):
        wrong = mistyped(key, keys[block])
        made.append(('key', block, key, wrong, with_line(n, lines[n].replace(key, wrong, 1)), n))
        if key == 'Kind':
            wrong = mistyped(value)
            made.append(('kind', block, value, wrong, with_line(n, f'{key} = {wrong}'), n))
        if key in NAMES:
            for name in sorted(set(re.findall(r'[A-Za-z_]\w*', value))):
                wrong = mistyped(name)
                new = re.sub(rf'\b{re.escape(name)}\b', wrong, value, count=1)
                made.append(('name', block, name, wrong, with_line(n, f'{key} = {new}'), n))
    return made


def answer(text, where, own, sort, block, old, new, is_unread):
    try:
        got = deck.from_text(text, where)
    except deck.DeckError as e:
        said = str(e)
        has_new = re.search(rf"\b{re.escape(new)}\b", said)
        has_old = re.search(rf"\b{re.escape(old)}\b", said)
        if where not in said or not (has_new or has_old):
            return 'REFUSED ELSEWHERE', said
        return ('named' if has_new and has_old else 'refused' if has_new else 'missing'), said
    c = got.configuration
    if c.hash() == own.hash():
        return ('no change' if is_unread else 'UNNOTICED'), ''
    if sort == 'key' and block == 'InitialCondition' and old in own.initial.constants:
        texts = [*own.initial.expressions, *(s.partition('=')[2] for s in own.initial.statements)]
        used = any(old in expressions._Evaluation(t.replace('-_', '- _'), {}).tokens for t in texts)
        if not used:
            return 'unused', ''
        try:
            expressions.evaluate(c.initial, *POINT)
        except expressions.ExpressionError as e:
            if re.search(rf"'({re.escape(old)}|{re.escape(new)})'", str(e)):
                return 'later', str(e)
    return 'UNNOTICED', ''


def old_key(text, block, word, sort):
    """The key under which a name or a kind stands."""
    if sort == 'kind':
        return 'Kind'
    return next((key for _, b, key, value in blocks(text)
                 if b == block and key in NAMES and re.search(rf'\b{re.escape(word)}\b', value)), '?')


def without_equals(pin):
    """(lines of the shipped .pin whose = was left out, those refused with the
    line number, the first that was not)."""
    with open(pin) as fh:
        text = fh.read()
    start = text.find('<apollo>') if '<apollo>' in text else text.find('<warpx>')
    lines, tried, refused, first = text.split('\n'), 0, 0, None
    first_line = text[:start].count('\n')
    continued = False
    for n, line in enumerate(lines):
        bare = re.sub('#.*', '', line).rstrip()
        was_continued, continued = continued, bare.endswith('\\')
        if n < first_line or was_continued or not re.fullmatch(r'\s*[A-Za-z_][\w-]*\s*=.*', bare):
            continue
        tried += 1
        changed = '\n'.join([*lines[:n], line.replace('=', ' ', 1), *lines[n + 1:]])
        try:
            deck._check_lines(changed, pin)
        except deck.DeckError as e:
            last = n + 1
            while last < len(lines) and re.sub('#.*', '', lines[last - 1]).rstrip().endswith('\\'):
                last += 1
            if any(f'line {k}:' in str(e) for k in range(n + 1, last + 1)):
                refused += 1
                continue
        first = first or f'{os.path.relpath(pin, ROOT)}, line {n + 1}: {line.strip()[:50]}'
    return tried, refused, first


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('out')
    a = ap.parse_args()
    counts = collections.defaultdict(collections.Counter)
    examples = collections.defaultdict(list)
    where_unnoticed = collections.Counter()
    equals = [0, 0, []]
    pins = decks.shipped()
    for pin in pins:
        name = os.path.relpath(pin, ROOT)
        with tempfile.TemporaryDirectory() as work:
            with open(deck.preprocess(pin, work)) as fh:
                text = fh.read()
        own, notes = deck.from_text(text, name)
        skipped = unread(text, notes)
        for sort, block, old, new, changed, line in mistakes(text):
            kind, said = answer(changed, name, own, sort, block, old, new, line in skipped)
            counts[sort][kind] += 1
            if kind in ('UNNOTICED', 'REFUSED ELSEWHERE', 'missing', 'refused'):
                where_unnoticed[sort, kind, old if sort == 'key' else f'in {old_key(text, block, old, sort)}'] += 1
            if len(examples[sort, kind]) < 4:
                examples[sort, kind].append({'deck': name, 'block': block, 'was': old,
                                             'mistyped': new, 'answer': said[:400]})
        tried, refused, first = without_equals(pin)
        equals[0] += tried
        equals[1] += refused
        if first:
            equals[2].append(first)
    result = {'decks': len(pins),
              'counts': {sort: dict(c) for sort, c in counts.items()},
              'equals': {'lines': equals[0], 'refused_with_the_line': equals[1],
                         'not_refused': equals[2][:10]},
              'not_named': [
                  {'sort': s, 'answer': k, 'what': w, 'times': n}
                  for (s, k, w), n in sorted(where_unnoticed.items(), key=lambda i: (-i[1], i[0]))],
              'examples': [{'sort': s, 'answer': k, 'cases': v} for (s, k), v in examples.items()]}
    with open(a.out, 'w') as fh:
        json.dump(result, fh, indent=1)
    print(f'{len(pins)} decks')
    order = ('named', 'refused', 'missing', 'later', 'unused', 'no change', 'REFUSED ELSEWHERE',
             'UNNOTICED')
    for sort in ('key', 'kind', 'name'):
        print(f'  {sort:6s} {sum(counts[sort].values()):5d} mistakes: '
              + ', '.join(f'{counts[sort][k]} {k}' for k in order if counts[sort][k]))
    print(f'  equals {equals[0]:5d} mistakes: {equals[1]} refused with the line'
          + (f'; not: {equals[2][0]}' if equals[2] else ''))
    print('  where the message does not have both words:')
    for (s, k, w), n in sorted(where_unnoticed.items(), key=lambda i: (-i[1], i[0])):
        print(f'      {n:4d}  {s}, {k}: {w}')
    bad = sum(counts[s][k] for s in counts for k in ('REFUSED ELSEWHERE', 'UNNOTICED'))
    return 1 if bad or equals[0] != equals[1] else 0


if __name__ == '__main__':
    sys.exit(main())
