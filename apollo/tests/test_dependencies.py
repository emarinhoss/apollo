"""The core must not depend on a layer marked prototype (Constitution, X)."""

import ast
import os
import tempfile
import unittest

PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORE = ('core', 'config', 'io', 'verify', 'fit')
PROTOTYPES = ('apollo.sweep', 'apollo.tools')


def imported_names(path, module):
    """Absolute dotted names imported anywhere in a file, function bodies
    included. `module` is the file's own dotted name, for relative imports."""
    package = module if os.path.basename(path) == '__init__.py' else module.rpartition('.')[0]
    names = []
    with open(path) as fh:
        tree = ast.parse(fh.read(), path)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ''
            if node.level:
                parts = package.split('.')
                parts = parts[:len(parts) - (node.level - 1)]
                base = '.'.join(parts + ([node.module] if node.module else []))
            names += [f'{base}.{a.name}' for a in node.names]
    return names


def violations(root):
    """(files read, 'file imports name' for each import of a prototype)."""
    read, bad = 0, []
    for part in CORE:
        for folder, _, files in os.walk(os.path.join(root, part)):
            for f in sorted(files):
                if not f.endswith('.py'):
                    continue
                path = os.path.join(folder, f)
                rel = os.path.relpath(path, root)
                module = 'apollo.' + rel[:-3].replace(os.sep, '.')
                module = module.removesuffix('.__init__')
                read += 1
                for name in imported_names(path, module):
                    if any(name == p or name.startswith(p + '.') for p in PROTOTYPES):
                        bad.append(f'{rel} imports {name}')
    return read, bad


class Dependencies(unittest.TestCase):
    def test_core_does_not_import_prototypes(self):
        read, bad = violations(PACKAGE)
        self.assertGreaterEqual(read, 3, 'the scan found almost no files')
        self.assertEqual(bad, [])

    def test_every_import_form_is_seen(self):
        forms = ('import apollo.tools', 'from apollo import tools',
                 'from apollo.sweep import x', 'from .. import tools',
                 'from ..tools import x', 'def f():\n    import apollo.sweep.y')
        for form in forms:
            with self.subTest(form), tempfile.TemporaryDirectory() as d:
                os.mkdir(os.path.join(d, 'core'))
                with open(os.path.join(d, 'core', 'm.py'), 'w') as fh:
                    fh.write(form + '\n')
                self.assertEqual(len(violations(d)[1]), 1)


if __name__ == '__main__':
    unittest.main()
