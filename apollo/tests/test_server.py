"""The MCP server (prototype), used by a client over stdio as an agent would."""

import asyncio
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from apollo.config.deck import REPO
from apollo.tests.test_problem import configuration
from apollo.tests.test_runs import PULSE
from apollo.tools import runs, server

LIMIT = 1000


class Server(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        shutil.copy(os.path.join(PULSE, 'grid.msh'), self.root)
        c = configuration('maxwell/circularPulse/circularPulse.pin')
        for name, end in (('short', 0.05), ('long', 2.0)):
            d = c.model_copy(update=dict(mesh='grid.msh', end=end, frames=1)).canonical()
            with open(os.path.join(self.root, name + '.json'), 'w') as fh:
                json.dump(d, fh)

    def script(self, *calls):
        """(names of the tools, [answer of each (tool, arguments)])."""
        async def go():
            command = StdioServerParameters(
                command=sys.executable, cwd=REPO, env=dict(os.environ),
                args=['-m', 'apollo.tools.server', '--root', self.root, '--limit', str(LIMIT)])
            async with stdio_client(command) as (r, w), ClientSession(r, w) as session:
                await session.initialize()
                tools = [t.name for t in (await session.list_tools()).tools]
                answers = []
                for name, arguments in calls:
                    result = await session.call_tool(name, arguments)
                    self.assertFalse(result.is_error, result)
                    answers.append(json.loads(result.content[0].text))
                return tools, answers
        return asyncio.run(asyncio.wait_for(go(), 300))

    def test_validate_estimate_run_compare(self):
        tools, (valid, cost, one, two, same, seen) = self.script(
            ('validate', dict(source='short.json')),
            ('estimate', dict(source='short.json')),
            ('run', dict(source='short.json', folder='one', budget_seconds=LIMIT)),
            ('run', dict(source='short.json', folder='two', budget_seconds=LIMIT)),
            ('compare', dict(first='one', second='two')),
            ('diagnose', dict(folder='one')))
        self.assertEqual(set(tools), {'codes', 'validate', 'estimate', 'run', 'resume',
                                      'compare', 'diagnose'})
        self.assertEqual(valid['configuration_hash'], cost['configuration_hash'])
        self.assertEqual((one['status'], one['actual']['steps']), ('finished', cost['steps']))
        self.assertTrue(same['identical'])
        self.assertTrue(seen['complete'])
        self.assertFalse([f for f in os.listdir(os.path.join(self.root, 'one'))
                          if f.endswith('.vtu')])

    def test_compare_at_a_frame_and_resume(self):
        def stop(name):
            os.remove(os.path.join(self.root, name, 'frame_0001.npz'))
        runs.run(os.path.join(self.root, 'short.json'), os.path.join(self.root, 'a'), vtu=False)
        shutil.copytree(os.path.join(self.root, 'a'), os.path.join(self.root, 'b'))
        stop('b')
        _, (at_0, over, limit, done, same) = self.script(
            ('compare', dict(first='a', second='b', frame=0)),
            ('resume', dict(folder='b', budget_seconds=1e-6)),
            ('resume', dict(folder='b', budget_seconds=LIMIT + 1)),
            ('resume', dict(folder='b', budget_seconds=LIMIT)),
            ('compare', dict(first='a', second='b')))
        self.assertEqual((at_0['frames'], at_0['identical']), ([0, 0], True))
        self.assertEqual((over['refused'], limit['refused']), ('over_budget', 'over_limit'))
        self.assertEqual((done['status'], done['resumed']), ('finished', [0]))
        self.assertEqual((same['frames'], same['identical']), ([1, 1], True))

    def test_nothing_outside_the_root_is_read(self):
        out = self.root + '-other'          # its name begins with that of the root
        os.mkdir(out)
        self.addCleanup(shutil.rmtree, out)
        for name in ('short.json', 'grid.msh'):
            shutil.copy(os.path.join(self.root, name), out)
        runs.run(os.path.join(out, 'short.json'), os.path.join(out, 'a'), vtu=False)
        for folder in ('meshes', 'run'):
            os.mkdir(os.path.join(self.root, folder))
        shutil.copy(os.path.join(self.root, 'grid.msh'), os.path.join(self.root, 'meshes', 'm.msh'))
        for name in os.listdir(os.path.join(out, 'a')):
            os.symlink(os.path.join(out, 'a', name), os.path.join(self.root, 'run', name))
        os.symlink(os.path.join(out, 'short.json'), os.path.join(self.root, 'link.json'))
        os.symlink(os.path.join(out, 'grid.msh'), os.path.join(self.root, 'link.msh'))
        for name, mesh in (('linked', 'link.msh'), ('apart', 'm.msh')):
            with open(os.path.join(self.root, 'short.json')) as fh:
                d = dict(json.load(fh), mesh=mesh)
            with open(os.path.join(self.root, name + '.json'), 'w') as fh:
                json.dump(d, fh)
        budget = dict(budget_seconds=LIMIT)
        _, (apart, *refused) = self.script(
            ('estimate', dict(source='apart.json', meshes='meshes')),
            ('validate', dict(source=os.path.join(out, 'short.json'))),
            ('validate', dict(source='link.json')),
            ('validate', dict(source='linked.json')),
            ('estimate', dict(source='linked.json')),
            ('run', dict(source='linked.json', folder='x', **budget)),
            ('diagnose', dict(folder='run')),
            ('resume', dict(folder='run', **budget)),
            ('compare', dict(first='run', second='run')),
            ('validate', dict(source='a\0b')))
        self.assertGreater(apart['steps'], 0)
        self.assertEqual([r.get('refused') for r in refused], ['outside_root'] * 9)

    def test_the_command_line(self):
        def start(*args):
            with mock.patch.object(sys, 'argv', ['server', '--root', *args]), \
                    mock.patch.object(server, 'build') as build, \
                    contextlib.redirect_stderr(io.StringIO()):
                server.main()
            return build.call_args.args
        self.assertEqual(start(self.root), (self.root, 600))
        self.assertEqual(start(self.root, '--limit', '5'), (self.root, 5))
        for bad in ((self.root, '--limit=nan'), (self.root, '--limit=inf'),
                    (self.root, '--limit=-1'), (self.root + '/none',)):
            with self.subTest(bad), self.assertRaises(SystemExit):
                start(*bad)

    def test_refusals(self):
        _, (codes, budget, limit, nan, outside, folder, link) = self.script(
            ('codes', {}),
            ('run', dict(source='long.json', folder='a', budget_seconds=0.001)),
            ('run', dict(source='short.json', folder='b', budget_seconds=LIMIT + 1)),
            ('run', dict(source='short.json', folder='b', budget_seconds='nan')),
            ('validate', dict(source=os.path.join(PULSE, 'circularPulse.pin'))),
            ('run', dict(source='short.json', folder='../b', budget_seconds=LIMIT)),
            ('validate', dict(source='short.json', meshes='..')))
        self.assertEqual([a.get('refused') for a in (budget, limit, nan, outside, folder, link)],
                         ['over_budget', 'over_limit', 'invalid_budget'] + ['outside_root'] * 3)
        self.assertGreater(budget['estimated_seconds'], 0.001)
        self.assertIn('over_budget', codes)
        self.assertEqual(sorted(os.listdir(self.root)), ['grid.msh', 'long.json', 'short.json'])


if __name__ == '__main__':
    unittest.main()
