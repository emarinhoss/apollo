"""The MCP server (prototype), used by a client over stdio as an agent would."""

import asyncio
import json
import os
import shutil
import sys
import tempfile
import unittest

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from apollo.config.deck import REPO
from apollo.tests.test_problem import configuration
from apollo.tests.test_runs import PULSE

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
            server = StdioServerParameters(
                command=sys.executable, cwd=REPO, env=dict(os.environ),
                args=['-m', 'apollo.tools.server', '--root', self.root, '--limit', str(LIMIT)])
            async with stdio_client(server) as (r, w), ClientSession(r, w) as session:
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
                         ['over_budget', 'over_limit', 'over_limit'] + ['outside_root'] * 3)
        self.assertGreater(budget['estimated_seconds'], 0.001)
        self.assertIn('over_budget', codes)
        self.assertEqual(sorted(os.listdir(self.root)), ['grid.msh', 'long.json', 'short.json'])


if __name__ == '__main__':
    unittest.main()
