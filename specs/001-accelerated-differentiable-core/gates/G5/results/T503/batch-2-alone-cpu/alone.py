# One member of the plan by itself on the CPU, a line a frame: what does batch 2 of the sweep do?
import sys, time
from apollo.config import parameters, problem, schema
from apollo.sweep import column as swept, dataset
folder, m = sys.argv[1], int(sys.argv[2])
plan = dataset.read_plan(folder)
c = schema.Configuration.model_validate(plan['configuration'])
q = problem.build(parameters.written(c, plan['names'], plan['members'][m]), folder)
look, began = swept.observer(q), time.time()
print('member', m, plan['members'][m], flush=True)
for f in q.run():
    seen = look(f)
    print(f'frame {f.index} steps {f.steps} limited {f.limited} refusals {f.refusals} '
          + ' '.join(f'{k} {v:.4g}' for k, v in seen.items() if isinstance(v, float)) + f' at {time.time() - began:.0f} s', flush=True)
