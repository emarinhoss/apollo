"""Gate G5 review: what a batch pays for a member that has left the rule.

    python3 specs/001-accelerated-differentiable-core/gates/G5/review/past_the_rule.py \\
        PLAN_FOLDER ITEM.json OUT.json LOG ... [--stored PREDICT.json]

Each LOG is what gates/G5/results/T503/batch-2-alone-cpu/alone.py prints for one
member of the plan in PLAN_FOLDER, run by itself: a line a frame, with the steps,
the limiter's count, the refusals and the observer's numbers. The review's logs
have the time of day before the run and, after it, `exit N` and the time of day
again; a member that was stopped by hand has an exit status that is not 0, and
the program says how long it had been in the frame it did not end. ITEM.json is
a timing of T503 for a batch of the size of the plan's batches
(items/batch-4.json): its seconds over its steps is what one step of such a
batch took on its card.

A batch runs, in every frame, the steps of its member with the most (batch.py:
"A batch costs what its member with the most steps costs"). So for the members
given, frame by frame as far as every log goes:

  - which bounds of the plan's rule each member's frame does not keep, and its
    first frame outside the rule;
  - the steps of the batch as the code is: the most of its members. A log has
    the steps of the try that was accepted, so the tries that were refused,
    which a batch makes whole, are not in this number;
  - the steps of the batch if a member were not advanced past its first frame
    outside the rule: the most of the members that are still inside it, or at
    that frame. A frame that takes a member outside the rule by a refusal is
    not known from a log, for the same reason;
  - both in minutes on the card of ITEM.json.

`--stored` judges by the same rule a history that a program of Milestone 4 stored
with its numbers by frame (gates/G4/results/T404/fit-1us/predict.json).

The logs print four digits. A number that is printed equal to a bound of the rule
cannot be judged from the log, and the program stops and says so.
"""
import argparse
import json
import os
import re
import sys

FRAME = re.compile(r'^frame (\d+) steps (\d+) limited (\d+) refusals (\d+) (.*) at (\d+) s$')
CLOCK = re.compile(r'^(\d\d):(\d\d):(\d\d)$')


def read(path, plan):
    """(member, [frame, ...], shell) of one log; shell has the exit status and the seconds from start to end, or None."""
    member, frames, clocks, status = None, [], [], None
    with open(path) as fh:
        for line in fh:
            line = line.rstrip('\n')
            if line.startswith('member '):
                member = int(line.split()[1])
                if json.loads(line.split(' ', 2)[2]) != plan['members'][member]:
                    sys.exit(f'{path}: {line!r} is not member {member} of the plan, {plan["members"][member]}')
            if line.startswith('exit '):
                status = int(line.split()[1])
            got = CLOCK.match(line)
            if got:
                clocks.append(3600 * int(got.group(1)) + 60 * int(got.group(2)) + int(got.group(3)))
            got = FRAME.match(line)
            if got:
                words = got.group(5).split()
                seen = {k: v for k, v in zip(words[::2], words[1::2])}
                frames.append(dict(index=int(got.group(1)), steps=int(got.group(2)), limited=int(got.group(3)),
                                   refusals=int(got.group(4)), printed=seen, at_seconds=int(got.group(6))))
    if member is None or [f['index'] for f in frames] != list(range(len(frames))):
        sys.exit(f'{path}: not the lines of alone.py for one member, frame after frame')
    shell = None
    if status is not None and len(clocks) == 2:
        shell = dict(exit=status, seconds=(clocks[1] - clocks[0]) % 86400)
    return member, frames, shell


def outside(rule, value, where):
    """The names of the rule's bounds that are not kept; value(name) gives a frame's number and how it was printed."""
    out = []
    for name, (least, most) in rule.items():
        number, text = value(name)
        for bound in (least, most):
            if text is not None and bound is not None and float(f'{bound:.4g}') == number:
                sys.exit(f'{where}: {name} is printed as {text}, which is the bound {bound} to the digits of the log')
        if (least is not None and number < least) or (most is not None and number > most):
            out.append(name)
    return out


def of_log(frame, where):
    def value(name):
        if name in ('limited', 'refusals'):
            return frame[name], None
        if name not in frame['printed']:
            sys.exit(f'{where}: the rule bounds {name!r}, and the log has {sorted(frame["printed"])}')
        return float(frame['printed'][name]), frame['printed'][name]
    return value


def stored(path, rule):
    """A history stored with its numbers by frame, judged by the rule."""
    with open(path) as fh:
        run = json.load(fh)
    by = run['by_frame']
    if run['refusals'] != 0:
        sys.exit(f'{path}: {run["refusals"]} refusals, and the file does not say in which frames')
    frames = len(by['limited']) - 1
    bad = {}
    for index in range(1, frames + 1):                        # the start is the initial condition
        got = outside(rule, lambda name: (0 if name == 'refusals' else by[name][index], None), f'{path}, frame {index}')
        if got:
            bad[index] = got
    first = min(bad) if bad else None
    return dict(file='/'.join(path.split('/')[-4:]), gauss=run['gauss'], resistivity=run['resistivity'], cfl=run['cfl'],
                frames=frames, to_us=run['t_us'][-1], steps=run['steps'], limited=run['limited'], refusals=run['refusals'],
                first_frame_outside_the_rule=first, at_us=run['t_us'][first - 1] if first else None,
                what_it_broke_there={k: by[k][first] for k in bad[first]} if first else {},
                frames_outside_the_rule=sorted(bad))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('folder')
    ap.add_argument('item')
    ap.add_argument('out')
    ap.add_argument('logs', nargs='+')
    ap.add_argument('--stored')
    a = ap.parse_args()
    with open(os.path.join(a.folder, 'plan.json')) as fh:
        plan = json.load(fh)
    with open(a.item) as fh:
        item = json.load(fh)
    rule = plan['rule']
    step_seconds = item['seconds'] / max(item['steps'])
    members = {}
    for path in a.logs:
        m, frames, shell = read(path, plan)
        first = None
        for f in frames[1:]:                                  # the start is the initial condition
            where = f'{path}, frame {f["index"]}'
            f['outside'] = outside(rule, of_log(f, where), where)
            if f['outside'] and first is None:
                first = f['index']
        members[m] = dict(values=plan['members'][m], frames_in_the_log=len(frames) - 1, first_frame_outside_the_rule=first,
                          what_it_broke_there=frames[first]['outside'] if first else [],
                          frames_outside_the_rule=[f['index'] for f in frames[1:] if f['outside']],
                          what_it_breaks_by_frame={f['index']: f['outside'] for f in frames[1:] if f['outside']},
                          steps=[f['steps'] for f in frames[1:]], limited=[f['limited'] for f in frames[1:]],
                          refusals=[f['refusals'] for f in frames[1:]],
                          greatest_speed_over_c0=[float(f['printed']['greatest_speed_over_c0']) for f in frames[1:]],
                          well_G_at_its_last_frame=float(frames[-1]['printed']['well_G']),
                          seconds_here_by_frame=[b['at_seconds'] - c['at_seconds'] for c, b in zip(frames, frames[1:])],
                          seconds_here_at_its_last_frame=frames[-1]['at_seconds'], shell=shell)
    batch = next((b for b in plan['batches'] if set(members) <= set(b)), None)
    if batch is None or sorted(members) != sorted(batch):
        sys.exit(f'the logs are of members {sorted(members)}, which is not one batch of the plan {plan["batches"]}')
    if item['members'] != len(batch):
        sys.exit(f'{a.item} times a batch of {item["members"]}, and the plan\'s batches are of {len(batch)}')

    # What a calm frame takes here, and how long a member that was stopped had been in the frame it did not end.
    fewest = min(min(v['steps']) for v in members.values())
    calm = sorted(s for v in members.values() for s, n, r in zip(v['seconds_here_by_frame'], v['steps'], v['refusals'])
                  if r == 0 and n == fewest)
    a_calm_frame = calm[len(calm) // 2]
    around = [v['shell']['seconds'] - v['seconds_here_at_its_last_frame'] for v in members.values()
              if v['shell'] and v['shell']['exit'] == 0]                       # before the first frame and after the last
    for v in members.values():
        if v['shell'] and v['shell']['exit'] != 0 and around:
            least = v['shell']['seconds'] - v['seconds_here_at_its_last_frame'] - max(around)
            v['stopped_by_hand'] = dict(in_frame=v['frames_in_the_log'] + 1, after_at_least_seconds_in_it=least,
                                        which_is_calm_frames_here=least / a_calm_frame)
    common = min(v['frames_in_the_log'] for v in members.values())
    longest = max(v['frames_in_the_log'] for v in members.values())

    def steps_of(frame, stopped_there):
        """The most steps of the members that take frame `frame` (1-based); None where a log does not say."""
        live = []
        for v in members.values():
            first = v['first_frame_outside_the_rule']
            if stopped_there and first is not None and frame > first:
                continue
            if frame > v['frames_in_the_log']:
                return None
            if stopped_there and frame == first and v['refusals'][frame - 1]:
                return None                                   # the log has the try that was accepted, not the first
            live.append(v['steps'][frame - 1])
        return max(live) if live else 0

    as_it_is = [steps_of(f, False) for f in range(1, longest + 1)]
    if_stopped = [steps_of(f, True) for f in range(1, longest + 1)]
    known = [s for s in as_it_is if s is not None]
    known_stopped = [s for s in if_stopped if s is not None]
    result = dict(
        what='what a batch pays for a member that has left the rule',
        plan=dict(members=plan['members'], batch=batch, rule=rule, frames=plan['configuration']['frames']),
        item=dict(file=os.path.basename(a.item), device=item['provenance']['device'], commit=item['provenance']['commit'],
                  seconds=item['seconds'], steps=max(item['steps']), seconds_a_step_of_the_batch=step_seconds),
        members=members,
        a_calm_frame_here=dict(steps=fewest, seconds=a_calm_frame),
        frames_every_log_has=common,
        the_batch_as_the_code_is=dict(
            steps_by_frame=as_it_is, frames_known=len(known), steps_known=sum(known),
            tries_that_were_refused_in_them=sum(v['refusals'][f] for v in members.values() for f in range(len(known))
                                                if f < v['frames_in_the_log']),
            minutes_on_the_card_for_the_frames_known=sum(known) * step_seconds / 60,
            its_longest_frame_known=dict(frame=1 + as_it_is.index(max(known)), steps=max(known),
                                         minutes_on_the_card=max(known) * step_seconds / 60)),
        the_batch_if_a_member_is_not_advanced_past_its_first_frame_outside_the_rule=dict(
            steps_by_frame=if_stopped, frames_known=len(known_stopped), steps_known=sum(known_stopped),
            minutes_on_the_card_for_the_frames_known=sum(known_stopped) * step_seconds / 60))
    if a.stored:
        result['a_stored_run_by_the_same_rule'] = stored(a.stored, rule)
    with open(a.out, 'w') as fh:
        json.dump(result, fh, indent=1)
    for m, v in sorted(members.items()):
        print(f'member {m} {v["values"]}: {v["frames_in_the_log"]} frames; first outside the rule at frame '
              f'{v["first_frame_outside_the_rule"]} {v["what_it_broke_there"]}; outside at {v["frames_outside_the_rule"]}; '
              f'most steps in a frame {max(v["steps"])}; refused in {[1 + i for i, r in enumerate(v["refusals"]) if r]}; '
              f'limited in {[1 + i for i, n in enumerate(v["limited"]) if n]}')
        if 'stopped_by_hand' in v:
            h = v['stopped_by_hand']
            print(f'    stopped by hand in frame {h["in_frame"]}, after at least {h["after_at_least_seconds_in_it"]} s in it: '
                  f'{h["which_is_calm_frames_here"]:.1f} calm frames of {a_calm_frame} s here')
    b, c = result['the_batch_as_the_code_is'], result['the_batch_if_a_member_is_not_advanced_past_its_first_frame_outside_the_rule']
    print(f'the batch as the code is: {b["steps_known"]} steps in the {b["frames_known"]} frames known, '
          f'{b["minutes_on_the_card_for_the_frames_known"]:.1f} min on {item["provenance"]["device"]}, and '
          f'{b["tries_that_were_refused_in_them"]} tries refused beside them; its longest frame known is frame '
          f'{b["its_longest_frame_known"]["frame"]}, {b["its_longest_frame_known"]["steps"]} steps')
    print(f'with a member stopped after its first frame outside the rule: {c["steps_known"]} steps in the '
          f'{c["frames_known"]} frames known, {c["minutes_on_the_card_for_the_frames_known"]:.1f} min')
    if a.stored:
        s = result['a_stored_run_by_the_same_rule']
        print(f'{s["file"]}: {s["gauss"]} G, {s["frames"]} frames to {s["to_us"]:.1f} us, first outside the rule at frame '
              f'{s["first_frame_outside_the_rule"]}, {s["at_us"]:.1f} us, {s["what_it_broke_there"]}')


if __name__ == '__main__':
    main()
