"""Check inductive place invariants proving Definition 6 on frozen RMT assets."""
from collections import Counter, defaultdict
import csv
import fcntl
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path
import re
import subprocess
import sys

from scripts.review_probability_matrix_v7 import LOCK, write

MARKER = 'task_done_place'
WIP = 'p_wip_capacity'
FINISH = 't_task_done'


def prove(model):
    places = set(model['places'])
    transitions = model['transitions']
    initial = model['initial_marking']
    membership, parts, configs, capacities = defaultdict(set), set(), defaultdict(list), {}
    membership[WIP].add(('wip',0))
    for place in places - {WIP, MARKER}:
        part = re.fullmatch(r'p(\d+)_(ready|done|op\d+_(?:start|end|(?:at|fault)_m\d+_cfg\d+))', place)
        resource = re.fullmatch(r'p_machine_(\d+)_(cap|cfg_\d+)', place)
        if part:
            j, stage = part.groups()
            parts.add(j)
            membership[place].add(('part',j))
            if stage not in ('ready','done'):
                membership[place].add(('wip',0))
            active = re.search(r'_m(\d+)_cfg\d+$', stage)
            if active:
                for kind in ('cap','cfg'):
                    membership[place].add((kind,active[1]))
        elif resource:
            k, kind = resource.groups()
            if kind == 'cap':
                capacities[k] = place
                membership[place].add(('cap',k))
            else:
                configs[k].append(place)
                membership[place].add(('cfg',k))
        else:
            raise ValueError('unclassified place: '+place)
    if not parts or not {MARKER,WIP} <= places or set(configs) != set(capacities):
        raise ValueError('incomplete place partition')
    done = {'p'+j+'_done' for j in parts}
    if not done <= places or set(initial) - places or initial.get(MARKER,0) or any(
            type(n) is not int or n < 0 for n in initial.values()):
        raise ValueError('invalid initial marking or part partition')
    totals = Counter()
    for place,n in initial.items():
        for key in membership[place]:
            totals[key] += n
    if any(totals['part',j] != 1 for j in parts) or any(totals['cfg',k] != 1 for k in configs):
        raise ValueError('part or configuration token is not initially unique')
    inputs, outputs = defaultdict(Counter), defaultdict(Counter)
    for a,b in model['arcs']:
        if a in places and b in transitions:
            inputs[b][a] += 1
        elif b in places and a in transitions:
            outputs[a][b] += 1
        else:
            raise ValueError('arc outside place/transition partition')
    if inputs[FINISH] != Counter(dict.fromkeys(done,1)) or outputs[FINISH] != {MARKER:1}:
        raise ValueError('unexpected final transition')
    for t, data in transitions.items():
        lo, hi = map(Fraction,data['interval'])
        if not 0 <= lo <= hi or data['is_fault'] and data['label'] not in ('',None):
            raise ValueError('invalid timing or visible fault')
        if t == FINISH:
            continue
        if MARKER in inputs[t] or MARKER in outputs[t] or not any(
                any(key[0]=='part' for key in membership[p]) for p in inputs[t]):
            raise ValueError('nonfinal transition bypasses part control or alters the completion marker')
        change = Counter()
        for sign, arcs in [(-1,inputs[t]),(1,outputs[t])]:
            for place,n in arcs.items():
                for key in membership[place]:
                    change[key] += sign*n
        if any(change.values()):
            raise ValueError('transition violates a place invariant: '+t)
    # When FINISH is enabled all part tokens are in their done places.
    # No part occupies WIP or a machine; resource totals therefore determine
    # the entire postmarking, up to one configuration selector per machine.
    base = {MARKER:1, WIP:totals['wip',0], **{place:totals['cap',k] for k,place in capacities.items()}}
    expected = {tuple(sorted((p,n) for p,n in (base | dict.fromkeys(choice,1)).items() if n))
                for choice in itertools.product(*configs.values())}
    actual = [tuple(sorted(map(tuple, marking))) for marking in model['completion_markings']]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError('declared completion markings differ from invariant consequence')


def main(root, out):
    seen, errors = set(), []
    with (root/'config_index.csv').open(newline='') as rows:
        for row in csv.DictReader(rows):
            key = row['model_sha256']
            if not key or key in seen:
                continue
            seen.add(key)
            try:
                data = (root/row['model_path']).read_bytes()
                if hashlib.sha256(data).hexdigest() != key:
                    raise ValueError('model bytes differ')
                prove(json.loads(data))
            except (ValueError, KeyError, TypeError) as exc:
                errors.append({'model_sha256':key,'example_config':row['candidate_id'],'reason':str(exc)})
    write(out, {'method':'inductive place invariants over all untimed reachable markings, hence all timed markings',
                'commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                'models_examined':len(seen),'definition6_proved':len(seen)-len(errors),
                'failures':errors,'formal_units':0})
    if len(seen) != 85024 or errors:
        raise SystemExit(1)


if __name__ == '__main__':
    with LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main(Path(sys.argv[1]),Path(sys.argv[2]))
