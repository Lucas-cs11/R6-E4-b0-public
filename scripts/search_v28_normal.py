"""Bounded existence search against one independently reviewed fault history."""
import json
from fractions import Fraction
import os
from pathlib import Path
import resource
import signal
import sys
from time import monotonic, process_time

from implementations.logic import engine, state_classes as sc
from implementations.logic.certificate import check_zero
from scripts.review_probability_matrix_v7 import digest, write


def schedule(n, edges):
    """Exact difference-constraint feasibility and a normalized schedule."""
    times = [Fraction(0)] * n
    for _ in range(n):
        changed = False
        for u, v, bound in edges:
            value = times[u] + bound
            if value < times[v]:
                times[v] = value
                changed = True
        if not changed:
            return [time - times[0] for time in times]
    return None


def coupled(normal, fault):
    a, b = len(normal['sequence']), len(fault['sequence'])
    remap = lambda index: index + a if index else 0
    edges = list(normal['constraints'])
    edges.extend((remap(u),remap(v),c) for u,v,c in fault['constraints'])
    edges.extend(((a,a+b,Fraction(0)),(a+b,a,Fraction(0))))
    times = schedule(a+b+1, edges)
    if times is None:
        return None
    return {'common_time':str(times[a]), 'runs':[
        {'sequence':rec['sequence'], 'firing_times':list(map(str, instants)),
         'word':rec['word'], 'fault':is_fault}
        for rec, instants, is_fault in ((normal,times[1:a+1],False),(fault,times[a+1:],True))
    ]}


def search(case, out):
    document = case['request']
    if digest(document) != case['request_sha256']:
        raise ValueError('request differs from v27')
    init, transitions, faults, _, completions, limit, horizon, _, _ = engine._parse(document)
    net = sc.Net.make(init, [sc.Transition.make(t['id'],t['pre'],t['post'],t['lo'],t['hi'],t['label'],t['id'] in faults)
                             for t in transitions])
    by_id = {t.id:t for t in net.transitions}
    fault = engine._record_from_history(init, transitions, faults, case['fault_sequence'], horizon)
    word = tuple(fault['word'])
    if not fault['fault'] or fault['marking'] not in completions or len(word)>limit:
        raise ValueError('archived fault history outside scope')
    weights = case['weights']
    rank = {t.id: sum(weights.get(p,0)*n for p,n in t.post)-sum(weights.get(p,0)*n for p,n in t.pre)
            for t in net.transitions}
    policy = case['caps']
    root = sc.initial_class(net)
    stack = [(root, 0)]
    seen = {(root.marking,root.zone)}
    attempts = expanded = max_depth = blocked = matches = 0
    witness = None
    while stack:
        state, cursor = stack.pop()
        if dict(state.marking) in completions:
            if state.word == word:
                matches += 1
                normal = engine._record_from_history(init, transitions, faults, state.history, horizon)
                witness = coupled(normal, fault)
                write(out/'last_pair.json', {'normal': engine._convert(normal), 'fault':engine._convert(fault),
                                            'same_completion_time_feasible':witness is not None})
                if witness:
                    valid, detail = check_zero(document, witness)
                    write(out/'independent_replay.json', {'valid':valid,'detail':detail,'witness':witness})
                    if not valid:
                        raise ValueError('independent replay refused the candidate pair')
                    break
                if matches >= policy['max_pairs']:
                    break
            continue
        eligible = sorted((by_id[name[2:]] for name in state.zone.clocks[2:] if name[2:] not in faults),
                          key=lambda t:(-rank[t.id],t.id))
        if cursor >= len(eligible):
            continue
        if ((cursor == 0 and expanded >= policy['max_history_expansions'])
                or attempts >= policy['max_successor_attempts']):
            stack.append((state,cursor))
            break
        expanded += cursor == 0
        tr = eligible[cursor]
        attempts += 1
        stack.append((state,cursor+1))
        if tr.label is not None and word[len(state.word):len(state.word)+1] != (tr.label,):
            continue
        nxt = sc.successor(net,state,tr.id,horizon)
        if nxt is None:
            continue
        max_depth = max(max_depth,len(nxt.history))
        key = (nxt.marking,nxt.zone)
        if len(nxt.history)>policy['max_depth'] or (key not in seen and len(seen)>=policy['max_states']):
            blocked += 1
            continue
        seen.add(key)
        stack.append((nxt,0))
    return {'candidate_verdict':0 if witness else 'PERP', 'normal_completions_same_word':matches,
            'fault_history':case['fault_sequence'], 'max_depth':max_depth, 'states':len(seen),
            'attempts':attempts, 'expanded':expanded, 'blocked':blocked, 'pending':len(stack)}


if __name__ == '__main__':
    if (os.getenv('GITHUB_ACTIONS'),os.getenv('GITHUB_RUN_ATTEMPT'),os.getenv('GITHUB_REPOSITORY')) != (
            'true','1','Lucas-cs11/R6-E4-b0-public'):
        raise SystemExit('first hosted attempt required')
    batches = json.loads(Path(sys.argv[1]).read_bytes())
    case = batches[int(sys.argv[2])]
    out = Path(sys.argv[3])
    out.mkdir()
    start, cpu = monotonic(), process_time()
    resource.setrlimit(resource.RLIMIT_CPU,(60,60))
    resource.setrlimit(resource.RLIMIT_AS,(4<<30,4<<30))
    signal.setitimer(signal.ITIMER_REAL,60)
    write(out/'case.json',case)
    result = search(case,out)
    write(out/'result.json', result | {'wall_seconds':monotonic()-start,'cpu_seconds':process_time()-cpu,
                                      'candidate_only':True})
