"""Local TCSCG graph checkpoints; synchronization and verdicts are separate."""
from dataclasses import asdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from .state_classes import StateClass, Zone
from .tcscg import Edge, Node, TCSCG, _marks


def encode(value):
    return json.dumps(value, default=str, sort_keys=True, separators=(',', ':')).encode()


def binding(net, horizon, L, marks, ablation, search_order, progress_weights):
    sources = Path(__file__).resolve().parent
    return {'net': asdict(net), 'horizon': str(Fraction(horizon)), 'L': L,
            'completions': sorted(marks), 'ablation': ablation,
            'search_order':search_order, 'progress_weights':sorted(progress_weights),
            'source': {name: sha256((sources/name).read_bytes()).hexdigest()
                       for name in ('tcscg.py','state_classes.py','tcscg_disk.py')}}


def save(path, graph):
    net, horizon, L, marks, ablation, search_order, weights = graph.resume_binding
    data = asdict(graph)
    data.pop('resume_binding')
    payload = encode({'schema':'E4_TCSCG_GRAPH_V3', 'binding':binding(net,horizon,L,marks,ablation,search_order,weights),
                      'graph':data})
    temporary = path.with_suffix('.tmp')
    temporary.write_bytes(sha256(payload).hexdigest().encode() + b'\n' + payload)
    temporary.replace(path)


def zone(raw):
    return Zone(tuple(raw['clocks']), tuple(tuple(Fraction(v) if v is not None else None
                                                   for v in row) for row in raw['matrix']))


def marking(raw):
    return tuple(map(tuple,raw))


def load(path, *, net, horizon, L, completion_markings, ablation=None, search_order='fifo', progress_weights=()):
    signature, payload = path.read_bytes().split(b'\n',1)
    if signature != sha256(payload).hexdigest().encode():
        raise ValueError('checkpoint bytes differ')
    data = json.loads(payload)
    marks = _marks(completion_markings)
    if data['schema'] != 'E4_TCSCG_GRAPH_V3' or encode(data['binding']) != encode(binding(net,horizon,L,marks,ablation,search_order,progress_weights)):
        raise ValueError('checkpoint belongs to a different source, model or observation bound')
    g = data['graph']
    nodes = tuple(Node(marking(n['marking']),zone(n['zone']),tuple(map(tuple,n['histories'])),n['complete'])
                  for n in g['nodes'])
    def states(rows):
        return tuple(StateClass(marking(n['marking']), zone(n['zone']),
                                tuple(n['history']), tuple(n['word']), n['faulty']) for n in rows)

    frontier = states(g['cutoff_successors'])
    return TCSCG(nodes, tuple(Edge(**edge) for edge in g['edges']), g['initial'], tuple(g['completions']),
                 tuple(map(tuple,g['cutoffs'])),g['word_pruned'],g['complete'],
                 tuple((tuple(h),i) for h,i in g['history_index']),frontier,
                 (net,Fraction(horizon),L,frozenset(marks),ablation,search_order,tuple(sorted(tuple(pair) for pair in progress_weights))),
                 tuple(g['resume_budget']),
                 states(g['pending_histories']), g['pending_reason'], g['expanded_histories'],
                 g['enabled_attempts'], g['timed_successors'], g['successor_computations'],
                 tuple(g['first_completion_seconds']),
                 tuple((tuple(history), cursor) for history, cursor in g['partial_history_offsets']),
                 g['deferred_successors'])
