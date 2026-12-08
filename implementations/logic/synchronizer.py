"""Observation synchronizer over visible labels, with completion-only joining.

Implements the observation synchronizer of the frozen theory
(def:observation-synchronizer, eq:synchronizer-update and
eq:synchronizer-tail-closure) over an exact state-class exploration, and the
completion join of TeX lines 1303-1319: a normal and a fault time axis share
only the time origin and the final completion time theta; intermediate event
timestamps stay independent (never eventwise synchronization).  All
arithmetic is exact rational (Fraction); there are no floats and no verdicts
here.  Every budget exhaustion is reported as an explicit unresolved
frontier, never as a property conclusion.
"""
from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from fractions import Fraction


def difference_closure(nodes, constraints):
    """Canonical all-pairs bounds for x_v - x_u <= c; None when infeasible."""
    d = [[None] * nodes for _ in range(nodes)]
    for i in range(nodes):
        d[i][i] = Fraction(0)
    for u, v, c in constraints:
        if d[u][v] is None or c < d[u][v]:
            d[u][v] = c
    for k in range(nodes):
        for i in range(nodes):
            if d[i][k] is None:
                continue
            for j in range(nodes):
                if d[k][j] is not None:
                    x = d[i][k] + d[k][j]
                    if d[i][j] is None or x < d[i][j]:
                        d[i][j] = x
    return None if any(d[i][i] < 0 for i in range(nodes)) else d


def couple_at_completion(left_constraints, left_events, right_constraints, right_events):
    """Join two independent time axes at the shared final completion time.

    Vertex 0 of each axis is its own time origin; only the two final event
    vertices are identified with the common completion time theta (TeX
    eq:coupled-polytope).  Intermediate events are never equated.  Returns
    (constraints, closure); a None closure means the two axes cannot share a
    completion time.
    """
    if type(left_events) is not int or type(right_events) is not int or left_events < 1 or right_events < 1:
        raise ValueError('each axis needs at least one event')
    n, m = left_events, right_events
    constraints = list(left_constraints)

    def remap(index):
        return 0 if index == 0 else n + index

    constraints.extend((remap(u), remap(v), bound) for u, v, bound in right_constraints)
    constraints.extend([(n, n + m, Fraction(0)), (n + m, n, Fraction(0))])
    return constraints, difference_closure(n + m + 1, constraints)


def edge_map_from_edges(edges, transitions):
    """Build state index -> ((label, is_fault, destination), ...) adjacency."""
    by_id = {t.id: t for t in transitions}
    edge_map = {}
    for source, transition_id, destination in edges:
        tr = by_id[transition_id]
        edge_map.setdefault(source, []).append((tr.label, tr.fault, destination))
    return {source: tuple(outgoing) for source, outgoing in edge_map.items()}


@dataclass(frozen=True)
class SynchronizerResult:
    """Candidate words plus exact component evidence; never a verdict."""
    candidates: tuple
    components: tuple
    configurations: int
    complete: bool
    frontier: tuple
    resume_binding: str = ""


def synchronize(*, edge_map, initial, completions, alphabet, L, max_configurations,
                truncate_completions=True, previous=None, binding_context=None):
    """Enumerate candidate visible words with the two-component synchronizer.

    edge_map maps a state index to its outgoing (label, is_fault,
    destination) edges; label None marks silent edges.  completions holds the
    terminal first-completion state indices; their outgoing edges are
    truncated, which is exactly the TCSCG completion boundary.  A word is a
    candidate when both tail-closure components reach a completion state
    (def:candidate-word, |word| <= L).  ``truncate_completions`` defaults to
    the first-completion semantics; the no-first-completion ablation passes
    False so continuation after a completion marking stays visible.  Components (X_N, X_F) follow
    eq:synchronizer-update: the normal component evolves only over fault-free
    segments; the fault component evolves over arbitrary segments and is
    entered from the normal one when a segment fires the first fault.  On
    configuration-budget exhaustion the search stops with complete=False and
    an explicit frontier entry; no verdict is produced here.
    """
    if type(initial) is not int or initial < 0:
        raise ValueError('initial must be a nonnegative state index')
    if type(L) is not int or L < 0:
        raise ValueError('L must be a nonnegative integer')
    if type(max_configurations) is not int or max_configurations < 1:
        raise ValueError('max_configurations must be positive')
    completions = frozenset(completions)
    alphabet = tuple(alphabet)

    def outgoing(state):
        if truncate_completions and state in completions:
            return ()
        return edge_map.get(state, ())

    def silent_closure(sources):
        normal, faulty, seen = set(), set(), set()
        stack = [(source, False) for source in sources]
        while stack:
            state, faulted = stack.pop()
            if (state, faulted) in seen:
                continue
            seen.add((state, faulted))
            (faulty if faulted else normal).add(state)
            for label, fault, destination in outgoing(state):
                if label is None:
                    stack.append((destination, faulted or fault))
        return normal, faulty

    def step(x_n, x_f, letter):
        cn, cf = silent_closure(x_n)
        next_n, next_f = set(), set()
        for state in cn:
            for label, fault, destination in outgoing(state):
                if label != letter:
                    continue
                (next_f if fault else next_n).add(destination)
        for state in cf:
            for label, fault, destination in outgoing(state):
                if label == letter:
                    next_f.add(destination)
        xfn, xff = silent_closure(x_f)
        for state in xfn | xff:
            for label, fault, destination in outgoing(state):
                if label == letter:
                    next_f.add(destination)
        return next_n, next_f

    def tail(x_n, x_f):
        tail_n, from_n_faulty = silent_closure(x_n)
        xf_n, xf_f = silent_closure(x_f)
        return tail_n, xf_n | xf_f | from_n_faulty

    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    binding = hashlib.sha256(json.dumps(
        [source_hash, sorted(edge_map.items()), initial, sorted(completions), alphabet, L,
         truncate_completions, binding_context], separators=(',', ':')).encode()).hexdigest()

    def configuration(row):
        return tuple(row['word']), frozenset(row['X_N']), frozenset(row['X_F'])

    start = ((), frozenset({initial}), frozenset())
    queue = deque([start])
    seen = {start}
    candidates, components, frontier = [], [], []
    configurations = 0
    if previous is not None:
        if previous.resume_binding != binding or previous.configurations > max_configurations:
            raise ValueError('synchronizer checkpoint binding or budget differs')
        if previous.configurations != len(previous.components):
            raise ValueError('synchronizer checkpoint count differs')
        if previous.complete == bool(previous.frontier) or len(previous.frontier) > 1:
            raise ValueError('synchronizer frontier is inconsistent')
        components = list(previous.components)
        candidates = list(previous.candidates)
        configurations = previous.configurations
        pending = previous.frontier[0]['pending_configurations'] if previous.frontier else []
        queue = deque(map(configuration, pending))
        seen = {configuration(row) for row in components} | set(queue)
        if len(seen) != configurations + len(queue) or start not in seen:
            raise ValueError('synchronizer checkpoint deduplication differs')
    complete = True
    while queue:
        if configurations >= max_configurations:
            complete = False
            frontier.append({'stage': 'observation_synchronizer',
                             'reason': 'CONFIGURATION_BUDGET',
                             'processed': configurations,
                             'pending': len(queue),
                             'pending_configurations': [
                                 {'word': list(word), 'X_N': sorted(x_n), 'X_F': sorted(x_f)}
                                 for word, x_n, x_f in queue]})
            break
        word, x_n, x_f = queue.popleft()
        configurations += 1
        tail_n, tail_f = tail(x_n, x_f)
        components.append({'word': list(word), 'X_N': sorted(x_n), 'X_F': sorted(x_f),
                           'tail_N': sorted(tail_n), 'tail_F': sorted(tail_f)})
        if tail_n & completions and tail_f & completions:
            candidates.append(word)
        if len(word) < L:
            for letter in alphabet:
                next_n, next_f = step(x_n, x_f, letter)
                # No history can extend an empty pair of state sets.
                if not next_n and not next_f:
                    continue
                nxt = (word + (letter,), frozenset(next_n), frozenset(next_f))
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
    return SynchronizerResult(tuple(candidates), tuple(components), configurations,
                              complete, tuple(frontier), binding)

def save_synchronizer(path, result):
    """Atomically store an integrity-checked synchronization checkpoint."""
    payload = json.dumps(asdict(result), sort_keys=True, separators=(',', ':')).encode()
    tmp = path.with_suffix('.tmp')
    tmp.write_bytes(hashlib.sha256(payload).hexdigest().encode() + b'\n' + payload)
    tmp.replace(path)


def load_synchronizer(path):
    claimed, payload = path.read_bytes().split(b'\n', 1)
    if hashlib.sha256(payload).hexdigest().encode() != claimed:
        raise ValueError('synchronizer checkpoint checksum differs')
    data = json.loads(payload)
    return SynchronizerResult(tuple(map(tuple, data['candidates'])), tuple(data['components']),
                              data['configurations'], data['complete'], tuple(data['frontier']),
                              data['resume_binding'])
