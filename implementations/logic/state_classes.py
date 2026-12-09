"""Standalone exact age-zone state classes for the frozen strong-time TPN.

No verdict or certificate is produced. Bounds are closed rational intervals;
``None`` denotes infinity. States preserve the complete discrete firing history,
including silent transitions, rather than merging paths by marking and zone.
The global clock is retained so its correlations with transition clocks survive.
"""
from collections import deque
from dataclasses import dataclass
from fractions import Fraction


def _q(value):
    if type(value) not in (int, str, Fraction):
        raise ValueError("times must be exact integers, rational strings, or Fractions")
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("invalid rational time") from exc


def _mark(raw):
    if not isinstance(raw, dict):
        raise ValueError("marking and arcs must be dictionaries")
    if any(not isinstance(p, str) or not p or type(n) is not int or n < 0
           for p, n in raw.items()):
        raise ValueError("invalid place or token count")
    return tuple(sorted((p, n) for p, n in raw.items() if n))


@dataclass(frozen=True)
class Transition:
    id: str
    pre: tuple
    post: tuple
    earliest: Fraction
    latest: object
    label: object = None
    fault: bool = False

    @classmethod
    def make(cls, id, pre, post, earliest, latest, label=None, fault=False):
        if not isinstance(id, str) or not id:
            raise ValueError("transition id must be nonempty")
        if label is not None and (not isinstance(label, str) or not label):
            raise ValueError("label must be None or a nonempty string")
        if type(fault) is not bool:
            raise ValueError("fault must be boolean")
        lo = _q(earliest)
        hi = None if latest is None else _q(latest)
        if lo < 0 or (hi is not None and hi < lo):
            raise ValueError("invalid firing interval")
        return cls(id, _mark(pre), _mark(post), lo, hi, label, fault)


@dataclass(frozen=True)
class Net:
    initial: tuple
    transitions: tuple

    @classmethod
    def make(cls, initial, transitions):
        transitions = tuple(transitions)
        if any(not isinstance(t, Transition) for t in transitions):
            raise ValueError("expected Transition objects")
        if len({t.id for t in transitions}) != len(transitions):
            raise ValueError("duplicate transition id")
        return cls(_mark(initial), tuple(sorted(transitions, key=lambda t: t.id)))


def _enabled(marking, transition):
    m = dict(marking)
    return all(m.get(p, 0) >= n for p, n in transition.pre)


def _fire(marking, transition):
    middle = dict(marking)
    for p, n in transition.pre:
        middle[p] -= n
        if not middle[p]:
            del middle[p]
    after = dict(middle)
    for p, n in transition.post:
        after[p] = after.get(p, 0) + n
    return _mark(middle), _mark(after)


def _close(matrix):
    """Return canonical DBM for x_i - x_j <= matrix[i][j], or None."""
    d = [list(row) for row in matrix]
    n = len(d)
    for k in range(n):
        for i in range(n):
            if d[i][k] is None:
                continue
            for j in range(n):
                if d[k][j] is None:
                    continue
                v = d[i][k] + d[k][j]
                if d[i][j] is None or v < d[i][j]:
                    d[i][j] = v
    if any(d[i][i] < 0 for i in range(n)):
        return None
    return tuple(tuple(row) for row in d)


def _constrain(matrix, i, j, bound):
    """Insert one edge into a closed, feasible DBM in quadratic time."""
    old_bound = matrix[i][j]
    if old_bound is not None and old_bound <= bound:
        return matrix
    reverse = matrix[j][i]
    if reverse is not None and reverse + bound < 0:
        return None
    # Without a negative cycle, a shortest path needs the new edge at most
    # once. Use the original matrix for both sides of that edge.
    column = matrix[j]
    updated = []
    for row in matrix:
        into_edge = row[i]
        if into_edge is None:
            updated.append(row)
            continue
        prefix = into_edge + bound
        values = list(row)
        for target, suffix in enumerate(column):
            if suffix is not None:
                candidate = prefix + suffix
                if values[target] is None or candidate < values[target]:
                    values[target] = candidate
        updated.append(tuple(values))
    return tuple(updated)


@dataclass(frozen=True)
class Zone:
    """Canonical closed DBM. clocks[0] is the zero clock; clocks[1] is time.

    Transition clock names use the prefix 't:' to separate them from time.
    Matrices use None for positive infinity and Fraction for finite entries.
    """
    clocks: tuple
    matrix: tuple

    def bound(self, left, right):
        return self.matrix[self.clocks.index(left)][self.clocks.index(right)]


@dataclass(frozen=True)
class StateClass:
    marking: tuple
    zone: Zone
    history: tuple
    word: tuple
    faulty: bool


def initial_class(net):
    active = tuple(t.id for t in net.transitions if _enabled(net.initial, t))
    clocks = ('0', 'time') + tuple('t:' + x for x in active)
    matrix = tuple(tuple(Fraction(0) for _ in clocks) for _ in clocks)
    return StateClass(net.initial, Zone(clocks, matrix), (), (), False)


def successor(net, state, transition_id, horizon=None):
    """Exact post-firing age zone, including arbitrary legal pre-fire delay.

    Return None for a disabled or temporally infeasible firing. The optional
    horizon is an inclusive bound on absolute firing time.
    """
    by_id = {t.id: t for t in net.transitions}
    if transition_id not in by_id:
        raise ValueError("unknown transition")
    tr = by_id[transition_id]
    before = {t.id for t in net.transitions if _enabled(state.marking, t)}
    if transition_id not in before:
        return None
    clocks = state.zone.clocks
    expected = ('0', 'time') + tuple('t:' + t.id for t in net.transitions if t.id in before)
    if clocks != expected:
        raise ValueError("state clocks do not match enabled transitions")
    if horizon is not None:
        horizon = _q(horizon)
        if horizon < 0:
            raise ValueError("horizon must be nonnegative")
    # Time elapse: all nonzero clocks advance at the same rate. Forget only
    # their individual upper bounds; pairwise differences remain unchanged.
    # Relaxing the whole upper-bound column keeps the matrix closed.
    # An intermediate zero can only lose paths. An unchanged finite
    # destination retains the old triangle inequalities.
    matrix = state.zone.matrix
    d = (matrix[0],) + tuple((None,) + row[1:] for row in matrix[1:])
    for active in net.transitions:
        if active.id in before and active.latest is not None:
            d = _constrain(d, clocks.index('t:' + active.id), 0, active.latest)
            if d is None:
                return None
    if horizon is not None:
        d = _constrain(d, 1, 0, horizon)
        if d is None:
            return None
    d = _constrain(d, 0, clocks.index('t:' + transition_id), -tr.earliest)
    if d is None:
        return None
    middle, after = _fire(state.marking, tr)
    after_enabled = {t.id for t in net.transitions if _enabled(after, t)}
    persistent = {t.id for t in net.transitions
                  if t.id != transition_id and t.id in before
                  and t.id in after_enabled and _enabled(middle, t)}
    new_clocks = ('0', 'time') + tuple('t:' + t.id for t in net.transitions if t.id in after_enabled)
    # Projection of a closed DBM is exact. A reset clock copies zero's row
    # and column, thus preserving correlations with all persistent clocks.
    source = [0, 1] + [clocks.index('t:' + t.id) if t.id in persistent else 0
                       for t in net.transitions if t.id in after_enabled]
    post = tuple(tuple(d[i][j] for j in source) for i in source)
    word = state.word + ((tr.label,) if tr.label is not None else ())
    return StateClass(after, Zone(new_clocks, post), state.history + (tr.id,),
                      word, state.faulty or tr.fault)


@dataclass(frozen=True)
class Exploration:
    states: tuple
    edges: tuple
    complete: bool
    cutoffs: tuple


def explore(net, *, horizon, max_depth, max_states):
    """Explore firing histories within horizon; report every resource cutoff.

    Completeness refers only to the supplied horizon, not unbounded time.
    Full histories are retained, so cyclic nets can exhaust either budget.
    Edges are (source index, transition id, destination index).
    """
    horizon = _q(horizon)
    if horizon < 0 or type(max_depth) is not int or max_depth < 0:
        raise ValueError("invalid horizon or max_depth")
    if type(max_states) is not int or max_states < 1:
        raise ValueError("max_states must be positive")
    states = [initial_class(net)]
    index = {states[0]: 0}
    queue = deque([0])
    edges, cutoffs = [], []
    while queue:
        i = queue.popleft()
        state = states[i]
        for tr in net.transitions:
            nxt = successor(net, state, tr.id, horizon)
            if nxt is None:
                continue
            if len(state.history) >= max_depth:
                cutoffs.append((i, tr.id, 'max_depth'))
                continue
            if nxt not in index:
                if len(states) >= max_states:
                    cutoffs.append((i, tr.id, 'max_states'))
                    continue
                index[nxt] = len(states)
                states.append(nxt)
                queue.append(index[nxt])
            edges.append((i, tr.id, index[nxt]))
    return Exploration(tuple(states), tuple(edges), not cutoffs, tuple(cutoffs))
