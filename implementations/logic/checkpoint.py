"""Verifiable checkpoint/resume for exact exploration frontiers.

R6-E4 v2 contract section 2.1 (P0-L): checkpoint/resume binds a paused
exploration to the model digest, the task/domain spec digest, a code
version string, the exploration budget, the processed class set and the
pending frontier. Restore revalidates every binding before continuing and
rejects on any mismatch:

* ``CHANGED_MODEL``  -- model digest, or task/domain spec digest, differs
* ``CHANGED_BUDGET`` -- horizon, depth or state budget differs
* ``CHANGED_CODE``   -- checkpoint was written by a different code version
* ``CORRUPT_STATE``  -- malformed payload, digest mismatch, duplicate
                        states, broken frontier invariant, or states
                        inconsistent with the bound net

Resume continues the exact BFS frontier from the checkpoint; it never
restarts silently. The restored driver exposes ``resumed_from`` metadata
(format, code version, processed/pending counts at save time). The BFS
discipline replicates ``state_classes.explore`` exactly (FIFO order,
transition iteration in sorted id order, identical cutoff rules), so a
resumed run produces the same ``Exploration`` as an uninterrupted one.

The embedded state digest is unkeyed: it makes corruption and casual
tampering evident, it is not a signature. Binding checks and downstream
certificate verification remain the authority.
"""
from collections import deque
from fractions import Fraction
from hashlib import sha256
import json

from .exhaustive_certificate import parse_document
from .state_classes import Exploration, StateClass, Zone, initial_class, successor

CHECKPOINT_FORMAT = 'r6e4-logic-exploration-checkpoint/v1'
CODE_VERSION = 'r6e4-logic-exploration-checkpoint/v1'

_FIELDS = {'format', 'code_version', 'model_digest', 'spec_digest', 'budget',
           'states', 'expanded', 'queue', 'edges', 'cutoffs', 'state_digest'}
_CUTOFF_REASONS = ('max_depth', 'max_states')


class CheckpointError(Exception):
    """Raised when a checkpoint cannot be restored; carries a machine code."""

    def __init__(self, code, reason):
        super().__init__(code + ': ' + reason)
        self.code = code
        self.reason = reason


def _q(value):
    if type(value) not in (int, str, Fraction):
        raise ValueError('times must be exact integers, rational strings, or Fractions')
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError('invalid rational time') from exc


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                             ensure_ascii=False).encode()).hexdigest()


def _normalize_budget(budget):
    if not isinstance(budget, dict) or set(budget) != {'horizon', 'max_depth', 'max_states'}:
        raise ValueError('budget must contain exactly horizon, max_depth, max_states')
    horizon = _q(budget['horizon'])
    if horizon < 0:
        raise ValueError('horizon must be nonnegative')
    max_depth, max_states = budget['max_depth'], budget['max_states']
    if type(max_depth) is not int or max_depth < 0:
        raise ValueError('max_depth must be a nonnegative integer')
    if type(max_states) is not int or max_states < 1:
        raise ValueError('max_states must be a positive integer')
    return {'horizon': horizon, 'max_depth': max_depth, 'max_states': max_states}


def _enabled(marking, transition):
    return all(marking.get(place, 0) >= count for place, count in transition.pre)


def _serialize_state(state):
    return {'marking': [[p, n] for p, n in state.marking],
            'zone': {'clocks': list(state.zone.clocks),
                     'matrix': [[None if v is None else str(v) for v in row]
                                for row in state.zone.matrix]},
            'history': list(state.history),
            'word': list(state.word),
            'faulty': state.faulty}


def _deserialize_state(raw, net):
    try:
        if not isinstance(raw, dict) or set(raw) != {'marking', 'zone', 'history',
                                                     'word', 'faulty'}:
            raise ValueError('state fields')
        raw_marking = raw['marking']
        if not isinstance(raw_marking, list):
            raise ValueError('marking')
        pairs = []
        for item in raw_marking:
            if (not isinstance(item, list) or len(item) != 2
                    or not isinstance(item[0], str) or not item[0]
                    or type(item[1]) is not int or item[1] <= 0):
                raise ValueError('marking entry')
            pairs.append((item[0], item[1]))
        if pairs != sorted(pairs) or len({p for p, _ in pairs}) != len(pairs):
            raise ValueError('marking is not canonical')
        zone_raw = raw['zone']
        if not isinstance(zone_raw, dict) or set(zone_raw) != {'clocks', 'matrix'}:
            raise ValueError('zone')
        clocks = zone_raw['clocks']
        if (not isinstance(clocks, list) or len(clocks) < 2
                or clocks[0] != '0' or clocks[1] != 'time'
                or any(not isinstance(c, str) or not c.startswith('t:') for c in clocks[2:])
                or len(set(clocks)) != len(clocks)):
            raise ValueError('clocks')
        raw_matrix = zone_raw['matrix']
        size = len(clocks)
        if not isinstance(raw_matrix, list) or len(raw_matrix) != size:
            raise ValueError('matrix')
        matrix = []
        for row in raw_matrix:
            if not isinstance(row, list) or len(row) != size:
                raise ValueError('matrix row')
            converted = []
            for value in row:
                if value is None:
                    converted.append(None)
                elif isinstance(value, str):
                    try:
                        converted.append(Fraction(value))
                    except (ValueError, ZeroDivisionError):
                        raise ValueError('matrix entry')
                else:
                    raise ValueError('matrix entry type')
            matrix.append(tuple(converted))
        matrix = tuple(matrix)
        if any(matrix[i][i] != 0 for i in range(size)):
            raise ValueError('matrix diagonal')
        history, word, faulty = raw['history'], raw['word'], raw['faulty']
        if not isinstance(history, list) or any(not isinstance(h, str) for h in history):
            raise ValueError('history')
        if not isinstance(word, list) or any(not isinstance(w, str) for w in word):
            raise ValueError('word')
        if type(faulty) is not bool:
            raise ValueError('faulty')
        state = StateClass(tuple(pairs), Zone(tuple(clocks), matrix),
                           tuple(history), tuple(word), faulty)
    except (TypeError, ValueError) as exc:
        raise CheckpointError('CORRUPT_STATE', 'invalid state entry: ' + str(exc))
    marking = dict(state.marking)
    expected = ('0', 'time') + tuple('t:' + t.id for t in net.transitions
                                     if _enabled(marking, t))
    if state.zone.clocks != expected:
        raise CheckpointError('CORRUPT_STATE', 'state clocks do not match its marking')
    return state


def _parse_saved_budget(raw):
    if not isinstance(raw, dict) or set(raw) != {'horizon', 'max_depth', 'max_states'}:
        raise CheckpointError('CORRUPT_STATE', 'budget fields')
    try:
        return _normalize_budget(raw)
    except ValueError as exc:
        raise CheckpointError('CORRUPT_STATE', 'budget: ' + str(exc))


def _parse_edges(raw, state_count, net):
    ids = {t.id for t in net.transitions}
    if not isinstance(raw, list):
        raise CheckpointError('CORRUPT_STATE', 'edges must be an array')
    edges = []
    for edge in raw:
        if (not isinstance(edge, list) or len(edge) != 3
                or type(edge[0]) is not int or type(edge[2]) is not int
                or not isinstance(edge[1], str) or edge[1] not in ids
                or not 0 <= edge[0] < state_count or not 0 <= edge[2] < state_count):
            raise CheckpointError('CORRUPT_STATE', 'edge entry')
        edges.append((edge[0], edge[1], edge[2]))
    return edges


def _parse_cutoffs(raw, state_count, net):
    ids = {t.id for t in net.transitions}
    if not isinstance(raw, list):
        raise CheckpointError('CORRUPT_STATE', 'cutoffs must be an array')
    cutoffs = []
    for cutoff in raw:
        if (not isinstance(cutoff, list) or len(cutoff) != 3
                or type(cutoff[0]) is not int or not isinstance(cutoff[1], str)
                or cutoff[1] not in ids or cutoff[2] not in _CUTOFF_REASONS
                or not 0 <= cutoff[0] < state_count):
            raise CheckpointError('CORRUPT_STATE', 'cutoff entry')
        cutoffs.append((cutoff[0], cutoff[1], cutoff[2]))
    return cutoffs


class ExplorationDriver:
    """Resumable exact re-implementation of the state_classes.explore BFS."""

    def __init__(self, parsed, budget):
        self._parsed = parsed
        self._budget = budget
        start = initial_class(parsed.net)
        self._states = [start]
        self._index = {start: 0}
        self._queue = deque([0])
        self._edges = []
        self._cutoffs = []
        self._expanded = 0
        self._resumed_from = None

    @classmethod
    def _resume(cls, parsed, budget, states, queue, edges, cutoffs, expanded,
                resumed_from):
        driver = cls.__new__(cls)
        driver._parsed = parsed
        driver._budget = budget
        driver._states = list(states)
        driver._index = {state: i for i, state in enumerate(states)}
        driver._queue = deque(queue)
        driver._edges = list(edges)
        driver._cutoffs = list(cutoffs)
        driver._expanded = expanded
        driver._resumed_from = resumed_from
        return driver

    @property
    def resumed_from(self):
        """Metadata of the checkpoint this driver resumed from, else None."""
        return self._resumed_from

    @property
    def processed(self):
        """Number of classes fully expanded so far."""
        return self._expanded

    @property
    def pending(self):
        """Number of classes waiting on the frontier."""
        return len(self._queue)

    def run(self, max_steps=None):
        """Expand up to max_steps frontier classes; None runs to exhaustion."""
        if max_steps is not None and (type(max_steps) is not int or max_steps < 0):
            raise ValueError('max_steps must be a nonnegative integer or None')
        steps = 0
        while self._queue and (max_steps is None or steps < max_steps):
            self._expand_one()
            steps += 1
        return 'PAUSED' if self._queue else 'COMPLETE'

    def _expand_one(self):
        # Identical discipline to state_classes.explore: FIFO dequeue,
        # transitions in sorted id order, depth cutoff before state cutoff,
        # cutoffs recorded without aborting the loop.
        i = self._queue.popleft()
        state = self._states[i]
        self._expanded += 1
        net = self._parsed.net
        for transition in net.transitions:
            nxt = successor(net, state, transition.id, self._budget['horizon'])
            if nxt is None:
                continue
            if len(state.history) >= self._budget['max_depth']:
                self._cutoffs.append((i, transition.id, 'max_depth'))
                continue
            if nxt not in self._index:
                if len(self._states) >= self._budget['max_states']:
                    self._cutoffs.append((i, transition.id, 'max_states'))
                    continue
                self._index[nxt] = len(self._states)
                self._states.append(nxt)
                self._queue.append(self._index[nxt])
            self._edges.append((i, transition.id, self._index[nxt]))

    def exploration(self):
        """Current snapshot as a state_classes Exploration."""
        return Exploration(tuple(self._states), tuple(self._edges),
                           not self._queue and not self._cutoffs,
                           tuple(self._cutoffs))

    def save(self):
        """Serialize the frontier, bound to model/spec digests, code, budget."""
        payload = {'format': CHECKPOINT_FORMAT,
                   'code_version': CODE_VERSION,
                   'model_digest': self._parsed.model_digest,
                   'spec_digest': self._parsed.spec_digest,
                   'budget': {'horizon': str(self._budget['horizon']),
                              'max_depth': self._budget['max_depth'],
                              'max_states': self._budget['max_states']},
                   'states': [_serialize_state(s) for s in self._states],
                   'expanded': self._expanded,
                   'queue': list(self._queue),
                   'edges': [[i, t, j] for i, t, j in self._edges],
                   'cutoffs': [[i, t, r] for i, t, r in self._cutoffs]}
        payload['state_digest'] = _digest(payload)
        return payload


def start_exploration(net_document, budget):
    """Begin a resumable exploration of the document net under budget."""
    parsed = parse_document(net_document)
    return ExplorationDriver(parsed, _normalize_budget(budget))


def restore(checkpoint, *, net_document, budget, code_version=CODE_VERSION):
    """Restore a checkpoint after revalidating every binding.

    Raises CheckpointError with code CHANGED_MODEL, CHANGED_BUDGET,
    CHANGED_CODE or CORRUPT_STATE on any mismatch; never silently restarts.
    """
    parsed = parse_document(net_document)
    expected_budget = _normalize_budget(budget)
    if not isinstance(checkpoint, dict):
        raise CheckpointError('CORRUPT_STATE', 'checkpoint must be an object')
    if set(checkpoint) != _FIELDS:
        raise CheckpointError('CORRUPT_STATE', 'checkpoint field set mismatch')
    if checkpoint['format'] != CHECKPOINT_FORMAT:
        raise CheckpointError('CORRUPT_STATE', 'unsupported checkpoint format')
    if not isinstance(checkpoint['state_digest'], str):
        raise CheckpointError('CORRUPT_STATE', 'state digest must be a string')
    payload = {key: checkpoint[key] for key in _FIELDS - {'state_digest'}}
    try:
        digest = _digest(payload)
    except (TypeError, ValueError) as exc:
        raise CheckpointError('CORRUPT_STATE', 'payload not serializable: ' + str(exc))
    if checkpoint['state_digest'] != digest:
        raise CheckpointError('CORRUPT_STATE', 'state digest mismatch')
    if checkpoint['code_version'] != code_version:
        raise CheckpointError('CHANGED_CODE',
                              'checkpoint code version %r, expected %r'
                              % (checkpoint['code_version'], code_version))
    if checkpoint['model_digest'] != parsed.model_digest:
        raise CheckpointError('CHANGED_MODEL', 'model digest mismatch')
    if checkpoint['spec_digest'] != parsed.spec_digest:
        raise CheckpointError('CHANGED_MODEL', 'task/domain spec digest mismatch')
    saved_budget = _parse_saved_budget(checkpoint['budget'])
    if saved_budget != expected_budget:
        raise CheckpointError('CHANGED_BUDGET', 'exploration budget mismatch')
    raw_states = checkpoint['states']
    if not isinstance(raw_states, list) or not raw_states:
        raise CheckpointError('CORRUPT_STATE', 'states must be a nonempty array')
    states = [_deserialize_state(raw, parsed.net) for raw in raw_states]
    if states[0] != initial_class(parsed.net):
        raise CheckpointError('CORRUPT_STATE',
                              'exploration does not start at the initial class')
    if len(set(states)) != len(states):
        raise CheckpointError('CORRUPT_STATE', 'duplicate states')
    expanded = checkpoint['expanded']
    if type(expanded) is not int or not 0 <= expanded <= len(states):
        raise CheckpointError('CORRUPT_STATE', 'expanded counter out of range')
    queue = checkpoint['queue']
    if not isinstance(queue, list) or any(type(q) is not int for q in queue):
        raise CheckpointError('CORRUPT_STATE', 'queue must be an integer array')
    if queue != list(range(expanded, len(states))):
        raise CheckpointError('CORRUPT_STATE',
                              'frontier invariant violated: queue must be the '
                              'unexpanded tail of the state list')
    edges = _parse_edges(checkpoint['edges'], len(states), parsed.net)
    cutoffs = _parse_cutoffs(checkpoint['cutoffs'], len(states), parsed.net)
    resumed_from = {'format': CHECKPOINT_FORMAT, 'code_version': code_version,
                    'expanded': expanded, 'pending': len(queue),
                    'states': len(states), 'edges': len(edges),
                    'cutoffs': len(cutoffs)}
    return ExplorationDriver._resume(parsed, expected_budget, states, queue,
                                     edges, cutoffs, expanded, resumed_from)


__all__ = ['CHECKPOINT_FORMAT', 'CODE_VERSION', 'CheckpointError',
           'ExplorationDriver', 'restore', 'start_exploration']
