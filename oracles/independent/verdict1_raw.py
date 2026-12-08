"""Independent verdict-1 certificate verifier (raw JSON document in, bool out).

R6-E4 rectification item 2.  The review rejected the shared-module verifier
(``implementations/logic/exhaustive_certificate.py:verify_verdict1``) as
complete independence because it re-explores through the same
``state_classes`` primitives as the subject under test.  This module is a
from-scratch re-implementation: it imports NOTHING from ``implementations/``
(standard library only) and shares no code with the subject.

Independent here (fresh code, same mathematics):

* difference-bound-matrix (DBM) representation, closure and projection.
  Sparse ``{(i, j): Fraction}`` storage with ``None``/absent as +infinity,
  clock order ``(origin, sorted transition clocks..., global time LAST)``,
  and queue-free fixpoint relaxation with a negative-cycle pass cap --
  versus the subject's dense tuple matrices ordered ``(zero, time,
  t:-prefixed clocks...)`` with Floyd-Warshall closure and incremental
  constrain-then-close steps.
* the (marking, clock-zone) exploration within the document horizon and
  budget: own BFS, own cutoff bookkeeping, own full-history state identity
  (marking, zone, history, word, fault flag -- histories are never merged).
* first-completion observation-class extraction (replay of each candidate
  history, excluding post-completion continuations) and exact rational
  projection of the completion-time interval.
* the coupled normal/fault feasibility check: direct negative-cycle
  detection (Bellman-Ford relaxation from an implicit super-source) over the
  union of the two closed zones sharing only the origin and the total
  completion time -- versus the subject's union-DBM construction followed by
  a full closure.
* the ruling-A global timed completion-boundary walk (2026-12-02 ruling,
  option A): exploration continues past completion markings, merging only by
  (marking, zone), checking the completion biconditional at every feasible
  firing from a non-complete marking, and producing a sparse replayable
  witness (firing sequence, feasible rational times, source/after markings)
  on violation; budget exhaustion is UNPROVEN, never a certificate.

Shared (by design, not code): the raw JSON document itself, the frozen
mathematical definitions (TeX eq. (logical-verdict), def:task-specification,
def:first-completion), and the certificate wire schema -- field names, the
format/kind/statement/method constants and the digest canonicalisation --
because the artifact under verification must be parsed against the same
schema it claims to follow.  Every digest, count, class, pair and boundary
claim is recomputed from the raw document by the code above; nothing in the
certificate is trusted.

API: ``verify_verdict1_independent(document, certificate)`` returns
``(bool, reasons)`` where ``reasons`` is a list of human-readable strings
(empty on success).  Any mismatch, any unexamined same-word cross-class
pair, any nonzero cutoff, any feasible pair, or an unproven/violated global
completion boundary yields ``False``.
"""
from collections import deque, namedtuple
from fractions import Fraction
from hashlib import sha256
import json

CERTIFICATE_FORMAT = 'r6e4-logic-verdict1-certificate/v1'
VERDICT_1_KIND = 'VERDICT_1_EXHAUSTIVE'
BOUNDARY_METHOD = ('timed (marking, zone) exploration without horizon; every feasible '
                   'firing from a non-complete marking checked against the completion '
                   'biconditional')
VERDICT_1_STATEMENT = (
    'v_L=1: exploration over the declared horizon completed with zero cutoffs; every '
    'same-word normal/fault completion pair is infeasible (empty coupled DBM); the '
    'global timed first-completion boundary is proven; no ambiguity witness exists.')

_CERTIFICATE_KEYS = frozenset({'format', 'kind', 'model_digest', 'spec_digest',
                               'exploration', 'completion_boundary',
                               'observation_classes', 'observation_class_count',
                               'cross_class_pairs', 'cross_pair_count', 'statement'})
_EXPLORATION_KEYS = frozenset({'horizon', 'max_depth', 'max_states', 'classes',
                               'edges', 'cutoffs', 'complete'})
_BOUNDARY_KEYS = frozenset({'status', 'method', 'classes', 'edges'})
_CLASS_KEYS = frozenset({'history', 'word', 'fault', 'completion_time_interval'})
_PAIR_KEYS = frozenset({'word', 'normal_history', 'fault_history', 'normal_interval',
                        'fault_interval', 'coupled_dbm_empty', 'reason'})
_PAIR_REASONS = ('DISJOINT_PROJECTED_INTERVAL', 'EMPTY_COUPLED_DBM')

_Parsed = namedtuple('_Parsed', ['transitions', 'by_id', 'initial', 'fault_ids',
                                 'completion_ids', 'completion_marks', 'L', 'H',
                                 'budget', 'model_digest', 'spec_digest'])
_Transition = namedtuple('_Transition', ['id', 'pre', 'post', 'earliest', 'latest',
                                         'label', 'fault'])
# A state is (marking, clocks, bounds, history, word, faulty).  ``bounds`` is
# the sparse DBM; ``clocks`` names variables 1..k (variable 0 is the origin,
# variable k+1 the global time).  ``marking`` is a canonical sorted tuple.
_State = namedtuple('_State', ['marking', 'clocks', 'bounds', 'history', 'word',
                               'faulty'])
_Record = namedtuple('_Record', ['history', 'word', 'fault', 'interval', 'state'])


def _rational(value):
    if type(value) not in (int, str, Fraction):
        raise ValueError('times must be exact integers, rational strings, or Fractions')
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError('invalid rational time') from exc


def _canonical_map(raw, name, allow_zero):
    if not isinstance(raw, dict):
        raise ValueError(name + ' must be an object')
    out = {}
    for place, count in raw.items():
        if not isinstance(place, str) or not place or type(count) is not int:
            raise ValueError('invalid place or token count in ' + name)
        if count < 0 or (count == 0 and not allow_zero):
            raise ValueError('invalid token count in ' + name)
        if count:
            out[place] = count
    return tuple(sorted(out.items()))


def _id_set(raw, name):
    if (not isinstance(raw, list)
            or any(not isinstance(item, str) or not item for item in raw)
            or len(set(raw)) != len(raw)):
        raise ValueError('invalid transition set: ' + name)
    return frozenset(raw)


def _digest(value):
    blob = json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False).encode('utf-8')
    return sha256(blob).hexdigest()


def _parse(document):
    """Strict parse of the portable four-section document; ValueError on defects."""
    if not isinstance(document, dict):
        raise ValueError('document must be an object')
    for key in ('model', 'task', 'domain', 'budget'):
        if not isinstance(document.get(key), dict):
            raise ValueError('missing or invalid section: ' + key)
    model, task, domain, budget = (document[k] for k in ('model', 'task', 'domain', 'budget'))
    initial = _canonical_map(model.get('initial'), 'initial', allow_zero=True)
    raw_transitions = model.get('transitions')
    if not isinstance(raw_transitions, list):
        raise ValueError('transitions must be an array')
    fault_ids = _id_set(task.get('fault_transitions'), 'fault_transitions')
    completion_ids = _id_set(task.get('completion_transitions'), 'completion_transitions')
    transitions = []
    seen_ids = set()
    for obj in raw_transitions:
        if not isinstance(obj, dict):
            raise ValueError('transition must be an object')
        ident = obj.get('id')
        if not isinstance(ident, str) or not ident or ident in seen_ids:
            raise ValueError('invalid or duplicate transition id')
        seen_ids.add(ident)
        label = obj.get('label')
        if label is not None and (not isinstance(label, str) or not label):
            raise ValueError('label must be None or a nonempty string')
        earliest = _rational(obj.get('earliest'))
        latest = obj.get('latest')
        latest = None if latest is None else _rational(latest)
        if earliest < 0 or (latest is not None and latest < earliest):
            raise ValueError('invalid firing interval')
        pre = _canonical_map(obj.get('pre'), 'pre of ' + ident, allow_zero=True)
        post = _canonical_map(obj.get('post'), 'post of ' + ident, allow_zero=True)
        transitions.append(_Transition(ident, pre, post, earliest, latest, label,
                                       ident in fault_ids))
    transitions.sort(key=lambda item: item.id)
    known = {item.id for item in transitions}
    if not fault_ids <= known:
        raise ValueError('unknown fault transition')
    if not completion_ids <= known:
        raise ValueError('unknown completion transition')
    by_id = {item.id: item for item in transitions}
    if any(by_id[item].label is not None for item in fault_ids):
        raise ValueError('fault transitions must be hidden')
    raw_marks = task.get('completion_markings')
    if not isinstance(raw_marks, list) or not raw_marks:
        raise ValueError('completion markings must be nonempty')
    places = {p for item in transitions for p, _ in item.pre + item.post}
    places.update(p for p, _ in initial)
    marks = set()
    for raw in raw_marks:
        marking = _canonical_map(raw, 'completion marking', allow_zero=True)
        if any(p not in places for p, _ in marking):
            raise ValueError('completion marking references unknown place')
        marks.add(marking)
    if initial in marks:
        raise ValueError('initial marking is complete')
    if task.get('external_completion_time') is not True:
        raise ValueError('external completion time unavailable')
    limit = domain.get('L')
    if type(limit) is not int or limit < 0:
        raise ValueError('L must be a nonnegative integer')
    horizon = _rational(domain.get('H'))
    if horizon <= 0:
        raise ValueError('H must be positive')
    parsed_budget = {}
    for key in ('max_states', 'max_paths', 'max_pairs'):
        value = budget.get(key)
        if type(value) is not int or value <= 0:
            raise ValueError('invalid budget: ' + key)
        parsed_budget[key] = value
    return _Parsed(tuple(transitions), by_id, initial, fault_ids, completion_ids,
                   frozenset(marks), limit, horizon, parsed_budget,
                   _digest(model), _digest({'task': task, 'domain': domain}))


# ---------------------------------------------------------------------------
# Sparse DBM kernel: closure by fixpoint relaxation, projection, feasibility.
# ---------------------------------------------------------------------------

def _closed(bounds, size):
    """All-pairs closure of x_i - x_j <= bounds[(i, j)]; None if infeasible.

    Fixpoint relaxation (Bellman-Ford style over joined edge pairs) instead of
    a Floyd-Warshall triple loop.  A shortest-path improvement still possible
    after ``size`` passes implies a negative cycle, hence emptiness.
    """
    d = {}
    for (i, j), value in bounds.items():
        if value is None:
            continue
        if (i, j) not in d or value < d[(i, j)]:
            d[(i, j)] = value
    for i in range(size):
        if (i, i) not in d or d[(i, i)] > 0:
            d[(i, i)] = Fraction(0)
    if any(d[(i, i)] < 0 for i in range(size)):
        return None
    for _ in range(size):
        changed = False
        snapshot = list(d.items())
        for (i, k), left in snapshot:
            for j in range(size):
                right = d.get((k, j))
                if right is None:
                    continue
                value = left + right
                if (i, j) not in d or value < d[(i, j)]:
                    d[(i, j)] = value
                    changed = True
        if any(d[(i, i)] < 0 for i in range(size)):
            return None
        if not changed:
            return d
    return None


def _time_interval(state):
    """Exact projection of a closed zone onto total completion time."""
    last = len(state.clocks) + 1
    lower = state.bounds.get((0, last))
    upper = state.bounds.get((last, 0))
    return (None if lower is None else -lower, upper)


def _zone_key(state):
    return state.clocks, tuple(sorted(state.bounds.items()))


def _state_key(state):
    return (state.marking, state.clocks, tuple(sorted(state.bounds.items())),
            state.history, state.word, state.faulty)


def _initial_state(parsed):
    enabled = sorted(item.id for item in parsed.transitions
                     if _enabled(parsed.initial, item))
    size = len(enabled) + 2
    bounds = {(i, j): Fraction(0) for i in range(size) for j in range(size)}
    return _State(parsed.initial, tuple(enabled), bounds, (), (), False)


def _enabled(marking, transition):
    tokens = dict(marking)
    return all(tokens.get(place, 0) >= count for place, count in transition.pre)


def _fire_marking(marking, transition):
    tokens = dict(marking)
    for place, count in transition.pre:
        if tokens.get(place, 0) < count:
            raise ValueError('exploration history is not firable on the document net')
        tokens[place] -= count
        if not tokens[place]:
            del tokens[place]
    for place, count in transition.post:
        tokens[place] = tokens.get(place, 0) + count
    return tuple(sorted((place, count) for place, count in tokens.items() if count))


def _successor(parsed, state, transition, horizon):
    """Exact post-firing age zone, or None when disabled/time-infeasible.

    Batch constraint assembly: elapse (forget every nonzero clock's upper
    bound, keep pairwise differences), re-impose enabled deadlines, the
    optional horizon, and the firing earliest bound; one closure decides.
    """
    if not _enabled(state.marking, transition):
        return None
    clocks = state.clocks
    if transition.id not in clocks:
        return None
    size = len(clocks) + 2
    time_var = size - 1
    bounds = dict(state.bounds)
    for i in range(1, size):
        bounds.pop((i, 0), None)

    def tighten(i, j, value):
        # Same mathematics as the subject's constrain step: keep the
        # strongest (smallest) upper bound on x_i - x_j.
        if (i, j) not in bounds or value < bounds[(i, j)]:
            bounds[(i, j)] = value

    index_of = {name: pos + 1 for pos, name in enumerate(clocks)}
    for item in parsed.transitions:
        if item.id in index_of and item.latest is not None:
            tighten(index_of[item.id], 0, item.latest)
    if horizon is not None:
        tighten(time_var, 0, horizon)
    tighten(0, index_of[transition.id], -transition.earliest)
    closed = _closed(bounds, size)
    if closed is None:
        return None
    middle = dict(state.marking)
    for place, count in transition.pre:
        middle[place] -= count
        if not middle[place]:
            del middle[place]
    after_tokens = dict(middle)
    for place, count in transition.post:
        after_tokens[place] = after_tokens.get(place, 0) + count
    after = tuple(sorted((p, n) for p, n in after_tokens.items() if n))
    middle_marking = tuple(sorted((p, n) for p, n in middle.items() if n))
    before_enabled = set(clocks)
    after_enabled = sorted(item.id for item in parsed.transitions
                           if _enabled(after, item))
    persistent = {name for name in after_enabled
                  if name != transition.id and name in before_enabled
                  and _enabled(middle_marking, parsed.by_id[name])}
    new_size = len(after_enabled) + 2
    # New variable layout is (origin, sorted clocks..., global time LAST):
    # origin maps to origin, each persistent clock to its old variable, each
    # newly enabled clock to the origin (reset copies zero's row/column), and
    # the new global-time variable to the old one.
    source_of = [0]
    for name in after_enabled:
        source_of.append(index_of[name] if name in persistent else 0)
    source_of.append(time_var)
    projected = {}
    for new_i in range(new_size):
        for new_j in range(new_size):
            value = closed.get((source_of[new_i], source_of[new_j]))
            if value is not None:
                projected[(new_i, new_j)] = value
    new_bounds = _closed(projected, new_size)
    if new_bounds is None:
        return None
    word = state.word + ((transition.label,) if transition.label is not None else ())
    return _State(after, tuple(after_enabled), new_bounds,
                  state.history + (transition.id,), word,
                  state.faulty or transition.fault)


def _explore(parsed, horizon, max_depth, max_states):
    """BFS over full-history (marking, zone) states within the horizon.

    Returns (states, edges, cutoffs).  Edge and cutoff bookkeeping matches
    the documented budget semantics: a firing past the depth cap or into a
    new state past the state cap is a reported cutoff, never silently dropped.
    """
    start = _initial_state(parsed)
    states = [start]
    index = {_state_key(start): 0}
    queue = deque([0])
    edges = []
    cutoffs = []
    while queue:
        i = queue.popleft()
        state = states[i]
        for transition in parsed.transitions:
            nxt = _successor(parsed, state, transition, horizon)
            if nxt is None:
                continue
            if len(state.history) >= max_depth:
                cutoffs.append((i, transition.id, 'max_depth'))
                continue
            key = _state_key(nxt)
            if key not in index:
                if len(states) >= max_states:
                    cutoffs.append((i, transition.id, 'max_states'))
                    continue
                index[key] = len(states)
                states.append(nxt)
                queue.append(index[key])
            edges.append((i, transition.id, index[key]))
    return states, edges, cutoffs


# ---------------------------------------------------------------------------
# Observation classes, coupled pair feasibility, completion boundary.
# ---------------------------------------------------------------------------

def _observation_classes(parsed, states):
    """First-completion classes with |word| <= L and exact time intervals.

    A completion class whose history reached a completion marking strictly
    before its last firing is a post-completion continuation, not a
    diagnostic record (def:first-completion), and is excluded.
    """
    records = []
    for state in states:
        if state.marking not in parsed.completion_marks or len(state.word) > parsed.L:
            continue
        marking = parsed.initial
        post_completion = False
        for ident in state.history[:-1]:
            marking = _fire_marking(marking, parsed.by_id[ident])
            if marking in parsed.completion_marks:
                post_completion = True
                break
        if post_completion:
            continue
        records.append(_Record(state.history, state.word, state.faulty,
                               _time_interval(state), state))
    return records


def _coupled_feasible(zone_a, zone_b):
    """Feasibility of two closed zones coupled at the origin and total time.

    Transition clocks stay side-specific; only variables 0 (origin) and the
    global-time variable are shared.  Infeasibility of the union is detected
    directly by Bellman-Ford relaxation from an implicit super-source (all
    potentials start at 0): a persisting improvement after a full round count
    (one round per coupled variable) is a negative cycle, i.e. an empty
    coupled polytope.
    """
    size_a = len(zone_a.clocks) + 2
    size_b = len(zone_b.clocks) + 2
    total = size_a + size_b - 2
    time_var = total - 1

    def remap(side_size, offset):
        mapping = [0] * side_size
        mapping[0] = 0
        mapping[side_size - 1] = time_var
        for k in range(1, side_size - 1):
            mapping[k] = offset + k - 1
        return mapping

    edges = []
    map_a = remap(size_a, 1)
    for (i, j), value in zone_a.bounds.items():
        edges.append((map_a[j], map_a[i], value))
    map_b = remap(size_b, size_a - 1)
    for (i, j), value in zone_b.bounds.items():
        edges.append((map_b[j], map_b[i], value))
    potential = [Fraction(0)] * total
    for _ in range(total):
        changed = False
        for source, target, weight in edges:
            candidate = potential[source] + weight
            if potential[target] > candidate:
                potential[target] = candidate
                changed = True
        if not changed:
            return True
    return False


def _disjoint(left, right):
    a_lo, a_hi = left
    b_lo, b_hi = right
    if a_lo is not None and b_hi is not None and a_lo > b_hi:
        return True
    if b_lo is not None and a_hi is not None and b_lo > a_hi:
        return True
    return False


def _pair_analysis(normal, fault):
    """Decide one cross-class pair: feasible, or infeasible with exact reason."""
    feasible = _coupled_feasible(normal.state, fault.state)
    if feasible:
        return {'feasible': True, 'reason': None, 'coupled_dbm_empty': False,
                'normal_interval': normal.interval, 'fault_interval': fault.interval}
    reason = ('DISJOINT_PROJECTED_INTERVAL'
              if _disjoint(normal.interval, fault.interval) else 'EMPTY_COUPLED_DBM')
    return {'feasible': False, 'reason': reason, 'coupled_dbm_empty': True,
            'normal_interval': normal.interval, 'fault_interval': fault.interval}


def _schedule_witness(parsed, sequence):
    """Feasible absolute firing times for one transition sequence (exact).

    Rebuilds the difference constraints along the sequence (monotone time,
    nonnegativity, earliest bounds, enabled deadlines, clock resets tested on
    the intermediate marking) and solves them by Bellman-Ford; the returned
    potentials are shifted so time zero sits at the origin.
    """
    clocks = {item.id: 0 for item in parsed.transitions
              if _enabled(parsed.initial, item)}
    constraints = []
    marking = parsed.initial
    for step, ident in enumerate(sequence, start=1):
        transition = parsed.by_id[ident]
        constraints.append((step, step - 1, Fraction(0)))
        constraints.append((step, 0, Fraction(0)))
        constraints.append((step, clocks[ident], -transition.earliest))
        for other, base in clocks.items():
            upper = parsed.by_id[other].latest
            if upper is not None:
                constraints.append((base, step, upper))
        middle = dict(marking)
        for place, count in transition.pre:
            middle[place] -= count
        after = dict(middle)
        for place, count in transition.post:
            after[place] = after.get(place, 0) + count
        middle_marking = tuple(sorted((p, n) for p, n in middle.items() if n))
        after_marking = tuple(sorted((p, n) for p, n in after.items() if n))
        clocks = {item.id: (clocks[item.id]
                            if item.id != ident and item.id in clocks
                            and _enabled(middle_marking, item) else step)
                  for item in parsed.transitions if _enabled(after_marking, item)}
        marking = after_marking
    size = len(sequence) + 1
    potential = [Fraction(0)] * size
    for _ in range(size):
        changed = False
        for source, target, weight in constraints:
            candidate = potential[source] + weight
            if potential[target] > candidate:
                potential[target] = candidate
                changed = True
        if not changed:
            origin = potential[0]
            return tuple(value - origin for value in potential)
    return None


def _boundary_validation(parsed, max_classes, max_attempts):
    """Ruling-A global timed completion-boundary walk, past completion markings.

    Merging by (marking, zone) only is exact for future feasibility.  Every
    feasible firing whose source marking is not complete must satisfy the
    biconditional (target complete iff the transition is a completion).
    PROVEN only when the merged space exhausts within budget; a violation
    returns a sparse replayable witness; budgets yield UNPROVEN.
    """
    marks = parsed.completion_marks
    completion_ids = parsed.completion_ids
    start = _initial_state(parsed)
    seen = {(_zone_key(start), start.marking)}
    queue = deque([start])
    classes = 1
    attempts = 0
    edges = 0
    while queue:
        state = queue.popleft()
        for transition in parsed.transitions:
            nxt = _successor(parsed, state, transition, None)
            if nxt is None:
                continue
            attempts += 1
            if attempts > max_attempts:
                return {'status': 'UNPROVEN', 'reason': 'PATH_BUDGET',
                        'classes': classes, 'edges': edges}
            if state.marking not in marks and ((nxt.marking in marks)
                                               != (transition.id in completion_ids)):
                sequence = state.history + (transition.id,)
                witness = {'sequence': sequence,
                           'times': _schedule_witness(parsed, sequence),
                           'source_marking': dict(state.marking),
                           'after_marking': dict(nxt.marking)}
                return {'status': 'VIOLATED',
                        'detail': 'transition %r fires from a non-complete marking '
                                  'to a %s marking' % (
                                      transition.id,
                                      'complete' if nxt.marking in marks
                                      else 'non-complete'),
                        'witness': witness}
            edges += 1
            key = (_zone_key(nxt), nxt.marking)
            if key not in seen:
                if len(seen) >= max_classes:
                    return {'status': 'UNPROVEN', 'reason': 'STATE_BUDGET',
                            'classes': classes, 'edges': edges}
                seen.add(key)
                classes += 1
                queue.append(nxt)
    return {'status': 'PROVEN', 'classes': classes, 'edges': edges}


# ---------------------------------------------------------------------------
# Certificate claim comparison.
# ---------------------------------------------------------------------------

def _interval_json(interval):
    lo, hi = interval
    return [None if lo is None else str(lo), None if hi is None else str(hi)]


def _valid_interval_json(value):
    if not isinstance(value, list) or len(value) != 2:
        return False
    for item in value:
        if item is None:
            continue
        if not isinstance(item, str):
            return False
        try:
            Fraction(item)
        except (ValueError, ZeroDivisionError):
            return False
    return True


def _string_list(value):
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _check_classes(certificate, records, reasons):
    if type(certificate['observation_class_count']) is not int \
            or certificate['observation_class_count'] != len(records):
        reasons.append('observation class count mismatch')
        return
    entries = certificate['observation_classes']
    if not isinstance(entries, list):
        reasons.append('malformed certificate: observation classes')
        return
    recomputed = {record.history: record for record in records}
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != _CLASS_KEYS:
            reasons.append('malformed certificate: observation class entry')
            return
        if (_string_list(entry['history']) is False or _string_list(entry['word']) is False
                or type(entry['fault']) is not bool
                or not _valid_interval_json(entry['completion_time_interval'])):
            reasons.append('malformed certificate: observation class entry')
            return
        key = tuple(entry['history'])
        if key in seen:
            reasons.append('duplicate observation class entry')
            return
        seen.add(key)
        record = recomputed.get(key)
        if record is None:
            reasons.append('certificate lists a class outside the independent '
                           'exploration')
            return
        if (entry['word'] != list(record.word) or entry['fault'] is not record.fault
                or entry['completion_time_interval'] != _interval_json(record.interval)):
            reasons.append('observation class evidence mismatch')
            return
    if seen != set(recomputed):
        reasons.append('observation class missing from certificate')


def _check_pairs(certificate, records, reasons):
    groups = {}
    for record in records:
        groups.setdefault(record.word, []).append(record)
    recomputed = {}
    for word, members in groups.items():
        normals = [item for item in members if not item.fault]
        faults = [item for item in members if item.fault]
        for normal in normals:
            for fault in faults:
                analysis = _pair_analysis(normal, fault)
                recomputed[(normal.history, fault.history)] = (word, analysis)
                if analysis['feasible']:
                    reasons.append('cross-class pair is feasible: a common completion '
                                   'time exists; word %r normal_history %r '
                                   'fault_history %r' % (
                                       word, normal.history, fault.history))
    if type(certificate['cross_pair_count']) is not int \
            or certificate['cross_pair_count'] != len(recomputed):
        reasons.append('cross-class pair count mismatch')
        return
    entries = certificate['cross_class_pairs']
    if not isinstance(entries, list):
        reasons.append('malformed certificate: cross-class pairs')
        return
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != _PAIR_KEYS:
            reasons.append('malformed certificate: cross-class pair entry')
            return
        if (_string_list(entry['normal_history']) is False
                or _string_list(entry['fault_history']) is False
                or _string_list(entry['word']) is False
                or type(entry['coupled_dbm_empty']) is not bool
                or entry['reason'] not in _PAIR_REASONS
                or not _valid_interval_json(entry['normal_interval'])
                or not _valid_interval_json(entry['fault_interval'])):
            reasons.append('malformed certificate: cross-class pair entry')
            return
        key = (tuple(entry['normal_history']), tuple(entry['fault_history']))
        if key in seen:
            reasons.append('duplicate cross-class pair entry')
            return
        seen.add(key)
        if key not in recomputed:
            reasons.append('phantom cross-class pair')
            return
        expected_word, analysis = recomputed[key]
        if (entry['word'] != list(expected_word)
                or entry['normal_interval'] != _interval_json(analysis['normal_interval'])
                or entry['fault_interval'] != _interval_json(analysis['fault_interval'])
                or entry['coupled_dbm_empty'] is not analysis['coupled_dbm_empty']
                or entry['reason'] != analysis['reason']):
            reasons.append('pair infeasibility evidence mismatch')
            return
    missing = set(recomputed) - seen
    if missing:
        reasons.append('unexamined cross-class pair: %r' % (sorted(missing)[0],))


def _check_boundary(parsed, certificate, reasons):
    claim = certificate['completion_boundary']
    if not isinstance(claim, dict) or set(claim) != _BOUNDARY_KEYS:
        reasons.append('malformed certificate: completion boundary')
        return
    if claim['status'] != 'PROVEN' or claim['method'] != BOUNDARY_METHOD:
        reasons.append('certificate lacks a proven global completion boundary')
        return
    if type(claim['classes']) is not int or type(claim['edges']) is not int:
        reasons.append('malformed certificate: completion boundary')
        return
    outcome = _boundary_validation(parsed, parsed.budget['max_states'],
                                   parsed.budget['max_paths'])
    if outcome['status'] == 'VIOLATED':
        witness = outcome['witness']
        reasons.append('completion boundary violated: ' + outcome['detail']
                       + '; witness sequence %r times %r source %r after %r' % (
                           list(witness['sequence']),
                           None if witness['times'] is None
                           else [str(t) for t in witness['times']],
                           witness['source_marking'], witness['after_marking']))
        return
    if outcome['status'] != 'PROVEN':
        reasons.append('independent boundary validation incomplete within budget: '
                       + outcome['reason'])
        return
    if claim['classes'] != outcome['classes'] or claim['edges'] != outcome['edges']:
        reasons.append('boundary count mismatch')


def verify_verdict1_independent(document, certificate):
    """Independently verify a verdict-1 certificate against the raw document.

    Every claim is recomputed from the raw JSON document with the fresh DBM,
    exploration, pairing and boundary code above.  Returns ``(bool, reasons)``:
    ``(True, [])`` only when every obligation is discharged; otherwise False
    with every detected mismatch listed.
    """
    try:
        parsed = _parse(document)
    except (KeyError, TypeError, ValueError) as exc:
        return False, ['invalid document: ' + str(exc)]
    if not isinstance(certificate, dict):
        return False, ['certificate must be an object']
    if set(certificate) != _CERTIFICATE_KEYS:
        return False, ['malformed certificate: field set mismatch']
    if certificate['format'] != CERTIFICATE_FORMAT \
            or certificate['kind'] != VERDICT_1_KIND:
        return False, ['unsupported certificate format']
    if certificate['statement'] != VERDICT_1_STATEMENT:
        return False, ['certificate statement mismatch']
    if certificate['model_digest'] != parsed.model_digest:
        return False, ['model digest mismatch']
    if certificate['spec_digest'] != parsed.spec_digest:
        return False, ['task/domain spec digest mismatch']
    claim = certificate['exploration']
    if not isinstance(claim, dict) or set(claim) != _EXPLORATION_KEYS:
        return False, ['malformed certificate: exploration']
    if claim['complete'] is not True or type(claim['cutoffs']) is not int \
            or claim['cutoffs'] != 0:
        return False, ['certificate does not assert a zero-cutoff complete '
                       'exploration']
    if (claim['horizon'] != str(parsed.H)
            or type(claim['max_depth']) is not int
            or claim['max_depth'] != parsed.budget['max_paths']
            or type(claim['max_states']) is not int
            or claim['max_states'] != parsed.budget['max_states']):
        return False, ['certificate exploration parameters do not match the document']
    states, edges, cutoffs = _explore(parsed, parsed.H,
                                      parsed.budget['max_paths'],
                                      parsed.budget['max_states'])
    if cutoffs:
        return False, ['independent re-exploration hit cutoffs; nothing can be '
                       'certified']
    reasons = []
    if type(claim['classes']) is not int or claim['classes'] != len(states):
        reasons.append('class count mismatch')
    if type(claim['edges']) is not int or claim['edges'] != len(edges):
        reasons.append('edge count mismatch')
    try:
        records = _observation_classes(parsed, states)
    except (KeyError, ValueError) as exc:
        return False, ['independent recomputation failed: ' + str(exc)]
    _check_classes(certificate, records, reasons)
    _check_pairs(certificate, records, reasons)
    _check_boundary(parsed, certificate, reasons)
    if reasons:
        return False, reasons
    return True, []


__all__ = ['BOUNDARY_METHOD', 'CERTIFICATE_FORMAT', 'VERDICT_1_KIND',
           'VERDICT_1_STATEMENT', 'verify_verdict1_independent']
