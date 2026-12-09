"""Bounded exact-history, state-class and TCSCG candidates for E4 logic.

Three explicit exploration mechanisms, dispatched only by the budget keys
``engine`` / ``ablation`` and never silently:

* ``history`` (explicit reference only: ``engine='history'`` or
  ``reference_engine='history'``, never an S/E cell): the original bounded
  full-history enumerator with exact rational difference constraints.  It is
  kept as a reference implementation for cross-checking, so it is always
  reported through ``mechanism['reference_engine']`` and never through
  ``mechanism['ablation']``.
* ``state_class`` (ablations S1E1/S1E0): first-completion-truncated exact
  age-zone state classes built through state_classes.successor, plus the
  observation synchronizer from synchronizer.py for candidate words.
* ``tcscg`` (ablations S1E1/S1E0/S0E1/S0E0): the explicit task-completion
  state-class graph from tcscg.build (class nodes retain every firing
  history), then the same synchronizer / pair / verdict pipeline.  Ruling A6
  (reports/rulings/A6_s0_cell.md): S0 and S1 share this exploration base; the
  S bit only switches the synchronizer / candidate-word filter on or off.  A
  synchronizer-disabled cell generates no candidate words and applies no
  same-word coupling restriction: it considers every normal/fault completion
  record pair, but a pair whose two runs expose different visible words is
  not a critical pair at all (ruling A6-b), not a failed replay, so it is
  skipped and scanning continues; only same-word pairs are handed to the
  coupled check and strict replay.  The cell still returns 0/1/PERP with a
  full frontier.  The explicit
  graph is the primary exploration; the reviewed state-class run is kept as
  a cross-engine gate (see below).

Input validity (2026-12-02 ruling A, reports/v2_evidence/
theory_ruling_boundary_20261202.md): before any dispatch, a global timed
completion-boundary validation explores feasible firing histories through
completion markings using this module's own Floyd-closure DBM (independent of
the oracles' Bellman-Ford and vertex enumeration).  A reachable violating
firing returns input_status INVALID_MODEL with a replayable witness; a budget
cutoff returns VALIDITY_UNRESOLVED with math_verdict None (never
PERP-as-validity, never valid); only a PROVEN boundary lets the diagnostic
mechanisms run, unchanged and first-completion truncated per ruling yi.

Verdicts: 0 only with a replayed witness; 1 only on the class-graph path when
exploration has no cutoffs, the completion boundary is PROVEN, every
candidate pair was examined (non-pairs skipped, invalid pairs recorded) and
none formed a valid pair, and (when the S bit is on) the synchronizer is
complete; otherwise PERP.  Absence of a witness never implies 1.  The
explicit history reference keeps its documented never-1 behaviour.  A state-class verdict 1 additionally carries an
``independent_crosscheck`` field: the canonical verdict-1 certificate (built
through exhaustive_certificate from the document-parameter exploration) is
handed to the stdlib-only independent verifier
``oracles/independent/verdict1_raw.verify_verdict1_independent``, which
recomputes every claim from the raw document and holds a veto -- disagreement
downgrades the result to PERP with CROSSCHECK_DISAGREE and the verifier's
reasons in U_L.  When the independent certificate is unavailable (the oracle
module cannot be imported, or the oracle pipeline raises: ValueError,
TypeError, KeyError, ...), degradation is not certification: the exhausted
exploration survives only as a candidate (``candidate_verdict = 1``,
``candidate_status = 'INDEPENDENT_CROSSCHECK_UNAVAILABLE'``) while the formal
result is PERP/PERP/INCOMPLETE with ``independent_crosscheck =
'CROSSCHECK_UNAVAILABLE'`` and a matching U_L stage entry; an oracle
exception additionally records CROSSCHECK_ERROR with the concrete exception.
Only an explicit independent AGREE may stand as a formal 1.

A ``tcscg`` selection emits the same verdict/evidence contract as
``state_class`` and additionally runs the reviewed state-class path as a
cross-engine reference.  ``cross_engine.status`` is ``AGREE`` or
``DISAGREE``; a disagreement is never resolved by silently preferring one
engine.  It is reported as ``ENGINE_VERDICT_DISAGREE`` in U_L, both candidate
verdicts are preserved, and the formal result is demoted to
PERP/PERP/INCOMPLETE.  As with every path, a TCSCG exhaustion is still only a
*candidate* verdict 1 until the independent certificate gate returns AGREE:
TCSCG naming does not replace certification, and an external coupled-LP
solver remains NOT_IMPLEMENTED.  The crosscheck is a veto check, not evidence
certification, and no result here is a signed release.
"""
from collections import deque
from fractions import Fraction
from hashlib import sha256
from itertools import product
from time import monotonic, process_time
import importlib
import json

from .pair_checkpoint import InvalidPairCheckpoint


def _rational(value):
    if type(value) not in (int, str):
        raise ValueError('time must be an integer or exact rational string')
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError('invalid rational') from exc


def _hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def _marking(raw, *, positive=False):
    if not isinstance(raw, dict):
        raise ValueError('marking or arc must be an object')
    result = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k or type(v) is not int or v < (1 if positive else 0):
            raise ValueError('invalid place or token count')
        if v:
            result[k] = v
    return result


def _enabled(mark, transition):
    return all(mark.get(p, 0) >= n for p, n in transition['pre'].items())


def _fire(mark, transition):
    middle = dict(mark)
    for p, n in transition['pre'].items():
        middle[p] -= n
        if not middle[p]:
            del middle[p]
    after = dict(middle)
    for p, n in transition['post'].items():
        after[p] = after.get(p, 0) + n
    return middle, after


def _closure(nodes, constraints):
    """Canonical difference bounds for x_v-x_u<=c via finite Floyd closure.

    Search budgets bound graph/history/pair enumeration outside this exact
    operation. Each call has at most nodes ** 3 update positions.
    """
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


def _s(v):
    return str(v)


def _couple(left, right):
    """Build and close two path DBMs sharing only zero and final time.

    Vertices 1..n are the left events, n+1..n+m the right events;
    vertex 0 is the shared time origin.  Equality edges connect just the
    two final events.  The returned constraints are a replayable rational LP
    instance, not an assertion of graph or history completeness.
    """
    n, m = len(left['sequence']), len(right['sequence'])
    constraints = list(left['constraints'])
    def remap(index):
        return 0 if index == 0 else n + index
    constraints.extend((remap(u), remap(v), bound)
                       for u, v, bound in right['constraints'])
    constraints.extend([(n, n + m, Fraction(0)), (n + m, n, Fraction(0))])
    return constraints, _closure(n + m + 1, constraints)


def _parse(document):
    if not isinstance(document, dict):
        raise ValueError('input must be an object')
    m, t, domain, budget = (document[k] for k in ('model', 'task', 'domain', 'budget'))
    if any(not isinstance(x, dict) for x in (m, t, domain, budget)):
        raise ValueError('input sections must be objects')
    initial = _marking(m['initial'])
    if not isinstance(m['transitions'], list):
        raise ValueError('transitions must be an array')
    transitions = []
    for obj in m['transitions']:
        if not isinstance(obj, dict):
            raise ValueError('transition must be an object')
        ident, label = obj['id'], obj['label']
        if not isinstance(ident, str) or not ident or (label is not None and (not isinstance(label, str) or not label)):
            raise ValueError('invalid transition id or label')
        lo = _rational(obj['earliest'])
        hi = None if obj['latest'] is None else _rational(obj['latest'])
        if lo < 0 or (hi is not None and hi < lo):
            raise ValueError('invalid firing interval')
        transitions.append(dict(id=ident, label=label, pre=_marking(obj['pre'], positive=True),
                                post=_marking(obj['post'], positive=True), lo=lo, hi=hi))
    ids = {x['id'] for x in transitions}
    if len(ids) != len(transitions):
        raise ValueError('duplicate transition id')
    for key in ('fault_transitions', 'completion_transitions'):
        if not isinstance(t[key], list) or any(not isinstance(x, str) for x in t[key]) or len(set(t[key])) != len(t[key]) or not set(t[key]) <= ids:
            raise ValueError('invalid transition set: ' + key)
    faults, completions = set(t['fault_transitions']), set(t['completion_transitions'])
    if any(x['id'] in faults and x['label'] is not None for x in transitions):
        raise ValueError('fault transitions must be hidden')
    if not isinstance(t['completion_markings'], list) or not t['completion_markings']:
        raise ValueError('completion markings must be nonempty')
    marks = [_marking(x) for x in t['completion_markings']]
    if initial in marks:
        raise ValueError('initial marking is complete')
    if type(t['external_completion_time']) is not bool:
        raise ValueError('external_completion_time must be boolean')
    if type(domain['L']) is not int or domain['L'] < 0:
        raise ValueError('L must be a nonnegative integer')
    H = _rational(domain['H'])
    if H <= 0:
        raise ValueError('H must be positive')
    for key in ('max_states', 'max_paths', 'max_pairs'):
        if type(budget[key]) is not int or budget[key] <= 0:
            raise ValueError('invalid budget: ' + key)
    for key in ('max_history_expansions', 'max_successor_attempts'):
        if key in budget and (type(budget[key]) is not int or budget[key] <= 0):
            raise ValueError('invalid budget: ' + key)
    engine_key = budget.get('engine')
    if engine_key is not None and engine_key not in ('history', 'state_class', 'tcscg'):
        raise ValueError('invalid budget engine')
    ablation = budget.get('ablation')
    if ablation is not None and ablation not in ('S1E1', 'S1E0', 'S0E1', 'S0E0'):
        raise ValueError('invalid budget ablation')
    reference_engine = budget.get('reference_engine')
    if reference_engine is not None and reference_engine != 'history':
        raise ValueError('invalid budget reference_engine')
    if 'max_depth' in budget and (type(budget['max_depth']) is not int or budget['max_depth'] < 0):
        raise ValueError('invalid budget: max_depth')
    if 'max_configurations' in budget and (type(budget['max_configurations']) is not int or budget['max_configurations'] <= 0):
        raise ValueError('invalid budget: max_configurations')
    # Ruling A6 (reports/rulings/A6_s0_cell.md): the S bit only enables or
    # disables the observation-synchronizer / candidate-word filter.  It never
    # swaps the exploration base.  S0E1/S0E0 therefore run the same state-class
    # graph as S1 (the explicit TCSCG), with the synchronizer switched off.
    reference = engine_key == 'history' or reference_engine == 'history'
    if reference:
        # History enumeration is reachable only as an explicit reference
        # implementation for cross-checking; it is no longer an S0 cell.
        if ablation is not None:
            raise ValueError('budget engine and ablation disagree')
        engine_key = 'history'
    elif ablation is None:
        if engine_key is None:
            # Back-compatible default request: the history reference path.
            engine_key = 'history'
        else:
            engine_key = 'tcscg' if engine_key == 'tcscg' else 'state_class'
            ablation = 'S1E1'
    else:
        implied_engine = 'tcscg' if ablation.startswith('S0') or engine_key == 'tcscg' else 'state_class'
        if engine_key is not None and engine_key != implied_engine:
            raise ValueError('budget engine and ablation disagree')
        engine_key = implied_engine
    state_class = engine_key in ('state_class', 'tcscg')
    synchronizer = state_class and ablation is not None and ablation.startswith('S1')
    mechanism = {'ablation': ablation,
                 'engine': engine_key,
                 'reference_engine': 'history' if engine_key == 'history' else None,
                 'state_class_exploration': state_class,
                 'tcscg_exploration': engine_key == 'tcscg',
                 'synchronizer': synchronizer,
                 'envelope_pruning': ablation is not None and ablation.endswith('E1'),
                 'max_depth': budget.get('max_depth', budget['max_states']),
                 'max_depth_source': 'budget' if 'max_depth' in budget else 'derived_from_max_states',
                 'max_configurations': budget.get('max_configurations', budget['max_states']),
                 'max_configurations_source': 'budget' if 'max_configurations' in budget else 'derived_from_max_states',
                 'not_implemented': ['external_coupled_lp_solver']}
    return initial, transitions, faults, completions, marks, domain['L'], H, budget, mechanism


def _timed_boundary(initial, transitions, completions, marks, budget, mechanism):
    """Global timed completion-boundary validation (2026-12-02 ruling A).

    Explores feasible timed firing histories through completion markings;
    validity never truncates at the first completion (frozen TeX
    def:task-specification, lines 625-634: the biconditional quantifies over
    every reachable non-completion marking, so exploration must pass through
    completion markings while the check itself applies only to firings whose
    source is not complete).  Every explored history carries its exact
    rational difference constraints; feasibility and witness times come from
    this module's own Floyd-closure DBM (_closure), algorithmically distinct
    from the oracles' Bellman-Ford and vertex enumeration.  No L/H cutoff
    applies to validity.  Clocks persist exactly as in the history path:
    through the consumed-token middle marking.

    Returns (status, evidence): 'INVALID_MODEL' with a replayable witness on
    a reachable violating firing; 'VALIDITY_UNRESOLVED' when a state, path or
    depth budget leaves feasible histories unexplored; otherwise 'PROVEN'.
    """
    method = ('global timed firing-history exploration; feasibility and witness '
              'times via this module\'s Floyd-closure DBM; no L/H cutoff')
    done = {tuple(sorted(m.items())) for m in marks}

    def key(marking):
        return tuple(sorted(marking.items()))

    def zone_key(closure_matrix, ref_node, clocks_map):
        verts = [ref_node] + [clocks_map[tid] for tid in sorted(clocks_map)]
        return tuple(tuple(closure_matrix[u][v] for v in verts) for u in verts)

    root_clocks = {tr['id']: 0 for tr in transitions if _enabled(initial, tr)}
    root_zone = tuple(tuple(Fraction(0) for _ in range(1 + len(root_clocks)))
                      for _ in range(1 + len(root_clocks)))
    queue = deque([(initial, root_clocks, [], [])])
    seen = {key(initial)}
    seen_states = {(key(initial), root_zone)}
    states = paths = 0
    pending = []
    while queue:
        if states >= budget['max_states']:
            pending.append({'reason': 'STATE_BUDGET', 'scope': 'BOUNDARY',
                            'sequence': list(queue[0][2])})
            break
        marking, clocks, sequence, constraints = queue.popleft()
        states += 1
        firable = [tr for tr in transitions if tr['id'] in clocks]
        for tr in firable:
            fired = sequence + [tr['id']]
            if len(fired) > mechanism['max_depth']:
                pending.append({'reason': 'DEPTH_BUDGET', 'scope': 'BOUNDARY',
                                'sequence': fired})
                continue
            if paths >= budget['max_paths']:
                pending.append({'reason': 'PATH_BUDGET', 'scope': 'BOUNDARY',
                                'sequence': fired})
                continue
            paths += 1
            # x_i >= x_(i-1); fired-transition earliest bound; every enabled
            # latest bound.  No horizon edge: validity is not H-bounded.
            n = len(fired)
            stepped = constraints + [(n, n - 1, Fraction(0)),
                                     (n, clocks[tr['id']], -tr['lo'])]
            for active_tr in firable:
                if active_tr['hi'] is not None:
                    stepped.append((clocks[active_tr['id']], n, active_tr['hi']))
            try:
                closure = _closure(n + 1, stepped)
            except TimeoutError:
                pending.append({'reason': 'CLOSURE_BUDGET', 'scope': 'BOUNDARY',
                                'sequence': fired})
                return 'UNPROVEN', {'method': method, 'status': 'UNPROVEN',
                                    'reason': 'CLOSURE_BUDGET',
                                    'markings': len(seen), 'states': states,
                                    'paths': paths, 'pending': pending}
            if closure is None:
                continue
            middle, after = _fire(marking, tr)
            if key(marking) not in done and (key(after) in done) != (tr['id'] in completions):
                times = [-closure[j][0] for j in range(n + 1)]
                witness = {'sequence': fired,
                           'firing_times': [_s(x) for x in times[1:]],
                           'constraints': _serial_constraints(stepped),
                           'source_marking': dict(marking),
                           'middle_marking': dict(middle),
                           'after_marking': dict(after),
                           'transition': tr['id']}
                return 'INVALID_MODEL', {'method': method, 'status': 'INVALID_MODEL',
                                         'reason': 'REACHABLE_COMPLETION_BOUNDARY_MISMATCH',
                                         'markings': len(seen), 'states': states,
                                         'paths': paths, 'witness': witness}
            following = {}
            for other in transitions:
                if _enabled(after, other):
                    persists = (other['id'] != tr['id'] and other['id'] in clocks
                                and _enabled(middle, other))
                    following[other['id']] = clocks[other['id']] if persists else n
            after_key = key(after)
            seen.add(after_key)
            state_key = (after_key, zone_key(closure, n, following))
            if state_key not in seen_states:
                seen_states.add(state_key)
                queue.append((after, following, fired, stepped))
    evidence = {'method': method, 'markings': len(seen), 'states': states, 'paths': paths}
    if pending:
        evidence.update(status='VALIDITY_UNRESOLVED', pending=pending)
        return 'VALIDITY_UNRESOLVED', evidence
    evidence['status'] = 'PROVEN'
    return 'PROVEN', evidence


def _serial_constraints(constraints):
    return [[a, b, _s(c)] for a, b, c in constraints]


def _convert(obj):
    if isinstance(obj, Fraction):
        return _s(obj)
    if isinstance(obj, dict):
        return {k: _convert(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_convert(v) for v in obj]
    return obj


def _replay_pair(runs, common_time, initial, transitions, faults, completions, marks, L, H):
    """Check concrete original-net runs independently of generated DBMs."""
    by_id = {tr['id']: tr for tr in transitions}
    observed = []
    for run in runs:
        mark = dict(initial)
        clocks = {tr['id']: Fraction(0) for tr in transitions if _enabled(mark, tr)}
        previous = Fraction(0)
        word, faulty = [], False
        if len(run['sequence']) != len(run['firing_times']) or not run['sequence']:
            return False
        for index, (ident, raw_time) in enumerate(zip(run['sequence'], run['firing_times'])):
            tr = by_id.get(ident)
            now = _rational(raw_time)
            if tr is None or ident not in clocks or now < previous or now > H:
                return False
            if any(active['hi'] is not None and now - clocks[active['id']] > active['hi']
                   for active in transitions if active['id'] in clocks):
                return False
            if now - clocks[ident] < tr['lo']:
                return False
            middle, after = _fire(mark, tr)
            final = index == len(run['sequence']) - 1
            if (after in marks) != final or (ident in completions) != final:
                return False
            if tr['label'] is not None:
                word.append(tr['label'])
            faulty = faulty or ident in faults
            clocks = {other['id']: (clocks[other['id']] if other['id'] != ident
                      and other['id'] in clocks and _enabled(middle, other) else now)
                      for other in transitions if _enabled(after, other)}
            mark, previous = after, now
        if previous != common_time or len(word) > L or word != run['word'] or faulty != run['fault']:
            return False
        observed.append((word, faulty))
    return len(observed) == 2 and observed[0][0] == observed[1][0] and observed[0][1] != observed[1][1]


def _total_time_envelope(record):
    """Exact closed projection of one record's total completion time."""
    n = len(record['sequence'])
    closure = _closure(n + 1, record['constraints'])
    return -closure[n][0], closure[0][n]


def _record_from_history(initial, transitions, faults, history, H):
    """Rebuild one firing history's exact per-event constraint record.

    This is the history path's incremental construction applied to a replayed
    history: elapsed-time order, horizon, fired-transition earliest bound,
    every enabled latest bound, and clock persistence through the
    consumed-token intermediate marking.
    """
    by_id = {tr['id']: tr for tr in transitions}
    mark = dict(initial)
    clocks = {tr['id']: 0 for tr in transitions if _enabled(mark, tr)}
    constraints, markings, clock_events = [], [dict(mark)], []
    sequence, word, faulty = [], [], False
    for i, ident in enumerate(history, 1):
        tr = by_id[ident]
        enabled_before = [other for other in transitions if other['id'] in clocks]
        if tr['label'] is not None:
            word = word + [tr['label']]
        constraints = constraints + [(i, i - 1, Fraction(0)), (0, i, H), (i, clocks[ident], -tr['lo'])]
        for active in enabled_before:
            if active['hi'] is not None:
                constraints.append((clocks[active['id']], i, active['hi']))
        middle, after = _fire(mark, tr)
        following = {}
        for other in transitions:
            if _enabled(after, other):
                persists = other['id'] != ident and other['id'] in clocks and _enabled(middle, other)
                following[other['id']] = clocks[other['id']] if persists else i
        clock_events.append({'before': clocks, 'middle': middle, 'after': following})
        markings.append(after)
        sequence.append(ident)
        faulty = faulty or ident in faults
        mark, clocks = after, following
    return {'marking': mark, 'clocks': clocks, 'sequence': sequence, 'word': word,
            'fault': faulty, 'constraints': constraints, 'markings': markings,
            'clock_events': clock_events}


def _explore_state_classes(sc, net, marks, horizon, max_depth, max_states, L):
    """First-completion-truncated exact state-class exploration.

    Every zone step uses the reviewed state_classes.successor.  A state whose
    marking is complete stays in the graph as a terminal node and is never
    expanded, which is the TCSCG completion boundary.  Successors whose
    visible word exceeds L are pruned exactly (words only grow) and counted,
    not treated as cutoffs.  Every resource refusal is a recorded cutoff.
    """
    states = [sc.initial_class(net)]
    index = {states[0]: 0}
    queue = deque([0])
    edges, cutoffs = [], []
    completions = set()
    word_pruned = 0
    while queue:
        i = queue.popleft()
        if i in completions:
            continue
        state = states[i]
        for tr in net.transitions:
            nxt = sc.successor(net, state, tr.id, horizon)
            if nxt is None:
                continue
            if len(nxt.word) > L:
                word_pruned += 1
                continue
            if len(state.history) >= max_depth:
                cutoffs.append(((i, tr.id, 'max_depth'), nxt))
                continue
            if nxt not in index:
                if len(states) >= max_states:
                    cutoffs.append(((i, tr.id, 'max_states'), nxt))
                    continue
                index[nxt] = len(states)
                states.append(nxt)
                queue.append(index[nxt])
                if dict(nxt.marking) in marks:
                    completions.add(index[nxt])
            edges.append((i, tr.id, index[nxt]))
    return states, edges, completions, cutoffs, word_pruned


def _state_class_modules():
    """Load the state-class and synchronizer modules only when dispatched.

    The mutation harness imports a byte copy of this file outside the
    package; a top-level relative import would break that copy.  The default
    history path never touches these modules.
    """
    try:
        from . import state_classes, synchronizer
        return state_classes, synchronizer, None
    except ImportError:
        pass
    try:
        from implementations.logic import state_classes, synchronizer
        return state_classes, synchronizer, None
    except ImportError as exc:
        return None, None, str(exc)


def _independent_crosscheck_modules():
    """Lazy imports for the independent verdict-1 crosscheck.

    ``oracles/independent/verdict1_raw.py`` is standard-library only, but the
    engine must stay deployable without the oracles/ or implementations/
    packages (the mutation harness imports a byte copy of this file outside
    the package), so every import happens here and any ImportError degrades
    the crosscheck to CROSSCHECK_UNAVAILABLE instead of crashing.
    ``importlib.import_module`` is used for the oracle so a poisoned
    ``sys.modules`` entry raises ImportError here rather than resolving a
    previously imported attribute.
    """
    try:
        verdict1_raw = importlib.import_module('oracles.independent.verdict1_raw')
    except ImportError as exc:
        return None, None, str(exc)
    try:
        try:
            from . import exhaustive_certificate
        except ImportError:
            exhaustive_certificate = importlib.import_module(
                'implementations.logic.exhaustive_certificate')
    except ImportError as exc:
        return None, None, str(exc)
    return verdict1_raw, exhaustive_certificate, None


def _crosscheck_error(exc):
    """Record a concrete oracle exception; never swallow it silently."""
    return {'reason': 'CROSSCHECK_ERROR',
            'details': '%s: %s' % (type(exc).__name__, exc)}


def _independent_verdict1_crosscheck(document, sc, journal=None):
    """Cross-check a would-be verdict 1 with the independent verifier.

    The canonical verdict-1 certificate is built through the reviewed
    builder from the document-parameter exploration (the same exploration
    both verifiers recompute; the engine's own first-completion-truncated
    exploration remains the primary evidence and is not the certificate
    space).  The stdlib-only independent verifier then recomputes every
    certificate claim from the raw document.

    Returns one of:
    * ``('AGREE', {'agree': True, 'reasons': []})`` -- the independent
      verifier accepts the certificate;
    * ``('DISAGREE', {'agree': False, 'reasons': [...]})`` -- the builder
      refuses or the verifier rejects; the independent verifier holds a
      veto, so v_L must not stand at 1;
    * ``('UNAVAILABLE', {'reason': 'CROSSCHECK_UNAVAILABLE', ...})`` -- the
      oracle module is missing (ImportError); no independent certificate
      exists, so degradation alone can never certify a formal 1;
    * ``('UNAVAILABLE', {'reason': 'CROSSCHECK_ERROR', 'details': ...})`` --
      the oracle pipeline raised (ValueError, TypeError, KeyError, ...).
      Treated exactly like a missing certificate, with the concrete
      exception type and message recorded, never silently swallowed and
      never promoted to 1.
    """
    verdict1_raw, certificates, error = _independent_crosscheck_modules()
    if verdict1_raw is None:
        return 'UNAVAILABLE', {'reason': 'CROSSCHECK_UNAVAILABLE',
                               'details': error}
    try:
        def build_certificate():
            net = certificates.net_from_document(document)
            params = certificates.exploration_parameters(document)
            exploration = sc.explore(net, **params)
            return certificates.build_verdict1_certificate(document, exploration)

        certificate = (journal.stage('exhaustion-certificate', build_certificate)
                       if journal is not None else build_certificate())
    except InvalidPairCheckpoint:
        raise
    except certificates.CertificateRefused as exc:
        return 'DISAGREE', {'agree': False,
                            'reasons': ['certificate build refused: ' + str(exc)]}
    except Exception as exc:  # noqa: BLE001 - degrade loudly, never to 1
        # The engine validated this document, so an unexpected certificate
        # pipeline failure means no independently verifiable certificate
        # exists.  That is a missing certificate, not a pass: record the
        # concrete exception for U_L instead of letting it escape.
        return 'UNAVAILABLE', _crosscheck_error(exc)
    try:
        def verify_certificate():
            agree, reasons = verdict1_raw.verify_verdict1_independent(document, certificate)
            return ('AGREE' if agree else 'DISAGREE',
                    {'agree': bool(agree), 'reasons': [str(reason) for reason in reasons]})

        if journal is None:
            return verify_certificate()

        def verify_bound_certificate():
            status, outcome = verify_certificate()
            return {'status': status, 'result': outcome,
                    'request_sha256': _hash(document),
                    'certificate_sha256': _hash(certificate)}

        review = journal.stage('independent-review', verify_bound_certificate)
        if (review['request_sha256'] != _hash(document)
                or review['certificate_sha256'] != _hash(certificate)):
            raise InvalidPairCheckpoint('independent review request or certificate differs')
        return review['status'], review['result']
    except InvalidPairCheckpoint:
        raise
    except Exception as exc:  # noqa: BLE001 - oracle failure is never a pass
        return 'UNAVAILABLE', _crosscheck_error(exc)


def _class_graph_verdict(result, document, initial, transitions, faults, completions, marks, L, H,
                         budget, mechanism, boundary_status, boundary, sc, sync,
                         synchronizer_transitions, states, edges, completion_indices,
                         cutoffs, word_pruned, records, name, checkpoint=None, pending=(), pending_reason=None,
                         search_started=None, pending_offsets=None):
    """Shared verdict/evidence pipeline for class-graph explorations.

    ``states`` supplies the class count; ``records`` is the list of
    ``(completion_index, record)`` pairs the caller built from its own
    histories.  The state-class path passes one representative history per
    completion state; the TCSCG path passes every history retained by each
    terminal class node.  Everything after exploration is shared, so both
    engines emit the same evidence contract.
    """
    frontier = [
        {'stage': name + '_exploration', 'reason': reason.upper(),
         'state_index': i, 'transition': tid,
         'pending_successor': {'history': nxt.history, 'marking': dict(nxt.marking),
                               'word': nxt.word, 'fault': nxt.faulty,
                               'zone': {'clocks': nxt.zone.clocks, 'matrix': nxt.zone.matrix}}}
        for (i, tid, reason), nxt in cutoffs
    ]
    frontier.extend({
        'stage': name + '_exploration', 'reason': pending_reason.upper(),
        'pending_history': {'history': state.history, 'marking': dict(state.marking),
                            'next_eligible_index': (pending_offsets or {}).get(state.history, 0),
                            'word': state.word, 'fault': state.faulty,
                            'zone': {'clocks': state.zone.clocks, 'matrix': state.zone.matrix}},
    } for state in pending)
    complete = {False: [], True: []}
    for index, record in records:
        complete[record['fault']].append(record)
    result['E_L']['completed_histories'] = _convert(complete)
    synchronizer_result = None
    candidates = ()
    groups = []  # (word or None, normal histories, fault histories)
    if mechanism['synchronizer']:
        edge_map = sync.edge_map_from_edges(edges, synchronizer_transitions)
        alphabet = tuple(sorted({tr['label'] for tr in transitions if tr['label'] is not None}))
        previous_sync = sync.load_synchronizer(checkpoint['sync_in']) if checkpoint and 'sync_in' in checkpoint else None
        synchronizer_result = sync.synchronize(edge_map=edge_map, initial=0,
                                               completions=frozenset(completion_indices),
                                               alphabet=alphabet, L=L,
                                               max_configurations=mechanism['max_configurations'],
                                               previous=previous_sync,
                                               binding_context={key: document[key] for key in ('model','task','domain')}
                                               | {'ablation':mechanism['ablation']})
        if checkpoint and 'sync_out' in checkpoint:
            sync.save_synchronizer(checkpoint['sync_out'], synchronizer_result)
        frontier.extend(synchronizer_result.frontier)
        candidates = [tuple(word) for word in synchronizer_result.candidates]
        result['E_L']['synchronizer'] = _convert({'complete': synchronizer_result.complete,
                                                  'configurations': synchronizer_result.configurations,
                                                  'candidates': [list(word) for word in candidates]})
        normal_by_word, fault_by_word = {}, {}
        for index, record in records:
            target = fault_by_word if record['fault'] else normal_by_word
            target.setdefault(tuple(record['word']), []).append(record)
        groups = [(word, normal_by_word[word], fault_by_word[word]) for word in candidates
                  if word in normal_by_word and word in fault_by_word]
    else:
        # S0 has no candidate-word filter. The Cartesian product is streamed.
        groups = [(None, complete[False], complete[True])]
    work_size = sum(len(normal) * len(fault) for _, normal, fault in groups)
    work = ((word, left, right) for word, normal, fault in groups
            for left, right in product(normal, fault))
    pairs = envelope_pruned = coupled_checked = 0
    not_pairs = invalid_pairs = 0
    rejections = []  # bounded evidence: why a candidate pair did not form a pair

    def reject(reason, stage, normal_record, fault_record, word):
        if len(rejections) >= 32:
            return
        rejections.append({'reason': reason, 'stage': stage,
                           'candidate_word': list(word) if word is not None else None,
                           'pair_words': [list(normal_record['word']),
                                          list(fault_record['word'])]})

    def pairing_evidence():
        return {'pairs_checked': pairs,
                'not_a_pair_pairs': not_pairs,
                'invalid_pairs': invalid_pairs,
                'rejections': list(rejections),
                'pair_rule': 'same visible words required; '
                             'coupled schedule must replay as two concrete runs'}

    def statistics():
        stats = {'classes': len(states), 'class_edges': len(edges),
                 'completion_records': len(records), 'pairs': pairs,
                 'envelope_pruned_pairs': envelope_pruned,
                 'coupled_pairs_checked': coupled_checked,
                 'not_a_pair_pairs': not_pairs,
                 'invalid_pairs': invalid_pairs,
                 'word_bound_pruned': word_pruned}
        if synchronizer_result is not None:
            stats['synchronizer_configurations'] = synchronizer_result.configurations
            stats['candidate_words'] = len(candidates)
        return stats

    def solve_pair(word, normal_record, fault_record):
        if word is None and normal_record['word'] != fault_record['word']:
            return {'kind':'different_word'}

        lo_n, hi_n = _total_time_envelope(normal_record)
        lo_f, hi_f = _total_time_envelope(fault_record)
        lo, hi = max(lo_n, lo_f), min(hi_n, hi_f)
        if mechanism['envelope_pruning'] and lo > hi:
            return {'kind':'envelope', 'completion_intersection':[_s(lo),_s(hi)]}
        coupled_constraints, coupled_closure = sync.couple_at_completion(
            normal_record['constraints'], len(normal_record['sequence']),
            fault_record['constraints'], len(fault_record['sequence']))
        if coupled_closure is None:
            # Same word, but the two records share no completion time under the
            # exact coupled LP: that pairing is infeasible, not a counterexample.
            return {'kind':'infeasible', 'constraints':_serial_constraints(coupled_constraints),
                    'normal_history':normal_record['sequence'], 'fault_history':fault_record['sequence']}
        runs = []
        for rec in (normal_record, fault_record):
            n = len(rec['sequence'])
            fixed = rec['constraints'] + [(0, n, lo), (n, 0, -lo)]
            dbm = _closure(n + 1, fixed)
            times = [-dbm[j][0] for j in range(n + 1)]
            runs.append({'sequence': rec['sequence'], 'word': rec['word'], 'fault': rec['fault'],
                         'firing_times': [_s(x) for x in times[1:]], 'markings': rec['markings'],
                         'clock_events': rec['clock_events'],
                         'constraints': _serial_constraints(fixed)})
        replayed = _replay_pair(runs, lo, initial, transitions, faults, completions, marks, L, H)
        witness = {
            'common_time': _s(lo), 'runs': runs,
            'coupled_lp': {'vertices': 1 + len(normal_record['sequence']) + len(fault_record['sequence']),
                           'constraints': _serial_constraints(coupled_constraints),
                           'shared': 'origin and final event only',
                           'completion_intersection': [_s(lo), _s(hi)]},
            'replay_status': 'PASSED' if replayed else 'FAILED',
            'independent_verification': 'UNVERIFIED',
            'exploration': name,
            'candidate_word': list(word) if word is not None else None,
            'pair_words': [list(normal_record['word']), list(fault_record['word'])]}
        if not replayed and word is None:
            # Ruling A6-b: on the S0 all-pairs path a same-word pair whose
            # coupled schedule does not replay as two concrete runs is an
            # invalid candidate pair, not a counterexample.  Record the reason
            # and keep scanning; exhaustion may still conclude 1.
            return {'kind':'failed_replay', 'witness':witness}
        return {'kind':'witness', 'witness':witness}

    journal = None
    if checkpoint and 'pairs' in checkpoint:
        from .pair_checkpoint import PairCheckpoint
        resume = checkpoint.get('resume_pairs', False)
        stable = not cutoffs and not pending and (synchronizer_result is None or synchronizer_result.complete)
        if stable:
            journal = PairCheckpoint(checkpoint['pairs'], document=document,
                                     frontier_digest=_hash(_convert([records, candidates])),
                                     count=work_size, resume=resume)
        elif resume:
            raise ValueError('pair checkpoint needs a complete graph and synchronizer')

    stopped = []
    for pair_index, (word, normal_record, fault_record) in enumerate(work):
        if pairs >= budget['max_pairs']:
            stopped.append({'stage': name + '_pairing', 'reason': 'BUDGET',
                            'candidate_word': list(word) if word is not None else None,
                            'words': [list(normal_record['word']), list(fault_record['word'])],
                            'pending': 'remaining normal/fault record pairs'})
            break
        pairs += 1

        if journal is None:
            outcome = solve_pair(word, normal_record, fault_record)
        else:
            outcome = journal.pair(pair_index, lambda: solve_pair(word, normal_record, fault_record))
        kind = outcome['kind']
        if kind == 'different_word':
            not_pairs += 1
            reject('DIFFERENT_VISIBLE_WORDS', 'pair_definition', normal_record, fault_record, word)
            continue
        if kind == 'envelope':
            envelope_pruned += 1
            continue
        coupled_checked += 1
        if kind == 'infeasible':
            invalid_pairs += 1
            reject('COUPLED_INFEASIBLE', 'coupled_feasibility', normal_record, fault_record, word)
            continue
        if kind == 'failed_replay':
            invalid_pairs += 1
            reject('REPLAY_FAILED', 'strict_original_replay', normal_record, fault_record, word)
            continue
        if kind != 'witness':
            raise ValueError('unknown atomic pair outcome')
        witness = outcome['witness']
        replayed = witness['replay_status'] == 'PASSED'
        result['E_L']['candidate_witness'] = witness
        current_word = list(word) if word is not None else None
        group_words = [candidate for candidate, _, _ in groups]
        remaining_words = ([list(later) for later in group_words[group_words.index(word) + 1:]]
                           if word is not None else [])
        exit_frontier = [*frontier, {'stage': name + '_pairing', 'reason': 'EARLY_WITNESS_EXIT',
                          'candidate_word': list(word) if word is not None else None,
                          'pair_words': [list(normal_record['word']), list(fault_record['word'])],
                          'candidate_pairs_remaining': work_size - pair_index - 1,
                          'remaining_candidate_words': remaining_words}]
        if boundary_status != 'PROVEN':
            exit_frontier.append({'stage': 'input_boundary', 'details': boundary})
        if not replayed:
            # S1 only: a synchronizer candidate word whose strict replay fails
            # contradicts the candidate-word contract, so the run stops at PERP.
            exit_frontier.append({'stage': 'strict_original_replay', 'reason': 'REPLAY_FAILED',
                                  'candidate': witness})
        result['E_L']['pairing'] = _convert(pairing_evidence())
        result['U_L'] = _convert(exit_frontier)
        result['statistics'] = statistics()
        if boundary_status == 'PROVEN' and replayed:
            if search_started is not None:
                result['E_L']['first_replayed_pair_wall_seconds'] = monotonic() - search_started
            result.update(v_L=0, math_verdict=0, execution_status='WITNESS_FOUND')
        else:
            result.update(v_L='PERP', math_verdict='PERP', execution_status='INCOMPLETE')
        return result
    synchronizer_exhausted = synchronizer_result is None or synchronizer_result.complete
    if (not cutoffs and not pending and synchronizer_exhausted and boundary_status == 'PROVEN'
            and not stopped):
        exhaustion = {'exploration_complete': True,
                      'synchronizer_enabled': mechanism['synchronizer'],
                      'classes': len(states),
                      'class_edges': len(edges),
                      'pairs_checked': pairs,
                      'not_a_pair_pairs': not_pairs,
                      'invalid_pairs': invalid_pairs,
                      'envelope_pruned_pairs': envelope_pruned,
                      'coupled_pairs_checked': coupled_checked,
                      'boundary_validated': boundary_status == 'PROVEN'}
        if synchronizer_result is not None:
            exhaustion['synchronizer_complete'] = synchronizer_result.complete
            exhaustion['candidate_words'] = [list(word) for word in candidates]
        result['E_L']['exhaustion'] = exhaustion
        result['E_L']['pairing'] = _convert(pairing_evidence())
        result['statistics'] = statistics()
        independent_start, independent_cpu = monotonic(), process_time()
        crosscheck_status, crosscheck = _independent_verdict1_crosscheck(document, sc, journal)
        if boundary.get('method') == 'RMT_DEFINITION6_INDUCTIVE_V1':
            result['E_L']['independent_resources'] = {
                'wall_seconds':monotonic()-independent_start,
                'cpu_seconds':process_time()-independent_cpu}
        if crosscheck_status == 'UNAVAILABLE':
            # Not certified: an exhausted exploration without an independent
            # certificate is only a candidate.  The formal result must never
            # stand at 1 on degradation alone (acceptance item 3).
            reason = crosscheck.get('reason', 'CROSSCHECK_UNAVAILABLE')
            unavailable = {'stage': 'independent_crosscheck', 'reason': reason,
                           'candidate_verdict': 1}
            if reason == 'CROSSCHECK_ERROR' and crosscheck.get('details'):
                unavailable['details'] = crosscheck['details']
            result['independent_crosscheck'] = 'CROSSCHECK_UNAVAILABLE'
            result['candidate_status'] = 'INDEPENDENT_CROSSCHECK_UNAVAILABLE'
            result['candidate_verdict'] = 1
            result['U_L'] = _convert([unavailable])
            result.update(v_L='PERP', math_verdict='PERP', execution_status='INCOMPLETE')
            return result
        result['independent_crosscheck'] = crosscheck
        if crosscheck['agree']:
            result['U_L'] = []
            result.update(v_L=1, math_verdict=1, execution_status='EXHAUSTED')
            return result
        # The independent verifier holds a veto: disagreement means v_L
        # must not stand at 1, so the result downgrades to PERP with the
        # verifier's reasons preserved in the frontier.
        result['U_L'] = _convert([{'stage': 'independent_crosscheck',
                                   'reason': 'CROSSCHECK_DISAGREE',
                                   'reasons': crosscheck['reasons']}])
        result.update(v_L='PERP', math_verdict='PERP', execution_status='INCOMPLETE')
        return result
    frontier.extend(stopped)
    if boundary_status != 'PROVEN':
        frontier.append({'stage': 'input_boundary', 'details': boundary})
    result['E_L']['pairing'] = _convert(pairing_evidence())
    result['U_L'] = _convert(frontier)
    result['statistics'] = statistics()
    result.update(v_L='PERP', math_verdict='PERP', execution_status='INCOMPLETE')
    return result


def _verify_state_class(result, document, initial, transitions, faults, completions, marks, L, H,
                        budget, mechanism, boundary_status, boundary):
    """Exact state-class exploration plus observation synchronizer path."""
    sc, sync, import_error = _state_class_modules()
    if sc is None:
        frontier = [{'stage': 'state_class_exploration', 'reason': 'MODULE_UNAVAILABLE',
                     'details': import_error}]
        if boundary_status != 'PROVEN':
            frontier.append({'stage': 'input_boundary', 'details': boundary})
        result['U_L'] = _convert(frontier)
        result.update(v_L='PERP', math_verdict='PERP', execution_status='INCOMPLETE')
        return result
    net = sc.Net.make(initial, [sc.Transition.make(tr['id'], tr['pre'], tr['post'],
                                                   tr['lo'], tr['hi'], tr['label'],
                                                   tr['id'] in faults)
                                for tr in transitions])
    states, edges, completion_indices, cutoffs, word_pruned = _explore_state_classes(
        sc, net, marks, H, mechanism['max_depth'], budget['max_states'], L)
    records = []
    for index in sorted(completion_indices):
        records.append((index, _record_from_history(initial, transitions, faults,
                                                    list(states[index].history), H)))
    return _class_graph_verdict(result, document, initial, transitions, faults, completions,
                                marks, L, H, budget, mechanism, boundary_status, boundary,
                                sc, sync, net.transitions, states, edges,
                                completion_indices, cutoffs, word_pruned, records,
                                'state_class')


def _tcscg_modules():
    """Load state_classes, synchronizer and tcscg only when TCSCG is selected.

    Mirrors :func:`_state_class_modules`: the mutation harness imports a byte
    copy of this file outside the package, so a top-level relative import
    would break that copy; the default history path never touches these.
    """
    try:
        from . import state_classes, synchronizer, tcscg
        return state_classes, synchronizer, tcscg, None
    except ImportError:
        pass
    try:
        from implementations.logic import state_classes, synchronizer, tcscg
        return state_classes, synchronizer, tcscg, None
    except ImportError as exc:
        return None, None, None, str(exc)


def _verify_tcscg_primary(result, document, initial, transitions, faults, completions, marks,
                          L, H, budget, mechanism, boundary_status, boundary, checkpoint=None):
    """Build the explicit TCSCG and run the shared class-graph pipeline."""
    sc, sync, tcscg, import_error = _tcscg_modules()
    if sc is None:
        frontier = [{'stage': 'tcscg_exploration', 'reason': 'MODULE_UNAVAILABLE',
                     'details': import_error}]
        if boundary_status != 'PROVEN':
            frontier.append({'stage': 'input_boundary', 'details': boundary})
        result['U_L'] = _convert(frontier)
        result.update(v_L='PERP', math_verdict='PERP', execution_status='INCOMPLETE')
        return result
    net = sc.Net.make(initial, [sc.Transition.make(tr['id'], tr['pre'], tr['post'],
                                                   tr['lo'], tr['hi'], tr['label'],
                                                   tr['id'] in faults)
                                for tr in transitions])
    order = boundary.get('qualification_search_order', 'fifo')
    weights = boundary.get('qualification_progress_weights', ())
    graph_inputs = {'horizon':H, 'L':L, 'completion_markings':[dict(marking) for marking in marks],
                    'search_order': order, 'progress_weights': weights}
    search_started, search_cpu = monotonic(), process_time()
    previous_graph = None
    if checkpoint and ('graph_in' in checkpoint or 'graph_out' in checkpoint):
        from . import tcscg_disk
        if 'graph_in' in checkpoint:
            previous_graph = tcscg_disk.load(checkpoint['graph_in'], net=net, **graph_inputs)
    graph = tcscg.build(net, max_depth=mechanism['max_depth'], max_states=budget['max_states'],
                        previous=previous_graph, max_history_expansions=budget.get('max_history_expansions'),
                        max_successor_attempts=budget.get('max_successor_attempts'), **graph_inputs)
    graph_wall, graph_cpu = monotonic() - search_started, process_time() - search_cpu
    if checkpoint and 'graph_out' in checkpoint:
        tcscg_disk.save(checkpoint['graph_out'], graph)
    records = []
    for index in sorted(graph.completions):
        for history in graph.nodes[index].histories:
            records.append((index, _record_from_history(initial, transitions, faults,
                                                        list(history), H)))
    result['E_L']['tcscg'] = {
        'engine': 'tcscg',
        'search_order': order,
        'graph_wall_seconds': graph_wall,
        'graph_cpu_seconds': graph_cpu,
        'first_normal_completion_wall_seconds': graph.first_completion_seconds[0],
        'first_fault_completion_wall_seconds': graph.first_completion_seconds[1],
        'nodes': len(graph.nodes),
        'edges': len(graph.edges),
        'completion_nodes': len(graph.completions),
        'histories': sum(len(node.histories) for node in graph.nodes),
        'maximum_retained_history_depth': max(map(len, graph.history_map())),
        'maximum_observed_history_depth': max(
            map(len, (history for history, _ in graph.history_index)),
            default=0) if not graph.cutoff_successors else max(
                max(map(len, graph.history_map())), max(len(s.history) for s in graph.cutoff_successors)),
        'completion_histories': len(records),
        'normal_completion_histories': sum(not rec['fault'] for _, rec in records),
        'fault_completion_histories': sum(rec['fault'] for _, rec in records),
        'expanded_histories': graph.expanded_histories,
        'pending_histories': len(graph.pending_histories),
        'pending_reason': graph.pending_reason,
        'fully_expanded_histories': graph.expanded_histories - len(graph.partial_history_offsets),
        'partially_expanded_histories': len(graph.partial_history_offsets),
        'deferred_successor_attempts': graph.deferred_successors,
        'net_transitions': len(net.transitions),
        'enabled_attempts': graph.enabled_attempts,
        'disabled_calls_avoided': graph.expanded_histories * len(net.transitions) - graph.enabled_attempts,
        'timed_successors': graph.timed_successors,
        'successor_computations': graph.successor_computations,
        'successor_cache_hits': graph.enabled_attempts - graph.successor_computations,
        'cutoffs': len(graph.cutoffs),
        'cutoff_kinds': sorted({reason for _, _, reason in graph.cutoffs}),
        'word_pruned': graph.word_pruned,
        'complete': graph.complete,
        'ablation': mechanism['ablation'],
        'synchronizer': mechanism['synchronizer']}
    return _class_graph_verdict(result, document, initial, transitions, faults, completions,
                                marks, L, H, budget, mechanism, boundary_status, boundary,
                                sc, sync, net.transitions, graph.nodes,
                                [(e.source, e.transition, e.target) for e in graph.edges],
                                graph.completions, tuple(zip(graph.cutoffs, graph.cutoff_successors, strict=True)),
                                graph.word_pruned,
                                records, 'tcscg', checkpoint, graph.pending_histories, graph.pending_reason, search_started, dict(graph.partial_history_offsets))


def _route_qualification_evidence(document, result):
    """Certify candidate evidence without a second full state-class solve."""
    verdict = result['math_verdict']
    route = {'status':'NOT_RUN_SUBJECT_UNRESOLVED' if verdict == 'PERP' else 'NOT_RUN_EVIDENCE_ROUTED',
             'reference_engine':'state_class', 'tcscg_verdict':verdict, 'state_class_verdict':None,
             'reference_wall_seconds':None, 'reference_cpu_seconds':None}
    result['cross_engine'] = route
    if verdict == 'PERP':
        return result
    if verdict == 0:
        from .certificate import check_zero
        start, cpu = monotonic(), process_time()
        valid, detail = check_zero(document, result['E_L']['candidate_witness'])
        route['independent_witness'] = {'valid':valid, 'details':detail,
                                        'wall_seconds':monotonic() - start,
                                        'cpu_seconds':process_time() - cpu}
    else:
        independent = result.get('independent_crosscheck')
        valid = (verdict == 1 and not result['U_L'] and isinstance(independent, dict)
                 and independent.get('agree') is True
                 and result['E_L'].get('exhaustion', {}).get('exploration_complete') is True)
        detail = 'complete independent exhaustion is required'
    if not valid:
        result['U_L'].append({'stage':'qualification_independent_evidence', 'reason':'UNCERTIFIED',
                              'candidate_verdict':verdict, 'details':detail})
        result.update(v_L='PERP', math_verdict='PERP', execution_status='INCOMPLETE')
    return result


def _verify_tcscg(result, document, initial, transitions, faults, completions, marks, L, H,
                  budget, mechanism, boundary_status, boundary, checkpoint=None):
    """Select TCSCG exploration and gate it against the state-class verdict.

    The TCSCG path emits the same verdict/evidence contract as the state-class
    path (exploration/cutoff frontier, completed histories, synchronizer,
    witness or exhaustion, and the independent verdict-1 certificate gate).
    In addition, the formal verdict must agree with the reviewed state-class
    path: a disagreement is not resolved by silently preferring one engine.
    It is reported as ``ENGINE_VERDICT_DISAGREE`` and the formal result is
    demoted to PERP/INCOMPLETE with both candidate verdicts preserved.
    """
    subject_start, subject_cpu = monotonic(), process_time()
    _verify_tcscg_primary(result, document, initial, transitions, faults, completions,
                          marks, L, H, budget, mechanism, boundary_status, boundary,
                          **({'checkpoint': checkpoint} if checkpoint else {}))
    if any(isinstance(item, dict) and item.get('reason') == 'MODULE_UNAVAILABLE'
           for item in result['U_L']):
        return result
    if boundary.get('qualification_reference_policy') == 'evidence_only':
        result['E_L']['subject_resources'] = {'wall_seconds':monotonic()-subject_start,
                                                'cpu_seconds':process_time()-subject_cpu}
        return _route_qualification_evidence(document, result)
    reference = _new_result()
    reference_start, reference_cpu = monotonic(), process_time()
    _verify_state_class(reference, document, initial, transitions, faults, completions,
                        marks, L, H, budget, mechanism, boundary_status, boundary)
    tcscg_verdict = result['math_verdict']
    class_verdict = reference['math_verdict']
    agree = tcscg_verdict == class_verdict
    result['cross_engine'] = {
        'status': 'AGREE' if agree else 'DISAGREE',
        'reference_engine': 'state_class',
        'agreement_scope': 'formal math_verdict (v_L)',
        'tcscg_verdict': tcscg_verdict,
        'state_class_verdict': class_verdict}
    if boundary.get('method') == 'RMT_DEFINITION6_INDUCTIVE_V1':
        result['cross_engine'].update(reference_frontier=reference['U_L'],
                                      reference_wall_seconds=monotonic()-reference_start,
                                      reference_cpu_seconds=process_time()-reference_cpu,
                                      reference_independent_resources=reference['E_L'].get('independent_resources'))
    if agree:
        return result
    if tcscg_verdict == 0 and class_verdict == 'PERP' and boundary.get('method') == 'RMT_DEFINITION6_INDUCTIVE_V1':
        # A budget cutoff in a reference is not an opposing mathematical answer.
        budget_frontier = any('BUDGET' in entry.get('reason','') or entry.get('reason') in
                              ('MAX_STATES','MAX_PATHS','MAX_DEPTH')
                              for entry in reference['U_L'])
        if budget_frontier:
            from .certificate import check_zero
            valid, detail = check_zero(document,result['E_L']['candidate_witness'])
            result['cross_engine']['independent_witness'] = {'valid':valid,'details':detail}
            if valid:
                result['cross_engine']['resolution'] = 'CERTIFIED_WITNESS_REFERENCE_BUDGET'
                result['cross_engine']['reference_frontier'] = reference['U_L']
                return result
    candidates = {'tcscg': tcscg_verdict if type(tcscg_verdict) is int else None,
                  'state_class': class_verdict if type(class_verdict) is int else None}
    result['cross_engine']['candidate_verdicts'] = candidates
    result['U_L'].append({'stage': 'cross_engine_agreement',
                          'reason': 'ENGINE_VERDICT_DISAGREE',
                          'tcscg_verdict': tcscg_verdict,
                          'state_class_verdict': class_verdict,
                          'candidate_verdicts': candidates})
    result.update(v_L='PERP', math_verdict='PERP', execution_status='INCOMPLETE')
    return result


def _new_result():
    """Blank result envelope shared by every engine path."""
    return {'input_status': 'VALIDATION_PENDING', 'support_status': 'PARTIAL',
            'execution_status': 'NOT_STARTED', 'math_verdict': None,
            'evidence_status': 'UNVERIFIED', 'release_status': 'UNSIGNED',
            'v_L': None, 'E_L': {}, 'U_L': []}


def verify(document, *, checkpoint=None):
    """Return candidate status and full evidence; never self-certify release."""
    return _verify(document, checkpoint=checkpoint)


def _verify(document, *, checkpoint=None, scoped_boundary=None):
    result = _new_result()
    try:
        initial, transitions, faults, completions, marks, L, H, budget, mechanism = _parse(document)
    except (KeyError, TypeError, ValueError) as exc:
        result.update(input_status='INVALID_INPUT', execution_status='NOT_STARTED', error=str(exc))
        return result
    if checkpoint is not None:
        if (not mechanism['tcscg_exploration'] or set(checkpoint) - {'graph_in','graph_out','sync_in','sync_out','pairs','resume_pairs'}
                or 'resume_pairs' in checkpoint and ('pairs' not in checkpoint
                                                      or type(checkpoint['resume_pairs']) is not bool)
                or not mechanism['synchronizer'] and set(checkpoint) & {'sync_in','sync_out'}):
            raise ValueError('checkpoint options do not match the selected mechanism')
    result['fingerprints'] = {key: _hash(document[key]) for key in ('model', 'task', 'domain', 'budget')}
    result['mechanism'] = mechanism
    if scoped_boundary is None:
        boundary_status, boundary = _timed_boundary(initial, transitions, completions, marks,
                                                    budget, mechanism)
    else:
        boundary_status, boundary = 'PROVEN', scoped_boundary
    result['E_L']['boundary_check'] = boundary
    if boundary_status == 'INVALID_MODEL':
        result.update(input_status='INVALID_MODEL', execution_status='NOT_STARTED',
                      math_verdict=None, reason=boundary['reason'],
                      boundary_witness=boundary['witness'])
        return result
    if boundary_status != 'PROVEN':
        result.update(input_status='VALIDITY_UNRESOLVED', execution_status='BUDGET_EXHAUSTED',
                      math_verdict=None)
        result['U_L'] = _convert([{'stage': 'input_boundary', 'reason': 'BUDGET',
                                   'details': boundary}])
        return result
    result['input_status'] = 'VALID'
    boundary_proven = boundary_status == 'PROVEN'
    if not document['task']['external_completion_time']:
        result.update(support_status='UNSUPPORTED', execution_status='NOT_STARTED',
                      error='external completion time unavailable')
        return result
    if mechanism['tcscg_exploration']:
        return _verify_tcscg(result, document, initial, transitions, faults, completions,
                             marks, L, H, budget, mechanism, boundary_status, boundary, checkpoint)
    if mechanism['state_class_exploration']:
        return _verify_state_class(result, document, initial, transitions, faults, completions,
                                   marks, L, H, budget, mechanism, boundary_status, boundary)
    enabled = {tr['id']: 0 for tr in transitions if _enabled(initial, tr)}
    root = {'marking': initial, 'clocks': enabled, 'sequence': [], 'word': [],
            'fault': False, 'constraints': [], 'markings': [initial], 'clock_events': []}
    queue = deque([root])
    complete = {False: [], True: []}
    states = paths = pairs = 0
    stopped = []
    envelope = mechanism['envelope_pruning']
    envelope_pruned = 0
    coupled_checked = 0
    while queue:
        if states >= budget['max_states']:
            stopped.append({'stage': 'history_expansion', 'reason': 'BUDGET', 'pending': list(queue),
                            'completed_histories_to_revisit': complete})
            break
        state = queue.popleft()
        states += 1
        i = len(state['sequence']) + 1
        enabled_trans = [tr for tr in transitions if tr['id'] in state['clocks']]
        # Strong time prevents delay beyond a [0,0] bound, not other zero-time firings.
        for branch_index, tr in enumerate(enabled_trans):
            word = state['word'] + ([tr['label']] if tr['label'] is not None else [])
            if len(word) > L:
                continue
            if paths >= budget['max_paths']:
                stopped.append({'stage': 'history_expansion', 'reason': 'PATH_BUDGET',
                                'parent_to_revisit': state,
                                'remaining_transition_ids': [x['id'] for x in enabled_trans[branch_index:]],
                                'pending': list(queue), 'completed_histories_to_revisit': complete})
                queue.clear()
                break
            paths += 1
            # x_i >= x_(i-1), x_i <= H; enforce every enabled upper bound.
            constraints = state['constraints'] + [(i, i - 1, Fraction(0)), (0, i, H),
                                                   (i, state['clocks'][tr['id']], -tr['lo'])]
            for active in enabled_trans:
                if active['hi'] is not None:
                    constraints.append((state['clocks'][active['id']], i, active['hi']))
            closure = _closure(i + 1, constraints)
            if closure is None:
                continue
            middle, after = _fire(state['marking'], tr)
            clocks = {}
            for other in transitions:
                if _enabled(after, other):
                    persists = other['id'] != tr['id'] and other['id'] in state['clocks'] and _enabled(middle, other)
                    clocks[other['id']] = state['clocks'][other['id']] if persists else i
            history = {'marking': after, 'clocks': clocks, 'sequence': state['sequence'] + [tr['id']],
                       'word': word, 'fault': state['fault'] or tr['id'] in faults,
                       'constraints': constraints, 'markings': state['markings'] + [after],
                       'clock_events': state['clock_events'] + [{'before': state['clocks'], 'middle': middle, 'after': clocks}]}
            if after in marks:
                for other in complete[not history['fault']]:
                    if other['word'] != word:
                        continue
                    if pairs >= budget['max_pairs']:
                        stopped.append({'stage': 'pairing', 'reason': 'BUDGET', 'history': history,
                                        'other': other, 'parent_to_revisit': state,
                                        'completed_histories_to_revisit': complete,
                                        'pending': list(queue)})
                        queue.clear()
                        break
                    pairs += 1
                    # Each history is convex; common total time is the intersection
                    # of its exact projected closed intervals, not event timestamps.
                    old = _closure(len(other['sequence']) + 1, other['constraints'])
                    lo = max(-closure[i][0], -old[len(other['sequence'])][0])
                    hi = min(closure[0][i], old[0][len(other['sequence'])])
                    if envelope and lo > hi:
                        envelope_pruned += 1
                        continue
                    # Exact product LP, with independent intermediate times.
                    # The closed interval projection above is a safe envelope;
                    # retain its endpoints and the complete coupled constraints.
                    coupled_constraints, coupled = _couple(history, other)
                    coupled_checked += 1
                    if coupled is not None:
                        runs = []
                        for h in (history, other):
                            n = len(h['sequence'])
                            fixed = h['constraints'] + [(0, n, lo), (n, 0, -lo)]
                            dbm = _closure(n + 1, fixed)
                            times = [-dbm[j][0] for j in range(n + 1)]
                            runs.append({'sequence': h['sequence'], 'word': h['word'], 'fault': h['fault'],
                                         'firing_times': [_s(x) for x in times[1:]], 'markings': h['markings'],
                                         'clock_events': h['clock_events'], 'constraints': _serial_constraints(fixed)})
                        replayed = _replay_pair(runs, lo, initial, transitions, faults, completions, marks, L, H)
                        result['E_L']['candidate_witness'] = {
                            'common_time': _s(lo), 'runs': runs,
                            'coupled_lp': {'vertices': 1 + len(history['sequence']) + len(other['sequence']),
                                           'constraints': _serial_constraints(coupled_constraints),
                                           'shared': 'origin and final event only',
                                           'completion_intersection': [_s(lo), _s(hi)]},
                            'replay_status': 'PASSED' if replayed else 'FAILED',
                            'independent_verification': 'UNVERIFIED'}
                        # The current parent and completed sets preserve remaining
                        # siblings and pair comparisons even on an early exit.
                        frontier = [{'stage': 'history_expansion_and_pairing', 'reason': 'EARLY_WITNESS_EXIT',
                                     'parent_to_revisit': state, 'current_history': history,
                                     'pending': list(queue), 'completed_histories_to_revisit': complete},
                                    {'stage': 'scg_synchronizer_and_independent_certificate', 'reason': 'NOT_IMPLEMENTED'}]
                        if not boundary_proven:
                            frontier.append({'stage': 'input_boundary', 'details': boundary})
                        if not replayed:
                            frontier.append({'stage': 'strict_original_replay', 'reason': 'REPLAY_FAILED',
                                             'candidate': result['E_L']['candidate_witness']})
                        result['U_L'] = _convert(frontier)
                        result['E_L']['completed_histories'] = _convert(complete)
                        if boundary_proven and replayed:
                            result.update(v_L=0, math_verdict=0, execution_status='WITNESS_FOUND')
                        else:
                            result.update(v_L='PERP', math_verdict='PERP', execution_status='INCOMPLETE')
                        result['statistics'] = {'states': states, 'paths': paths, 'pairs': pairs,
                                'envelope_pruned_pairs': envelope_pruned,
                                'coupled_pairs_checked': coupled_checked}
                        return result
                else:
                    complete[history['fault']].append(history)
                    continue
                break
            queue.append(history)
    # A finite enumerated tree is useful evidence but is not an SCG/synchronizer
    # exhaustion certificate. Preserve exact runnable frontier even when empty.
    def convert(obj):
        if isinstance(obj, Fraction):
            return _s(obj)
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [convert(v) for v in obj]
        return obj
    result['U_L'] = convert(stopped + ([] if boundary_proven else [{'stage': 'input_boundary', 'details': boundary}]) +
                            [{'stage': 'scg_synchronizer_and_independent_certificate', 'reason': 'NOT_IMPLEMENTED'}])
    result['E_L']['completed_histories'] = convert(complete)
    result['statistics'] = {'states': states, 'paths': paths, 'pairs': pairs,
                                'envelope_pruned_pairs': envelope_pruned,
                                'coupled_pairs_checked': coupled_checked}
    result.update(v_L='PERP', math_verdict='PERP', execution_status='INCOMPLETE')
    return result
