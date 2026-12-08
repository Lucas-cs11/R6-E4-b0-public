"""Exhaustive verdict-1 certificate builder and independent verifier.

R6-E4 v2 contract section 2.1 (P0-L), certificate half. A verdict-1
certificate asserts v_L = 1 under the frozen verdict semantics (TeX
eq. (logical-verdict), lines 1401-1412): the confirmed witness set is
empty and every necessary construction is complete. The certificate is
explicit: model and task/domain spec digests, class and edge counts, an
explicit zero-cutoff statement, the complete observation-class set with
normal/fault membership, every cross-class pair with its infeasibility
reason (empty coupled DBM or disjoint projected interval), and the global
first-completion boundary validation result (TeX lines 625-643).

``build_verdict1_certificate`` derives the certificate from a
caller-supplied ``state_classes`` exploration and refuses
(:class:`CertificateRefused`) whenever any obligation is undischarged:
nonzero cutoffs, a feasible cross-class pair, a violated or unproven
completion boundary, or an exploration inconsistent with the document.

``verify_verdict1`` trusts nothing in the certificate. It re-parses the
raw document, re-explores through ``state_classes`` primitives on its own
code path, recomputes counts, observation classes, pair infeasibility and
the boundary, and returns ``(bool, reason)``. A certificate with any
unexamined cross-class pair or any nonzero cutoff fails verification.

Never certifiable here, by design: models whose exploration inside the
declared L/H domain hits a resource cutoff (for example zero-time cycles
generating infinitely many distinct histories), and models whose global
timed completion boundary does not exhaust within budget (for example
persistent timed cycles after completion). Both produce refusals, never
weakened claims.
"""
from collections import deque, namedtuple
from fractions import Fraction
from hashlib import sha256
import json

from .state_classes import Exploration, Net, Transition, explore, initial_class, successor

CERTIFICATE_FORMAT = 'r6e4-logic-verdict1-certificate/v1'
VERDICT_1_KIND = 'VERDICT_1_EXHAUSTIVE'
BOUNDARY_METHOD = ('timed (marking, zone) exploration without horizon; every feasible '
                   'firing from a non-complete marking checked against the completion '
                   'biconditional')
VERDICT_1_STATEMENT = (
    'v_L=1: exploration over the declared horizon completed with zero cutoffs; every '
    'same-word normal/fault completion pair is infeasible (empty coupled DBM); the '
    'global timed first-completion boundary is proven; no ambiguity witness exists.')

_CERTIFICATE_KEYS = {'format', 'kind', 'model_digest', 'spec_digest', 'exploration',
                     'completion_boundary', 'observation_classes', 'observation_class_count',
                     'cross_class_pairs', 'cross_pair_count', 'statement'}
_EXPLORATION_KEYS = {'horizon', 'max_depth', 'max_states', 'classes', 'edges',
                     'cutoffs', 'complete'}
_BOUNDARY_KEYS = {'status', 'method', 'classes', 'edges'}
_CLASS_KEYS = {'history', 'word', 'fault', 'completion_time_interval'}
_PAIR_KEYS = {'word', 'normal_history', 'fault_history', 'normal_interval',
              'fault_interval', 'coupled_dbm_empty', 'reason'}
_PAIR_REASONS = ('DISJOINT_PROJECTED_INTERVAL', 'EMPTY_COUPLED_DBM')

ParsedDocument = namedtuple('ParsedDocument',
                            ['net', 'faults', 'completion_ids', 'completion_marks',
                             'L', 'H', 'budget', 'model_digest', 'spec_digest'])


class CertificateRefused(Exception):
    """Raised when no honest verdict-1 certificate can be issued."""

    def __init__(self, reason):
        super().__init__(reason)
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


def _sparse_marking(raw, name):
    if not isinstance(raw, dict):
        raise ValueError(name + ' must be an object')
    out = {}
    for place, count in raw.items():
        if not isinstance(place, str) or not place or type(count) is not int or count < 0:
            raise ValueError('invalid place or token count in ' + name)
        if count:
            out[place] = count
    return out


def _id_set(raw, name):
    if (not isinstance(raw, list) or any(not isinstance(x, str) or not x for x in raw)
            or len(set(raw)) != len(raw)):
        raise ValueError('invalid transition set: ' + name)
    return set(raw)


def parse_document(document):
    """Strict parse of the portable four-section document; ValueError on any defect."""
    if not isinstance(document, dict):
        raise ValueError('document must be an object')
    for key in ('model', 'task', 'domain', 'budget'):
        if not isinstance(document.get(key), dict):
            raise ValueError('missing or invalid section: ' + key)
    model, task, domain, budget = (document[k] for k in ('model', 'task', 'domain', 'budget'))
    initial = _sparse_marking(model.get('initial'), 'initial')
    raw_transitions = model.get('transitions')
    if not isinstance(raw_transitions, list):
        raise ValueError('transitions must be an array')
    fault_ids = _id_set(task.get('fault_transitions'), 'fault_transitions')
    completion_ids = _id_set(task.get('completion_transitions'), 'completion_transitions')
    transitions = []
    for obj in raw_transitions:
        if not isinstance(obj, dict):
            raise ValueError('transition must be an object')
        ident = obj.get('id')
        transitions.append(Transition.make(ident, obj.get('pre'), obj.get('post'),
                                           obj.get('earliest'), obj.get('latest'),
                                           obj.get('label'), ident in fault_ids))
    net = Net.make(initial, transitions)
    ids = {t.id for t in net.transitions}
    if not fault_ids <= ids:
        raise ValueError('unknown fault transition')
    if not completion_ids <= ids:
        raise ValueError('unknown completion transition')
    by_id = {t.id: t for t in net.transitions}
    if any(by_id[t].label is not None for t in fault_ids):
        raise ValueError('fault transitions must be hidden')
    raw_marks = task.get('completion_markings')
    if not isinstance(raw_marks, list) or not raw_marks:
        raise ValueError('completion markings must be nonempty')
    places = {p for t in net.transitions for p, _ in t.pre + t.post}
    places.update(p for p, _ in net.initial)
    marks = set()
    for raw in raw_marks:
        marking = _sparse_marking(raw, 'completion marking')
        if any(p not in places for p in marking):
            raise ValueError('completion marking references unknown place')
        marks.add(tuple(sorted(marking.items())))
    if net.initial in marks:
        raise ValueError('initial marking is complete')
    if task.get('external_completion_time') is not True:
        raise ValueError('external completion time unavailable')
    limit = domain.get('L')
    if type(limit) is not int or limit < 0:
        raise ValueError('L must be a nonnegative integer')
    horizon = _q(domain.get('H'))
    if horizon <= 0:
        raise ValueError('H must be positive')
    parsed_budget = {}
    for key in ('max_states', 'max_paths', 'max_pairs'):
        value = budget.get(key)
        if type(value) is not int or value <= 0:
            raise ValueError('invalid budget: ' + key)
        parsed_budget[key] = value
    return ParsedDocument(net, frozenset(fault_ids), frozenset(completion_ids),
                          frozenset(marks), limit, horizon, parsed_budget,
                          _digest(model), _digest({'task': task, 'domain': domain}))


def net_from_document(document):
    """Build the state_classes Net for a portable document."""
    return parse_document(document).net


def exploration_parameters(document):
    """Document-derived exploration budget, shared by builder and verifier.

    The document budget has no depth entry, so max_depth is derived from
    max_paths: any history of length k requires at least k successful
    extensions, so a depth cap at max_paths cannot cut an exploration that
    the path budget would have allowed to finish. A cutoff under these
    parameters always yields refusal, never a certificate.
    """
    parsed = parse_document(document)
    return {'horizon': parsed.H, 'max_depth': parsed.budget['max_paths'],
            'max_states': parsed.budget['max_states']}


def _fire(marking, transition):
    middle = dict(marking)
    for place, count in transition.pre:
        if middle.get(place, 0) < count:
            raise ValueError('exploration history is not firable on the document net')
        middle[place] -= count
        if not middle[place]:
            del middle[place]
    after = dict(middle)
    for place, count in transition.post:
        after[place] = after.get(place, 0) + count
    return after


def _canon(marking):
    return tuple(sorted((p, n) for p, n in marking.items() if n))


def _projected_interval(zone):
    """Exact projection of a closed zone onto total completion time.

    bound('0', 'time') upper-bounds (0 - time), i.e. negates to the lower
    bound of time; bound('time', '0') upper-bounds time. None is infinite.
    """
    lower = zone.bound('0', 'time')
    upper = zone.bound('time', '0')
    return (None if lower is None else -lower, upper)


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


def _close_dbm(matrix):
    """Canonical closed DBM for x_i - x_j <= matrix[i][j], or None if empty."""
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


def _coupled_dbm(zone_left, zone_right):
    """DBM coupling two completion zones at exactly the origin and total time.

    Transition clocks stay separate (right-side clocks are prefixed), so the
    only shared variables are '0' and 'time', mirroring the coupled LP of the
    frozen TeX (eq. (coupled-polytope)) on the state-class representation.
    """
    extra_left = [c for c in zone_left.clocks if c not in ('0', 'time')]
    extra_right = ['B:' + c for c in zone_right.clocks if c not in ('0', 'time')]
    clocks = ('0', 'time') + tuple(extra_left) + tuple(extra_right)
    index = {c: i for i, c in enumerate(clocks)}
    n = len(clocks)
    d = [[None] * n for _ in range(n)]
    for i in range(n):
        d[i][i] = Fraction(0)
    for zone, prefix in ((zone_left, ''), (zone_right, 'B:')):
        for i, ci in enumerate(zone.clocks):
            for j, cj in enumerate(zone.clocks):
                bound = zone.matrix[i][j]
                if bound is None:
                    continue
                a = index[ci if ci in ('0', 'time') else prefix + ci]
                b = index[cj if cj in ('0', 'time') else prefix + cj]
                if d[a][b] is None or bound < d[a][b]:
                    d[a][b] = bound
    return _close_dbm(d)


def _disjoint(a, b):
    a_lo, a_hi = a
    b_lo, b_hi = b
    if a_lo is not None and b_hi is not None and a_lo > b_hi:
        return True
    if b_lo is not None and a_hi is not None and b_lo > a_hi:
        return True
    return False


def _pair_analysis(normal_zone, fault_zone):
    """Decide one cross-class pair: feasible, or infeasible with exact reason."""
    normal_interval = _projected_interval(normal_zone)
    fault_interval = _projected_interval(fault_zone)
    coupled = _coupled_dbm(normal_zone, fault_zone)
    if coupled is not None:
        return {'feasible': True, 'reason': None, 'coupled_dbm_empty': False,
                'normal_interval': normal_interval, 'fault_interval': fault_interval}
    reason = ('DISJOINT_PROJECTED_INTERVAL'
              if _disjoint(normal_interval, fault_interval) else 'EMPTY_COUPLED_DBM')
    return {'feasible': False, 'reason': reason, 'coupled_dbm_empty': True,
            'normal_interval': normal_interval, 'fault_interval': fault_interval}


def _observation_classes(parsed, exploration):
    """First-completion classes with |word| <= L, each with exact time interval.

    First-completion truncation (TeX def. (first-completion), lines 638-643):
    a completion class whose history reached a completion marking strictly
    before its last firing is a post-completion continuation, not a
    diagnostic record, and is excluded.
    """
    marks = parsed.completion_marks
    by_id = {t.id: t for t in parsed.net.transitions}
    initial = dict(parsed.net.initial)
    records = []
    for state in exploration.states:
        if state.marking not in marks or len(state.word) > parsed.L:
            continue
        marking = dict(initial)
        post_completion = False
        for ident in state.history[:-1]:
            transition = by_id.get(ident)
            if transition is None:
                raise ValueError('exploration history references unknown transition')
            marking = _fire(marking, transition)
            if _canon(marking) in marks:
                post_completion = True
                break
        if post_completion:
            continue
        records.append({'history': tuple(state.history), 'word': tuple(state.word),
                        'fault': bool(state.faulty), 'interval': _projected_interval(state.zone),
                        'zone': state.zone})
    return records


def _boundary_validation(parsed, max_classes, max_attempts):
    """Global timed completion-boundary validation (TeX lines 625-636).

    Explores feasible timed firing histories without a horizon, merging
    states by (marking, zone): future feasibility depends only on that pair,
    so merging is exact. Every feasible firing whose source marking is not
    complete must satisfy the biconditional (target complete iff transition
    in T_c). PROVEN only when the merged space exhausts within budget;
    budgets yield UNPROVEN, never a structural excuse.
    """
    net = parsed.net
    marks = parsed.completion_marks
    completion_ids = parsed.completion_ids
    start = initial_class(net)
    seen = {(start.marking, start.zone)}
    queue = deque([start])
    classes = 1
    attempts = 0
    edges = 0
    while queue:
        state = queue.popleft()
        for transition in net.transitions:
            nxt = successor(net, state, transition.id, None)
            if nxt is None:
                continue
            attempts += 1
            if attempts > max_attempts:
                return {'status': 'UNPROVEN', 'reason': 'PATH_BUDGET',
                        'classes': classes, 'edges': edges}
            if state.marking not in marks and ((nxt.marking in marks)
                                               != (transition.id in completion_ids)):
                return {'status': 'VIOLATED',
                        'detail': 'transition %r fires from a non-complete marking to a %s '
                                  'marking' % (transition.id,
                                               'complete' if nxt.marking in marks else 'non-complete')}
            edges += 1
            key = (nxt.marking, nxt.zone)
            if key not in seen:
                if len(seen) >= max_classes:
                    return {'status': 'UNPROVEN', 'reason': 'STATE_BUDGET',
                            'classes': classes, 'edges': edges}
                seen.add(key)
                classes += 1
                queue.append(nxt)
    return {'status': 'PROVEN', 'classes': classes, 'edges': edges}


def build_verdict1_certificate(net_document, exploration_result):
    """Build a verdict-1 certificate from a caller-supplied exploration.

    Raises CertificateRefused whenever any proof obligation is undischarged;
    a refused build never degrades into a weaker certificate.
    """
    try:
        parsed = parse_document(net_document)
    except (KeyError, TypeError, ValueError) as exc:
        raise CertificateRefused('invalid document: ' + str(exc))
    if not isinstance(exploration_result, Exploration):
        raise CertificateRefused('exploration_result must be a state_classes Exploration')
    if not exploration_result.complete or exploration_result.cutoffs:
        raise CertificateRefused('exploration reported cutoffs; a verdict-1 certificate '
                                 'requires a complete zero-cutoff exploration')
    states, edges = exploration_result.states, exploration_result.edges
    if not states or states[0] != initial_class(parsed.net):
        raise CertificateRefused('exploration does not start from the document initial class')
    if len(set(states)) != len(states):
        raise CertificateRefused('exploration contains duplicate classes')
    ids = {t.id for t in parsed.net.transitions}
    for edge in edges:
        if (not isinstance(edge, tuple) or len(edge) != 3
                or type(edge[0]) is not int or type(edge[2]) is not int
                or not isinstance(edge[1], str) or edge[1] not in ids
                or not 0 <= edge[0] < len(states) or not 0 <= edge[2] < len(states)):
            raise CertificateRefused('malformed exploration edge')
    try:
        classes = _observation_classes(parsed, exploration_result)
    except ValueError as exc:
        raise CertificateRefused('exploration inconsistent with the document net: ' + str(exc))
    groups = {}
    for record in classes:
        groups.setdefault(record['word'], []).append(record)
    pair_entries = []
    for word in sorted(groups):
        members = groups[word]
        normals = [r for r in members if not r['fault']]
        faults = [r for r in members if r['fault']]
        for normal in normals:
            for fault in faults:
                analysis = _pair_analysis(normal['zone'], fault['zone'])
                if analysis['feasible']:
                    raise CertificateRefused(
                        'cross-class pair shares a feasible common completion time; '
                        'verdict 1 is impossible')
                pair_entries.append({'word': list(word),
                                     'normal_history': list(normal['history']),
                                     'fault_history': list(fault['history']),
                                     'normal_interval': _interval_json(analysis['normal_interval']),
                                     'fault_interval': _interval_json(analysis['fault_interval']),
                                     'coupled_dbm_empty': analysis['coupled_dbm_empty'],
                                     'reason': analysis['reason']})
    boundary = _boundary_validation(parsed, parsed.budget['max_states'],
                                    parsed.budget['max_paths'])
    if boundary['status'] == 'VIOLATED':
        raise CertificateRefused('completion boundary violated: ' + boundary['detail'])
    if boundary['status'] != 'PROVEN':
        raise CertificateRefused('global completion boundary not proven within budget: '
                                 + boundary['reason'])
    class_entries = [{'history': list(record['history']), 'word': list(record['word']),
                      'fault': record['fault'],
                      'completion_time_interval': _interval_json(record['interval'])}
                     for record in sorted(classes, key=lambda r: r['history'])]
    pair_entries.sort(key=lambda e: (e['word'], e['normal_history'], e['fault_history']))
    return {'format': CERTIFICATE_FORMAT, 'kind': VERDICT_1_KIND,
            'model_digest': parsed.model_digest, 'spec_digest': parsed.spec_digest,
            'exploration': {'horizon': str(parsed.H), 'max_depth': parsed.budget['max_paths'],
                            'max_states': parsed.budget['max_states'],
                            'classes': len(states), 'edges': len(edges),
                            'cutoffs': 0, 'complete': True},
            'completion_boundary': {'status': 'PROVEN', 'method': BOUNDARY_METHOD,
                                    'classes': boundary['classes'], 'edges': boundary['edges']},
            'observation_classes': class_entries,
            'observation_class_count': len(class_entries),
            'cross_class_pairs': pair_entries,
            'cross_pair_count': len(pair_entries),
            'statement': VERDICT_1_STATEMENT}


def _check_classes(certificate, classes):
    if type(certificate['observation_class_count']) is not int \
            or certificate['observation_class_count'] != len(classes):
        return False, 'observation class count mismatch'
    entries = certificate['observation_classes']
    if not isinstance(entries, list):
        return False, 'malformed certificate: observation classes'
    recomputed = {record['history']: record for record in classes}
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != _CLASS_KEYS:
            return False, 'malformed certificate: observation class entry'
        history, word = entry['history'], entry['word']
        if (not isinstance(history, list) or any(not isinstance(h, str) for h in history)
                or not isinstance(word, list) or any(not isinstance(w, str) for w in word)
                or type(entry['fault']) is not bool
                or not _valid_interval_json(entry['completion_time_interval'])):
            return False, 'malformed certificate: observation class entry'
        key = tuple(history)
        if key in seen:
            return False, 'duplicate observation class entry'
        seen.add(key)
        record = recomputed.get(key)
        if record is None:
            return False, 'certificate lists a class outside the independent exploration'
        if (word != list(record['word']) or entry['fault'] != record['fault']
                or entry['completion_time_interval'] != _interval_json(record['interval'])):
            return False, 'observation class evidence mismatch'
    if seen != set(recomputed):
        return False, 'observation class missing from certificate'
    return True, ''


def _check_pairs(certificate, classes):
    groups = {}
    for record in classes:
        groups.setdefault(record['word'], []).append(record)
    recomputed = {}
    for word, members in groups.items():
        normals = [r for r in members if not r['fault']]
        faults = [r for r in members if r['fault']]
        for normal in normals:
            for fault in faults:
                recomputed[(normal['history'], fault['history'])] = (
                    word, _pair_analysis(normal['zone'], fault['zone']))
    if type(certificate['cross_pair_count']) is not int \
            or certificate['cross_pair_count'] != len(recomputed):
        return False, 'cross-class pair count mismatch'
    entries = certificate['cross_class_pairs']
    if not isinstance(entries, list):
        return False, 'malformed certificate: cross-class pairs'
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != _PAIR_KEYS:
            return False, 'malformed certificate: cross-class pair entry'
        normal_history, fault_history, word = (entry['normal_history'],
                                               entry['fault_history'], entry['word'])
        if (not isinstance(normal_history, list)
                or any(not isinstance(h, str) for h in normal_history)
                or not isinstance(fault_history, list)
                or any(not isinstance(h, str) for h in fault_history)
                or not isinstance(word, list) or any(not isinstance(w, str) for w in word)
                or type(entry['coupled_dbm_empty']) is not bool
                or entry['reason'] not in _PAIR_REASONS
                or not _valid_interval_json(entry['normal_interval'])
                or not _valid_interval_json(entry['fault_interval'])):
            return False, 'malformed certificate: cross-class pair entry'
        key = (tuple(normal_history), tuple(fault_history))
        if key in seen:
            return False, 'duplicate cross-class pair entry'
        seen.add(key)
        if key not in recomputed:
            return False, 'phantom cross-class pair'
        expected_word, analysis = recomputed[key]
        if analysis['feasible']:
            return False, 'cross-class pair is feasible: a common completion time exists'
        if (word != list(expected_word)
                or entry['normal_interval'] != _interval_json(analysis['normal_interval'])
                or entry['fault_interval'] != _interval_json(analysis['fault_interval'])
                or entry['coupled_dbm_empty'] is not analysis['coupled_dbm_empty']
                or entry['reason'] != analysis['reason']):
            return False, 'pair infeasibility evidence mismatch'
    missing = set(recomputed) - seen
    if missing:
        return False, 'unexamined cross-class pair: %r' % (sorted(missing)[0],)
    return True, ''


def _check_boundary(parsed, certificate):
    claim = certificate['completion_boundary']
    if not isinstance(claim, dict) or set(claim) != _BOUNDARY_KEYS:
        return False, 'malformed certificate: completion boundary'
    if claim['status'] != 'PROVEN' or claim['method'] != BOUNDARY_METHOD:
        return False, 'certificate lacks a proven global completion boundary'
    if type(claim['classes']) is not int or type(claim['edges']) is not int:
        return False, 'malformed certificate: completion boundary'
    outcome = _boundary_validation(parsed, parsed.budget['max_states'],
                                   parsed.budget['max_paths'])
    if outcome['status'] == 'VIOLATED':
        return False, 'completion boundary violated: ' + outcome['detail']
    if outcome['status'] != 'PROVEN':
        return False, 'independent boundary validation incomplete within budget'
    if claim['classes'] != outcome['classes'] or claim['edges'] != outcome['edges']:
        return False, 'boundary count mismatch'
    return True, ('verdict-1 certificate verified: zero-cutoff exploration, every '
                  'cross-class pair infeasible, global completion boundary proven')


def verify_verdict1(document, certificate):
    """Independently verify a verdict-1 certificate against the raw document.

    Re-explores with its own code path through state_classes primitives and
    recomputes every certificate claim. Returns (bool, reason).
    """
    try:
        parsed = parse_document(document)
    except (KeyError, TypeError, ValueError) as exc:
        return False, 'invalid document: ' + str(exc)
    if not isinstance(certificate, dict):
        return False, 'certificate must be an object'
    if set(certificate) != _CERTIFICATE_KEYS:
        return False, 'malformed certificate: field set mismatch'
    if certificate['format'] != CERTIFICATE_FORMAT or certificate['kind'] != VERDICT_1_KIND:
        return False, 'unsupported certificate format'
    if certificate['statement'] != VERDICT_1_STATEMENT:
        return False, 'certificate statement mismatch'
    if certificate['model_digest'] != parsed.model_digest:
        return False, 'model digest mismatch'
    if certificate['spec_digest'] != parsed.spec_digest:
        return False, 'task/domain spec digest mismatch'
    claim = certificate['exploration']
    if not isinstance(claim, dict) or set(claim) != _EXPLORATION_KEYS:
        return False, 'malformed certificate: exploration'
    if claim['complete'] is not True or type(claim['cutoffs']) is not int \
            or claim['cutoffs'] != 0:
        return False, 'certificate does not assert a zero-cutoff complete exploration'
    params = {'horizon': parsed.H, 'max_depth': parsed.budget['max_paths'],
              'max_states': parsed.budget['max_states']}
    if (claim['horizon'] != str(params['horizon'])
            or type(claim['max_depth']) is not int or claim['max_depth'] != params['max_depth']
            or type(claim['max_states']) is not int
            or claim['max_states'] != params['max_states']):
        return False, 'certificate exploration parameters do not match the document'
    re_exploration = explore(parsed.net, **params)
    if not re_exploration.complete:
        return False, 'independent re-exploration hit cutoffs; nothing can be certified'
    if type(claim['classes']) is not int or claim['classes'] != len(re_exploration.states):
        return False, 'class count mismatch'
    if type(claim['edges']) is not int or claim['edges'] != len(re_exploration.edges):
        return False, 'edge count mismatch'
    try:
        classes = _observation_classes(parsed, re_exploration)
    except ValueError as exc:
        return False, 'independent recomputation failed: ' + str(exc)
    ok, reason = _check_classes(certificate, classes)
    if not ok:
        return False, reason
    ok, reason = _check_pairs(certificate, classes)
    if not ok:
        return False, reason
    return _check_boundary(parsed, certificate)


__all__ = ['BOUNDARY_METHOD', 'CERTIFICATE_FORMAT', 'CertificateRefused',
           'VERDICT_1_KIND', 'VERDICT_1_STATEMENT', 'build_verdict1_certificate',
           'exploration_parameters', 'net_from_document', 'parse_document',
           'verify_verdict1']
