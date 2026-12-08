"""Candidate timed LSTPN propagation by exact rational sample-box subdivision.

This module computes conservative event-tree mass bounds, not Algorithm 4.1
certificates.  Leaves carry semantic termination types z_c/z_d/z_e/z_h and the
affine first-fault time; resolved uniform competitions record loser margins so
that support_check can enumerate the zero-mass deadline ties the mass
computation skips.  See TIMED_DOMAIN.md for the wire, proof obligations and
limits.

2026-12-02 rectification increment:

* Ruling A (reports/v2_evidence/theory_ruling_boundary_20261202.md): a
  bounded GLOBAL completion-boundary validity pass runs before propagation,
  covering reachable behavior including markings reachable only after a
  completion.  Immediate edges are exact; uniform edges are confirmed only
  with a feasible schedule built by interval refinement of the sample box.
  A schedule-confirmed violation returns input_status INVALID_MODEL with a
  replayable witness (firing sequence, per-firing timing intervals, sparse
  markings) and suppresses every diagnostic output; the same status and
  witness obligation apply when the first-completion propagation itself
  reaches a violating firing while the global pass is unresolved.  Budget
  exhaustion or an unconfirmable candidate returns VALIDITY_UNRESOLVED --
  never a silent pass, never a property verdict, never conflated with
  undiagnosability.
* Ruling yi (reports/v2_evidence/theory_ruling_truncation_20261202.md):
  domain.B_d > 0 propagates an independent post-completion observation
  window over [tau_c, min{tau_c+B_d, horizon}] (frozen TeX lines 670-675,
  closed interval).  The frozen z_c leaf is recorded BEFORE the window
  continuation spawns and stays byte-identical to a B_d=0 run; persistent
  uniform clocks keep their sampled absolute deadlines (only a fired
  transition that stays enabled is resampled, the standard activation
  rule); window events close into per-leaf observation_windows records and
  never enter the fault hypothesis, the first-completion time, the B_c/v_c
  verdict or the diagnostic mass ledger (ruling yi item 4).  Explicit
  domain.B_d == 0 is exactly the record-level first-completion truncation
  this engine already implements and is identical to an absent B_d.
  Optional domain.H_psi refines first_fault_time into record-level
  H1/H0-for-window membership, subdividing boxes AT the H_psi hyperplane
  (never at a midpoint) when it is axis-aligned, else keeping the mass as
  explicit unresolved window mass.  Optional domain.B_c adds a record-level
  bounded-completion candidate with the frozen TeX z_h endpoint rule.
  v_P stays None, a_P stays bottom, and no release field is touched anywhere
  in this module.
"""
from collections import deque
from fractions import Fraction as F


class InputError(ValueError):
    pass


class InvalidInput(ValueError):
    """Malformed or out-of-contract domain gate values (H_psi/B_c/B_d)."""


def frac(x):
    if not isinstance(x, str):
        raise InputError('rationals must be strings')
    try:
        return F(x)
    except (ValueError, ZeroDivisionError):
        raise InputError('invalid rational')


def affine_add(a, b, sign=1):
    r = dict(a)
    for k, v in b.items():
        r[k] = r.get(k, F(0)) + sign * v
        if not r[k]:
            del r[k]
    return r


def bounds(expr, box):
    low = high = expr.get(-1, F(0))
    for i, c in expr.items():
        if i == -1:
            continue
        a, b = box[i]
        low += c * (a if c >= 0 else b)
        high += c * (b if c >= 0 else a)
    return low, high


def enabled(m, t):
    return all(m.get(p, 0) >= n for p, n in t['pre'].items())


def fire(m, t):
    mid = dict(m)
    for p, n in t['pre'].items():
        mid[p] = mid.get(p, 0) - n
    mid = {p: n for p, n in mid.items() if n}
    post = dict(mid)
    for p, n in t['post'].items():
        post[p] = post.get(p, 0) + n
    return mid, post


def _keys(value, expected, where):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise InputError(where + ' has missing or unknown fields')


def _marking(x):
    if not isinstance(x, dict) or any(not isinstance(p, str) or not p or type(n) is not int or n <= 0 for p, n in x.items()):
        raise InputError('marking/arcs require positive integer entries')
    return dict(x)


def _encode_expr(expr):
    return {str(k): str(v) for k, v in sorted(expr.items())}


def _gate_rational(domain, key):
    # Optional diagnostic-spec parameters are contract inputs: malformed or
    # out-of-range values are INVALID_INPUT, never silently defaulted.
    if key not in domain:
        return None
    value = domain[key]
    if not isinstance(value, str):
        raise InvalidInput('domain.%s must be a rational string' % key)
    try:
        return F(value)
    except (ValueError, ZeroDivisionError):
        raise InvalidInput('domain.%s is not a rational' % key)


def _activate(ts, state, mid, fired=None):
    # A sample is an independent coordinate added exactly once per new clock.
    old = state['clocks']
    clocks = {}
    for t in ts:
        if t['kind'] != 'uniform' or not enabled(state['m'], t):
            continue
        tid = t['id']
        if tid != fired and tid in old and enabled(mid, t):
            clocks[tid] = old[tid]
        else:
            i = len(state['box'])
            state['box'].append((t['lo'], t['hi']))
            state['base'].append((t['lo'], t['hi']))
            clocks[tid] = affine_add(state['time'], {i: F(1)})
    state['clocks'] = clocks


def _uniform_winners(state, candidates):
    winners = []
    for t in candidates:
        deadline = state['clocks'][t['id']]
        if all(bounds(affine_add(deadline, state['clocks'][u['id']], -1), state['box'])[1] <= 0
               for u in candidates if u is not t):
            winners.append(t)
    return winners


def _structural_violations(ts, initial, cm, completions, k_bound, max_nodes, max_depth):
    """Untimed over-approximation for the global completion-boundary check.

    Explores the reachable marking graph (finite under k_bound), INCLUDING
    markings reachable only after a completion, and checks the
    completion-boundary biconditional (frozen TeX def:task-specification,
    lines 625-634) on every edge whose SOURCE marking is not a completion
    marking.  Structural reachability over-approximates timed reachability,
    so a clean complete pass proves the timed model valid.  Returns
    (violations, complete); each violation is
    (source, transition, middle, after, sequence) with sequence the firing
    sequence from the initial marking through the violating firing.
    """
    visited = {tuple(sorted(initial.items()))}
    queue = deque([(dict(initial), ())])
    violations = []
    complete = True
    while queue:
        m, path = queue.popleft()
        if len(path) >= max_depth:
            complete = False
            continue
        for t in ts:
            if not enabled(m, t):
                continue
            mid, after = fire(m, t)
            if any(n > k_bound for n in after.values()):
                raise InputError('reachable marking exceeds k_bound')
            if m not in cm and ((t['id'] in completions) != (after in cm)):
                violations.append((dict(m), t, mid, dict(after), path + (t['id'],)))
            key = tuple(sorted(after.items()))
            if key not in visited:
                if len(visited) >= max_nodes:
                    complete = False
                    continue
                visited.add(key)
                queue.append((after, path + (t['id'],)))
    return violations, complete


def _phase2_win(ts, state, target, splits, max_splits):
    """Refine state's sample box until the uniform transition target is the
    unique competition winner on it, using interval arithmetic on the affine
    earliest/latest firing windows.  Returns ('won', state, splits),
    ('lost', None, splits) when target provably cannot win anywhere on the
    box, or ('undecided', None, splits) when the split budget is exhausted.
    """
    stack = [state]
    while stack:
        s = stack.pop()
        if any(x['kind'] == 'immediate' and enabled(s['m'], x) for x in ts):
            continue  # enabled immediates preempt every uniform on this box
        candidates = [x for x in ts if x['kind'] == 'uniform' and enabled(s['m'], x)]
        winners = _uniform_winners(s, candidates)
        if len(winners) == 1:
            if winners[0]['id'] == target['id']:
                return 'won', s, splits
            continue  # target loses on this sub-box
        if not s['box'] or splits >= max_splits:
            return 'undecided', None, splits
        i = max(range(len(s['box'])),
                key=lambda j: (s['box'][j][1]-s['box'][j][0])/(s['base'][j][1]-s['base'][j][0]))
        a, b = s['box'][i]
        c = (a+b)/2
        for interval in ((a, c), (c, b)):
            child = {'m': dict(s['m']), 'time': dict(s['time']), 'clocks': dict(s['clocks']),
                     'box': list(s['box']), 'base': list(s['base']),
                     'timings': list(s['timings'])}
            child['box'][i] = interval
            stack.append(child)
        splits += 1
    return 'lost', None, splits


def _confirm_violation(ts, by_id, initial, violation, max_splits):
    """Try to realize one structural violation edge with a concrete feasible
    schedule, refining sample boxes by interval arithmetic.  Returns
    ('confirmed', witness) only with a replayable schedule; ('infeasible',
    None) when the explored structural path provably cannot be timed;
    ('undecided', None) when feasibility is undecidable within this
    arithmetic and budget.  Never confirms an infeasible branch.
    """
    source, target, _mid_v, _after_v, sequence = violation
    state = {'m': dict(initial), 'time': {}, 'clocks': {}, 'box': [], 'base': [],
             'timings': []}
    _activate(ts, state, {})
    splits = 0
    for tid in sequence[:-1]:
        t = by_id[tid]
        if t['kind'] == 'immediate':
            if not any(x['kind'] == 'immediate' and enabled(state['m'], x) for x in ts):
                return 'infeasible', None  # defensive; the structural path guarantees enablement
            state['timings'].append((tid, dict(state['time'])))
            mid, m2 = fire(state['m'], t)
            state['m'] = m2
            _activate(ts, state, mid, tid)
            continue
        status, won, splits = _phase2_win(ts, state, t, splits, max_splits)
        if status != 'won':
            return ('infeasible', None) if status == 'lost' else ('undecided', None)
        state = won
        when = state['clocks'][tid]
        state['timings'].append((tid, dict(when)))
        mid, m2 = fire(state['m'], t)
        state['m'] = m2
        state['time'] = dict(when)
        _activate(ts, state, mid, tid)
    if tuple(sorted(state['m'].items())) != tuple(sorted(source.items())):
        return 'infeasible', None  # defensive: path simulation diverged
    if target['kind'] == 'immediate':
        if not any(x['kind'] == 'immediate' and enabled(state['m'], x) for x in ts):
            return 'infeasible', None
        state['timings'].append((target['id'], dict(state['time'])))
    else:
        if any(x['kind'] == 'immediate' and enabled(state['m'], x) for x in ts):
            return 'infeasible', None  # enabled immediates preempt the uniform violator
        status, won, splits = _phase2_win(ts, state, target, splits, max_splits)
        if status != 'won':
            return ('infeasible', None) if status == 'lost' else ('undecided', None)
        state = won
        when = state['clocks'][target['id']]
        state['timings'].append((target['id'], dict(when)))
    box = state['box']
    timing = []
    for tid, expr in state['timings']:
        lo, hi = bounds(expr, box)
        timing.append({'transition': tid, 'time_interval': [str(lo), str(hi)]})
    mid, after = fire(state['m'], target)
    witness = {'kind': 'completion_boundary_biconditional',
               'sequence': list(sequence), 'transition': target['id'],
               'timing': timing,
               'source_marking': dict(state['m']), 'middle_marking': mid,
               'after_marking': after,
               'sample_box': [[str(a), str(b)] for a, b in box],
               'sample_support': [[str(a), str(b)] for a, b in state['base']],
               'ruling': 'reports/v2_evidence/theory_ruling_boundary_20261202.md'}
    return 'confirmed', witness


def _validity_pass(ts, initial, cm, completions, k_bound, budget):
    """Bounded global completion-boundary validity (ruling A).

    Returns ('VALID', None), ('INVALID_MODEL', witness), or
    ('VALIDITY_UNRESOLVED', detail).  VALID requires a complete structural
    exploration with no reachable violating edge; INVALID_MODEL requires a
    schedule-confirmed violation; everything else -- budget exhaustion or a
    candidate that cannot be schedule-confirmed -- is VALIDITY_UNRESOLVED,
    never INVALID_MODEL on an infeasible or undecided branch.
    """
    violations, complete = _structural_violations(
        ts, initial, cm, completions, k_bound, budget['max_nodes'], budget['max_depth'])
    infeasible = 0
    undecided = 0
    for violation in violations[:budget['max_nodes']]:
        status, witness = _confirm_violation(ts, {t['id']: t for t in ts},
                                             initial, violation, budget['max_splits'])
        if status == 'confirmed':
            return 'INVALID_MODEL', witness
        if status == 'undecided':
            undecided += 1
        else:
            infeasible += 1
    if not violations and complete:
        return 'VALID', None
    if not violations:
        return 'VALIDITY_UNRESOLVED', ('structural reachability budget exhausted before the '
                                       'global completion-boundary check completed')
    return 'VALIDITY_UNRESOLVED', (
        '%d reachable boundary-violation candidate(s) not schedule-confirmed '
        '(%d infeasible on the explored path, %d undecided, %d untried); '
        'alternative-path enumeration is not implemented'
        % (len(violations), infeasible, undecided,
           max(0, len(violations) - budget['max_nodes'])))


def solve(request):
    result = {'input_status': 'UNKNOWN', 'support_status': 'NOT_ANALYZED',
              'execution_status': 'NOT_STARTED', 'math_verdict': None,
              'evidence_status': 'UNVERIFIED', 'release_status': 'NOT_RELEASED',
              'a_P': '⊥', 'v_c': '⊥', 'v_P': None,
              'model_validity': 'NOT_EVALUATED',
              'verdict_capability': 'NONE_RECORD_LEVEL_ONLY'}
    try:
        _keys(request, ('model', 'task', 'domain', 'budget'), 'request')
        model, task, domain, budget = (request[k] for k in ('model', 'task', 'domain', 'budget'))
        _keys(model, ('initial', 'transitions'), 'model')
        task_required = ('fault_transitions', 'completion_transitions', 'completion_markings', 'observation')
        if (not isinstance(task, dict) or not set(task_required) <= set(task)
                or not set(task) <= set(task_required + ('normal_termination_markings',))):
            raise InputError('task has missing or unknown fields')
        domain_required = ('wire', 'horizon', 'k_bound')
        if (not isinstance(domain, dict) or not set(domain_required) <= set(domain)
                or not set(domain) <= set(domain_required + ('H_psi', 'B_c', 'B_d'))):
            raise InputError('domain has missing or unknown fields')
        _keys(budget, ('max_nodes', 'max_depth', 'max_splits'), 'budget')
        if domain['wire'] != 'e4-timed-box/v3':
            raise InputError('unknown wire')
        horizon = frac(domain['horizon'])
        if horizon <= 0 or type(domain['k_bound']) is not int or domain['k_bound'] < 1:
            raise InputError('positive horizon and k_bound required')
        # Optional diagnostic-spec gates (ruling yi execution notes).  H_psi
        # and B_d are nonnegative, B_c is positive (frozen TeX lines 841 and
        # 944); malformed or out-of-range values are INVALID_INPUT.
        h_psi = _gate_rational(domain, 'H_psi')
        b_c = _gate_rational(domain, 'B_c')
        b_d = _gate_rational(domain, 'B_d')
        if h_psi is not None and h_psi < 0:
            raise InvalidInput('domain.H_psi must be nonnegative')
        if b_c is not None and b_c <= 0:
            raise InvalidInput('domain.B_c must be positive (frozen TeX def:bounded-postfault-completion)')
        if b_d is not None and b_d < 0:
            raise InvalidInput('domain.B_d must be nonnegative')
        # Ruling yi item 3 (implemented): B_d > 0 propagates an independent
        # post-completion observation window over [tau_c, min{tau_c+B_d,
        # horizon}] (frozen TeX lines 670-675).  The frozen z_c leaf, the
        # fault hypothesis, the first-completion time and the B_c/v_c
        # verdict are fixed at the completing firing; window events only
        # extend the observation record (ruling yi item 4).
        b_d_active = b_d is not None and b_d > 0
        # Explicit B_d == 0 is exactly the record-level first-completion
        # truncation this engine already implements (ruling yi item 2); it is
        # deliberately indistinguishable from an absent B_d below.
        if any(type(budget[k]) is not int or budget[k] < 1 for k in budget):
            raise InputError('positive integer budget required')
        initial = _marking(model['initial'])
        if any(n > domain['k_bound'] for n in initial.values()):
            raise InputError('initial marking exceeds k_bound')
        if not isinstance(model['transitions'], list) or not model['transitions']:
            raise InputError('nonempty transition list required')
        ts = []
        ids = set()
        for raw in model['transitions']:
            _keys(raw, ('id', 'pre', 'post', 'kind', 'weight', 'delay', 'label'), 'transition')
            tid = raw['id']
            if not isinstance(tid, str) or not tid or tid in ids:
                raise InputError('invalid or duplicate transition id')
            ids.add(tid)
            if raw['label'] is not None and (not isinstance(raw['label'], str) or not raw['label']):
                raise InputError('invalid label')
            t = dict(raw, pre=_marking(raw['pre']), post=_marking(raw['post']))
            if t['kind'] == 'immediate':
                t['w'] = frac(t['weight'])
                if t['w'] <= 0 or t['delay'] is not None:
                    raise InputError('invalid immediate distribution')
            elif t['kind'] == 'uniform':
                if t['weight'] is not None or not isinstance(t['delay'], list) or len(t['delay']) != 2:
                    raise InputError('uniform requires two delay bounds and null weight')
                t['lo'], t['hi'] = map(frac, t['delay'])
                if t['lo'] < 0 or t['lo'] >= t['hi']:
                    raise InputError('uniform delay needs 0 <= lo < hi')
            else:
                raise InputError('unsupported transition kind')
            ts.append(t)
        for k in ('fault_transitions', 'completion_transitions'):
            if not isinstance(task[k], list) or any(not isinstance(x, str) for x in task[k]) or len(set(task[k])) != len(task[k]) or not set(task[k]) <= ids:
                raise InputError('invalid ' + k)
        faults, completions = set(task['fault_transitions']), set(task['completion_transitions'])
        if not completions:
            # A task declaring completion markings but no completion
            # transition can never produce a first-completion record; reject
            # it as a malformed task spec (input contract), not as a model
            # validity verdict.
            raise InputError('completion transitions required')
        if any(t['label'] is not None for t in ts if t['id'] in faults):
            raise InputError('faults must be hidden')
        if not isinstance(task['completion_markings'], list) or not task['completion_markings']:
            raise InputError('completion markings required')
        cm = [_marking(m) for m in task['completion_markings']]
        if initial in cm:
            raise InputError('initial marking is completed')
        nm_raw = task.get('normal_termination_markings', [])
        if not isinstance(nm_raw, list):
            raise InputError('normal_termination_markings must be a list')
        nm = [_marking(m) for m in nm_raw]
        obs = task['observation']
        _keys(obs, ('completion_time_edges',), 'observation')
        if not isinstance(obs['completion_time_edges'], list):
            raise InputError('observation edges must be a list')
        cuts = list(map(frac, obs['completion_time_edges']))
        if any(x < 0 for x in cuts) or any(a >= b for a, b in zip(cuts, cuts[1:])):
            raise InputError('observation edges must be strictly increasing and nonnegative')

        # Ruling A: the global completion-boundary validity pass runs BEFORE
        # propagation and gates everything below.  INVALID_MODEL suppresses
        # every diagnostic output; VALIDITY_UNRESOLVED lets the record-level
        # propagation run but flags every validity-dependent field.
        validity_status, validity_payload = _validity_pass(
            ts, initial, cm, completions, domain['k_bound'], budget)
        if validity_status == 'INVALID_MODEL':
            result.update({'input_status': 'INVALID_MODEL', 'execution_status': 'NOT_EXECUTED',
                           'model_validity': 'INVALID',
                           'reason': 'reachable completion-boundary biconditional violation with a feasible schedule (ruling A)',
                           'boundary_witness': validity_payload,
                           'verdict_capability': 'NONE_INVALID_MODEL'})
            return result

        def activate(state, mid, fired=None):
            _activate(ts, state, mid, fired)

        root = {'m': initial, 'time': {}, 'clocks': {}, 'box': [], 'base': [],
                'weight': F(1), 'fault': False, 'done': False, 'history': [],
                'splits': 0, 'depth': 0, 'first_fault_time': None, 'timings': []}
        root['node_id'] = '0'
        next_node_id = 0
        def identify(child):
            nonlocal next_node_id
            next_node_id += 1
            child['node_id'] = str(next_node_id)
        activate(root, {})
        queue = [root]
        leaves, frontier, edges = [], [], []
        count = 0
        def mass(s):
            value = s['weight']
            for (a, b), (lo, hi) in zip(s['box'], s['base']):
                value *= (b-a)/(hi-lo)
            return value
        def snapshot(s, reason, termination=None):
            return {'node_id': s['node_id'], 'reason': reason, 'termination': termination, 'marking': s['m'], 'history': s['history'],
                    'fault_before_completion': s['fault'], 'completed': s['done'],
                    'first_fault_time': _encode_expr(s['first_fault_time']) if s['first_fault_time'] is not None else None,
                    'mass': str(mass(s)), 'box': [[str(a), str(b)] for a, b in s['box']],
                    'sample_support': [[str(a), str(b)] for a, b in s['base']],
                    'time_affine': _encode_expr(s['time']),
                    'clock_deadlines': {k: _encode_expr(v) for k, v in s['clocks'].items()}}
        def clone(s):
            return dict(s, m=dict(s['m']), clocks=dict(s['clocks']), box=list(s['box']),
                        base=list(s['base']), history=list(s['history']),
                        timings=list(s['timings']))
        def subdivide(s, reason):
            if not s['box'] or s['splits'] >= budget['max_splits']:
                record_frontier(s, reason)
                return
            # Longest relative side; all sides remain rational and positive.
            i = max(range(len(s['box'])), key=lambda j: (s['box'][j][1]-s['box'][j][0])/(s['base'][j][1]-s['base'][j][0]))
            a, b = s['box'][i]
            c = (a+b)/2
            children = []
            for interval in ((a,c),(c,b)):
                child = clone(s)
                child['box'][i] = interval
                child['splits'] += 1
                identify(child)
                children.append(child)
            edges.append({'kind': 'split', 'parent_mass': str(mass(s)),
                          'parent_history': list(s['history']), 'parent_state': snapshot(s, 'split_parent'),
                          'child_states': [snapshot(x, 'split_child') for x in children],
                          'child_masses': [str(mass(x)) for x in children], 'coordinate': i, 'cut': str(c)})
            queue.extend(children)

        # --- H_psi / B_c record-level refinement -------------------------
        def axis_cut(expr, threshold):
            # Coordinate and exact rational value where an axis-parallel
            # affine hyperplane expr = threshold crosses the box; None when
            # the hyperplane is oblique (more than one nonzero coefficient).
            items = [(i, c) for i, c in expr.items() if i != -1 and c]
            if len(items) != 1:
                return None
            i, c = items[0]
            return i, (threshold - expr.get(-1, F(0))) / c

        def boundary_split(s, coord, cut, reason):
            # Split AT the domain boundary (never a midpoint); child masses
            # conserve the parent mass exactly.
            a, b = s['box'][coord]
            children = []
            for interval in ((a, cut), (cut, b)):
                child = clone(s)
                child['box'][coord] = interval
                child['splits'] += 1
                identify(child)
                children.append(child)
            edges.append({'kind': 'split', 'parent_mass': str(mass(s)),
                          'parent_history': list(s['history']), 'parent_state': snapshot(s, 'split_parent'),
                          'child_states': [snapshot(x, 'split_child') for x in children],
                          'child_masses': [str(mass(x)) for x in children],
                          'coordinate': coord, 'cut': str(cut), 'reason': reason})
            queue.extend(children)

        def window_fields(s, termination, allow_split):
            # Record-level H1 membership of first_fault_time against H_psi
            # (frozen TeX def:probability-hypotheses, boundary inclusive).
            # A leaf without a fault ended fault-free (tau_f = infinity); a
            # frontier state without a fault may still fault in-window.
            f = s['first_fault_time']
            if f is None:
                if termination is not None:
                    return {'h1_window': 'H0_for_window'}
                return {'h1_window': 'UNRESOLVED',
                        'h1_window_note': 'no fault yet on an unfinished history'}
            lo, hi = bounds(f, s['box'])
            if hi <= h_psi:
                return {'h1_window': 'H1'}
            if lo > h_psi:
                return {'h1_window': 'H0_for_window'}
            if lo == h_psi:
                return {'h1_window': 'H0_for_window',
                        'h1_window_note': 'min face at H_psi assigned to H1 (zero box mass)'}
            cut = axis_cut(f, h_psi)
            if (allow_split and cut is not None and s['box']
                    and s['box'][cut[0]][0] < cut[1] < s['box'][cut[0]][1]
                    and s['splits'] < budget['max_splits']):
                boundary_split(s, cut[0], cut[1], 'h_psi boundary')
                return None
            return {'h1_window': 'UNRESOLVED'}

        def bc_fields(s, termination, window, allow_split):
            # Record-level bounded post-fault completion status (frozen TeX
            # def:bounded-postfault-completion and line 1615).  The B_c
            # obligation applies only to H1-candidate faulted histories.
            if not s['fault']:
                if termination is not None:
                    return {'b_c_status': 'not_applicable'}
                return {'b_c_status': 'unresolved',
                        'b_c_note': 'frontier state; fault and completion unresolved'}
            if window == 'H0_for_window':
                return {'b_c_status': 'not_applicable'}
            if window == 'UNRESOLVED':
                return {'b_c_status': 'unresolved',
                        'b_c_note': 'H1 window membership unresolved'}
            if termination is None:
                return {'b_c_status': 'unresolved',
                        'b_c_note': 'frontier state; completion unresolved'}
            if termination in ('z_d', 'z_e'):
                return {'b_c_status': 'violation',
                        'b_c_note': 'faulted noncompletion termination (frozen TeX line 1615)'}
            if termination == 'z_c':
                delay = affine_add(s['time'], s['first_fault_time'], -1)
                lo, hi = bounds(delay, s['box'])
                out = {'b_c_delay': [str(lo), str(hi)]}
                if hi <= b_c:
                    out['b_c_status'] = 'satisfied'
                elif lo > b_c:
                    out['b_c_status'] = 'violation'
                elif lo == b_c:
                    out['b_c_status'] = 'violation'
                    out['b_c_note'] = ('min face at B_c satisfied (zero box mass); '
                                       'positive-mass interior exceeds B_c')
                else:
                    cut = axis_cut(delay, b_c)
                    if (allow_split and cut is not None and s['box']
                            and s['box'][cut[0]][0] < cut[1] < s['box'][cut[0]][1]
                            and s['splits'] < budget['max_splits']):
                        boundary_split(s, cut[0], cut[1], 'b_c boundary')
                        return None
                    out['b_c_status'] = 'unresolved'
                return out
            # z_h: theta_f at the horizon is horizon - first_fault_time (the
            # recorded time_affine is the last firing time, not the horizon).
            # The engine forms z_h only after every endpoint-allowed firing
            # has been processed (no enabled immediate, every uniform
            # deadline beyond the horizon), so the frozen TeX line 842
            # endpoint rule applies exactly: theta_f >= B_c violates,
            # equality included.
            theta = affine_add({-1: horizon}, s['first_fault_time'], -1)
            lo, hi = bounds(theta, s['box'])
            out = {'b_c_delay': [str(lo), str(hi)]}
            if lo >= b_c:
                out['b_c_status'] = 'violation'
                out['b_c_note'] = ('theta_f(horizon) >= B_c over the whole box; endpoint '
                                   'equality violates (frozen TeX line 842)')
            elif hi < b_c:
                out['b_c_status'] = 'unresolved'
                out['b_c_note'] = ('truncated before the B_c deadline; completion beyond '
                                   'the horizon is unobserved')
            elif hi == b_c:
                out['b_c_status'] = 'unresolved'
                out['b_c_note'] = ('only the zero-mass theta_f=B_c endpoint face violates '
                                   '(frozen TeX line 1615); interior truncated before the deadline')
            else:
                cut = axis_cut(theta, b_c)
                if (allow_split and cut is not None and s['box']
                        and s['box'][cut[0]][0] < cut[1] < s['box'][cut[0]][1]
                        and s['splits'] < budget['max_splits']):
                    boundary_split(s, cut[0], cut[1], 'b_c endpoint boundary')
                    return None
                out['b_c_status'] = 'unresolved'
            return out

        def refine_fields(s, termination, allow_split):
            fields = {}
            window = None
            if h_psi is not None:
                wf = window_fields(s, termination, allow_split)
                if wf is None:
                    return None
                fields.update(wf)
                window = wf['h1_window']
            if b_c is not None:
                bf = bc_fields(s, termination, window, allow_split)
                if bf is None:
                    return None
                fields.update(bf)
            return fields

        def record_leaf(s, reason, termination, extra=None):
            fields = refine_fields(s, termination, True)
            if fields is None:
                return False  # subdivided AT a domain boundary; children re-queued
            leaf = snapshot(s, reason, termination)
            if extra:
                leaf.update(extra)
            leaf.update(fields)
            leaves.append(leaf)
            return True

        def record_frontier(s, reason):
            entry = snapshot(s, reason)
            entry.update(refine_fields(s, None, False))
            frontier.append(entry)

        # --- B_d post-completion observation window (ruling yi item 3) ----
        window_records = []
        window_node_seq = 0

        def next_window_id():
            # Window node ids come from a separate sequence so diagnostic
            # node ids (and therefore every frozen leaf) are identical to a
            # B_d=0 run.
            nonlocal window_node_seq
            window_node_seq += 1
            return 'w' + str(window_node_seq)

        def window_completeness(s):
            # Frozen TeX line 672: the full B_d window is collected only when
            # tau_c + B_d <= H_A; a horizon-truncated window is flagged here,
            # never silently claimed complete.
            lo, hi = bounds(affine_add(s['window_end_expr'], {-1: horizon}, -1), s['box'])
            if hi <= 0:
                return 'yes'
            if lo > 0:
                return 'no'
            return 'unresolved'

        def close_window_path(s, reason, note=None, partial=False):
            # Close one window path into its leaf's observation record.  The
            # record is evidence BESIDE the frozen z_c leaf: it never enters
            # the diagnostic leaves/frontier/edges ledger, the fault
            # hypothesis, the completion time or the B_c/v_c verdict
            # (ruling yi item 4).  Budget/boundary stops keep the unfinished
            # path as PARTIAL evidence with unresolved window mass.
            rec = s['window_record']
            entry = {'node_id': s['node_id'], 'history': list(s['history']),
                     'events': list(s['window_events']),
                     'window_faults': list(s['window_faults']),
                     'fault_in_window': bool(s['window_faults']),
                     'close_reason': reason,
                     'mass': str(mass(s)),
                     'box': [[str(a), str(b)] for a, b in s['box']],
                     'sample_support': [[str(a), str(b)] for a, b in s['base']],
                     'time_affine': _encode_expr(s['time']),
                     'window_complete': window_completeness(s)}
            if note:
                entry['note'] = note
            if partial:
                rec['status'] = 'PARTIAL'
                rec['unresolved_window_mass'] = str(F(rec['unresolved_window_mass']) + mass(s))
                rec['partial_paths'].append(entry)
            else:
                rec['paths'].append(entry)

        def spawn_window(s):
            # Open the independent post-completion observation channel for a
            # just-recorded z_c leaf (ruling yi item 3).  The continuation
            # inherits marking, time, clocks, box and mass but never re-enters
            # the diagnostic ledger; the frozen leaf above is byte-identical
            # to a B_d=0 run.
            rec = {'leaf_node_id': s['node_id'],
                   'completion_history': list(s['history']),
                   'window_start': _encode_expr(s['time']),
                   'window_end': _encode_expr(affine_add(s['time'], {-1: b_d})),
                   'horizon': str(horizon),
                   'status': 'COMPLETE', 'paths': [], 'partial_paths': [],
                   'edges': [], 'unresolved_window_mass': '0'}
            window_records.append(rec)
            w = clone(s)
            w['node_id'] = next_window_id()
            w['window_open'] = True
            w['window_record'] = rec
            w['window_events'] = []
            w['window_faults'] = []
            w['window_end_expr'] = affine_add(s['time'], {-1: b_d})
            queue.append(w)

        def window_split(s, intervals, reason, coordinate, cut):
            children = []
            for interval in intervals:
                child = clone(s)
                child['box'][coordinate] = interval
                child['splits'] += 1
                child['node_id'] = next_window_id()
                children.append(child)
            s['window_record']['edges'].append(
                {'kind': 'window_split', 'parent_node_id': s['node_id'],
                 'parent_mass': str(mass(s)),
                 'child_masses': [str(mass(x)) for x in children],
                 'coordinate': coordinate, 'cut': str(cut), 'reason': reason})
            queue.extend(children)

        def window_subdivide(s, reason):
            if not s['box'] or s['splits'] >= budget['max_splits']:
                close_window_path(s, 'budget', partial=True,
                                  note='window competition unresolved within the split budget')
                return
            # Longest relative side, same discipline as the diagnostic
            # propagation; all sides remain rational and positive.
            i = max(range(len(s['box'])),
                    key=lambda j: (s['box'][j][1]-s['box'][j][0])/(s['base'][j][1]-s['base'][j][0]))
            a, b = s['box'][i]
            c = (a+b)/2
            window_split(s, ((a, c), (c, b)), reason, i, c)

        def window_boundary_split(s, coord, cut, reason):
            # Split AT the window end / horizon (never a midpoint); child
            # masses conserve the parent mass exactly.
            a, b = s['box'][coord]
            window_split(s, ((a, cut), (cut, b)), reason, coord, cut)

        def expand_window(s):
            # Propagate one post-completion window state.  Returns a boundary
            # witness dict when the propagation itself reaches a reachable
            # completion-boundary violation (ruling A item 3 applies to this
            # discovery path too), else None.
            rec = s['window_record']
            if s['m'] in nm:
                # A model-defined normal termination ends the observable
                # post-completion run; the window closes.
                close_window_path(s, 'normal_termination')
                return None
            en = [t for t in ts if enabled(s['m'], t)]
            if not en:
                close_window_path(s, 'deadlock')
                return None
            immediate = [t for t in en if t['kind'] == 'immediate']
            if immediate:
                total = sum((t['w'] for t in immediate), F(0))
                chosen = [(t, t['w']/total, s['time']) for t in immediate]
            else:
                candidates = [t for t in en if t['kind'] == 'uniform']
                winners = _uniform_winners(s, candidates)
                if len(winners) != 1:
                    window_subdivide(s, 'window competition unresolved')
                    return None
                t = winners[0]
                deadline = s['clocks'][t['id']]
                # The frozen TeX window is [tau_c, min{tau_c+B_d, H_A}]
                # (lines 670-675), a CLOSED interval: an event at exactly
                # tau_c+B_d or exactly the horizon is in-window.  Persistent
                # clocks keep their sampled absolute deadlines (no
                # resampling); activate() below resamples only a fired
                # transition that stays enabled, exactly as in the
                # diagnostic propagation.
                d_minus_e = affine_add(deadline, s['window_end_expr'], -1)
                lo_e, hi_e = bounds(d_minus_e, s['box'])
                lo_d, hi_d = bounds(deadline, s['box'])
                if lo_e > 0:
                    close_window_path(s, 'window_end')
                    return None
                if lo_d > horizon:
                    close_window_path(s, 'window_horizon')
                    return None
                if hi_e > 0 or hi_d > horizon:
                    if lo_e == 0:
                        # Only the zero-mass endpoint face d = tau_c+B_d is
                        # in-window (closed interval); the positive-mass
                        # interior lies beyond the window (zero-mass face
                        # discipline as in the B_c endpoint rule).
                        close_window_path(s, 'window_end',
                                          note='zero-mass endpoint face at tau_c+B_d in-window; '
                                               'positive-mass interior beyond the window')
                        return None
                    if lo_d == horizon and hi_d > horizon:
                        close_window_path(s, 'window_horizon',
                                          note='zero-mass endpoint face at the horizon in-window; '
                                               'positive-mass interior beyond the horizon')
                        return None
                    cut = axis_cut(d_minus_e, F(0)) if hi_e > 0 else None
                    reason = 'b_d window boundary'
                    if cut is None and hi_d > horizon:
                        cut = axis_cut(deadline, horizon)
                        reason = 'b_d horizon boundary'
                    if (cut is not None and s['box'][cut[0]][0] < cut[1] < s['box'][cut[0]][1]
                            and s['splits'] < budget['max_splits']):
                        window_boundary_split(s, cut[0], cut[1], reason)
                    else:
                        # Oblique window-end hyperplane or split budget
                        # exhausted: keep the whole mass as explicit
                        # unresolved window mass instead of approximating.
                        close_window_path(s, 'unresolved_window_boundary', partial=True)
                    return None
                chosen = [(t, F(1), deadline)]
            children = []
            for t, probability, when in chosen:
                child = clone(s)
                child['weight'] *= probability
                child['time'] = dict(when)
                child['timings'] = s['timings'] + [(t['id'], dict(when))]
                mid, child['m'] = fire(s['m'], t)
                if any(n > domain['k_bound'] for n in child['m'].values()):
                    raise InputError('reachable marking exceeds k_bound')
                if s['m'] not in cm and ((t['id'] in completions) != (child['m'] in cm)):
                    # Ruling A item 3 on the window discovery path: the
                    # window propagation itself reached a reachable boundary
                    # violation (possible only while the global pass is
                    # VALIDITY_UNRESOLVED).  Same status word, same witness
                    # obligation; every diagnostic output is suppressed.
                    timing = []
                    for fired_id, fired_expr in child['timings']:
                        tlo, thi = bounds(fired_expr, s['box'])
                        timing.append({'transition': fired_id,
                                       'time_interval': [str(tlo), str(thi)]})
                    return {'kind': 'completion_boundary_biconditional',
                            'discovery': 'observation-window propagation',
                            'sequence': list(s['history']) + [t['id']],
                            'transition': t['id'], 'timing': timing,
                            'source_marking': dict(s['m']), 'middle_marking': mid,
                            'after_marking': dict(child['m']),
                            'sample_box': [[str(a), str(b)] for a, b in s['box']],
                            'sample_support': [[str(a), str(b)] for a, b in s['base']],
                            'ruling': 'reports/v2_evidence/theory_ruling_boundary_20261202.md'}
                child['history'].append(t['id'])
                child['window_events'] = s['window_events'] + [
                    {'transition': t['id'], 'label': t['label'], 'time': _encode_expr(when)}]
                child['window_faults'] = list(s['window_faults'])
                if t['id'] in faults:
                    # An in-window fault is observation evidence only; the
                    # frozen hypothesis and first_fault_time are unchanged
                    # (ruling yi item 4).
                    child['window_faults'].append(t['id'])
                child['depth'] += 1
                activate(child, mid, t['id'])
                child['node_id'] = next_window_id()
                children.append(child)
            rec['edges'].append({'kind': 'window_fire', 'parent_node_id': s['node_id'],
                                 'parent_mass': str(mass(s)),
                                 'transitions': [t['id'] for t, _, _ in chosen],
                                 'child_masses': [str(mass(x)) for x in children]})
            queue.extend(children)
            return None

        while queue:
            s = queue.pop()
            if count >= budget['max_nodes'] or s['depth'] >= budget['max_depth']:
                if s.get('window_open'):
                    # Window work shares the declared budget; exhaustion here
                    # truncates the observation window only, never the frozen
                    # diagnostic record.
                    close_window_path(s, 'budget', partial=True)
                else:
                    record_frontier(s, 'budget')
                continue
            count += 1
            if s.get('window_open'):
                violation = expand_window(s)
                if violation is not None:
                    result.update({'input_status': 'INVALID_MODEL',
                                   'execution_status': 'NOT_EXECUTED',
                                   'model_validity': 'INVALID',
                                   'reason': 'reachable completion-boundary biconditional violation '
                                             'with a feasible schedule (ruling A)',
                                   'boundary_witness': violation,
                                   'verdict_capability': 'NONE_INVALID_MODEL'})
                    return result
                continue
            en = [t for t in ts if enabled(s['m'], t)]
            immediate = [t for t in en if t['kind'] == 'immediate']
            if s['done']:
                low, high = bounds(s['time'], s['box'])
                # Constant cut values are atoms and belong to the bin on the right;
                # equality on a nonconstant affine expression has zero box mass.
                left = sum(low >= x for x in cuts)
                right = left if low == high else sum(high > x for x in cuts)
                if left != right:
                    subdivide(s, 'observation bin unresolved')
                elif record_leaf(s, 'first_completion', 'z_c', {'observation_bin': left}):
                    if b_d_active:
                        # Ruling yi item 3: the frozen z_c leaf is recorded;
                        # NOW propagate the independent post-completion
                        # observation window from the same state.
                        spawn_window(s)
                continue
            if s['m'] in nm:
                # Explicit model-defined noncompletion termination; it preempts
                # both deadlock and further firing, even with enabled
                # continuations, which are recorded but not explored here.
                record_leaf(s, 'normal_termination', 'z_e', {'unexplored_continuations': bool(en)})
                continue
            if not en:
                record_leaf(s, 'deadlock', 'z_d')
                continue
            chosen = []
            competition = None
            if immediate:
                total = sum((t['w'] for t in immediate), F(0))
                chosen = [(t, t['w']/total, s['time']) for t in immediate]
            else:
                candidates = [t for t in en if t['kind'] == 'uniform']
                winners = _uniform_winners(s, candidates)
                if len(winners) != 1:
                    subdivide(s, 'competition unresolved')
                    continue
                t = winners[0]
                deadline = s['clocks'][t['id']]
                lo, hi = bounds(deadline, s['box'])
                if lo > horizon:
                    record_leaf(s, 'analysis_horizon', 'z_h')
                    continue
                if hi > horizon:
                    subdivide(s, 'analysis horizon unresolved')
                    continue
                competition = {'winner': t['id'], 'losers': {}}
                for u in candidates:
                    if u is t:
                        continue
                    mlo, mhi = bounds(affine_add(deadline, s['clocks'][u['id']], -1), s['box'])
                    competition['losers'][u['id']] = [str(mlo), str(mhi)]
                chosen = [(t, F(1), deadline)]
            children = []
            for t, probability, when in chosen:
                child = clone(s)
                child['weight'] *= probability
                child['time'] = dict(when)
                child['timings'] = s['timings'] + [(t['id'], dict(when))]
                mid, child['m'] = fire(s['m'], t)
                if any(n > domain['k_bound'] for n in child['m'].values()):
                    raise InputError('reachable marking exceeds k_bound')
                if not s['done'] and ((t['id'] in completions) != (child['m'] in cm)):
                    # Ruling A item 3: the propagation itself reached a
                    # reachable boundary violation.  This is possible only
                    # when the global pass was VALIDITY_UNRESOLVED (a VALID
                    # pass has already excluded every reachable violating
                    # edge), but the status word and the witness obligation
                    # are the same: INVALID_MODEL with a replayable witness.
                    # The current box is non-empty by construction, so every
                    # sample in it realizes this schedule.
                    timing = []
                    for fired_id, fired_expr in child['timings']:
                        tlo, thi = bounds(fired_expr, s['box'])
                        timing.append({'transition': fired_id,
                                       'time_interval': [str(tlo), str(thi)]})
                    witness = {'kind': 'completion_boundary_biconditional',
                               'discovery': 'first-completion propagation',
                               'sequence': list(s['history']) + [t['id']],
                               'transition': t['id'], 'timing': timing,
                               'source_marking': dict(s['m']), 'middle_marking': mid,
                               'after_marking': dict(child['m']),
                               'sample_box': [[str(a), str(b)] for a, b in s['box']],
                               'sample_support': [[str(a), str(b)] for a, b in s['base']],
                               'ruling': 'reports/v2_evidence/theory_ruling_boundary_20261202.md'}
                    result.update({'input_status': 'INVALID_MODEL',
                                   'execution_status': 'NOT_EXECUTED',
                                   'model_validity': 'INVALID',
                                   'reason': 'reachable completion-boundary biconditional violation '
                                             'with a feasible schedule (ruling A)',
                                   'boundary_witness': witness,
                                   'verdict_capability': 'NONE_INVALID_MODEL'})
                    return result
                child['fault'] = s['fault'] or (not s['done'] and t['id'] in faults)
                if not s['fault'] and not s['done'] and t['id'] in faults:
                    # Affine absolute time of the first fault firing on this
                    # history; later H1/H_psi refinement reads this expression.
                    child['first_fault_time'] = dict(when)
                child['done'] = s['done'] or t['id'] in completions
                child['history'].append(t['id'])
                child['depth'] += 1
                activate(child, mid, t['id'])
                identify(child)
                children.append(child)
            edge = {'kind': 'fire', 'parent_history': s['history'], 'parent_mass': str(mass(s)),
                    'parent_state': snapshot(s, 'fire_parent'),
                    'child_states': [snapshot(x, 'fire_child') for x in children],
                    'transitions': [t['id'] for t, _, _ in chosen],
                    'child_masses': [str(mass(x)) for x in children]}
            if competition is not None:
                # Resolved uniform competition: loser margins let support_check
                # enumerate the zero-mass deadline-tie hyperplanes that the
                # box-mass computation assigns to the strict winner.
                edge['competition'] = competition
                edge['parent_state'] = snapshot(s, 'competition_parent')
            edges.append(edge)
            queue.extend(children)
        lm = sum((F(x['mass']) for x in leaves), F(0))
        fm = sum((F(x['mass']) for x in frontier), F(0))
        window_partial = any(rec['status'] == 'PARTIAL' for rec in window_records)
        capability = ('V_C_CANDIDATE_RECORD_LEVEL' if b_c is not None else
                      'H1_WINDOW_RECORD_LEVEL_ONLY' if h_psi is not None else
                      'B_D_WINDOW_RECORD_LEVEL_ONLY' if b_d_active else
                      'NONE_RECORD_LEVEL_ONLY')
        result.update({'input_status': 'PARTIALLY_VALIDATED' if validity_status == 'VALID' else 'VALIDITY_UNRESOLVED',
                       'model_validity': validity_status,
                       'support_status': 'UNCERTIFIED',
                       'execution_status': 'EXHAUSTED' if not frontier and not window_partial else 'PARTIAL',
                       'leaves': leaves, 'frontier': frontier, 'edges': edges,
                       'leaf_mass': str(lm), 'frontier_mass': str(fm), 'total_mass': str(lm+fm),
                       'expanded_nodes': count,
                       'verdict_capability': capability,
                       'reason': 'first-completion propagation only; support and Algorithm 4.1 '
                                 'certification are pending'
                                 + ('; the B_d post-completion observation window is recorded as a '
                                    'record-level candidate beside the frozen leaves'
                                    if b_d_active else '')})
        if b_d_active:
            # The observation windows are evidence BESIDE the frozen leaves
            # (ruling yi items 3-4): they are not part of the diagnostic mass
            # ledger above (each window's paths plus its unresolved mass sum
            # to the frozen leaf mass), and they never change the fault
            # hypothesis, the first-completion time or the B_c/v_c verdict.
            result['observation_windows'] = window_records
            result['b_d'] = {'B_d': str(b_d),
                             'basis': 'record_level_observation_window_candidate',
                             'window_rule': ('post-completion observation over '
                                             '[tau_c, min{tau_c+B_d, horizon}], a closed interval '
                                             '(frozen TeX lines 670-675); persistent clocks keep '
                                             'their sampled absolute deadlines (no resampling); an '
                                             'event at exactly tau_c+B_d or the horizon is in-window'),
                             'isolation': ('frozen z_c leaves, fault hypotheses, first-completion '
                                           'times and the B_c/v_c verdict are fixed at the '
                                           'completing firing; window events only extend the '
                                           'observation record (ruling yi item 4)'),
                             'windows': len(window_records),
                             'partial_windows': sum(1 for rec in window_records
                                                    if rec['status'] == 'PARTIAL'),
                             'unresolved_window_mass': str(sum(
                                 (F(rec['unresolved_window_mass']) for rec in window_records),
                                 F(0)))}
        if validity_status != 'VALID':
            result['validity_detail'] = validity_payload
        if h_psi is not None:
            wm = {'H1': F(0), 'H0_for_window': F(0), 'UNRESOLVED': F(0)}
            for x in leaves + frontier:
                wm[x['h1_window']] += F(x['mass'])
            result['h_psi'] = {'H_psi': str(h_psi), 'basis': 'record_level_first_fault_time',
                               'h1_mass': str(wm['H1']),
                               'h0_for_window_mass': str(wm['H0_for_window']),
                               'unresolved_window_mass': str(wm['UNRESOLVED'])}
        if b_c is not None:
            sm = {'satisfied': F(0), 'violation': F(0), 'unresolved': F(0), 'not_applicable': F(0)}
            for x in leaves + frontier:
                sm[x['b_c_status']] += F(x['mass'])
            witnesses = [{'history': x['history'], 'termination': x['termination'],
                          'marking': x['marking'], 'b_c_delay': x.get('b_c_delay'),
                          'note': x.get('b_c_note')}
                         for x in leaves if x['b_c_status'] == 'violation']
            if witnesses:
                # A record-level violation witness is a fact independent of
                # the validity pass outcome.
                v_c = 0
            elif sm['unresolved'] > 0 or frontier or validity_status != 'VALID':
                v_c = '⊥'
            else:
                v_c = 1
            result['v_c'] = v_c
            result['v_c_basis'] = 'record_level_completion_support_candidate_not_a_certificate'
            result['b_c'] = {'B_c': str(b_c), 'basis': 'record_level_completion_support_candidate',
                             'status_mass': {k: str(v) for k, v in sm.items()},
                             'witnesses': witnesses,
                             'endpoint_rule': ('z_h: theta_f(horizon) >= B_c violates with equality '
                                               'included (frozen TeX line 842); a zero-mass-only '
                                               'endpoint face stays unresolved (frozen TeX line 1615)')}
        return result
    except InvalidInput as exc:
        result.update({'input_status': 'INVALID_INPUT', 'execution_status': 'NOT_EXECUTED',
                       'reason': str(exc), 'verdict_capability': 'NONE_INPUT_REJECTED'})
        return result
    except (InputError, KeyError, TypeError, ValueError) as exc:
        result.update({'input_status': 'INVALID_OR_UNSUPPORTED', 'execution_status': 'NOT_EXECUTED',
                       'reason': str(exc), 'verdict_capability': 'NONE_INPUT_REJECTED'})
        return result
