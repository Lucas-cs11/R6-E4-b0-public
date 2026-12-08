"""Independent replay and coupled-feasibility certificate for
``def:prob-critical-pair`` (frozen TeX lines 850-856).

The previous support-layer certificate was structural plus one representative
point: it replayed the transition sequence without time, then compared the
last recorded firing instant of two hand-picked runs.  That is not the frozen
definition.  This module replaces it with a certificate that, from the
original net alone:

* replays BOTH histories step by step: exact rational firing times, markings
  before/after each firing, the full enabled set, persistent / newly enabled
  clocks through the standard activation rule, immediate priority, the
  completion-boundary biconditional, the post-completion B_d window and the
  actual termination;
* recomputes the H0/H1 window class and the B_c bounded-completion delay from
  each run's own first fault (inclusive at H_psi), never from a caller flag;
* derives the observation ``Y`` from each run (visible word + completion
  record, exact for continuous observation or half-open-bin for quantized
  observation) instead of accepting a caller-supplied observation;
* builds the exact path polytope of each history as a difference-bound matrix
  over the prefix-sum variables ``S_i`` (all constraints are interval bounds on
  sums of delays, so the DBM is exact), couples the two DBMs through the
  common observation, and decides feasibility exactly over the rationals.
  A feasible DBM is a proof for the whole polytope, not for a sampled point;
  the common completion-time interval is reported as algebraic evidence.

Fail-closed: a missing field, an unevaluable instant, a replay failure or an
unsolved LP can only produce ``not_certified``/``unresolved``, never True.
Zero mass is *not* a rejection reason: ``mass`` is recorded next to
``support_feasible``, ``critical_pair_status`` and
``completion_violation_status`` and never gates the certificate.
"""
from fractions import Fraction as F

SCHEMA = 'R6_E4_N02_CRITICAL_PAIR_V5'

CONTINUOUS = 'continuous'
QUANTIZED = 'quantized'
ATOM = 'atom'


class PairUncertified(Exception):
    """A definite failure to certify; the code is recorded in ``missing``."""

    def __init__(self, code, detail=''):
        super().__init__(code + (': ' + detail if detail else ''))
        self.code = code
        self.detail = detail


# ---------------------------------------------------------------------------
# exact rational helpers and net semantics (identical to the frozen engine)
# ---------------------------------------------------------------------------

def _rat(value, where):
    if isinstance(value, bool) or not isinstance(value, (str, int, F)):
        raise PairUncertified('%s_not_rational' % where)
    try:
        return F(value)
    except (TypeError, ValueError, ZeroDivisionError):
        raise PairUncertified('%s_not_rational' % where)


def is_timed(t):
    return t.get('kind') in ('uniform', 'poly')


def support(t):
    """Exact closed delay support ``[a, b]`` of one timed transition."""
    kind = t.get('kind')
    if kind == 'uniform':
        delay = t.get('delay')
        if not isinstance(delay, (list, tuple)) or len(delay) != 2:
            raise PairUncertified('transition_support_missing')
        lo, hi = _rat(delay[0], 'delay'), _rat(delay[1], 'delay')
    elif kind == 'poly':
        density = t.get('density') or {}
        raw = density.get('support')
        if not isinstance(raw, (list, tuple)) or len(raw) != 2:
            raise PairUncertified('transition_support_missing')
        lo, hi = _rat(raw[0], 'density.support'), _rat(raw[1], 'density.support')
    else:
        raise PairUncertified('transition_kind_invalid')
    if lo < 0 or lo >= hi:
        raise PairUncertified('transition_support_invalid')
    return lo, hi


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


def _label(t):
    return t.get('label')


# ---------------------------------------------------------------------------
# exact difference-bound matrix (all constraints are x_j - x_i <= c)
# ---------------------------------------------------------------------------

class DBM:
    """Exact rational DBM; ``le(i, j, c)`` means ``x_j - x_i <= c``."""

    def __init__(self, n):
        self.n = n
        self.d = [[None] * n for _ in range(n)]
        for i in range(n):
            self.d[i][i] = F(0)

    def le(self, i, j, c):
        if i == j:
            # x_i - x_i = 0 <= c; a negative constant is an immediate
            # contradiction, recorded on the diagonal.
            if c < self.d[i][i]:
                self.d[i][i] = c
            return
        if self.d[i][j] is None or c < self.d[i][j]:
            self.d[i][j] = c

    def eq(self, i, j, c=0):
        self.le(i, j, c)
        self.le(j, i, -c)

    def close(self):
        d = self.d
        n = self.n
        for k in range(n):
            dk = d[k]
            for i in range(n):
                dik = d[i][k]
                if dik is None:
                    continue
                di = d[i]
                for j in range(n):
                    dkj = dk[j]
                    if dkj is None:
                        continue
                    value = dik + dkj
                    if di[j] is None or value < di[j]:
                        di[j] = value

    def feasible(self):
        self.close()
        return all(self.d[i][i] is not None and self.d[i][i] >= 0
                   for i in range(self.n))

    def upper(self, i, j):
        """Exact upper bound of ``x_j - x_i`` after closure, or None."""
        return self.d[i][j]

    def lower(self, i, j):
        value = self.d[j][i]
        return None if value is None else -value


# ---------------------------------------------------------------------------
# independent replay of one recorded history
# ---------------------------------------------------------------------------

def replay_run(ts, initial, cm, faults, completions, run, *,
               h_psi, b_c, b_d, horizon):
    """Replay one recorded run against the original net.

    Returns a dict with the reconstructed timed execution.  Every field is
    recomputed; recorded ``marking``/``fault``/``completed`` flags are only
    cross-checked, never trusted.  Raise ``PairUncertified`` on any missing
    field, bad clock, illegal time point or illegal enabled/priority step.
    """
    if not isinstance(run, dict):
        raise PairUncertified('run_missing')
    history = run.get('history')
    if not isinstance(history, list) or not history:
        raise PairUncertified('history_missing')
    if any(not isinstance(tid, str) or not tid for tid in history):
        raise PairUncertified('history_invalid')
    raw_times = run.get('firing_times')
    if not isinstance(raw_times, list) or len(raw_times) != len(history):
        raise PairUncertified('firing_times_missing')
    times = [_rat(x, 'firing_time') for x in raw_times]
    if any(b < a for a, b in zip(times, times[1:])):
        raise PairUncertified('firing_times_not_monotone')
    if h_psi is None:
        raise PairUncertified('h_psi_missing')
    by_id = {t['id']: t for t in ts}
    m = dict(initial)
    act = {t['id']: 0 for t in ts if is_timed(t) and enabled(m, t)}
    times_abs = [F(0)] + times
    done = False
    done_index = None
    done_time = None
    first_fault_index = None
    first_fault_time = None
    word = []
    steps = []
    for i, tid in enumerate(history):
        when = times[i]
        if horizon is not None and when > horizon:
            raise PairUncertified('outside_horizon')
        t = by_id.get(tid)
        if t is None:
            raise PairUncertified('unknown_transition')
        if not enabled(m, t):
            raise PairUncertified('transition_not_enabled')
        imms = [u for u in ts
                if u.get('kind') == 'immediate' and enabled(m, u)]
        unis = [u for u in ts if is_timed(u) and enabled(m, u)]
        if done:
            if b_d is None:
                raise PairUncertified('post_completion_without_bd')
            if when > done_time + b_d:
                raise PairUncertified('outside_post_completion_window')
        delay = F(0)
        act_index = None
        if imms:
            if t.get('kind') != 'immediate':
                raise PairUncertified('immediate_priority_violation')
            current = times[i - 1] if i else F(0)
            if when != current:
                raise PairUncertified('immediate_time_nonzero')
        elif t.get('kind') == 'immediate':
            delay = F(0)
        else:
            if tid not in act:
                raise PairUncertified('clock_missing')
            act_index = act[tid]
            delay = when - times_abs[act_index]
            lo, hi = support(t)
            if delay < lo or delay > hi:
                raise PairUncertified('firing_outside_delay')
            # Strong-time winner check: no other enabled transition can have
            # passed its latest deadline at this instant.
            for u in unis:
                if u is t:
                    continue
                uid = u['id']
                au = act.get(uid)
                if au is None:
                    raise PairUncertified('competitor_clock_missing')
                bu = support(u)[1]
                if when - times_abs[au] > bu:
                    raise PairUncertified('lost_deadline_race')
        step_act = dict(act)
        mid, m2 = fire(m, t)
        if not done:
            completes = tid in completions
            enters = m2 in cm
            if completes != enters:
                raise PairUncertified('completion_boundary_violation')
            if tid in faults and first_fault_index is None:
                first_fault_index = i
                first_fault_time = when
            if enters:
                done = True
                done_index = i
                done_time = when
        # else: firings after the first completion are the B_d observation
        # window and never change H0/H1, the first completion or B_c.
        if _label(t) is not None:
            word.append(_label(t))
        newact = {}
        for u in ts:
            if not is_timed(u):
                continue
            uid = u['id']
            if not enabled(m2, u):
                continue
            if uid == tid:
                newact[uid] = i + 1
            elif uid in act and enabled(mid, u):
                newact[uid] = act[uid]
            else:
                newact[uid] = i + 1
        act = newact
        steps.append({'transition': tid, 'time': str(when),
                      'act_before': step_act,
                      'enabled_uniform': [u['id'] for u in unis],
                      'enabled_immediate': [u['id'] for u in imms],
                      'marking_before': dict(m),
                      'marking_mid': dict(mid),
                      'marking_after': dict(m2),
                      'delay': str(delay),
                      'activation_index': act_index})
        m = m2
    if run.get('marking') is not None and dict(run['marking']) != m:
        raise PairUncertified('marking_mismatch')
    if 'fault' in run and bool(run['fault']) != (first_fault_index is not None):
        raise PairUncertified('fault_flag_mismatch')
    if 'completed' in run and bool(run['completed']) != done:
        raise PairUncertified('completed_flag_mismatch')
    if first_fault_time is None:
        window = 'H0'
    elif first_fault_time <= h_psi:
        window = 'H1'
    else:
        window = 'H0_for_window'
    if window == 'H1':
        if not done:
            bc = {'status': 'violation', 'delay': None,
                  'B_c': None if b_c is None else str(b_c),
                  'note': 'no completion after the first fault'}
        elif b_c is None:
            bc = {'status': 'unresolved', 'delay': None, 'B_c': None}
        else:
            delay = done_time - first_fault_time
            bc = {'status': 'satisfied' if 0 <= delay <= b_c else 'violation',
                  'delay': str(delay), 'B_c': str(b_c)}
    else:
        bc = {'status': 'not_applicable', 'delay': None,
              'B_c': None if b_c is None else str(b_c)}
    return {'history': list(history), 'firing_times': [str(x) for x in times],
            'markings_before': [s['marking_before'] for s in steps],
            'markings_after': [s['marking_after'] for s in steps],
            'steps': steps, 'word': word,
            'completion_index': done_index,
            'completion_time': None if done_time is None else str(done_time),
            'first_fault_index': first_fault_index,
            'first_fault_time': (None if first_fault_time is None
                                 else str(first_fault_time)),
            'window_class': window, 'b_c': bc,
            'termination': 'z_c' if done else 'not_completed',
            'completed': done,
            'post_completion_events': (0 if done_index is None
                                       else len(history) - done_index - 1),
            'bd_window_complete': (None if done_time is None or b_d is None
                                   or horizon is None
                                   else bool(done_time + b_d <= horizon))}


# ---------------------------------------------------------------------------
# observation Y derived from a replayed run (never supplied by the caller)
# ---------------------------------------------------------------------------

def _bin_of(value, edges):
    """Half-open bin ``[k*w, (k+1)*w)``; a value equal to a cut is on the
    right, following the frozen quantized-observation rule."""
    index = 0
    for cut in edges:
        if value >= cut:
            index += 1
        else:
            break
    lo = None if index == 0 else edges[index - 1]
    hi = edges[index] if index < len(edges) else None
    return index, lo, hi


def derive_observation(rep, protocol):
    if not isinstance(protocol, dict):
        raise PairUncertified('observation_protocol_missing')
    kind = protocol.get('kind')
    if rep.get('termination') != 'z_c' or rep.get('completion_time') is None:
        raise PairUncertified('completion_record_missing')
    word = list(rep['word'])
    time = _rat(rep['completion_time'], 'completion_time')
    if kind in ('completion_time_continuous', CONTINUOUS):
        return {'word': word, 'completion_time': str(time),
                'termination': 'z_c'}
    if kind in ('completion_time_edges', QUANTIZED):
        raw = protocol.get('edges')
        if not isinstance(raw, (list, tuple)):
            raise PairUncertified('observation_edges_missing')
        edges = [_rat(x, 'observation_edge') for x in raw]
        if any(a >= b for a, b in zip(edges, edges[1:])):
            raise PairUncertified('observation_edges_not_increasing')
        index, lo, hi = _bin_of(time, edges)
        return {'word': word, 'bin': index,
                'bin_interval': [None if lo is None else str(lo),
                                 None if hi is None else str(hi)],
                'completion_time': str(time), 'termination': 'z_c'}
    if kind == ATOM:
        at = protocol.get('at')
        if not isinstance(at, str) or not at.startswith('time:'):
            raise PairUncertified('observation_atom_missing')
        exact = _rat(at[len('time:'):].split('|', 1)[0], 'observation_atom')
        if time != exact:
            raise PairUncertified('observation_atom_mismatch')
        return {'word': word, 'completion_time': str(time),
                'termination': 'z_c'}
    raise PairUncertified('observation_kind_unsupported')


def _same_observation(normal_y, faulty_y, kind):
    if normal_y.get('word') != faulty_y.get('word'):
        raise PairUncertified('word_mismatch')
    if normal_y.get('termination') != faulty_y.get('termination'):
        raise PairUncertified('termination_mismatch')
    if kind in ('completion_time_continuous', CONTINUOUS):
        if normal_y.get('completion_time') != faulty_y.get('completion_time'):
            raise PairUncertified('completion_time_mismatch')
    elif kind == ATOM:
        if normal_y.get('completion_time') != faulty_y.get('completion_time'):
            raise PairUncertified('completion_time_mismatch')
    else:
        if normal_y.get('bin') != faulty_y.get('bin'):
            raise PairUncertified('observation_bin_mismatch')


# ---------------------------------------------------------------------------
# exact path polytope (DBM over prefix sums) and coupled feasibility
# ---------------------------------------------------------------------------

def path_dbm(rep, by_id, horizon):
    """Exact DBM of one fixed history's path polytope.

    Variables ``S_0..S_n`` are the absolute prefix sums, ``S_0 = 0``.  Every
    strong-time constraint of ``def:path-polytope`` becomes a difference
    bound:
      * ``d_i = S_i - S_{i-1} >= 0``;
      * firing transition ``t`` at step i: ``a_t <= S_i - S_act(t) <= b_t``;
      * every other enabled timed ``u``: ``S_i - S_act(u) <= b_u``;
      * immediate firing: ``S_i = S_{i-1}``;
      * horizon: ``S_n - S_0 <= H``.
    """
    steps = rep['steps']
    n = len(steps)
    dbm = DBM(n + 1)
    for i in range(n):
        dbm.le(i + 1, i, F(0))  # d_{i+1} = S_{i+1}-S_i >= 0
    for i, step in enumerate(steps):
        tid = step['transition']
        t = by_id[tid]
        now = i + 1
        if t.get('kind') == 'immediate':
            dbm.eq(i, now)
            continue
        act = step['act_before']
        a, b = support(t)
        ai = act[tid]
        dbm.le(ai, now, b)          # S_i - S_ai <= b
        dbm.le(now, ai, -a)         # S_ai - S_i <= -a
        for uid in step['enabled_uniform']:
            if uid == tid:
                continue
            bu = support(by_id[uid])[1]
            dbm.le(act[uid], now, bu)  # no enabled rival passed its max
    if horizon is not None:
        dbm.le(0, n, horizon)
    return dbm


def coupled_feasibility(rep_n, rep_f, by_id, protocol, horizon):
    """Exact joint feasibility of the two paths sharing the observation.

    The two histories are first-completion runs of the same net, so they can
    share an observation only if their completion instants can be made equal
    (continuous exact Y), equal to the atom instant (atom Y), or equal to a
    common instant (which always lies in one half-open bin, so it is exactly
    equivalent to sharing a quantized bin as well).  The joint DBM therefore
    couples the two completion variables by an exact equality; feasibility is
    the absence of a negative cycle and the common interval is exact
    algebraic evidence for the whole polytope, not a sampled point.
    """
    if rep_n.get('completion_index') is None or rep_f.get('completion_index') is None:
        raise PairUncertified('completion_record_missing')
    dn = path_dbm(rep_n, by_id, horizon)
    df = path_dbm(rep_f, by_id, horizon)
    n_n, n_f = dn.n, df.n
    joint = DBM(n_n + n_f)
    for i in range(n_n):
        for j in range(n_n):
            if dn.d[i][j] is not None:
                joint.le(i, j, dn.d[i][j])
    off = n_n
    for i in range(n_f):
        for j in range(n_f):
            if df.d[i][j] is not None:
                joint.le(off + i, off + j, df.d[i][j])
    # Both histories start at the same physical instant (S_0 = 0).
    joint.eq(0, off)
    cn = rep_n['completion_index'] + 1
    cf = rep_f['completion_index'] + 1
    joint.eq(cn, off + cf)
    kind = protocol.get('kind')
    if kind == ATOM:
        at = _rat(protocol['at'][len('time:'):].split('|', 1)[0],
                  'observation_atom')
        joint.eq(0, cn, at)
    if not joint.feasible():
        return {'status': 'infeasible',
                'reason': 'coupled path polytopes have no common completion time'}
    lo = joint.lower(0, cn)
    hi = joint.upper(0, cn)
    return {'status': 'feasible',
            'common_interval': {
                'interval': [None if lo is None else str(lo),
                             None if hi is None else str(hi)],
                'width': (None if lo is None or hi is None else str(hi - lo))},
            'dbm_variables': joint.n}


# ---------------------------------------------------------------------------
# certificate
# ---------------------------------------------------------------------------

def _summary(rep):
    """Compact replay evidence kept inside the certificate record."""
    return {'history': rep['history'],
            'firing_times': rep['firing_times'],
            'markings_before': rep['markings_before'],
            'markings_mid': [s['marking_mid'] for s in rep['steps']],
            'markings_after': rep['markings_after'],
            'enabled_sets': [{'uniform': s['enabled_uniform'],
                              'immediate': s['enabled_immediate']}
                             for s in rep['steps']],
            'clock_activation': [s['act_before'] for s in rep['steps']],
            'clock_delays': [s['delay'] for s in rep['steps']],
            'word': rep['word'],
            'completion_time': rep['completion_time'],
            'first_fault_time': rep['first_fault_time'],
            'window_class': rep['window_class'],
            'termination': rep['termination'],
            'b_c': rep['b_c'],
            'post_completion_events': rep['post_completion_events'],
            'bd_window_complete': rep['bd_window_complete']}


def certify_critical_pair(ts, initial, cm, faults, completions,
                          normal_run, faulty_run, *, protocol,
                          h_psi, b_c, b_d='0', horizon=None, mass=None,
                          observation_hint=None):
    """Independently replay both runs and certify ``def:prob-critical-pair``.

    Returns ``(ok, record)``.  ``ok`` is True only for
    ``critical_pair_status == 'certified'``; every missing field, replay
    failure or unsolved LP is fail-closed.  ``mass`` is recorded but never
    used as a rejection reason (a zero-mass boundary point is legitimate).
    """
    h_psi = None if h_psi is None else _rat(h_psi, 'h_psi')
    b_c = None if b_c is None else _rat(b_c, 'b_c')
    b_d = None if b_d is None else _rat(b_d, 'b_d')
    horizon = None if horizon is None else _rat(horizon, 'horizon')
    by_id = {t['id']: t for t in ts}
    record = {'schema': SCHEMA,
              'normal_run': None, 'faulty_run': None,
              'observation': {'protocol': protocol,
                              'normal_Y': None, 'faulty_Y': None,
                              'match': None},
              'replayed': {'normal_run': False, 'faulty_run': False},
              'support_feasible': None,
              'mass': None if mass is None else str(mass),
              'critical_pair_status': 'unresolved',
              'completion_violation_status': 'unresolved',
              'coupled_lp': {'status': 'unresolved'},
              'window': {'h_psi': None if h_psi is None else str(h_psi),
                         'B_c': None if b_c is None else str(b_c),
                         'B_d': None if b_d is None else str(b_d),
                         'H_A': None if horizon is None else str(horizon)},
              'missing': []}

    def note(code):
        if code not in record['missing']:
            record['missing'].append(code)

    if (h_psi is not None and b_c is not None and b_d is not None
            and horizon is not None and horizon != h_psi + b_c + b_d):
        note('horizon_mismatch')

    def replay_side(name, run):
        if run is None:
            note(name)
            return None
        try:
            rep = replay_run(ts, initial, cm, faults, completions, run,
                             h_psi=h_psi, b_c=b_c, b_d=b_d, horizon=horizon)
        except PairUncertified as exc:
            note(name)
            note(exc.code)
            record['replayed'][name] = False
            record.setdefault('replay_errors', {})[name] = exc.code
            return None
        record['replayed'][name] = True
        record[name] = _summary(rep)
        return rep

    rep_n = replay_side('normal_run', normal_run)
    rep_f = replay_side('faulty_run', faulty_run)
    if rep_n is None or rep_f is None:
        record['critical_pair_status'] = 'not_certified'
        return False, record

    # The role of each run is recomputed, never read from a caller flag.
    if rep_n['window_class'] != 'H0':
        note('normal_run_window_class')
    if rep_f['window_class'] != 'H1':
        note('faulty_run_window_class')
    if rep_n['termination'] != 'z_c':
        note('normal_run_completion')
    if rep_f['termination'] != 'z_c':
        note('faulty_run_completion')
    record['completion_violation_status'] = rep_f['b_c']['status']
    if rep_f['window_class'] == 'H1' and rep_f['b_c']['status'] != 'satisfied':
        note('faulty_run_bc')
    if h_psi is None:
        note('h_psi_missing')
    if b_c is None:
        record['completion_violation_status'] = 'unresolved'
        note('b_c_missing')

    # Y is derived from the replay, not accepted from the caller.
    try:
        y_n = derive_observation(rep_n, protocol)
        y_f = derive_observation(rep_f, protocol)
        record['observation']['normal_Y'] = y_n
        record['observation']['faulty_Y'] = y_f
        _same_observation(y_n, y_f, protocol.get('kind'))
        if observation_hint is not None:
            # A contradictory caller hint is never allowed to create a pass.
            hint_n = _hint_matches(y_n, observation_hint)
            hint_f = _hint_matches(y_f, observation_hint)
            if not (hint_n and hint_f):
                raise PairUncertified('common_observation')
        record['observation']['match'] = True
    except PairUncertified as exc:
        record['observation']['match'] = False
        note('common_observation')
        record.setdefault('observation_error', exc.code)

    # A run without a completion record cannot contribute the completion-time
    # observation at all.  This is a definite failure (not an unresolved LP):
    # the B_c definition itself requires a finite first completion.
    if rep_n['termination'] != 'z_c' or rep_f['termination'] != 'z_c':
        record['coupled_lp'] = {'status': 'unresolved',
                                'reason': 'completion_record_missing'}
        record['support_feasible'] = None
        record['critical_pair_status'] = 'not_certified'
        return False, record

    # Exact coupled feasibility over the two path polytopes.  This is kept
    # independent of the pointwise Y match: support_feasible records whether
    # the two histories can share an observation, while critical_pair_status
    # additionally requires the recorded runs themselves to agree.
    try:
        coupled = coupled_feasibility(rep_n, rep_f, by_id, protocol, horizon)
    except PairUncertified as exc:
        coupled = {'status': 'unresolved', 'reason': exc.code}
    record['coupled_lp'] = coupled
    if coupled['status'] == 'feasible':
        record['support_feasible'] = True
    elif coupled['status'] == 'infeasible':
        record['support_feasible'] = False
        record['critical_pair_status'] = 'not_certified'
        note('coupled_feasibility')
        return False, record
    else:
        record['support_feasible'] = None
        record['critical_pair_status'] = 'unresolved'
        note('coupled_feasibility')
        return False, record

    if record['missing']:
        record['critical_pair_status'] = 'not_certified'
        return False, record
    record['critical_pair_status'] = 'certified'
    return True, record


def _hint_matches(derived, hint):
    """A legacy caller hint may only corroborate the derived Y."""
    if not isinstance(hint, dict):
        return False
    word = hint.get('word')
    if word is not None and list(word) != derived['word']:
        return False
    interval = hint.get('interval')
    if interval is not None:
        if 'completion_time' not in derived:
            return False
        value = _rat(derived['completion_time'], 'completion_time')
        try:
            lo, hi = F(str(interval[0])), F(str(interval[1]))
        except (TypeError, ValueError, IndexError, ZeroDivisionError):
            return False
        return lo <= value <= hi
    at = hint.get('at')
    if at is not None:
        if not isinstance(at, str) or not at.startswith('time:'):
            return False
        try:
            exact = F(at[len('time:'):].split('|', 1)[0])
            value = F(derived.get('completion_time'))
        except (TypeError, ValueError, ZeroDivisionError):
            return False
        return value == exact
    return True
