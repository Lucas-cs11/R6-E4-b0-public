"""Completion-support (v_c) evidence checker for e4-timed-box/v3 results.

Given a timed_boxes request and its result, this module checks the
completion-boundary support evidence behind v_c.  It never infers support
from positive box mass alone, and it never trusts the submitted artifacts:
before any verdict, the result is checked for evidence consistency against
the REQUEST net --

* every leaf/frontier history is replayed against the request net
  (transitions exist, are enabled in sequence, reach the recorded marking;
  time/clock/sample-support/fault/completion/first-fault fields are
  recomputed by the same activation rule and cross-checked);
* every leaf mass is recomputed from net weights and box volumes (the
  recorded mass field is never trusted);
* the edge ledger must form a complete tree from the root: every fire edge
  accounts for the full enabled set of its replayed parent (immediate
  competitions must list every enabled immediate with exact weight ratios;
  uniform competitions must list every enabled loser with margins
  recomputed from the replayed parent clocks over the recorded parent box),
  every terminal node and every fire-edge parent is reachable from the
  root through recorded fire edges, child masses match recomputed subtree
  masses, and the mass accounting closes at the root (M(()) == 1).
  Tampered evidence (forged completion leaf, removed propagation edge,
  replaced mass, omitted branch) is rejected with a specific reason and
  downgraded to UNPROVEN.

Deadline-tie analysis is FULL-REGION, not single-vertex.  A resolved
uniform competition with loser margin attaining zero on the closed box
defines a FACE of the sample box: {x in B : d(x) = 0} with d the affine
winner-minus-loser deadline difference.  Violation is existential over the
whole face, so each face is explored symbolically:

* the equality is eliminated through a pivot coordinate
  (x_p = (-c0 - sum c_i x_i)/c_p); the exploration region is the remaining
  box intervals, a superset of the face projection, so cleanliness over the
  region implies cleanliness over the face;
* continuations branch over all enabled immediates and over every uniform
  that can win anywhere on the region (necessary interval condition
  lo(d_t - d_u) <= 0 for all u, i.e. a feasible superset), plus a horizon
  truncation branch when every deadline can exceed the horizon; fresh
  uniform clocks extend the region by their full support instead of
  blocking;
* a violation branch yields VIOLATED_WITH_WITNESS only after a concrete
  rational face point is extracted and the whole boundary path is replayed
  at that point (enablement, minimum-deadline wins with ties allowed,
  horizon, completion-boundary biconditional, terminal type, fault flag);
  the witness carries the face definition plus the certified point, which
  serves as the existence proof -- the SEARCH covers the face, a clean
  single point proves nothing;
* all face continuations provably clean within budget -> face clean;
  budget exhaustion (shared step cap), region-dimension overflow, or an
  uncertifiable violation candidate -> UNPROVEN.  Nothing between
  full-region and pending.

Mixed-region fallback (exact partition).  The coarse search above keeps the
whole region for every uniform that can win *somewhere* and certifies a
violation from a fixed candidate sample.  When one part of the face
violates and another part is clean -- e.g. the winning continuation or the
horizon crossing depends on a second face coordinate -- that sample can
miss the violating cell and the face degrades to UNPROVEN.  Such a face is
re-explored by an exact partition classifier: axis-parallel constraint
hyperplanes (horizon crossings and single-coordinate deadline-order
constraints) are cut at their exact rational root; oblique constraints are
refined at rational midpoints until each cell is homogeneous or the split
budget is exhausted.  Split children tile the parent region (the shared cut
hyperplane has zero measure) and their exact Fraction volumes sum to the
parent volume; the full split tree with per-cell clean/violated/unresolved
conclusions is emitted as report['face_splits'].  A violated cell yields
the witness, all-clean cells keep their support, and budget exhaustion
keeps the unresolved tree while the verdict stays UNPROVEN.

Complexity guards: max_steps bounds the total number of explored face
continuation states across all faces; max_dims bounds region growth from
fresh uniform clocks; max_point_candidates bounds witness point extraction
(vertices when the region has at most 8 free coordinates, plus the
midpoint and axis points).  The partition fallback uses its own bounded
cell sample and split depth/node caps, but shares the face step budget.

Window/B_c gating: the exact partition explorer
(``_explore_face_split``) optionally evaluates, per TERMINAL region, the
H1/H0-for-window membership of the affine first-fault time (boundary
inclusive) and the B_c time bound of the completion (or the z_h endpoint
rule) when the caller supplies ``h_psi`` and ``b_c``.  A faulted completion
beyond B_c inside H1 is returned with a certified rational face point plus
the first-fault time, completion time and B_c; a straddling window or delay,
or a face whose fault window crosses H_psi between faulted terminals, stays
UNRESOLVED.  The coarse walk and the ``verify`` entry point pass no gates and
keep the support-only semantics (H1 membership and the B_c time bound are not
evaluated there); witnesses carry the affine first-fault time for later
refinement. Split geometry is checked using node-linked parent and child
snapshots; stale results without those snapshots are UNPROVEN. No density
slicing, threshold roots, error certificates, B_d window, or observation
pushforward is performed here.  This checker produces engineering evidence,
not an Algorithm 4.1 certificate.
"""
import itertools
from fractions import Fraction as F

from .timed_boxes import InputError, affine_add, bounds, enabled, fire, frac

VERDICTS = ('SUPPORTED', 'VIOLATED_WITH_WITNESS', 'UNPROVEN')
TERMINATIONS = ('z_c', 'z_d', 'z_e', 'z_h')
_SCOPE = ('completion-boundary support only; H1/H_psi membership, the B_c time bound, '
          'B_d windows, observation pushforward, density slicing, threshold roots and '
          'error certificates are not evaluated by this checker')
_DEFAULT_MAX_DIMS = 16
_DEFAULT_MAX_CANDIDATES = 512


def _decode_expr(expr):
    return {int(k): frac(v) for k, v in expr.items()}


def _eval(expr, point):
    total = expr.get(-1, F(0))
    for i, c in expr.items():
        if i != -1:
            total += c * point[i]
    return total


def _rbounds(expr, region):
    # Interval bounds of an affine expression over a region {coord: (lo, hi)}.
    low = high = expr.get(-1, F(0))
    for i, c in expr.items():
        if i == -1:
            continue
        a, b = region[i]
        low += c * (a if c >= 0 else b)
        high += c * (b if c >= 0 else a)
    return low, high


def _substitute(expr, pivot, diff):
    # Eliminate the pivot coordinate using diff = 0:
    # x_p = (-c0 - sum_{i != p} c_i x_i) / c_p.  The substitution contributes
    # to every coordinate of diff, not only those already present in expr.
    cp = diff[pivot]
    factor = expr.get(pivot, F(0)) / cp
    out = {}
    for i in set(expr) | set(diff):
        if i == -1 or i == pivot:
            continue
        v = expr.get(i, F(0)) - factor * diff.get(i, F(0))
        if v:
            out[i] = v
    constant = expr.get(-1, F(0)) - factor * diff.get(-1, F(0))
    if constant:
        out[-1] = constant
    return out


def _parse_model(request):
    # Minimal re-parse of the v3 wire; any deviation fails closed through
    # InputError.  Weights are kept so immediate-competition masses can be
    # recomputed instead of trusted.
    model, task, domain = request['model'], request['task'], request['domain']
    if domain.get('wire') != 'e4-timed-box/v3':
        raise InputError('unsupported wire')
    horizon = frac(domain['horizon'])
    ts = []
    for raw in model['transitions']:
        t = {'id': raw['id'], 'pre': dict(raw['pre']), 'post': dict(raw['post']),
             'kind': raw['kind']}
        if t['kind'] == 'uniform':
            t['lo'], t['hi'] = frac(raw['delay'][0]), frac(raw['delay'][1])
        elif t['kind'] == 'immediate':
            t['w'] = frac(raw['weight'])
        else:
            raise InputError('unsupported transition kind')
        ts.append(t)
    cm = [dict(m) for m in task['completion_markings']]
    nm_raw = task.get('normal_termination_markings', [])
    if not isinstance(nm_raw, list):
        raise InputError('normal_termination_markings must be a list')
    nm = [dict(m) for m in nm_raw]
    faults = set(task['fault_transitions'])
    completions = set(task['completion_transitions'])
    cuts = [frac(x) for x in task['observation']['completion_time_edges']]
    initial = dict(model['initial'])
    return {'ts': ts, 'by_id': {t['id']: t for t in ts}, 'initial': initial,
            'cm': cm, 'nm': nm, 'faults': faults, 'completions': completions,
            'horizon': horizon, 'cuts': cuts}


def _check_global_boundary(ctx, request, max_steps):
    """Prove ruling A on an untimed over-approximation of the original net.

    This is independent of the producer's validity pass and explores beyond
    completion markings. Structural violation candidates are not claimed to
    be timed reachable: they make the proof inconclusive.
    """
    k = request['domain']['k_bound']
    if type(k) is not int or k < 1 or type(max_steps) is not int or max_steps < 1:
        raise InputError('global validity: invalid bound or exploration budget')
    def valid_marking(m):
        return (isinstance(m, dict) and all(isinstance(p, str) and p
                and type(n) is int and 0 < n <= k for p, n in m.items()))
    if not valid_marking(ctx['initial']) or not all(valid_marking(m) for m in ctx['cm']):
        raise InputError('global validity: malformed marking or k_bound exceeded')
    ids = [t['id'] for t in ctx['ts']]
    if (any(not isinstance(i, str) or not i for i in ids)
            or len(set(ids)) != len(ids) or not ctx['completions']
            or not ctx['completions'].issubset(ids) or not ctx['faults'].issubset(ids)):
        raise InputError('global validity: malformed transition identifiers')
    for t in ctx['ts']:
        for arcs in (t['pre'], t['post']):
            if not isinstance(arcs, dict) or any(not isinstance(p, str) or not p
                    or type(n) is not int or n <= 0 for p, n in arcs.items()):
                raise InputError('global validity: malformed arcs')
        if t['kind'] == 'immediate' and t['w'] <= 0:
            raise InputError('global validity: nonpositive immediate weight')
        if t['kind'] == 'uniform' and not (0 <= t['lo'] < t['hi']):
            raise InputError('global validity: invalid uniform support')
    if ctx['horizon'] <= 0 or not ctx['cm']:
        raise InputError('global validity: invalid horizon or completion markings')
    pending = [ctx['initial']]
    seen = {tuple(sorted(ctx['initial'].items()))}
    examined = 0
    while pending:
        m = pending.pop()
        examined += 1
        if examined > max_steps:
            raise InputError('global validity: structural exploration budget exhausted')
        for t in ctx['ts']:
            if not enabled(m, t):
                continue
            _, after = fire(m, t)
            if not valid_marking(after):
                raise InputError('global validity: reachable marking exceeds k_bound')
            if m not in ctx['cm'] and ((t['id'] in ctx['completions']) != (after in ctx['cm'])):
                raise InputError('global validity: structural completion-boundary violation candidate '
                                 'at %s; timed reachability unproven' % t['id'])
            key = tuple(sorted(after.items()))
            if key not in seen:
                if len(seen) >= max_steps:
                    raise InputError('global validity: structural exploration budget exhausted')
                seen.add(key)
                pending.append(after)
    return examined


def _replay_history(ctx, history):
    # Replay a recorded firing sequence against the REQUEST net, mirroring
    # the producer activation rule.  Returns the recomputed state; any
    # deviation from the net semantics is an InputError.
    if not isinstance(history, list) or any(not isinstance(x, str) for x in history):
        raise InputError('history must be a list of transition ids')
    m = dict(ctx['initial'])
    time, clocks, base = {}, {}, []
    for t in ctx['ts']:
        if t['kind'] == 'uniform' and enabled(m, t):
            base.append((t['lo'], t['hi']))
            clocks[t['id']] = {len(base) - 1: F(1)}
    weight = F(1)
    fault = done = False
    first_fault = None
    for tid in history:
        t = ctx['by_id'].get(tid)
        if t is None:
            raise InputError('replay: unknown transition %r in history' % tid)
        if done:
            raise InputError('replay: history continues after the first completion')
        if not enabled(m, t):
            raise InputError('replay: transition %s is not enabled in marking %s' % (tid, m))
        if t['kind'] == 'immediate':
            imms = [x for x in ctx['ts'] if x['kind'] == 'immediate' and enabled(m, x)]
            total = sum((x['w'] for x in imms), F(0))
            weight *= t['w'] / total
            when = dict(time)
        else:
            if tid not in clocks:
                raise InputError('replay: uniform %s fired without an active clock' % tid)
            when = dict(clocks[tid])
        mid, m2 = fire(m, t)
        if not done and ((tid in ctx['completions']) != (m2 in ctx['cm'])):
            raise InputError('replay: completion boundary mismatch at %s' % tid)
        if not fault and not done and tid in ctx['faults']:
            fault = True
            first_fault = dict(when)
        done = done or tid in ctx['completions']
        newclocks = {}
        for u in ctx['ts']:
            if u['kind'] != 'uniform' or not enabled(m2, u):
                continue
            uid = u['id']
            if uid != tid and uid in clocks and enabled(mid, u):
                newclocks[uid] = clocks[uid]
            else:
                base.append((u['lo'], u['hi']))
                newclocks[uid] = affine_add(when, {len(base) - 1: F(1)})
        clocks = newclocks
        m = m2
        time = dict(when)
    return {'marking': m, 'time': time, 'clocks': clocks, 'base': base,
            'weight': weight, 'fault': fault, 'done': done,
            'first_fault_time': first_fault}


def _parse_subbox(raw_box, base, where):
    box = [(frac(a), frac(b)) for a, b in raw_box]
    if len(box) != len(base):
        raise InputError('%s box dimension does not match the replayed sample support' % where)
    for (a, b), (lo, hi) in zip(box, base):
        if not (a < b and lo <= a and b <= hi):
            raise InputError('%s box is not a positive sub-interval of the sample support' % where)
    return box


def _check_termination(ctx, node, st, z, box):
    m = st['marking']
    en = [t for t in ctx['ts'] if enabled(m, t)]
    if z == 'z_c':
        if (not st['done'] or not node['history']
                or node['history'][-1] not in ctx['completions'] or m not in ctx['cm']):
            raise InputError('forged completion leaf: history does not reach a completion marking')
        low, high = bounds(st['time'], box)
        cuts = ctx['cuts']
        left = sum(low >= x for x in cuts)
        right = left if low == high else sum(high > x for x in cuts)
        if left != right or node.get('observation_bin') != left:
            raise InputError('observation bin mismatch on a completion leaf')
    elif z == 'z_d':
        if st['done'] or m in ctx['nm'] or en:
            raise InputError('z_d leaf inconsistent with the replayed state '
                             '(completion, normal-termination marking or enabled continuation present)')
    elif z == 'z_e':
        if st['done'] or m not in ctx['nm']:
            raise InputError('z_e leaf marking is not a declared normal-termination marking')
        if bool(node.get('unexplored_continuations')) != bool(en):
            raise InputError('z_e unexplored-continuation flag mismatch')
    elif z == 'z_h':
        if st['done'] or not en or any(t['kind'] != 'uniform' for t in en):
            raise InputError('z_h leaf has no uniform continuation or an enabled immediate')
        clocks = st['clocks']
        winners = [t for t in en
                   if all(bounds(affine_add(clocks[t['id']], clocks[u['id']], -1), box)[1] <= 0
                          for u in en)]
        if len(winners) != 1 or bounds(clocks[winners[0]['id']], box)[0] <= ctx['horizon']:
            raise InputError('z_h leaf has no unique winner beyond the analysis horizon')


def _check_node(ctx, node, is_leaf):
    # Replay and cross-check one leaf/frontier snapshot; recompute its mass
    # from net weights and box volumes.  Returns (state, box, mass).
    history = node.get('history')
    st = _replay_history(ctx, history)
    where = 'history %s' % (history,)
    if dict(node.get('marking', {})) != st['marking']:
        raise InputError('replayed marking does not match the recorded marking for %s' % where)
    recorded_base = [(frac(a), frac(b)) for a, b in node['sample_support']]
    if recorded_base != st['base']:
        raise InputError('sample support does not match the replayed activation for %s' % where)
    box = _parse_subbox(node['box'], st['base'], where)
    if _decode_expr(node['time_affine']) != st['time']:
        raise InputError('time affine mismatch for %s' % where)
    clocks = {tid: _decode_expr(expr) for tid, expr in node['clock_deadlines'].items()}
    if clocks != st['clocks']:
        raise InputError('clock deadlines mismatch for %s' % where)
    if bool(node.get('fault_before_completion')) != st['fault']:
        raise InputError('fault flag mismatch for %s' % where)
    if bool(node.get('completed')) != st['done']:
        raise InputError('completed flag mismatch for %s' % where)
    fft = node.get('first_fault_time')
    if st['first_fault_time'] is None:
        if fft is not None:
            raise InputError('first fault time mismatch for %s' % where)
    elif fft is None or _decode_expr(fft) != st['first_fault_time']:
        raise InputError('first fault time mismatch for %s' % where)
    volume = F(1)
    for (a, b), (lo, hi) in zip(box, st['base']):
        volume *= (b - a) / (hi - lo)
    mass = st['weight'] * volume
    if F(node['mass']) != mass:
        raise InputError('replaced mass: recorded mass %s does not match recomputed mass %s for %s'
                         % (node['mass'], mass, where))
    z = node.get('termination')
    if is_leaf:
        if z not in TERMINATIONS:
            raise InputError('leaf missing semantic termination typing; stale or foreign result')
        _check_termination(ctx, node, st, z, box)
    elif z is not None:
        raise InputError('frontier entry carries a semantic termination')
    return st, box, mass


def _check_tree(ctx, edges, terminals):
    """Bind every region to a unique reachable parent and replay its state."""
    nodes, outgoing, incoming = {}, {}, {}

    def register(node, duplicate_reason='split geometry unproven'):
        if not isinstance(node, dict):
            raise InputError('split geometry unproven: missing node state')
        ident = node.get('node_id')
        if not isinstance(ident, str) or not ident:
            raise InputError('split geometry unproven: missing node identifier')
        st, box, mass = _check_node(ctx, node, False)
        signature = (tuple(node['history']), tuple(box), tuple(st['base']), mass)
        if ident in nodes and nodes[ident] != signature:
            raise InputError(duplicate_reason + ': node state mismatch')
        nodes[ident] = signature
        return ident, st, box, mass

    for node in terminals:
        # Termination semantics are independently checked by verify().
        copy = dict(node, termination=None)
        ident = copy.get('node_id')
        if ident in outgoing:
            raise InputError('split geometry unproven: duplicate terminal node')
        ident, _, _, _ = register(copy)
        outgoing[ident] = ()
    for edge in edges:
        parent = edge.get('parent_state')
        children = edge.get('child_states')
        if not isinstance(children, list) or not isinstance(parent, dict):
            raise InputError('split geometry unproven: missing parent/child evidence')
        pid, pst, pbox, pm = register(parent)
        if pid in outgoing:
            raise InputError('split geometry unproven: duplicate node expansion')
        if parent['history'] != edge.get('parent_history') or pm != F(edge['parent_mass']):
            raise InputError('split geometry unproven: parent source mismatch')
        child_data = [register(c) for c in children]
        if len(child_data) != len(edge['child_masses']):
            raise InputError('split geometry unproven: missing children')
        for (cid, _, _, cm), recorded in zip(child_data, edge['child_masses']):
            if cm != F(recorded) or cid in incoming:
                raise InputError('split geometry unproven: child mass or provenance mismatch')
            incoming[cid] = pid
        outgoing[pid] = tuple(c[0] for c in child_data)
        if edge['kind'] == 'split':
            if len(child_data) != 2:
                raise InputError('split geometry unproven: expected two children')
            coord, cut = edge['coordinate'], frac(edge['cut'])
            if coord >= len(pbox) or not pbox[coord][0] < cut < pbox[coord][1]:
                raise InputError('split geometry unproven: cut outside parent')
            expected = [list(pbox), list(pbox)]
            expected[0][coord] = (pbox[coord][0], cut)
            expected[1][coord] = (cut, pbox[coord][1])
            if ('reason' not in edge and cut * 2 != sum(pbox[coord])):
                raise InputError('split geometry unproven: non-midpoint cut')
            for child, (_, _, box, _) , target in zip(children, child_data, expected):
                if child['history'] != parent['history'] or box != target:
                    raise InputError('split geometry unproven: overlapping, missing or foreign child')
        elif edge['kind'] == 'fire':
            transitions = edge['transitions']
            if len(children) != len(transitions):
                raise InputError('removed propagation edge: child count mismatch')
            for child, (_, st, box, _), tid in zip(children, child_data, transitions):
                if child['history'] != parent['history'] + [tid]:
                    raise InputError('removed propagation edge: child history mismatch')
                if st['base'][:len(pst['base'])] != pst['base'] or box != pbox + st['base'][len(pbox):]:
                    raise InputError('split geometry unproven: fire child box source mismatch')
        else:
            raise InputError('unknown edge kind')
    if '0' not in nodes or '0' in incoming:
        raise InputError('removed propagation edge: root missing')
    history, box, base, mass = nodes['0']
    if history or box != base or mass != 1:
        raise InputError('split geometry unproven: invalid root region')
    seen, stack = set(), ['0']
    while stack:
        ident = stack.pop()
        if ident in seen or ident not in outgoing:
            raise InputError('removed propagation edge: duplicate or missing node')
        seen.add(ident)
        stack.extend(outgoing[ident])
    if seen != set(nodes) or set(incoming) != seen - {'0'}:
        raise InputError('removed propagation edge: unreachable node')


def _check_edges(ctx, edges, terminal_masses, terminal_histories):
    # Verify local firing semantics and enumerate zero-mass tie faces.
    faces = []
    replay_cache = {}

    def replay(h):
        if h not in replay_cache:
            replay_cache[h] = _replay_history(ctx, list(h))
        return replay_cache[h]

    for edge in edges:
        kind = edge.get('kind')
        if kind == 'split':
            pm = F(edge['parent_mass'])
            cms = [F(x) for x in edge['child_masses']]
            if len(cms) != 2 or pm <= 0 or any(c <= 0 for c in cms):
                raise InputError('split edge mass ledger malformed')
            if pm != sum(cms):
                raise InputError('replaced mass: split edge does not conserve mass')
            if 'reason' not in edge and (cms[0] != cms[1] or 2 * cms[0] != pm):
                raise InputError('split edge is not a midpoint subdivision')
            frac(edge['cut'])
            if type(edge.get('coordinate')) is not int or edge['coordinate'] < 0:
                raise InputError('split edge coordinate malformed')
            # Geometry and provenance are checked at node granularity below.
        elif kind == 'fire':
            if (not isinstance(edge.get('parent_history'), list)
                    or any(not isinstance(x, str) for x in edge['parent_history'])):
                raise InputError('fire edge parent_history malformed')
            h = tuple(edge['parent_history'])
            st = replay(h)
            if st['done']:
                raise InputError('fire edge expands a completed state')
            m = st['marking']
            if m in ctx['nm']:
                raise InputError('fire edge expands a normal-termination state')
            en = [t for t in ctx['ts'] if enabled(m, t)]
            if not en:
                raise InputError('fire edge expands a deadlock state')
            transitions = edge.get('transitions')
            if (not isinstance(transitions, list) or not transitions
                    or any(not isinstance(x, str) for x in transitions)):
                raise InputError('fire edge transitions malformed')
            cms = [F(x) for x in edge['child_masses']]
            pm = F(edge['parent_mass'])
            if len(transitions) != len(cms) or pm <= 0 or any(c <= 0 for c in cms):
                raise InputError('fire edge mass ledger malformed')
            if pm != sum(cms):
                raise InputError('replaced mass or omitted branch: fire edge does not conserve mass')
            imms = [t for t in en if t['kind'] == 'immediate']
            if imms:
                if sorted(transitions) != sorted(t['id'] for t in imms):
                    raise InputError('omitted branch: enabled immediate set %s is not fully '
                                     'accounted by fire edge transitions %s under history %s'
                                     % (sorted(t['id'] for t in imms), sorted(transitions), list(h)))
                total = sum((t['w'] for t in imms), F(0))
                for tid, cmass in zip(transitions, cms):
                    if cmass * total != pm * ctx['by_id'][tid]['w']:
                        raise InputError('replaced mass: immediate competition weight ratio '
                                         'mismatch for %s under history %s' % (tid, list(h)))
            else:
                en_u = [t for t in en if t['kind'] == 'uniform']
                if len(transitions) != 1 or transitions[0] not in {u['id'] for u in en_u}:
                    raise InputError('uniform fire edge must fire exactly one enabled uniform winner')
                winner = transitions[0]
                comp = edge.get('competition')
                ps = edge.get('parent_state')
                if not isinstance(comp, dict) or not isinstance(ps, dict):
                    raise InputError('uniform fire edge missing competition evidence')
                if comp.get('winner') != winner:
                    raise InputError('competition winner mismatch')
                losers = comp.get('losers')
                if not isinstance(losers, dict):
                    raise InputError('competition losers malformed')
                if set(losers) != {u['id'] for u in en_u} - {winner}:
                    raise InputError('omitted branch: competition losers %s do not match the '
                                     'enabled uniform set %s under history %s'
                                     % (sorted(losers), sorted(u['id'] for u in en_u), list(h)))
                if list(ps.get('history', [])) != list(h) or dict(ps.get('marking', {})) != m:
                    raise InputError('competition parent state does not match the replayed parent')
                ps_base = [(frac(a), frac(b)) for a, b in ps['sample_support']]
                if ps_base != st['base']:
                    raise InputError('competition parent sample support mismatch')
                ps_box = _parse_subbox(ps['box'], ps_base, 'competition parent')
                if _decode_expr(ps['time_affine']) != st['time']:
                    raise InputError('competition parent time affine mismatch')
                ps_clocks = {tid: _decode_expr(expr) for tid, expr in ps['clock_deadlines'].items()}
                if ps_clocks != st['clocks']:
                    raise InputError('competition parent clock deadlines mismatch')
                if (bool(ps.get('fault_before_completion')) != st['fault']
                        or bool(ps.get('completed')) != st['done']):
                    raise InputError('competition parent flags mismatch')
                if F(ps['mass']) != pm:
                    raise InputError('replaced mass: competition parent mass mismatch')
                wt = st['clocks'][winner]
                if bounds(wt, ps_box)[1] > ctx['horizon']:
                    raise InputError('uniform winner deadline exceeds analysis horizon')
                for loser, recorded in losers.items():
                    margin = bounds(affine_add(wt, st['clocks'][loser], -1), ps_box)
                    if F(recorded[0]) != margin[0] or F(recorded[1]) != margin[1]:
                        raise InputError('recorded competition margin mismatch for ' + loser)
                    if margin[1] > 0:
                        raise InputError('recorded competition winner is not strict for ' + loser)
                    if margin[1] == 0:
                        faces.append({'winner': winner, 'loser': loser,
                                      'diff': affine_add(wt, st['clocks'][loser], -1),
                                      'box': ps_box, 'clocks': st['clocks'], 'time': st['time'],
                                      'marking': m, 'fault': st['fault'], 'done': st['done'],
                                      'history': list(h)})
        else:
            raise InputError('unknown edge kind %r' % (kind,))
    return faces


def _activate_region(ctx, cur, fired_id, when, mid, m2):
    clocks = {}
    region = dict(cur['region'])
    nc = cur['next_coord']
    for u in ctx['ts']:
        if u['kind'] != 'uniform' or not enabled(m2, u):
            continue
        uid = u['id']
        if uid != fired_id and uid in cur['clocks'] and enabled(mid, u):
            clocks[uid] = cur['clocks'][uid]
        else:
            region[nc] = (u['lo'], u['hi'])
            clocks[uid] = affine_add(when, {nc: F(1)})
            nc += 1
    return clocks, region, nc


def _fire_region(ctx, cur, t, when):
    mid, m2 = fire(cur['marking'], t)
    if not cur['done'] and ((t['id'] in ctx['completions']) != (m2 in ctx['cm'])):
        raise InputError('completion boundary mismatch on a tie continuation')
    clocks, region, nc = _activate_region(ctx, cur, t['id'], when, mid, m2)
    newly_fault = (not cur['done']) and t['id'] in ctx['faults']
    first_fault = cur.get('first_fault')
    if first_fault is None and newly_fault:
        # Affine absolute time of the first fault firing on this face path.
        # Later H1/H_psi and B_c refinement reads this expression per
        # terminal region instead of a single representative point.
        first_fault = dict(when)
    return {'marking': m2, 'time': dict(when), 'clocks': clocks,
            'fault': cur['fault'] or newly_fault,
            'first_fault': first_fault,
            'done': cur['done'] or t['id'] in ctx['completions'],
            'history': cur['history'] + [t['id']], 'region': region, 'next_coord': nc}


def _encode_expr(expr):
    if expr is None:
        return None
    return {str(k): str(v) for k, v in sorted(expr.items())}


def _window_bounds(first_fault, region, h_psi, open_lower=False):
    """H1 membership of the first-fault time over one terminal region.

    Boundary inclusive (hi <= H_psi is H1), matching ``_classify_by_window``
    and the frozen timed_boxes window rule.  A region whose fault-time
    interval straddles H_psi is UNRESOLVED, never clean.  ``open_lower``
    marks the right child of an exact H_psi split: its lower bound sits ON
    the cut hyperplane, which is assigned to the H1 sibling, so the endpoint
    itself is not part of this cell and lo == H_psi is H0.
    """
    if h_psi is None:
        return None
    if first_fault is None:
        return 'UNRESOLVED'
    lo, hi = _rbounds(first_fault, region)
    if hi <= h_psi:
        return 'H1'
    if lo > h_psi or (open_lower and lo >= h_psi):
        return 'H0_for_window'
    return 'UNRESOLVED'


def _terminal_record(term, region, faulted, first_fault, time_aff, h_psi, b_c, horizon,
                     open_lower=False):
    """Fault-window and bounded-completion classification of one terminal."""
    out = {'termination': term, 'faulted': bool(faulted),
           'first_fault_time': _encode_expr(first_fault),
           'completion_time': _encode_expr(time_aff),
           'h1_window': 'H0_for_window' if not faulted else None,
           'b_c_status': 'not_applicable'}
    if not faulted:
        return out
    window = _window_bounds(first_fault, region, h_psi, open_lower)
    out['h1_window'] = window
    if b_c is None or h_psi is None:
        return out
    if window == 'H0_for_window':
        out['b_c_status'] = 'not_applicable'
        return out
    if window != 'H1':
        out['b_c_status'] = 'unresolved'
        out['b_c_note'] = 'H1 window membership unresolved'
        return out
    if term in ('z_d', 'z_e'):
        out['b_c_status'] = 'violation'
        out['b_c_note'] = 'faulted noncompletion termination (frozen TeX line 1615)'
        return out
    if term == 'z_c':
        delay = _rbounds(affine_add(time_aff, first_fault, -1), region)
        out['completion_delay'] = [str(delay[0]), str(delay[1])]
        if delay[1] <= b_c:
            out['b_c_status'] = 'satisfied'
        elif delay[0] >= b_c:
            # lo == B_c with a positive-mass interior beyond B_c violates;
            # the zero-mass equality face itself is satisfied.
            out['b_c_status'] = 'violation'
            out['b_c_note'] = ('completion delay >= B_c over the terminal region; '
                               'the B_c equality face is satisfied but the interior '
                               'exceeds the bound')
        else:
            out['b_c_status'] = 'unresolved'
            out['b_c_note'] = 'completion delay straddles B_c'
        return out
    # z_h: theta_f at the horizon is horizon - first_fault_time.
    theta = _rbounds(affine_add({-1: horizon}, first_fault, -1), region)
    out['completion_delay'] = [str(theta[0]), str(theta[1])]
    if theta[0] >= b_c:
        out['b_c_status'] = 'violation'
        out['b_c_note'] = ('theta_f(horizon) >= B_c over the terminal region; endpoint '
                           'equality violates (frozen TeX line 842)')
    else:
        out['b_c_status'] = 'unresolved'
        out['b_c_note'] = ('truncated before the B_c deadline; only the zero-mass '
                           'theta_f=B_c endpoint face violates')
    return out


def _terminal_status(record):
    """Map one terminal classification to a support-layer status."""
    if not record['faulted']:
        return 'clean'
    window = record['h1_window']
    if window is None:
        # No H_psi/B_c gate supplied: preserve the support-only rule (a
        # faulted completion is not a support violation, a faulted
        # noncompletion termination is).
        return 'clean' if record['termination'] == 'z_c' else 'violated'
    if window == 'H0_for_window':
        return 'clean'          # observation only, never a violation
    if window != 'H1':
        return 'unresolved'
    status = record['b_c_status']
    if status == 'violation':
        return 'violated'
    if status in (None, 'not_applicable', 'satisfied'):
        return 'clean'
    return 'unresolved'


def _candidate_points(region, max_candidates):
    free = sorted(region)
    seen = set()
    out = []

    def add(assign):
        key = tuple(assign[i] for i in free)
        if key not in seen:
            seen.add(key)
            out.append(assign)

    if len(free) <= 8:
        for combo in itertools.product(*[(region[i][0], region[i][1]) for i in free]):
            add(dict(zip(free, combo)))
            if len(out) >= max_candidates:
                return out
    mid = {i: (region[i][0] + region[i][1]) / 2 for i in free}
    add(mid)
    for i in free:
        for v in (region[i][0], region[i][1]):
            a = dict(mid)
            a[i] = v
            add(a)
    return out[:max_candidates]


def _replay_point(ctx, face, point, cont, termination):
    # Certify one concrete face point: replay the boundary path under the
    # exact timed semantics at that point.
    m = dict(face['marking'])
    clocks = {tid: _eval(expr, point) for tid, expr in face['clocks'].items()}
    time = _eval(face['time'], point)
    fault = face['fault']
    done = face['done']
    nc = len(face['box'])
    for tid in cont:
        t = ctx['by_id'].get(tid)
        if t is None or done or not enabled(m, t):
            return False
        if t['kind'] == 'immediate':
            when = time
        else:
            if tid not in clocks:
                return False
            d = clocks[tid]
            if d > ctx['horizon']:
                return False
            if any(d > clocks[u['id']] for u in ctx['ts']
                   if u['kind'] == 'uniform' and enabled(m, u)):
                return False
            when = d
        mid, m2 = fire(m, t)
        if not done and ((tid in ctx['completions']) != (m2 in ctx['cm'])):
            return False
        fault = fault or (not done and tid in ctx['faults'])
        done = done or tid in ctx['completions']
        newc = {}
        for u in ctx['ts']:
            if u['kind'] != 'uniform' or not enabled(m2, u):
                continue
            uid = u['id']
            if uid != tid and uid in clocks and enabled(mid, u):
                newc[uid] = clocks[uid]
            else:
                if nc not in point:
                    return False
                newc[uid] = when + point[nc]
                nc += 1
        clocks = newc
        m = m2
        time = when
    if not fault or done:
        return False
    en = [t for t in ctx['ts'] if enabled(m, t)]
    if termination == 'z_d':
        return not en
    if termination == 'z_e':
        return m in ctx['nm']
    if termination == 'z_h':
        return (bool(en) and all(t['kind'] == 'uniform' for t in en)
                and all(clocks[t['id']] > ctx['horizon'] for t in en))
    return False


def _replay_completion(ctx, face, point, cont, b_c):
    """Replay the boundary path plus continuation at one concrete face point
    and certify a faulted completion whose delay from the first fault exceeds
    B_c.  Returns the certificate dict or None."""
    m = dict(face['marking'])
    clocks = {tid: _eval(expr, point) for tid, expr in face['clocks'].items()}
    time = _eval(face['time'], point)
    fault = face['fault']
    done = face['done']
    base_ff = face.get('first_fault')
    first_fault = _eval(base_ff, point) if base_ff is not None else None
    if fault and first_fault is None:
        return None
    nc = len(face['box'])
    for tid in cont:
        t = ctx['by_id'].get(tid)
        if t is None or done or not enabled(m, t):
            return None
        if t['kind'] == 'immediate':
            when = time
        else:
            if tid not in clocks:
                return None
            d = clocks[tid]
            if d > ctx['horizon']:
                return None
            if any(d > clocks[u['id']] for u in ctx['ts']
                   if u['kind'] == 'uniform' and enabled(m, u)):
                return None
            when = d
        mid, m2 = fire(m, t)
        if not done and ((tid in ctx['completions']) != (m2 in ctx['cm'])):
            return None
        newly_fault = (not done) and tid in ctx['faults']
        if newly_fault and first_fault is None:
            first_fault = when
        fault = fault or newly_fault
        done = done or tid in ctx['completions']
        newc = {}
        for u in ctx['ts']:
            if u['kind'] != 'uniform' or not enabled(m2, u):
                continue
            uid = u['id']
            if uid != tid and uid in clocks and enabled(mid, u):
                newc[uid] = clocks[uid]
            else:
                if nc not in point:
                    return None
                newc[uid] = when + point[nc]
                nc += 1
        clocks = newc
        m = m2
        time = when
    if not done or not fault or first_fault is None:
        return None
    delay = time - first_fault
    if delay <= b_c:
        return None
    times = _history_times_at(ctx, list(face['history']) + list(cont), point)
    return {'first_fault_time': str(first_fault),
            'completion_time': str(time),
            'completion_delay': str(delay),
            'firing_times': [str(x) for x in times] if times is not None else [],
            'B_c': str(b_c)}


def _certify_completion_cell(ctx, face, state, pivot, diff, max_candidates, b_c):
    region = state['region']
    free = sorted(region)
    plen = len(face['history'])
    for cand in _candidate_points(region, max_candidates):
        point = dict(cand)
        if pivot is not None:
            xp = (-(diff.get(-1, F(0)))
                  - sum(diff.get(i, F(0)) * point[i] for i in free)) / diff[pivot]
            a_p, b_p = face['box'][pivot]
            if not (a_p <= xp <= b_p):
                continue
            point[pivot] = xp
        if _eval(diff, point) != 0:
            continue
        cert = _replay_completion(ctx, face, point, state['history'][plen:], b_c)
        if cert is not None:
            cert['tie_point'] = {str(i): str(point[i]) for i in sorted(point)}
            cert['tie_time'] = str(_eval(face['clocks'][face['loser']], point))
            return cert
    return None


def _history_times_at(ctx, history, point):
    """Evaluate the firing time of every step of ``history`` at ``point``.

    ``point`` assigns a rational to every fresh-clock coordinate in the same
    activation order as ``_replay_history`` (the first ``len(face['box'])``
    coordinates are the boundary clock sample, later ones are fresh clocks
    activated while replaying the continuation).  Returns a list of
    ``Fraction`` firing instants, one per history entry, or ``None`` when the
    point does not supply a required coordinate or the sequence is not a
    concrete firing sequence.  This is the per-step timing that lets a
    zero-mass witness be bound to a normal run by completion time.
    """
    m = dict(ctx['initial'])
    time, clocks = {}, {}
    nc = 0
    for t in ctx['ts']:
        if t['kind'] == 'uniform' and enabled(m, t):
            clocks[t['id']] = {nc: F(1)}
            nc += 1
    done = False
    times = []
    for tid in history:
        t = ctx['by_id'].get(tid)
        if t is None or done or not enabled(m, t):
            return None
        if t['kind'] == 'immediate':
            when = dict(time)
        else:
            if tid not in clocks:
                return None
            when = dict(clocks[tid])
        if any(i not in point for i in when):
            return None
        times.append(_eval(when, point))
        mid, m2 = fire(m, t)
        if not done and ((tid in ctx['completions']) != (m2 in ctx['cm'])):
            return None
        done = done or tid in ctx['completions']
        newc = {}
        for u in ctx['ts']:
            if u['kind'] != 'uniform' or not enabled(m2, u):
                continue
            uid = u['id']
            if uid != tid and uid in clocks and enabled(mid, u):
                newc[uid] = clocks[uid]
            else:
                newc[uid] = affine_add(when, {nc: F(1)})
                nc += 1
        clocks = newc
        m = m2
        time = dict(when)
    return times


def _replay_terminal(ctx, face, point, cont, termination, h_psi, b_c):
    """Replay one concrete face point to its terminal and certify the
    per-point window membership and completion-deadline check.

    Unlike ``_replay_completion`` this accepts clean terminals as well: the
    returned record states whether the replayed first-fault time lies in the
    H1 window (``first_fault <= H_psi``, endpoint inclusive) and whether the
    completion deadline (``completion - first_fault <= B_c`` for z_c,
    ``horizon - first_fault <= B_c`` for z_h) holds at that exact point.
    """
    m = dict(face['marking'])
    clocks = {tid: _eval(expr, point) for tid, expr in face['clocks'].items()}
    time = _eval(face['time'], point)
    fault = face['fault']
    done = face['done']
    base_ff = face.get('first_fault')
    first_fault = _eval(base_ff, point) if base_ff is not None else None
    nc = len(face['box'])
    for tid in cont:
        t = ctx['by_id'].get(tid)
        if t is None or done or not enabled(m, t):
            return None
        if t['kind'] == 'immediate':
            when = time
        else:
            if tid not in clocks:
                return None
            d = clocks[tid]
            if d > ctx['horizon']:
                return None
            if any(d > clocks[u['id']] for u in ctx['ts']
                   if u['kind'] == 'uniform' and enabled(m, u)):
                return None
            when = d
        mid, m2 = fire(m, t)
        if not done and ((tid in ctx['completions']) != (m2 in ctx['cm'])):
            return None
        newly_fault = (not done) and tid in ctx['faults']
        if newly_fault and first_fault is None:
            first_fault = when
        fault = fault or newly_fault
        done = done or tid in ctx['completions']
        newc = {}
        for u in ctx['ts']:
            if u['kind'] != 'uniform' or not enabled(m2, u):
                continue
            uid = u['id']
            if uid != tid and uid in clocks and enabled(mid, u):
                newc[uid] = clocks[uid]
            else:
                if nc not in point:
                    return None
                newc[uid] = when + point[nc]
                nc += 1
        clocks = newc
        m = m2
        time = when
    completion_time = None
    if termination == 'z_c':
        if not done:
            return None
        completion_time = time
    elif termination == 'z_h':
        if done:
            return None
        en = [t for t in ctx['ts'] if enabled(m, t)]
        if not (en and all(t['kind'] == 'uniform' for t in en)
                and all(clocks[t['id']] > ctx['horizon'] for t in en)):
            return None
        completion_time = ctx['horizon']
    elif termination == 'z_e':
        if done or m not in ctx['nm']:
            return None
    elif termination == 'z_d':
        if done or [t for t in ctx['ts'] if enabled(m, t)]:
            return None
    else:
        return None
    out = {'termination': termination,
           'point': {str(i): str(point[i]) for i in sorted(point)},
           'faulted': bool(fault),
           'first_fault_time': (str(first_fault) if first_fault is not None
                                else None),
           'completion_time': (str(completion_time)
                               if completion_time is not None else None),
           'h1_window': None,
           'b_c_status': 'not_applicable',
           'completion_delay': None}
    # Thread the evaluated firing instant of every step into the terminal
    # evidence.  The completion instant is the last entry; without these the
    # critical pair can only bind structurally and its time_binding must stay
    # unavailable.
    times = _history_times_at(ctx, list(face['history']) + list(cont), point)
    out['firing_times'] = [str(x) for x in times] if times is not None else []
    if not fault or first_fault is None:
        return out
    if h_psi is not None:
        out['h1_window'] = ('H1' if first_fault <= h_psi else 'H0_for_window')
    if termination == 'z_c' and b_c is not None and out['h1_window'] == 'H1':
        delay = completion_time - first_fault
        out['completion_delay'] = str(delay)
        out['b_c_status'] = 'satisfied' if delay <= b_c else 'violation'
        out['deadline_check'] = {'quantity': 'completion_delay',
                                 'value': str(delay), 'B_c': str(b_c),
                                 'satisfied': delay <= b_c}
    elif termination == 'z_h' and b_c is not None and out['h1_window'] == 'H1':
        theta = ctx['horizon'] - first_fault
        out['completion_delay'] = str(theta)
        out['b_c_status'] = 'violation' if theta >= b_c else 'unresolved'
        out['deadline_check'] = {'quantity': 'theta_at_horizon',
                                 'value': str(theta), 'B_c': str(b_c),
                                 'satisfied': theta < b_c}
    return out


def _certify_terminal_cell(ctx, face, state, termination, pivot, diff,
                           max_candidates, h_psi, b_c):
    """Find one concrete point of the terminal cell whose replayed window
    membership and completion-deadline check agree with the cell evidence."""
    region = state['region']
    free = sorted(region)
    plen = len(face['history'])
    for cand in _cell_candidates(region, max_candidates):
        point = dict(cand)
        if pivot is not None:
            xp = (-(diff.get(-1, F(0)))
                  - sum(diff.get(i, F(0)) * point[i] for i in free)) / diff[pivot]
            a_p, b_p = face['box'][pivot]
            if not (a_p <= xp <= b_p):
                continue
            point[pivot] = xp
        if _eval(diff, point) != 0:
            continue
        ev = _replay_terminal(ctx, face, point, state['history'][plen:],
                              termination, h_psi, b_c)
        if ev is not None:
            return ev
    return None


def _completion_witness(face, state, point, face_def):
    return {'kind': 'zero_mass_tie_boundary_completion_delay',
            'termination': 'z_c',
            'boundary_history': list(state['history']),
            'marking': dict(state['marking']),
            'fault_before_completion': True,
            'tie': {'winner': face['winner'], 'loser': face['loser'],
                    'tie_point': dict(point['tie_point']),
                    'tie_time': point['tie_time'],
                    'parent_history': list(face['history'])},
            'face': face_def,
            'first_fault_time': point['first_fault_time'],
            'completion_time': point['completion_time'],
            'completion_delay': point['completion_delay'],
            'firing_times': list(point.get('firing_times') or []),
            'B_c': point['B_c']}


def _certify(ctx, face, state, termination, pivot, diff, max_candidates):
    region = state['region']
    free = sorted(region)
    plen = len(face['history'])
    for cand in _candidate_points(region, max_candidates):
        point = dict(cand)
        if pivot is not None:
            xp = (-(diff.get(-1, F(0)))
                  - sum(diff.get(i, F(0)) * point[i] for i in free)) / diff[pivot]
            a_p, b_p = face['box'][pivot]
            if not (a_p <= xp <= b_p):
                continue
            point[pivot] = xp
        if _eval(diff, point) != 0:
            continue
        if _replay_point(ctx, face, point, state['history'][plen:], termination):
            return point
    return None


def _face_witness(ctx, face, state, termination, point, face_def):
    times = _history_times_at(ctx, list(state['history']), point)
    return {'kind': 'zero_mass_tie_boundary', 'termination': termination,
            'boundary_history': list(state['history']), 'marking': dict(state['marking']),
            'time': str(_eval(state['time'], point)), 'fault_before_completion': True,
            'tie': {'winner': face['winner'], 'loser': face['loser'],
                    'tie_point': {str(i): str(point[i]) for i in sorted(point)},
                    'tie_time': str(_eval(face['clocks'][face['loser']], point)),
                    'parent_history': list(face['history'])},
            'firing_times': [str(x) for x in times] if times is not None else [],
            'face': face_def}


_SPLIT_MAX_DEPTH = 8
_SPLIT_MAX_NODES = 128
_SPLIT_CELL_CANDIDATES = 64
_SPLIT_BOUNDARY_POLICY = ('children tile the parent region; the shared cut hyperplane has zero '
                          'measure (no positive-measure overlap or gap), and child region '
                          'volumes sum to the parent volume exactly')


def _region_evidence(region):
    return {str(i): [str(a), str(b)] for i, (a, b) in sorted(region.items())}


def _region_volume(region):
    volume = F(1)
    for a, b in region.values():
        volume *= (b - a)
    return volume


def _tree_node(op, region, status, **extra):
    node = {'op': op, 'status': status, 'region': _region_evidence(region),
            'volume': str(_region_volume(region))}
    node.update(extra)
    return node


def _project_fixed(expr, region):
    # Fold coordinates pinned to a single value (e.g. a tie face collapsed
    # by the pivot sample box) into the constant term so the remaining
    # hyperplane can still be an exact axis cut.
    out = dict(expr)
    for i, (a, b) in region.items():
        if a == b and i in out:
            c = out.pop(i)
            out[-1] = out.get(-1, F(0)) + c * a
    return out


def _constraint_axis_cut(expr, region):
    # Exact rational cut when the constraint hyperplane {expr = 0} is
    # axis-parallel on the region: expr has exactly one nonzero coordinate
    # coefficient.  Returns (coordinate, cut) only when the cut is strictly
    # inside the parent interval, so the two children are non-degenerate.
    items = [(i, c) for i, c in sorted(expr.items()) if i != -1 and c]
    if len(items) != 1:
        return None
    i, c = items[0]
    if i not in region:
        return None
    cut = -expr.get(-1, F(0)) / c
    a, b = region[i]
    if a < cut < b:
        return i, cut
    return None


def _midpoint_cut(region, expr=None):
    # Oblique constraints cannot be cut into two boxes by one axis-parallel
    # hyperplane; refine on the widest coordinate that the constraint touches.
    coords = [i for i, c in (expr or {}).items() if i != -1 and c and i in region]
    if not coords:
        coords = list(region)
    coord = max(coords, key=lambda i: region[i][1] - region[i][0])
    a, b = region[coord]
    return coord, (a + b) / 2


def _split_region(region, coord, cut):
    a, b = region[coord]
    left, right = dict(region), dict(region)
    left[coord] = (a, cut)
    right[coord] = (cut, b)
    return left, right


def _cell_candidates(region, max_candidates):
    # Midpoint first: after exact partitioning each cell is homogeneous up to
    # the zero-measure cut faces, so the interior point is the primary witness.
    free = sorted(region)
    seen, out = set(), []

    def add(assign):
        key = tuple(assign[i] for i in free)
        if key in seen:
            return False
        seen.add(key)
        out.append(assign)
        return len(out) >= max_candidates

    mid = {i: (region[i][0] + region[i][1]) / 2 for i in free}
    if add(mid):
        return out
    if len(free) <= 8:
        for combo in itertools.product(*[(region[i][0], region[i][1]) for i in free]):
            if add(dict(zip(free, combo))):
                return out
    for i in free:
        for v in (region[i][0], region[i][1]):
            assign = dict(mid)
            assign[i] = v
            if add(assign):
                return out
    return out


def _certify_cell(ctx, face, state, termination, pivot, diff, max_candidates):
    region = state['region']
    free = sorted(region)
    plen = len(face['history'])
    for cand in _cell_candidates(region, max_candidates):
        point = dict(cand)
        if pivot is not None:
            xp = (-(diff.get(-1, F(0)))
                  - sum(diff.get(i, F(0)) * point[i] for i in free)) / diff[pivot]
            a_p, b_p = face['box'][pivot]
            if not (a_p <= xp <= b_p):
                continue
            point[pivot] = xp
        if _eval(diff, point) != 0:
            continue
        if _replay_point(ctx, face, point, state['history'][plen:], termination):
            return point
    return None


def _tree_volume_conserved(node):
    children = node.get('children') or []
    if node.get('op') == 'split':
        if not children:
            return False
        if sum((F(child['volume']) for child in children), F(0)) != F(node['volume']):
            return False
    return all(_tree_volume_conserved(child) for child in children)


def _split_witness(ctx, face, state, termination, point, face_def):
    witness = _face_witness(ctx, face, state, termination, point, face_def)
    witness['split_region'] = _region_evidence(state['region'])
    witness['split_volume'] = str(_region_volume(state['region']))
    witness['split_point'] = {str(i): str(point[i]) for i in sorted(point)}
    return witness


def _explore_face_split(ctx, face, budget, max_steps, max_dims, h_psi=None, b_c=None):
    # Exact partition classifier for one tie face.  The old single-region
    # search fires every uniform that can win *somewhere* while keeping the
    # whole region, then extracts a witness from a fixed vertex/midpoint
    # sample.  When the face splits into a violated cell and a clean cell
    # (e.g. the winner depends on a second coordinate, or the horizon cuts
    # the deadline interval), that coarse search either misses the witness
    # (UNPROVEN) or cannot say which subregion is which.  This explorer
    # partitions the region along the deciding constraint hyperplanes:
    #   * axis-parallel horizon / order constraints are cut at the exact
    #     rational hyperplane crossing (rational coefficients throughout);
    #   * oblique constraints are refined on the widest touched coordinate at
    #     rational midpoints until each cell is homogeneous or the split
    #     depth/node budget is exhausted;
    #   * split children share the cut hyperplane, so the union is the parent
    #     region and the overlap is the zero-measure cut set; region volumes
    #     satisfy child sums == parent exactly in Fraction arithmetic.
    #
    # Every terminal node additionally records the affine first-fault time
    # and completion time of its path.  Their exact rational bounds over the
    # terminal REGION give the H1/H0-for-window membership (H_psi inclusive at
    # hi == H_psi) and the bounded-completion status against B_c; a terminal
    # whose fault window or completion delay straddles its boundary is
    # UNRESOLVED, never clean.  A faulted z_c completion whose delay exceeds
    # B_c inside the H1 window is a violation with a concrete rational face
    # point, the first-fault time, the completion time and B_c in the
    # witness.  Pass h_psi=None, b_c=None for the original support-only
    # behaviour (no window/B_c gate).
    # Returns (status, payload, tree).
    box, diff = face['box'], face['diff']
    horizon = ctx['horizon']
    pivot = None
    for i, c in sorted(diff.items()):
        if i != -1 and c:
            pivot = i
            break
    if pivot is None:
        region0 = {i: ab for i, ab in enumerate(box)}

        def sub(e):
            return dict(e)
    else:
        region0 = {i: ab for i, ab in enumerate(box) if i != pivot}

        def sub(e):
            return _substitute(e, pivot, diff)

    clocks = {tid: sub(expr) for tid, expr in face['clocks'].items()}
    first_fault0 = sub(face['first_fault']) if face.get('first_fault') is not None else None
    loser_t = ctx['by_id'].get(face['loser'])
    if loser_t is None or not enabled(face['marking'], loser_t):
        raise InputError('tie loser is not enabled at the competition parent')
    when = clocks[face['loser']]
    mid, m2 = fire(face['marking'], loser_t)
    if not face['done'] and ((face['loser'] in ctx['completions']) != (m2 in ctx['cm'])):
        raise InputError('completion boundary mismatch on the tie firing')
    loser_fault = (not face['done']) and face['loser'] in ctx['faults']
    if first_fault0 is None and loser_fault:
        first_fault0 = dict(when)
    start = {'marking': m2, 'time': dict(when), 'clocks': clocks,
             'fault': face['fault'] or loser_fault,
             'first_fault': first_fault0,
             'done': face['done'] or face['loser'] in ctx['completions'],
             'history': face['history'] + [face['loser']],
             'region': dict(region0), 'next_coord': len(box)}
    start['clocks'], start['region'], start['next_coord'] = _activate_region(
        ctx, start, face['loser'], when, mid, m2)
    face_def = {'equality': {str(k): str(v) for k, v in sorted(diff.items())},
                'pivot': pivot,
                'region': {str(i): [str(a), str(b)] for i, (a, b) in sorted(region0.items())}}
    stats = {'nodes': 0}
    pivot_expr = sub({pivot: F(1)}) if pivot is not None else None

    def _feasible_region(region):
        # The pivot substitution relaxes the face to a superset of its
        # projection.  The pivot's own sample box is an additional linear
        # constraint: x_pivot in box[pivot].  When x_pivot is an affine
        # function of a SINGLE free coordinate, tighten that coordinate
        # exactly.  This turns the relaxed-region window/B_c classification
        # into the classification of the REAL face (e.g. a tie face that is
        # a single point, or an H_psi endpoint that only the relaxed
        # interior crosses).
        if pivot is None:
            return region
        a_p, b_p = box[pivot]
        const = pivot_expr.get(-1, F(0))
        terms = [(i, c) for i, c in pivot_expr.items() if i != -1 and c]
        if not terms:
            return region if a_p <= const <= b_p else None
        if len(terms) != 1:
            return region
        i, c = terms[0]
        if i not in region:
            return region
        v1, v2 = (a_p - const) / c, (b_p - const) / c
        if c < 0:
            v1, v2 = v2, v1
        lo, hi = region[i]
        nlo, nhi = max(lo, v1), min(hi, v2)
        if nlo > nhi:
            return None
        out = dict(region)
        out[i] = (nlo, nhi)
        return out

    def visit(cur, depth):
        budget['steps'] += 1
        if budget['steps'] > max_steps:
            return ('unresolved',
                    _tree_node('unresolved', cur['region'], 'unresolved',
                               reason='face split exploration step cap exceeded',
                               history=list(cur['history'])), None)
        region = cur['region']
        fregion = _feasible_region(region)
        if fregion is None:
            return ('clean',
                    _tree_node('clean', region, 'clean', feasible_face=False,
                               reason='empty feasible face region: the pivot '
                                      'sample box excludes the whole cell',
                               history=list(cur['history'])), None)
        m = cur['marking']

        def replay_evidence(term):
            return _certify_terminal_cell(ctx, face, cur, term, pivot, diff,
                                          _SPLIT_CELL_CANDIDATES, h_psi, b_c)

        def term_node(term, status, reason=None, extra=None):
            rec = _terminal_record(term, fregion, cur['fault'], cur.get('first_fault'),
                                   cur['time'], h_psi, b_c, horizon,
                                   cur.get('open_lower', False))
            if (status == 'clean' and rec['faulted']
                    and rec['h1_window'] == 'H0_for_window'):
                # A post-window fault is observation evidence only.
                rec['support_status'] = 'observation_only'
            else:
                rec['support_status'] = status
            ev = replay_evidence(term)
            if ev is not None:
                rec['replay'] = ev
            if extra:
                rec.update(extra)
            if reason is not None:
                rec['reason'] = reason
            return _tree_node(status, region, status,
                              history=list(cur['history']), **rec)

        def unresolved(reason, term=None):
            extra = {'reason': reason, 'support_status': 'unresolved'}
            if term is not None:
                extra.update(_terminal_record(term, fregion, cur['fault'],
                                              cur.get('first_fault'), cur['time'],
                                              h_psi, b_c, horizon))
            return ('unresolved',
                    _tree_node('unresolved', region, 'unresolved',
                               history=list(cur['history']), **extra), None)

        def violation(termination):
            point = _certify_cell(ctx, face, cur, termination, pivot, diff,
                                  _SPLIT_CELL_CANDIDATES)
            if point is None:
                return unresolved('%s violation candidate not certifiable inside the split cell'
                                  % termination, termination)
            rec = _terminal_record(termination, fregion, cur['fault'],
                                   cur.get('first_fault'), cur['time'], h_psi, b_c, horizon,
                                   cur.get('open_lower', False))
            node = _tree_node('violated', region, 'violated',
                              point={str(i): str(point[i]) for i in sorted(point)},
                              history=list(cur['history']),
                              **{k: v for k, v in rec.items() if k != 'termination'})
            node['termination'] = termination
            node['support_status'] = 'violated'
            ev = replay_evidence(termination)
            if ev is not None:
                node['replay'] = ev
            return 'violated', node, _split_witness(ctx, face, cur, termination, point, face_def)

        def split_and_recurse(cur_state, depth, parent_region, coord, cut, expr, kind,
                              open_right=False):
            if depth >= _SPLIT_MAX_DEPTH:
                return unresolved('face split depth cap exceeded')
            if stats['nodes'] >= _SPLIT_MAX_NODES:
                return unresolved('face split node cap exceeded')
            left, right = _split_region(parent_region, coord, cut)
            stats['nodes'] += 1
            children, witness, status = [], None, 'clean'
            for side, child_region in enumerate((left, right)):
                child = dict(cur_state, region=child_region)
                if side == 1 and open_right:
                    # The cut hyperplane belongs to the H1 (left) sibling;
                    # the right cell's lower bound is open at H_psi.
                    child['open_lower'] = True
                cstatus, cnode, cwit = visit(child, depth + 1)
                children.append(cnode)
                if cstatus == 'violated':
                    status, witness = 'violated', cwit
                elif cstatus == 'unresolved' and status != 'violated':
                    status = 'unresolved'
            return (status,
                    _tree_node('split', parent_region, status, coordinate=coord,
                               cut=str(cut),
                               constraint={str(k): str(v) for k, v in sorted(expr.items())},
                               split_kind=kind,
                               parent_volume=str(_region_volume(parent_region)),
                               child_volumes=[str(_region_volume(left)),
                                              str(_region_volume(right))],
                               boundary_policy=_SPLIT_BOUNDARY_POLICY,
                               children=children, history=list(cur_state['history'])),
                    witness)

        # Exact H_psi split: an H1/H0-mixed terminal cell is partitioned at
        # the exact hyperplane first_fault = H_psi (endpoint assigned to H1),
        # so a certified H1 violation is not hidden by a straddling region.
        # A face that ends up with both classes but no violation keeps the
        # conservative UNRESOLVED verdict below.
        ff = cur.get('first_fault')
        if ff is not None and h_psi is not None:
            lo, hi = _rbounds(ff, fregion)
            if lo < h_psi < hi:
                expr = _project_fixed(affine_add(ff, {-1: h_psi}, -1), fregion)
                axis = _constraint_axis_cut(expr, fregion)
                if axis is not None:
                    coord, cut = axis
                    return split_and_recurse(cur, depth, fregion, coord, cut, expr,
                                             'h_psi_hyperplane',
                                             open_right=expr.get(coord, F(0)) > 0)
                coord, cut = _midpoint_cut(fregion, expr)
                return split_and_recurse(cur, depth, fregion, coord, cut, expr,
                                         'h_psi_midpoint',
                                         open_right=expr.get(coord, F(0)) > 0)

        if cur['done']:
            rec = _terminal_record('z_c', fregion, cur['fault'], cur.get('first_fault'),
                                   cur['time'], h_psi, b_c, horizon,
                                   cur.get('open_lower', False))
            status = _terminal_status(rec)
            # Exact B_c split: a completion-delay cell that straddles the
            # deadline is partitioned at completion - first_fault = B_c, so
            # the over-deadline part is certified instead of reported as a
            # single stale UNRESOLVED cell.
            if (cur['fault'] and rec.get('h1_window') == 'H1'
                    and b_c is not None):
                delay = affine_add(cur['time'], cur['first_fault'], -1)
                lo, hi = _rbounds(delay, fregion)
                if lo < b_c < hi:
                    expr = _project_fixed(affine_add(delay, {-1: b_c}, -1),
                                          fregion)
                    axis = _constraint_axis_cut(expr, fregion)
                    if axis is not None:
                        coord, cut = axis
                        return split_and_recurse(cur, depth, fregion, coord, cut, expr,
                                                 'b_c_hyperplane')
                    coord, cut = _midpoint_cut(fregion, expr)
                    return split_and_recurse(cur, depth, fregion, coord, cut, expr,
                                             'b_c_midpoint')
            if status == 'violated':
                cert = _certify_completion_cell(ctx, face, cur, pivot, diff,
                                                _SPLIT_CELL_CANDIDATES, b_c)
                if cert is None:
                    return unresolved('completion-delay violation candidate not certifiable '
                                      'inside the split cell', 'z_c')
                node = _tree_node(
                    'violated', region, 'violated',
                    reason='faulted completion delay exceeds B_c inside the H1 window',
                    history=list(cur['history']),
                    point=dict(cert['tie_point']),
                    **{k: v for k, v in rec.items() if k != 'termination'})
                node['termination'] = 'z_c'
                node['support_status'] = 'violated'
                ev = replay_evidence('z_c')
                if ev is not None:
                    node['replay'] = ev
                return 'violated', node, _completion_witness(face, cur, cert, face_def)
            if status == 'unresolved':
                return ('unresolved', term_node('z_c', 'unresolved',
                        rec.get('b_c_note') or 'H1 window membership unresolved'), None)
            return 'clean', term_node('z_c', 'clean', 'completion reached'), None
        if m in ctx['nm']:
            rec = _terminal_record('z_e', fregion, cur['fault'], cur.get('first_fault'),
                                   cur['time'], h_psi, b_c, horizon,
                                   cur.get('open_lower', False))
            status = _terminal_status(rec)
            if status == 'violated':
                return violation('z_e')
            if status == 'unresolved':
                return ('unresolved', term_node('z_e', 'unresolved',
                        rec.get('b_c_note') or 'H1 window membership unresolved'), None)
            return 'clean', term_node('z_e', 'clean', 'normal termination without a fault'), None
        en = [t for t in ctx['ts'] if enabled(m, t)]
        if not en:
            rec = _terminal_record('z_d', fregion, cur['fault'], cur.get('first_fault'),
                                   cur['time'], h_psi, b_c, horizon,
                                   cur.get('open_lower', False))
            status = _terminal_status(rec)
            if status == 'violated':
                return violation('z_d')
            if status == 'unresolved':
                return ('unresolved', term_node('z_d', 'unresolved',
                        rec.get('b_c_note') or 'H1 window membership unresolved'), None)
            return 'clean', term_node('z_d', 'clean', 'deadlock without a fault'), None
        imms = [t for t in en if t['kind'] == 'immediate']
        if imms:
            children, witness, status = [], None, 'clean'
            for t in imms:
                cstatus, cnode, cwit = visit(_fire_region(ctx, cur, t, cur['time']), depth)
                children.append(cnode)
                if cstatus == 'violated':
                    status, witness = 'violated', cwit
                elif cstatus == 'unresolved' and status != 'violated':
                    status = 'unresolved'
            return (status,
                    _tree_node('branch', region, status,
                               transitions=[t['id'] for t in imms], children=children,
                               history=list(cur['history'])), witness)
        unis = [t for t in en if t['kind'] == 'uniform']
        if len(region) > max_dims:
            return unresolved('fresh uniform clocks exceed the region dimension budget')

        H = horizon
        # 1. Split a deadline interval that straddles the horizon exactly at
        #    d = H (axis-parallel rational cut), so each child is uniformly
        #    inside or beyond the horizon.
        for t in unis:
            dt = cur['clocks'][t['id']]
            lo, hi = _rbounds(dt, region)
            if not (lo < H < hi):
                continue
            expr = affine_add(dt, {-1: H}, -1)
            axis = _constraint_axis_cut(expr, region)
            if axis is not None:
                coord, cut = axis
                return split_and_recurse(cur, depth, region, coord, cut, expr,
                                         'horizon_hyperplane')
            coord, cut = _midpoint_cut(region, expr)
            return split_and_recurse(cur, depth, region, coord, cut, expr,
                                     'horizon_midpoint')
        strict = [t for t in unis if _rbounds(cur['clocks'][t['id']], region)[1] <= H]
        bound = [t for t in unis
                 if _rbounds(cur['clocks'][t['id']], region)[0] <= H
                 < _rbounds(cur['clocks'][t['id']], region)[1]]
        if not strict:
            # Every deadline is at or beyond the horizon on this cell; the
            # positive-measure interior is z_h and the zero-measure cut face
            # is assigned to the sibling.
            if cur['fault']:
                rec = _terminal_record('z_h', fregion, cur['fault'], cur.get('first_fault'),
                                       cur['time'], h_psi, b_c, horizon,
                                   cur.get('open_lower', False))
                status = _terminal_status(rec)
                if status == 'violated':
                    return violation('z_h')
                if status == 'unresolved':
                    return ('unresolved', term_node('z_h', 'unresolved',
                            rec.get('b_c_note') or 'H1 window membership unresolved'), None)
                return 'clean', term_node('z_h', 'clean',
                                          'horizon truncation with a post-window fault'), None
            if bound:
                # At the zero-measure endpoint some deadline can still fire;
                # do not claim a clean cell without exploring that face.
                return unresolved('zero-measure endpoint firing at the horizon '
                                  'is not partitioned')
            return 'clean', term_node('z_h', 'clean',
                                      'horizon truncation without a fault'), None
        if bound:
            return unresolved('endpoint tie branch at the horizon is not partitioned')
        fireable = strict
        any_w = [t for t in fireable
                 if all(_rbounds(affine_add(cur['clocks'][t['id']],
                                            cur['clocks'][u['id']], -1), region)[0] <= 0
                        for u in fireable)]
        all_w = [t for t in fireable
                 if all(_rbounds(affine_add(cur['clocks'][t['id']],
                                            cur['clocks'][u['id']], -1), region)[1] <= 0
                        for u in fireable)]
        if not any_w:
            return unresolved('no uniform winner inside the split cell')
        extras = [t for t in any_w if t not in all_w]
        if extras:
            t = extras[0]
            dt = cur['clocks'][t['id']]
            for u in fireable:
                expr = affine_add(dt, cur['clocks'][u['id']], -1)
                lo, hi = _rbounds(expr, region)
                if not (lo <= 0 < hi):
                    continue
                axis = _constraint_axis_cut(expr, region)
                if axis is not None:
                    coord, cut = axis
                    return split_and_recurse(cur, depth, region, coord, cut, expr,
                                             'winner_hyperplane')
                coord, cut = _midpoint_cut(region, expr)
                return split_and_recurse(cur, depth, region, coord, cut, expr,
                                         'winner_midpoint')
            return unresolved('winner constraint has no splittable coordinate inside the cell')
        children, witness, status = [], None, 'clean'
        for t in all_w:
            cstatus, cnode, cwit = visit(_fire_region(ctx, cur, t, cur['clocks'][t['id']]), depth)
            children.append(cnode)
            if cstatus == 'violated':
                status, witness = 'violated', cwit
            elif cstatus == 'unresolved' and status != 'violated':
                status = 'unresolved'
        return (status,
                _tree_node('branch', region, status,
                           transitions=[t['id'] for t in all_w], children=children,
                           history=list(cur['history'])), witness)

    status, root, witness = visit(start, 0)
    if status != 'violated' and h_psi is not None:
        classes = set()
        _collect_window_classes(root, classes)
        if 'H1' in classes and 'H0_for_window' in classes:
            # The face carries faulted terminals on both sides of H_psi: the
            # fault window CROSSES the boundary across the face.  Without a
            # certified violation this stays unresolved (v_c bottom), never
            # clean.  Collapse the clean split back to a single conservative
            # UNRESOLVED terminal so the outward evidence keeps the
            # pre-split shape; a violation would have won above and kept
            # the exact H1/H0 partition.
            status = 'unresolved'
            rec = {'termination': None, 'faulted': True,
                   'first_fault_time': None, 'completion_time': None,
                   'h1_window': 'UNRESOLVED', 'b_c_status': 'unresolved',
                   'support_status': 'unresolved',
                   'reason': ('fault window crosses H_psi across the face '
                              'partition (both H1 and H0-for-window faulted '
                              'terminals); no certified violation')}
            root = _tree_node('unresolved', start['region'], 'unresolved',
                              history=list(start['history']), **rec)
            witness = None
    return status, witness if status == 'violated' else None, root


def _collect_window_classes(node, out):
    children = node.get('children') or []
    if children:
        for child in children:
            _collect_window_classes(child, out)
        return
    if node.get('faulted'):
        out.add(node.get('h1_window'))


def _explore_face(ctx, face, budget, max_steps, max_dims, max_candidates):
    # Full-region exploration of one tie face {x in box : diff = 0}.
    box = face['box']
    diff = face['diff']
    pivot = None
    for i, c in sorted(diff.items()):
        if i != -1 and c:
            pivot = i
            break
    if pivot is None:
        region0 = {i: ab for i, ab in enumerate(box)}

        def sub(e):
            return dict(e)
    else:
        region0 = {i: ab for i, ab in enumerate(box) if i != pivot}

        def sub(e):
            return _substitute(e, pivot, diff)

    clocks = {tid: sub(expr) for tid, expr in face['clocks'].items()}
    loser_t = ctx['by_id'][face['loser']]
    if not enabled(face['marking'], loser_t):
        return 'unresolved', {'reason': 'tie loser is not enabled at the competition parent'}
    when = clocks[face['loser']]
    mid, m2 = fire(face['marking'], loser_t)
    if not face['done'] and ((face['loser'] in ctx['completions']) != (m2 in ctx['cm'])):
        return 'unresolved', {'reason': 'completion boundary mismatch on the tie firing'}
    first_fault0 = sub(face['first_fault']) if face.get('first_fault') is not None else None
    loser_fault = (not face['done']) and face['loser'] in ctx['faults']
    if first_fault0 is None and loser_fault:
        first_fault0 = dict(when)
    start = {'marking': m2, 'time': dict(when), 'clocks': clocks,
             'fault': face['fault'] or loser_fault,
             'first_fault': first_fault0,
             'done': face['done'] or face['loser'] in ctx['completions'],
             'history': face['history'] + [face['loser']],
             'region': dict(region0), 'next_coord': len(box)}
    start['clocks'], start['region'], start['next_coord'] = _activate_region(
        ctx, start, face['loser'], when, mid, m2)
    face_def = {'equality': {str(k): str(v) for k, v in sorted(diff.items())},
                'pivot': pivot,
                'region': {str(i): [str(a), str(b)] for i, (a, b) in sorted(region0.items())}}
    stack = [start]
    uncertified = []
    while stack:
        cur = stack.pop()
        budget['steps'] += 1
        if budget['steps'] > max_steps:
            return 'unresolved', {'reason': 'face exploration step cap exceeded',
                                  'history': list(cur['history'])}
        m = cur['marking']
        if cur['done']:
            continue
        if m in ctx['nm']:
            if cur['fault']:
                point = _certify(ctx, face, cur, 'z_e', pivot, diff, max_candidates)
                if point is not None:
                    return 'violated', _face_witness(ctx, face, cur, 'z_e', point, face_def)
                uncertified.append({'termination': 'z_e', 'history': list(cur['history'])})
            continue
        en = [t for t in ctx['ts'] if enabled(m, t)]
        if not en:
            if cur['fault']:
                point = _certify(ctx, face, cur, 'z_d', pivot, diff, max_candidates)
                if point is not None:
                    return 'violated', _face_witness(ctx, face, cur, 'z_d', point, face_def)
                uncertified.append({'termination': 'z_d', 'history': list(cur['history'])})
            continue
        imms = [t for t in en if t['kind'] == 'immediate']
        if imms:
            for t in imms:
                stack.append(_fire_region(ctx, cur, t, cur['time']))
            continue
        unis = [t for t in en if t['kind'] == 'uniform']
        if len(cur['region']) > max_dims:
            return 'unresolved', {'reason': 'fresh uniform clocks exceed the region dimension '
                                            'budget', 'history': list(cur['history'])}
        fired = False
        for t in unis:
            dt = cur['clocks'][t['id']]
            if _rbounds(dt, cur['region'])[0] > ctx['horizon']:
                continue
            if all(_rbounds(affine_add(dt, cur['clocks'][u['id']], -1), cur['region'])[0] <= 0
                   for u in unis):
                stack.append(_fire_region(ctx, cur, t, dt))
                fired = True
        truncation = all(_rbounds(cur['clocks'][u['id']], cur['region'])[1] > ctx['horizon']
                         for u in unis)
        if truncation and cur['fault']:
            point = _certify(ctx, face, cur, 'z_h', pivot, diff, max_candidates)
            if point is not None:
                return 'violated', _face_witness(ctx, face, cur, 'z_h', point, face_def)
            uncertified.append({'termination': 'z_h', 'history': list(cur['history'])})
        if not fired and not truncation:
            return 'unresolved', {'reason': 'no feasible continuation within the horizon',
                                  'history': list(cur['history'])}
    if uncertified:
        return 'unresolved', {'reason': 'violation candidates could not be certified at a '
                                        'concrete face point', 'cases': uncertified}
    return 'clean', None


def verify(request, result, max_steps=10000, max_dims=_DEFAULT_MAX_DIMS,
           max_point_candidates=_DEFAULT_MAX_CANDIDATES):
    """Check completion-support evidence for a timed_boxes result.

    Returns a report whose verdict is SUPPORTED, VIOLATED_WITH_WITNESS, or
    UNPROVEN.  The submitted result is first checked for evidence
    consistency against the request net (replayed histories, recomputed
    masses, complete propagation tree); inconsistent evidence is UNPROVEN
    with a specific reason.  The verdict never follows from positive mass
    alone: SUPPORTED additionally requires every reachable zero-mass
    deadline-tie face to be explored clean over its whole region, and any
    unresolved evidence downgrades to UNPROVEN.
    """
    report = {'verdict': 'UNPROVEN', 'reasons': [], 'witnesses': [], 'checked': {},
              'scope': _SCOPE, 'evidence_status': 'UNVERIFIED', 'release_status': 'NOT_RELEASED'}
    try:
        if not isinstance(result, dict):
            raise InputError('result must be an object')
        if (result.get('input_status') != 'PARTIALLY_VALIDATED'
                or result.get('execution_status') not in ('EXHAUSTED', 'PARTIAL')):
            report['reasons'].append(
                'engine did not produce a usable expansion: input_status=%r execution_status=%r'
                % (result.get('input_status'), result.get('execution_status')))
            return report
        leaves, frontier, edges = result.get('leaves'), result.get('frontier'), result.get('edges')
        if not isinstance(leaves, list) or not isinstance(frontier, list) or not isinstance(edges, list):
            raise InputError('result leaves/frontier/edges must be lists')
        try:
            lm, fm, tm = F(result['leaf_mass']), F(result['frontier_mass']), F(result['total_mass'])
        except (KeyError, TypeError, ValueError):
            raise InputError('result mass ledger missing or non-rational')
        if lm + fm != tm or tm != 1:
            report['reasons'].append('mass ledger does not balance to 1: leaves=%s frontier=%s total=%s'
                                     % (lm, fm, tm))
            return report
        ctx = _parse_model(request)
        global_states = _check_global_boundary(ctx, request, 10000)
        terminal_masses = {}
        terminal_histories = set()
        counts = {z: 0 for z in TERMINATIONS}
        direct = []
        leaf_sum = F(0)
        frontier_sum = F(0)
        for leaf in leaves:
            st, box, mass = _check_node(ctx, leaf, True)
            leaf_sum += mass
            g = tuple(leaf['history'])
            terminal_masses[g] = terminal_masses.get(g, F(0)) + mass
            terminal_histories.add(g)
            counts[leaf['termination']] += 1
            if leaf['fault_before_completion'] and leaf['termination'] in ('z_d', 'z_e', 'z_h'):
                direct.append({'kind': 'positive_mass_leaf', 'termination': leaf['termination'],
                               'history': leaf.get('history'), 'marking': leaf.get('marking'),
                               'mass': str(mass),
                               'first_fault_time': leaf.get('first_fault_time')})
        for entry in frontier:
            st, box, mass = _check_node(ctx, entry, False)
            frontier_sum += mass
            g = tuple(entry['history'])
            terminal_masses[g] = terminal_masses.get(g, F(0)) + mass
            terminal_histories.add(g)
        if leaf_sum != lm or frontier_sum != fm:
            raise InputError('replaced mass: recorded ledger does not match the recomputed '
                             'leaf/frontier masses')
        faces = _check_edges(ctx, edges, terminal_masses, terminal_histories)
        _check_tree(ctx, edges, leaves + frontier)
        report['checked'] = {'leaves': len(leaves), 'terminations': counts,
                             'frontier': len(frontier), 'frontier_mass': str(frontier_sum),
                             'evidence_consistency': 'PASS',
                             'global_boundary': 'INDEPENDENT_STRUCTURAL_OVERAPPROXIMATION_PASS',
                             'global_boundary_states': global_states,
                             'tie_candidates': len(faces), 'tie_candidates_clean': 0,
                             'tie_candidates_unresolved': 0}
        if direct:
            report['verdict'] = 'VIOLATED_WITH_WITNESS'
            report['witnesses'] = direct
            report['reasons'].append('%d faulted noncompletion leaf/leaves reachable with positive mass'
                                     % len(direct))
            return report
        if frontier:
            report['reasons'].append('unresolved frontier mass %s: support not fully classified' % fm)
            return report
        budget = {'steps': 0}
        unresolved = []
        split_records = []
        report['face_splits'] = split_records
        clean = 0
        split_resolved = 0
        for face in faces:
            try:
                status, payload = _explore_face(ctx, face, budget, max_steps, max_dims,
                                                max_point_candidates)
            except (InputError, KeyError, TypeError, ValueError) as exc:
                status, payload = 'unresolved', {'reason': str(exc)}
            if status == 'unresolved':
                # The coarse single-region search may be inconclusive exactly
                # when the face is mixed (one cell violates, another is
                # clean).  Re-explore by exact partition along the deciding
                # constraint hyperplanes; every split is recorded as evidence.
                try:
                    sstatus, spayload, stree = _explore_face_split(
                        ctx, face, budget, max_steps, max_dims)
                except (InputError, KeyError, TypeError, ValueError,
                        ZeroDivisionError) as exc:
                    sstatus = 'unresolved'
                    spayload = {'reason': 'face split explorer failed: %s' % exc}
                    stree = {'op': 'unresolved', 'status': 'unresolved',
                             'reason': 'face split explorer failed: %s' % exc,
                             'volume': None, 'children': []}
                split_records.append({'winner': face['winner'], 'loser': face['loser'],
                                      'status': sstatus, 'tree': stree,
                                      'region_volume': stree.get('volume'),
                                      'volume_conserved': _tree_volume_conserved(stree),
                                      'face_mass': '0', 'mass_conserved': True})
                if sstatus in ('violated', 'clean'):
                    status, payload = sstatus, spayload
                    split_resolved += 1
            if status == 'violated':
                report['verdict'] = 'VIOLATED_WITH_WITNESS'
                report['witnesses'] = [payload]
                report['checked']['tie_candidates_clean'] = clean
                report['checked']['tie_candidates_unresolved'] = len(unresolved)
                report['checked']['tie_candidates_split_resolved'] = split_resolved
                report['reasons'].append(
                    'zero-mass deadline tie face (loser %s at tie with winner %s) reaches a '
                    'faulted noncompletion termination at a certified face point; the box-mass '
                    'computation assigns this boundary to the winner'
                    % (face['loser'], face['winner']))
                if isinstance(payload, dict) and 'split_region' in payload:
                    report['reasons'].append(
                        'the tie face was partitioned along constraint hyperplanes; the witness '
                        'lies in the violated subregion of volume %s (a clean sibling subregion '
                        'is recorded in face_splits)'
                        % payload.get('split_volume'))
                return report
            if status == 'unresolved':
                unresolved.append({'loser': face['loser'], 'winner': face['winner'],
                                   'detail': payload})
            else:
                clean += 1
        report['checked']['tie_candidates_unresolved'] = len(unresolved)
        report['checked']['tie_candidates_clean'] = clean
        report['checked']['tie_candidates_split_resolved'] = split_resolved
        if unresolved:
            report['reasons'].append('%d tie face(s) not fully explorable by this checker'
                                     % len(unresolved))
            report['unresolved_candidates'] = unresolved
            return report
        report['verdict'] = 'SUPPORTED'
        report['reasons'].append(
            'expansion exhausted; no faulted noncompletion leaf; %d reachable zero-mass tie '
            'face(s) checked clean over their whole region' % len(faces))
        return report
    except (InputError, KeyError, TypeError, ValueError, AttributeError, IndexError,
            ZeroDivisionError, OverflowError) as exc:
        report['verdict'] = 'UNPROVEN'
        report['reasons'] = ['checker could not validate evidence: %s' % exc]
        report['witnesses'] = []
        return report
