"""Exact path-event expansion for a finite, purely immediate Petri net.

This is a candidate subject, not an independently verified certificate.
"""
from collections import defaultdict
from fractions import Fraction
import json


class Invalid(ValueError):
    pass


class InvalidModel(ValueError):
    """Reachable completion-boundary biconditional violation (2026-12-02 ruling).

    Distinct from Invalid (malformed input): the model is well-formed, but a
    reachable firing disagrees with the declared completion boundary. Carries a
    replayable witness: the firing sequence from the initial marking to the
    violating firing, plus the source/middle/after markings of that firing."""

    def __init__(self, message, witness):
        super().__init__(message)
        self.witness = witness


class Unsupported(ValueError):
    pass


def rat(x, name):
    if not isinstance(x, str):
        raise Invalid(name + ' must be a rational string')
    try:
        return Fraction(x)
    except (ValueError, ZeroDivisionError):
        raise Invalid(name + ' is not rational')


def integer(x, name, minimum=0):
    if type(x) is not int or x < minimum:
        raise Invalid(name + ' must be an integer >= ' + str(minimum))
    return x


def marking(x, name):
    if not isinstance(x, dict):
        raise Invalid(name + ' must be an object')
    result = {}
    for p, n in x.items():
        if not isinstance(p, str) or not p:
            raise Invalid(name + ' contains an invalid place')
        integer(n, name + '.' + p)
        if n:
            result[p] = n
    return result


def exact_keys(obj, allowed, where):
    if not isinstance(obj, dict):
        raise Invalid(where + ' must be an object')
    extra = set(obj) - set(allowed)
    if extra:
        raise Unsupported(where + ' fields: ' + ', '.join(sorted(extra)))


def text(x):
    return str(x)


def solve(request):
    # The timed candidate uses a separate, explicit wire and never inherits
    # the immediate solver's certification claims.
    if isinstance(request, dict) and isinstance(request.get('domain'), dict) and request['domain'].get('wire') == 'e4-timed-box/v3':
        from .timed_boxes import solve as solve_timed
        return solve_timed(request)
    result = {'input_status': 'UNKNOWN', 'support_status': 'NOT_ANALYZED',
              'execution_status': 'NOT_STARTED', 'math_verdict': None,
              'evidence_status': 'UNVERIFIED', 'release_status': 'NOT_RELEASED',
              'a_P': None, 'v_c': None, 'v_P': None}
    try:
        exact_keys(request, ('model', 'task', 'domain', 'budget'), 'request')
        model, task, domain, budget = (request[k] for k in ('model', 'task', 'domain', 'budget'))
        exact_keys(model, ('initial', 'transitions'), 'model')
        exact_keys(task, ('fault_transitions', 'completion_transitions', 'completion_markings',
                          'external_completion_time', 'observation', 'normal_termination_markings',
                          'external_termination_signals'), 'task')
        exact_keys(domain, ('probability',), 'domain')
        exact_keys(budget, ('max_states', 'max_paths', 'max_pairs'), 'budget')
        b = {k: integer(budget[k], 'budget.' + k, 1) for k in ('max_states', 'max_paths', 'max_pairs')}
        spec = domain['probability']
        exact_keys(spec, ('wire', 'k_bound', 'H_psi', 'B_c', 'B_d', 'pi0', 'pi1',
                          'epsilon', 'delta', 'gamma'), 'domain.probability')
        if spec['wire'] != 'e4-probability/v1':
            raise Unsupported('unknown probability wire')
        k = integer(spec['k_bound'], 'k_bound', 1)
        s = {key: rat(spec[key], key) for key in ('H_psi', 'B_c', 'B_d', 'pi0', 'pi1', 'epsilon', 'delta', 'gamma')}
        if (s['H_psi'] < 0 or s['B_c'] <= 0 or s['B_d'] < 0 or
            s['pi0'] <= 0 or s['pi1'] <= 0 or s['pi0'] + s['pi1'] != 1 or
            not 0 <= s['epsilon'] <= 1 or not 0 < s['delta'] < Fraction(1, 2) or
            not 0 <= s['gamma'] <= 1):
            raise Invalid('invalid probability specification')
        obs = task['observation']
        exact_keys(obs, ('include_event_word', 'include_event_times', 'include_completion_time',
                         'include_termination', 'label_map'), 'observation')
        for name in ('include_event_word', 'include_event_times', 'include_completion_time', 'include_termination'):
            if type(obs[name]) is not bool:
                raise Invalid('observation.' + name + ' must be boolean')
        if type(task['external_completion_time']) is not bool:
            raise Invalid('external_completion_time must be boolean')
        if obs['include_completion_time'] and not task['external_completion_time']:
            raise Invalid('completion time is not externally available')
        labels = obs['label_map']
        if not isinstance(labels, dict) or any(not isinstance(a, str) or (v is not None and (not isinstance(v, str) or not v)) for a, v in labels.items()):
            raise Invalid('label_map must map labels to nonempty labels or null')
        initial = marking(model['initial'], 'initial')
        if any(v > k for v in initial.values()):
            raise Invalid('initial marking exceeds k_bound')
        if not isinstance(model['transitions'], list):
            raise Invalid('transitions must be a list')
        ts = []
        ids = set()
        for t in model['transitions']:
            exact_keys(t, ('id', 'pre', 'post', 'label', 'earliest', 'latest', 'kind', 'weight'), 'transition')
            tid = t['id']
            if not isinstance(tid, str) or not tid or tid in ids:
                raise Invalid('transition IDs must be unique nonempty strings')
            ids.add(tid)
            if t['kind'] != 'instantaneous':
                raise Unsupported('timed transition ' + tid)
            if rat(t['earliest'], 'earliest') != 0 or rat(t['latest'], 'latest') != 0:
                raise Invalid('immediate transition must have [0,0] interval')
            w = rat(t['weight'], 'weight')
            if w <= 0:
                raise Invalid('immediate transition weight must be positive')
            label = t['label']
            if label is not None and (not isinstance(label, str) or not label):
                raise Invalid('transition label must be nonempty or null')
            pre, post = marking(t['pre'], 'pre'), marking(t['post'], 'post')
            if len(pre) != len(t['pre']) or len(post) != len(t['post']):
                raise Invalid('arc weights must be positive')
            ts.append((tid, pre, post, label, w))
        def idset(name):
            value = task[name]
            if not isinstance(value, list) or any(not isinstance(x, str) for x in value) or len(set(value)) != len(value) or not set(value) <= ids:
                raise Invalid(name + ' must list distinct transition IDs')
            return set(value)
        faults, completions = idset('fault_transitions'), idset('completion_transitions')
        if any(t[3] is not None for t in ts if t[0] in faults):
            raise Invalid('fault transitions must be hidden')
        def marking_list(name):
            value = task[name]
            if not isinstance(value, list):
                raise Invalid(name + ' must be an array')
            return [marking(x, name) for x in value]
        completion_marks = marking_list('completion_markings')
        if not completion_marks:
            raise Invalid('completion_markings must be nonempty')
        terminal_marks = marking_list('normal_termination_markings')
        if initial in completion_marks:
            raise Invalid('initial marking is a completion marking')
        signals = task['external_termination_signals']
        if not isinstance(signals, dict):
            raise Unsupported('external_termination_signals must map termination kinds to external signal strings')
        if any(z not in ('z_c', 'z_e', 'z_d', 'z_h') or not isinstance(v, str) or not v for z, v in signals.items()):
            raise Invalid('external termination signals must map z_c/z_e/z_d/z_h to nonempty strings')
        # Entries represent explicit physical channels, not the internal kind itself.
        #
        # 2026-12-02 truncation ruling (option yi,
        # reports/v2_evidence/theory_ruling_truncation_20261202.md): the
        # first-completion diagnostic record freezes AT the completion firing
        # (frozen TeX def:first-completion, lines 638-643: the record forms at
        # the first entry into Mc; later behavior is not part of the same
        # task-completion diagnosis). The z_c leaf is therefore emitted inside
        # the child loop at the completing firing, with history, observation
        # word, hypothesis (fault flag), mass and completion time all fixed at
        # that instant; no post-completion event may appear in any z_c leaf
        # field, and at Bd=0 the record ends there (ruling item 2).
        #
        # 2026-12-02 boundary ruling (option A,
        # reports/v2_evidence/theory_ruling_boundary_20261202.md): the
        # completion-boundary biconditional is a GLOBAL validity condition, so
        # the done state keeps expanding after the freeze on a validity-only
        # path. That path emits no leaf, extends no observation, joins no
        # frontier and changes no mass; it exists solely to check the
        # biconditional on later edges (raising InvalidModel with a witness)
        # and to report VALIDITY_UNRESOLVED -- never a property verdict --
        # when a budget stops it. The diagnostic and validity paths never
        # share one continue/stop switch.
        #
        # Observation window (ruling yi item 3, B_d>0, implemented): an
        # independent post-completion observation channel rides the
        # validity-only continuation below over the frozen TeX window
        # [tau_c, min{tau_c+B_d, H_A}] (lines 670-675). In this immediate
        # domain tau_c=0 and every event time is 0, so the window reduces to
        # [0, B_d] and every reachable post-completion immediate event is
        # in-window. Window event sequences close into per-leaf
        # observation_windows records stored BESIDE the frozen z_c leaves
        # (the leaf dicts are byte-identical to a B_d=0 run); they never
        # alter the frozen hypothesis, first-completion time or
        # bounded-completion verdict, and they only extend the conditional
        # observation distribution, Pe and Gamma (ruling yi item 4). At
        # B_d=0 the channel is absent and behavior is identical to the
        # pre-window engine.
        b_d = s['B_d']
        window_records = []
        window_records_by_leaf = {}
        stack = [(initial, False, False, (), (), Fraction(1), (), (), None)]
        leaves, frontier, edges = [], [], []
        expanded = 0
        support_violation = None
        unsupported_reason = None
        validation_incomplete = False
        validity_budget_exhausted = False

        def emit_leaf(m, faulty, done, word, times, mass, history, z):
            # Single construction site for z_c/z_e/z_d diagnostic records.
            nonlocal support_violation
            if faulty and not done and support_violation is None:
                support_violation = {'history': list(history), 'marking': m, 'termination': z}
            observation = {}
            if obs['include_event_word']:
                observation['event_word'] = list(word)
            if obs['include_event_times']:
                observation['event_times'] = list(times)
            if obs['include_completion_time']:
                observation['completion_time'] = '0' if done else None
            if obs['include_termination']:
                observation['termination_signal'] = signals.get(z)
            leaves.append({'history': list(history), 'marking': m, 'hypothesis': int(faulty),
                           'termination': z, 'observation': observation, 'mass': text(mass)})

        def close_window_path(window, mass, history, reason, partial=False):
            # Close one post-completion observation path into its window
            # record (ruling yi item 3). The record is evidence stored beside
            # the frozen z_c leaf: it never changes the leaf, the hypothesis,
            # the completion time or v_c (ruling yi item 4). A state-budget
            # stop keeps the unfinished path as PARTIAL evidence and carries
            # its mass as unresolved window mass.
            record = window['record']
            entry = {'history': list(history),
                     'window_events': [{'transition': tid, 'label': label, 'time': time}
                                       for tid, label, time in window['events']],
                     'window_faults': list(window['faults']),
                     'fault_in_window': bool(window['faults']),
                     'close_reason': reason, 'mass': text(mass)}
            if partial:
                record['status'] = 'PARTIAL'
                record['unresolved_mass'] += mass
                record['partial_paths'].append(entry)
            else:
                record['paths'].append(entry)

        while stack:
            m, faulty, done, word, times, mass, history, ancestors, window = stack.pop()
            state = (tuple(sorted(m.items())), faulty, done)
            if state in ancestors:
                unsupported_reason = 'reachable instantaneous cycle; finite immediate-depth assumption not met'
                break
            if done:
                # A done state is always the validity-only continuation of an
                # already frozen completion record. It draws on the state
                # budget (its expansions are real work) but never on the path
                # budget: it retains no diagnostic path, and the frozen z_c
                # leaf already accounts for its mass. Exhaustion here affects
                # validity status only (ruling yi execution note); the frozen
                # leaf, every mass and the frontier stay untouched.
                if expanded >= b['max_states']:
                    validity_budget_exhausted = True
                    if window is not None:
                        # The B_d>0 observation window rides the same
                        # expansion as the validity-only continuation, so a
                        # state-budget stop truncates both: keep the
                        # unfinished window path as PARTIAL evidence with
                        # unresolved mass (ruling yi item 3).
                        close_window_path(window, mass, history, 'budget', partial=True)
                    continue
            else:
                # Path-budget accounting is invariant under the freeze: a
                # completed path contributes exactly one to
                # len(leaves) + pending_diagnostic, because its z_c leaf is
                # counted from the completing firing onward while its
                # validity-only continuation is excluded from the pending set.
                pending_diagnostic = sum(1 for entry in stack if not entry[2])
                if expanded >= b['max_states'] or len(leaves) + pending_diagnostic >= b['max_paths']:
                    frontier.append((m, faulty, done, word, times, mass, history))
                    continue
            expanded += 1
            enabled = [t for t in ts if all(m.get(p, 0) >= n for p, n in t[1].items())]
            child_window_base = window
            if done:
                # Validity-only continuation (ruling A): expand solely to
                # check the boundary biconditional on outgoing edges in the
                # child loop below. A dead end closes the validity path
                # silently -- no z_c/z_e/z_d leaf, no observation, no mass
                # movement, no frontier entry. The B_d>0 observation channel
                # closes its own paths here (ruling yi item 3): a
                # model-defined normal termination ends the observable window
                # (the validity path still explores past it, the two channels
                # never share one continue/stop switch), and a dead end
                # closes the window path; neither close moves diagnostic mass.
                if window is not None and m in terminal_marks:
                    close_window_path(window, mass, history, 'normal_termination')
                    child_window_base = None
                if not enabled:
                    if child_window_base is not None:
                        close_window_path(child_window_base, mass, history, 'deadlock')
                    continue
            elif m in terminal_marks:
                # This event tree stops here, so enabled continuations remain
                # unexplored for global Petri-net validity checks.
                if enabled:
                    validation_incomplete = True
                emit_leaf(m, faulty, done, word, times, mass, history, 'z_e')
                continue
            elif not enabled:
                emit_leaf(m, faulty, done, word, times, mass, history, 'z_d')
                continue
            total = sum((t[4] for t in enabled), Fraction(0))
            children = []
            for tid, pre, post, label, weight in enabled:
                nxt = dict(m)
                for place, n in pre.items():
                    nxt[place] -= n
                    if not nxt[place]:
                        del nxt[place]
                for place, n in post.items():
                    nxt[place] = nxt.get(place, 0) + n
                if any(v > k for v in nxt.values()):
                    raise Invalid('reachable marking exceeds k_bound: ' + tid)
                completes = tid in completions
                if m not in completion_marks and (completes != (nxt in completion_marks)):
                    # Global completion-boundary biconditional (frozen TeX
                    # def:task-specification, lines 625-634; 2026-12-02 ruling):
                    # the event-tree expansion explores past completion, so this
                    # check fires on every expanded edge whose source is a
                    # non-completion marking, including markings reached only
                    # after an earlier completion. Diagnosis/propagation stays
                    # first-completion truncated; this validity check does not.
                    middle = dict(m)
                    for place, n in pre.items():
                        middle[place] -= n
                        if not middle[place]:
                            del middle[place]
                    witness = {'sequence': list(history) + [tid], 'transition': tid,
                               'source_marking': dict(m), 'middle_marking': middle,
                               'after_marking': dict(nxt)}
                    raise InvalidModel('completion transition/marking boundary mismatch: ' + tid,
                                       witness)
                mapped = labels.get(label, label) if label is not None else None
                new_word = word + ((mapped,) if mapped is not None else ())
                new_times = times + (('0',) if mapped is not None else ())
                childmass = mass * weight / total
                h = history + (tid,)
                child_faulty = faulty or (not done and tid in faults)
                child_window = None
                if not done and completes:
                    # First completion on this path: freeze the diagnostic
                    # record NOW (ruling yi item 1). Hypothesis H is determined
                    # at this firing (ruling yi item 2: the Bd=0 record ends
                    # here); history, observation word, mass and completion
                    # time are fixed at the same instant, so no post-completion
                    # event can appear in any z_c leaf field. The done child
                    # pushed below continues for boundary validity only.
                    emit_leaf(nxt, child_faulty, True, new_word, new_times,
                              childmass, h, 'z_c')
                    if b_d > 0:
                        # Ruling yi item 3: open the independent
                        # post-completion observation channel AFTER the
                        # completing firing. The z_c leaf above is already
                        # frozen; window events thread through the done child
                        # and close into this record, stored beside the leaf.
                        record = {'leaf': len(leaves) - 1, 'history': list(h),
                                  'window': ['0', text(b_d)], 'status': 'COMPLETE',
                                  'paths': [], 'partial_paths': [],
                                  'unresolved_mass': Fraction(0)}
                        window_records.append(record)
                        window_records_by_leaf[len(leaves) - 1] = record
                        child_window = {'record': record, 'events': (), 'faults': ()}
                elif done and child_window_base is not None:
                    # Thread the window through this post-completion firing:
                    # every firing is evidence; only externally visible
                    # labels extend the observation word, and an in-window
                    # fault is recorded here without touching the frozen
                    # hypothesis (ruling yi item 4).
                    events = child_window_base['events'] + ((tid, mapped, '0'),)
                    faults_seen = child_window_base['faults']
                    if tid in faults:
                        faults_seen = faults_seen + (tid,)
                    child_window = {'record': child_window_base['record'],
                                    'events': events, 'faults': faults_seen}
                children.append((nxt, child_faulty, done or completes,
                                 new_word, new_times, childmass, h, ancestors + (state,),
                                 child_window))
                edges.append({'parent': list(history), 'transition': tid, 'weight': text(weight),
                              'enabled_weight_sum': text(total), 'child_mass': text(childmass)})
            stack.extend(reversed(children))
        if unsupported_reason:
            raise Unsupported(unsupported_reason)
        unresolved = sum((x[5] for x in frontier), Fraction(0))
        validity_proved = (not frontier and not validation_incomplete
                           and not validity_budget_exhausted)
        # A nonempty frontier (budget cap), unexplored continuations at a
        # normal-termination marking, or budget exhaustion on the
        # post-completion validity path leave the global validity check
        # unfinished: report VALIDITY_UNRESOLVED (ruling 2026-12-02 section 4)
        # -- never a silent pass, never a property verdict, and never
        # conflated with PERP. The first two causes concern the diagnostic
        # tree; the third leaves the frozen diagnostic record (leaves, q,
        # frontier, frontier_mass) exactly as the diagnostic tree produced it
        # and flips only validity-dependent fields.
        result.update({'input_status': 'VALID' if validity_proved else 'VALIDITY_UNRESOLVED',
                       'execution_status': 'EXHAUSTED' if not frontier else 'BUDGET_EXHAUSTED',
                       'support_status': 'COMPLETE' if not frontier else 'PARTIAL',
                       'v_c': (int(not support_violation) if validity_proved else '⊥'),
                       'leaves': leaves, 'edges': edges, 'expanded_nodes': expanded,
                       'frontier': [{'marking': m, 'faulty': f, 'completed': d, 'event_word': list(w),
                                     'event_times': list(t), 'mass': text(p), 'history': list(h)}
                                    for m, f, d, w, t, p, h in frontier],
                       'frontier_mass': text(unresolved), 'completion_violation': support_violation})
        if b_d > 0:
            for record in window_records:
                record['unresolved_mass'] = text(record['unresolved_mass'])
            result['observation_windows'] = window_records
            result['b_d'] = {'B_d': text(b_d),
                             'basis': 'record_level_observation_window',
                             'window_rule': ('post-completion observation over '
                                             '[tau_c, tau_c+B_d]; tau_c=0 and every event '
                                             'time is 0 in this immediate domain, so every '
                                             'reachable post-completion immediate event is '
                                             'in-window (frozen TeX lines 670-675)'),
                             'isolation': ('frozen z_c leaves, fault hypotheses, '
                                           'first-completion times and v_c are fixed at the '
                                           'completing firing; window events only extend the '
                                           'observation distribution, Pe and Gamma '
                                           '(ruling yi item 4)')}

        def observation_shares(index, leaf):
            # (full observation, mass) shares of one leaf. With B_d>0 a
            # completed run's probability observation extends the frozen
            # record with its post-completion window word (frozen TeX
            # def:probability-observation and line 672), so the leaf mass is
            # distributed over its closed window paths; the shares of a
            # COMPLETE window sum exactly to the leaf mass (window mass
            # conservation). Non-completed runs have no window phase. With
            # B_d=0 this is the frozen observation alone.
            if b_d > 0 and leaf['termination'] == 'z_c':
                shares = []
                for path in window_records_by_leaf[index]['paths']:
                    full = dict(leaf['observation'])
                    if obs['include_event_word']:
                        full['event_word'] = (list(full.get('event_word', ()))
                                              + [e['label'] for e in path['window_events']
                                                 if e['label'] is not None])
                    if obs['include_event_times']:
                        full['event_times'] = (list(full.get('event_times', ()))
                                               + [e['time'] for e in path['window_events']
                                                  if e['label'] is not None])
                    shares.append((full, Fraction(path['mass'])))
                return shares
            return [(leaf['observation'], Fraction(leaf['mass']))]
        # Support critical pairs compare full, externally observable records. Only
        # completed H1 histories qualify; a budget limit retains unresolved pairs.
        normal = [(i, x) for i, x in enumerate(leaves) if x['hypothesis'] == 0]
        faulty_completed = [(i, x) for i, x in enumerate(leaves)
                            if x['hypothesis'] == 1 and x['termination'] == 'z_c']
        critical_pairs = []
        checked = 0
        pair_total = len(normal) * len(faulty_completed)
        for f_index, f in faulty_completed:
            for n_index, n in normal:
                if checked >= b['max_pairs']:
                    break
                checked += 1
                # With B_d>0 the full record includes the post-completion
                # window word (ruling yi items 3-4): a pair matches when any
                # window path of each side yields the same complete
                # observation.
                match = None
                for f_obs, _ in observation_shares(f_index, f):
                    for n_obs, _ in observation_shares(n_index, n):
                        if f_obs == n_obs:
                            match = f_obs
                            break
                    if match is not None:
                        break
                if match is not None:
                    critical_pairs.append({'H1_history': f['history'], 'H0_history': n['history'],
                                           'observation': match})
            if checked >= b['max_pairs']:
                break
        windows_complete = all(record['status'] == 'COMPLETE' for record in window_records)
        result['support_pairs'] = {'checked': checked, 'total_known': pair_total,
                                   'critical_pairs': critical_pairs,
                                   'complete': (not frontier and windows_complete
                                                and checked == pair_total)}
        if checked < pair_total or not windows_complete:
            result['support_status'] = 'PARTIAL'
        qs = [sum((Fraction(x['mass']) for x in leaves if x['hypothesis'] == i), Fraction(0)) for i in (0, 1)]
        # A completed path has a fixed class; a faulted incomplete path also has H1 fixed.
        # Frontier entries are diagnostic paths only: under the 2026-12-02
        # truncation ruling a done state is a validity-only continuation and
        # never reaches the frontier, so d is always False here; the branch is
        # retained as defensive mass accounting.
        fixed = [Fraction(0), Fraction(0)]
        ambiguous = Fraction(0)
        for _, f, d, _, _, p, _ in frontier:
            if f:
                fixed[1] += p
            elif d:
                fixed[0] += p
            else:
                ambiguous += p
        lo = [qs[i] + fixed[i] for i in (0, 1)]
        hi = [lo[i] + ambiguous for i in (0, 1)]
        result['q'] = [[text(lo[i]), text(hi[i])] for i in (0, 1)]
        # Reachability-dependent input validity is unproved while work remains.
        # The bounds describe the explored tree; they are not formal verdicts.
        if not validity_proved:
            result['a_P'] = '⊥'
            result['v_P'] = None
            result['Pe'] = ['0', text(min(s['pi0'], s['pi1']))]
            result['Gamma'] = ['0', '1']
            return result
        if hi[0] == 0 or hi[1] == 0:
            result['a_P'] = 0
            return result
        if lo[0] == 0 or lo[1] == 0:
            result['a_P'] = '⊥'
            return result
        result['a_P'] = 1
        boxes = defaultdict(lambda: [Fraction(0), Fraction(0)])
        for index, leaf in enumerate(leaves):
            # With B_d>0 the box key is the FULL observation (frozen record
            # plus window word), so the window can reshape the conditional
            # observation distribution, Pe and Gamma (ruling yi item 4); the
            # frozen leaves and q are untouched. Every window here is
            # COMPLETE: a PARTIAL window implies validity_budget_exhausted,
            # which returned the conservative branch above.
            for full, share in observation_shares(index, leaf):
                key = json.dumps(full, sort_keys=True, separators=(',', ':'))
                boxes[key][leaf['hypothesis']] += share
        pe, gamma, out = Fraction(0), Fraction(0), []
        for key, q in sorted(boxes.items()):
            p = [q[i] / qs[i] for i in (0, 1)]
            u = [s['pi0'] * p[0], s['pi1'] * p[1]]
            mix = sum(u)
            error = min(u)
            pe += error
            reliable = mix > 0 and error <= s['delta'] * mix
            if reliable:
                gamma += mix
            out.append({'observation': json.loads(key), 'Q': list(map(text, q)),
                        'P': list(map(text, p)), 'posterior_fault': text(u[1] / mix),
                        'reliable': reliable})
        result.update({'Q': out, 'Pe': text(pe), 'Gamma': text(gamma)})
        result['v_P'] = int(not support_violation and pe <= s['epsilon'] and gamma >= s['gamma'])
        result['math_verdict'] = result['v_P']
        return result
    except Unsupported as e:
        result.update({'support_status': 'UNSUPPORTED_MODEL', 'execution_status': 'NOT_EXECUTED', 'reason': str(e)})
        return result
    except InvalidModel as e:
        result.update({'input_status': 'INVALID_MODEL', 'execution_status': 'NOT_EXECUTED',
                       'reason': str(e), 'boundary_witness': e.witness})
        return result
    except (Invalid, KeyError, TypeError) as e:
        result.update({'input_status': 'INVALID_INPUT', 'execution_status': 'NOT_EXECUTED', 'reason': str(e)})
        return result
