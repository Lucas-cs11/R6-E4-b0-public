"""Single entry point: one model request + one observation map -> one verdict.

The R6-E4 subject is assembled here from the three existing candidate
components, in-process (no test-script chaining, no shell, no fixtures on
disk):

* ``continuous_v2.solve`` -- exact rational path-event propagation over the
  frozen F1/F2 LSTPNs (Q1 continuous-observation quantities);
* ``quantized_observation.observe_regions`` -- the REAL Q2/Q3 bin pushforward
  ``Q2(t)=floor(2t)/2`` / ``Q3(t)=floor(t)`` with half-open bins, applied to
  the engine's exact ``density_lambda`` regions (never re-derived here);
* ``risk_certificate.certify`` -- the frozen Algorithm 4.1 priority with its
  replayable certificate and fail-closed evidence checks.

Contract
--------
``solve_subject(request, observation_kind='Q1', b_d='0')`` returns::

    {'verdict': 1 | 0 | '⊥',
     'pe':      {'exact': str|None, 'lower': str, 'upper': str} | None,
     'gamma':   {'exact': str|None, 'lower': str, 'upper': str} | None,
     'a_p':     1 | 0 | '⊥',
     'evidence': {...},
     'reason':  str}

* ``Q1`` is the identity observation ``Q1(t)=t``: the engine already reports
  the exact continuous Pe/Gamma and there is no finite bin partition, so the
  identity certificate carries the engine's exact record as its evidence.
* ``Q2``/``Q3`` bin the engine's exact prior-weighted regions, then take
  Pe/Gamma from the bin ledger (``risk_certificate.diagnose_bins``) and
  submit the RAW bin ledger to ``certify``, which independently recomputes
  coverage and mass conservation before issuing a certificate.
* ``b_d`` is the post-completion observation window length (frozen TeX
  ``def:...`` lines 670-675, ``[tau_c, min{tau_c+B_d, H_A}]``).  Because the
  frozen horizon is ``H_A = H_psi + B_c + B_d``, the entry DERIVES
  ``domain.horizon`` from the caller's ``H_psi``, ``B_c`` and the requested
  ``b_d``; the caller never has to keep two consistent numbers by hand.
  ``B_d`` is a record-level observation channel: it may move Pe/Gamma (and
  therefore the verdict that is a function of them) but the frozen
  hypothesis masses ``q``, the first-completion record and the ``B_c``/``v_c``
  completion verdict are invariant.  ``evidence['frozen']`` exposes exactly
  those fields so the invariance is checkable, not asserted.

Fail-closed behaviour
---------------------
Invalid or unusable input returns ``verdict='⊥'`` with a non-empty
``reason`` and never a fabricated number:

* unknown observation kind, malformed ``b_d``, non-dict request, missing
  ``H_psi``/``B_c``/``spec``;
* engine rejections (``INVALID_INPUT``, ``INVALID_MODEL``, ``UNSUPPORTED``);
* engine ``VALIDITY_UNRESOLVED`` or ``a_P != 1`` (no applicability);
* Q2/Q3 with atom-only completion mass, an unresolved region, a coverage gap
  or a non-conserved mass ledger -- ``observe_regions`` reports those beside
  the bins and this entry refuses to guess them into a bin (the real binning
  rule is not reimplemented here);
* ``certify`` refusals (inconsistent raw ledger, ``a_P=1`` without proof,
  summary-only evidence).

Known limit: a completion distribution made only of constant-time atoms has
no density region to integrate, so ``observe_regions`` keeps it in its
``atoms`` map and Q2/Q3 refuses with that reason.  Q1 stays exact for it.
"""
from fractions import Fraction as F
import copy

from .continuous_v2 import (
    solve as solve_continuous,
    InputError,
    InvalidInput,
    Unsupported,
)
from .quantized_observation import ObservationError, observe_regions
from .q_contract import (
    Q_STATUS,
    QContractError,
    QInfeasible,
    parse_q_boxes,
    parse_q_pair,
    refusal_report,
    tighten_q,
)
from .risk_certificate import (
    WORD_SEPARATION_SCHEMA, WORD_TIME_KIND, EvidenceError, certify, diagnose_bins,
)

SCHEMA = 'E4_SUBJECT_ENTRY_V1'
KINDS = ('Q1', 'Q2', 'Q3')
BOTTOM = '⊥'


class EntryError(ValueError):
    """Malformed entry argument."""


# --------------------------------------------------------------------------
# strict scalar helpers
# --------------------------------------------------------------------------

def _rat(value, where):
    if isinstance(value, bool) or not isinstance(value, (str, int, F)):
        raise EntryError('%s must be a rational string or integer' % where)
    try:
        return F(value)
    except (ValueError, ZeroDivisionError):
        raise EntryError('%s is not a rational' % where)


def _interval_out(entry):
    """Normalise an engine/certificate Pe or Gamma block to the public shape."""
    if entry is None:
        return None
    if not isinstance(entry, dict):
        raise EntryError('pe/gamma block must be a dict')
    if 'exact' in entry or ('lower' in entry and 'upper' in entry):
        return {'exact': None if entry.get('exact') is None else str(entry['exact']),
                'lower': None if entry.get('lower') is None else str(entry['lower']),
                'upper': None if entry.get('upper') is None else str(entry['upper'])}
    raise EntryError('pe/gamma block requires lower/upper')


def _bottom(reason, kind, b_d, evidence=None):
    return {'verdict': BOTTOM, 'pe': None, 'gamma': None, 'a_p': BOTTOM,
            'evidence': evidence or {'schema': SCHEMA, 'observation_kind': kind,
                                     'b_d': b_d, 'status': 'REFUSED'},
            'reason': reason}


def _q_refusal(exc, kind, b_d, evidence=None, report=None):
    """Named Q refusal: status Q_INFEASIBLE, no verdict, no numbers."""
    evidence = evidence or {'schema': SCHEMA, 'observation_kind': kind,
                            'b_d': b_d}
    evidence['q_contract'] = report if report is not None else refusal_report(exc)
    evidence['status'] = 'REFUSED'
    return {'verdict': BOTTOM, 'pe': None, 'gamma': None, 'a_p': BOTTOM,
            'status': Q_STATUS, 'evidence': evidence,
            'reason': 'Q contract refused (%s): %s'
                      % (getattr(exc, 'check', 'q_infeasible'), exc)}


_Q_CONTRACT_KEYS = ('q', 'boxes')


def _parse_contract(contract, observation_kind):
    """Validate the explicit Q input contract before any model work."""
    if contract is None:
        return None, None
    if not isinstance(contract, dict):
        raise QContractError('q_contract must be a dict with q and/or boxes')
    unknown = sorted(set(contract) - set(_Q_CONTRACT_KEYS))
    if unknown:
        raise QContractError('q_contract has unknown key(s): %r' % (unknown,))
    supplied_q = (parse_q_pair(contract['q'], 'q_contract.q')
                  if 'q' in contract else None)
    supplied_boxes = (parse_q_boxes(contract['boxes'], 'q_contract.boxes')
                      if 'boxes' in contract else None)
    if supplied_q is None and not supplied_boxes:
        raise QContractError('q_contract requires q and/or boxes')
    if supplied_boxes and observation_kind == 'Q1':
        raise QContractError('per-box Q requires a finite observation partition '
                             '(Q2/Q3); Q1 is the identity map with no boxes')
    return supplied_q, supplied_boxes


def _engine_q(result):
    """Engine q as exact fraction intervals (fail closed if malformed)."""
    return parse_q_pair(result.get('q'), 'engine q')


def _q_dict(pair):
    return {'H0': [str(pair[0][0]), str(pair[0][1])],
            'H1': [str(pair[1][0]), str(pair[1][1])]}


def _derived_boxes(bins):
    """Per-box exact joint intervals from the subject's own bin ledger."""
    out = {}
    for entry in bins.get('bins') or []:
        label = entry.get('label')
        if not isinstance(label, str):
            raise EntryError('subject bin without a string label')
        class_mass = entry.get('class_mass') or {}
        out[label] = [
            (_rat(class_mass.get('H0', '0'), 'bin %r H0' % label),
             _rat(class_mass.get('H0', '0'), 'bin %r H0' % label)),
            (_rat(class_mass.get('H1', '0'), 'bin %r H1' % label),
             _rat(class_mass.get('H1', '0'), 'bin %r H1' % label)),
        ]
    return out


# --------------------------------------------------------------------------
# request normalisation
# --------------------------------------------------------------------------

def _normalise_request(request, b_d):
    """Deep-copy the caller's request and pin B_d / the frozen horizon.

    ``H_A = H_psi + B_c + B_d`` is the frozen relation the continuous wire
    enforces; the entry owns it so ``b_d`` is a single knob.
    """
    if not isinstance(request, dict):
        raise EntryError('request must be a dict')
    domain = request.get('domain')
    if not isinstance(domain, dict):
        raise EntryError('request.domain must be a dict')
    if 'H_psi' not in domain or 'B_c' not in domain:
        raise EntryError('request.domain requires H_psi and B_c to derive the '
                         'frozen horizon H_A = H_psi + B_c + B_d')
    h_psi = _rat(domain['H_psi'], 'domain.H_psi')
    b_c = _rat(domain['B_c'], 'domain.B_c')
    if h_psi < 0 or b_c <= 0:
        raise EntryError('domain.H_psi must be nonnegative and domain.B_c positive')
    spec = request.get('spec')
    if not isinstance(spec, dict) or not set(('pi0', 'pi1', 'epsilon', 'delta',
                                              'gamma')) <= set(spec):
        raise EntryError('request.spec requires pi0, pi1, epsilon, delta, gamma')
    canon = copy.deepcopy(request)
    canon['domain']['B_d'] = str(b_d)
    canon['domain']['horizon'] = str(h_psi + b_c + b_d)
    return canon, h_psi + b_c + b_d


# --------------------------------------------------------------------------
# evidence assembly
# --------------------------------------------------------------------------

def _frozen_record(result):
    """The fields the B_d channel may never change (ruling item 4)."""
    leaves = []
    for leaf in result.get('leaves') or []:
        if F(leaf.get('mass', '0')) == 0:
            continue
        leaves.append({'mass': str(leaf['mass']),
                       'fault_before_completion': bool(leaf.get('fault_before_completion')),
                       'termination': leaf.get('termination'),
                       'completed': bool(leaf.get('completed'))})
    leaves.sort(key=lambda item: (item['mass'], item['fault_before_completion'],
                                  str(item['termination'])))
    b_c = result.get('b_c')
    return {
        'a_p': result.get('a_P'),
        'q': copy.deepcopy(result.get('q')),
        'v_c': result.get('v_c'),
        'v_c_basis': result.get('v_c_basis'),
        'b_c': None if not isinstance(b_c, dict) else {
            'B_c': b_c.get('B_c'),
            'status_mass': copy.deepcopy(b_c.get('status_mass')),
        },
        'h_psi': copy.deepcopy(result.get('h_psi')),
        'completion_mass': {'leaf_mass': result.get('leaf_mass'),
                            'frontier_mass': result.get('frontier_mass')},
        'completed_leaves': leaves,
    }


def _engine_record(result, include_region_records=False):
    record = {'input_status': result.get('input_status'),
            'execution_status': result.get('execution_status'),
            'support_status': result.get('support_status'),
            'model_validity': result.get('model_validity'),
            'expanded_nodes': result.get('expanded_nodes'),
            'leaf_mass': result.get('leaf_mass'),
            'frontier_mass': result.get('frontier_mass'),
            'unresolved_observation_mass': result.get('unresolved_observation_mass'),
            'decision': copy.deepcopy(result.get('decision')),
            'engine_v_P': result.get('v_P'),
            'engine_Pe': _interval_out(result.get('Pe')),
            'engine_Gamma': _interval_out(result.get('Gamma')),
            'regions': len(result.get('regions') or []),
            'atoms': copy.deepcopy(result.get('atoms')),
            'joint_window': copy.deepcopy(result.get('joint_window')),
            'observation_windows': (None if not isinstance(result.get('b_d'), dict)
                                    else {'count': result['b_d'].get('windows'),
                                          'partial': result['b_d'].get('partial_windows'),
                                          'unresolved_mass': result['b_d'].get('unresolved_window_mass')}),
            'reason': result.get('reason')}
    if include_region_records:
        record['region_records'] = copy.deepcopy(result.get('regions') or [])
    return record


def _affine(expr):
    """Engine affine-time record as canonical string pairs."""
    if expr is None:
        return None
    if not isinstance(expr, dict):
        raise EntryError('engine affine time is malformed')
    return {str(key): str(value) for key, value in sorted(expr.items())}


def _timed_tree(result, canon):
    """Raw timed tree of one continuous run, for the risk certificate.

    This is not a test scaffold: it is the engine's own leaf/frontier/window
    ledger, reduced to the fields the certificate validates (mass,
    hypothesis, termination, first-fault/first-completion, B_c status and the
    post-completion window clock events).  ``risk_certificate`` recomputes the
    mass ledger, class masses and window conservation from it and binds its
    digest into the certificate.
    """
    leaves = []
    for index, leaf in enumerate(result.get('leaves') or []):
        leaves.append({
            'index': index,
            'history': [str(item) for item in (leaf.get('history') or [])],
            'mass': str(leaf.get('mass')),
            'hypothesis': 1 if leaf.get('fault_before_completion') else 0,
            'termination': leaf.get('termination'),
            'completed': bool(leaf.get('completed')),
            'fault_before_completion': bool(leaf.get('fault_before_completion')),
            'first_fault_time': _affine(leaf.get('first_fault_time')),
            'completion_time': _affine(leaf.get('time_affine')),
            'b_c_status': leaf.get('b_c_status'),
            'b_c_delay': (None if leaf.get('b_c_delay') is None
                          else [str(item) for item in leaf['b_c_delay']]),
            'h1_window': leaf.get('h1_window'),
        })
    frontier = []
    for index, node in enumerate(result.get('frontier') or []):
        possible = ([1] if node.get('fault_before_completion')
                    else [0, 1])
        frontier.append({
            'index': index,
            'history': [str(item) for item in (node.get('history') or [])],
            'mass': str(node.get('mass')),
            'possible_hypotheses': possible,
        })
    windows = []
    for rec in result.get('observation_windows') or []:
        paths = []
        for path in rec.get('paths') or []:
            events = [{'transition': event.get('transition'),
                       'label': event.get('label'),
                       'time_affine': _affine(event.get('time_affine'))}
                      for event in (path.get('window_events') or [])]
            paths.append({'history': [str(item) for item in
                                      (path.get('history') or [])],
                          'mass': str(path.get('mass')),
                          'word': path.get('word') or '',
                          'close_reason': path.get('close_reason') or '',
                          'events': events})
        windows.append({'leaf': rec.get('leaf'),
                        'completion_history': [str(item) for item in
                                               (rec.get('completion_history') or [])],
                        'window': rec.get('window'),
                        'status': rec.get('status'),
                        'paths': paths,
                        'unresolved_mass': str(rec.get('unresolved_mass', '0'))})
    q = result.get('q')
    if not isinstance(q, dict) or 'H0' not in q or 'H1' not in q:
        raise EntryError('engine did not report the hypothesis-mass record')
    return {
        'schema': 'E4_TIMED_TREE_V1',
        'wire': 'e4-continuous/v2',
        'B_d': str(canon['domain']['B_d']),
        'horizon': str(canon['domain']['horizon']),
        'leaves': leaves,
        'frontier': frontier,
        'windows': windows,
        'mass': {'leaf': str(result.get('leaf_mass', '0')),
                 'frontier': str(result.get('frontier_mass', '0'))},
        'q': copy.deepcopy(q),
        'a_P': result.get('a_P'),
        'v_c': result.get('v_c'),
    }


def _attach_decision(evidence, decision, tree):
    """Copy the risk decision and its certificate into the evidence block."""
    evidence['risk'] = {'status': decision.get('status'),
                        'valid': decision.get('valid'),
                        'branch': decision.get('branch'),
                        'a_P': decision.get('a_P'),
                        'v_c': decision.get('v_c'),
                        'v_P': decision.get('v_P'),
                        'q': copy.deepcopy(decision.get('q')),
                        'pi': copy.deepcopy(decision.get('pi')),
                        'evidence': copy.deepcopy(decision.get('evidence')),
                        'certificate_digest': (None if not isinstance(
                            decision.get('certificate'), dict)
                            else decision['certificate'].get('certificate_digest')),
                        'reason': decision.get('reason')}
    if isinstance(decision.get('certificate'), dict):
        evidence['certificate'] = decision['certificate']
    evidence['timed_tree'] = copy.deepcopy(decision.get('timed_tree'))
    # The exact ledger the certificate consumed, kept for audit/replay;
    # ``timed_tree`` above is the compact digest report.
    evidence['timed_tree_raw'] = copy.deepcopy(tree)


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------

def _marked_bin_arithmetic(result, kind, horizon, pi, delta):
    """Integrate exact window-word regions by (bin, word), without certifying v_P."""
    delta = F(delta)
    joint = result['joint_window']
    if joint.get('status') != 'EXACT' or joint.get('unresolved_mass') != {'H0':'0','H1':'0'}:
        raise ObservationError('joint window is not exact')
    q = {h: tuple(map(F, result['q'][h])) for h in ('H0','H1')}
    if any(lo <= 0 or lo != hi for lo,hi in q.values()):
        raise ObservationError('joint window requires exact positive hypothesis masses')
    word_mass = joint.get('word_mass') or {}
    regions = result.get('regions') or []
    groups = {}
    for reg in regions:
        if reg.get('kind') == 'atom' or 'at' in reg:
            raise ObservationError('joint atomic window bins are not supported')
        groups.setdefault(reg.get('word',''),[]).append(reg)
    if not groups or set(groups) != set(word_mass):
        raise ObservationError('joint region words differ from exact window mass ledger')
    pe = gamma = total = F(0)
    cells = []
    for word,group in sorted(groups.items()):
        obs = observe_regions(group,kind,str(horizon))
        if obs['status']!='EXACT' or obs['atoms'] or obs['coverage'].get('gaps'):
            raise ObservationError('incomplete joint bin ledger')
        for h,prior in zip(('H0','H1'),map(F,pi)):
            lo,hi = map(F,word_mass[word][h])
            measured = sum(F(b['class_mass'][h]) for b in obs['bins'])
            if not 0 <= lo == hi or measured != prior*lo/q[h][0]:
                raise ObservationError('joint word mass does not reconcile')
        for bin_record in obs['bins']:
            u0,u1 = (F(bin_record['class_mass'][h]) for h in ('H0','H1'))
            if min(u0,u1) < 0:
                raise ObservationError('joint bin has negative class mass')
            mixture = u0+u1
            if not mixture:
                continue
            error = min(u0,u1)
            pe += error
            total += mixture
            if error <= delta*mixture:
                gamma += mixture
            cells.append({'word':word,'bin':bin_record['label'],'interval':bin_record['interval'],
                          'class_mass':{'H0':str(u0),'H1':str(u1)}})
    if total != 1:
        raise ObservationError('joint bins do not conserve unit mass')
    return {'schema':'E4_MARKED_BIN_ARITHMETIC_V1','cells':cells,'pe':_interval_out(
        {'lower':pe,'upper':pe,'exact':pe}),'gamma':_interval_out({'lower':gamma,'upper':gamma,'exact':gamma})}


def solve_subject(request, observation_kind='Q1', b_d='0', q_contract=None, include_region_records=False):
    """One request + one observation map -> ``{verdict, pe, gamma, a_p, evidence}``.

    ``q_contract`` is the explicit Q input contract: ``{'q': {...}}`` supplies
    the two hypothesis-mass intervals, ``{'boxes': {label: {...}}}`` supplies
    per-observation-box joint-mass intervals, and both may be combined.  Values
    are rational scalars, ``[lower, upper]`` pairs or ``{lower, upper}`` dicts.
    Supplied intervals are intersected with the subject's own bounds.  An
    inverted interval (``Q^- > Q^+``) or an empty per-box/multi-box
    intersection returns ``status='Q_INFEASIBLE'`` with no verdict and no
    Pe/Gamma number.
    """
    try:
        if type(include_region_records) is not bool or (include_region_records and observation_kind != 'Q1'):
            raise EntryError('region records require an explicit boolean Q1 request')
        if observation_kind not in KINDS:
            raise EntryError('observation_kind must be one of %s' % (', '.join(KINDS),))
        try:
            b_d_value = _rat(b_d, 'b_d')
        except EntryError as exc:
            return _bottom(str(exc), observation_kind, str(b_d))
        if b_d_value < 0:
            return _bottom('b_d must be nonnegative', observation_kind, str(b_d))
        try:
            supplied_q, supplied_boxes = _parse_contract(q_contract, observation_kind)
        except QInfeasible as exc:
            return _q_refusal(exc, observation_kind, str(b_d))
        except QContractError as exc:
            return _bottom(str(exc), observation_kind, str(b_d))
        try:
            canon, horizon = _normalise_request(request, b_d_value)
        except EntryError as exc:
            return _bottom(str(exc), observation_kind, str(b_d_value))
    except EntryError as exc:  # defensive: nothing above should escape
        return _bottom(str(exc), observation_kind, str(b_d))

    task = canon.get('task') or {}
    word_separation = isinstance(task, dict) and task.get('observation') == {'kind': WORD_TIME_KIND}
    engine_request = canon
    if word_separation:
        if observation_kind != 'Q1' or b_d_value != 0 or q_contract is not None:
            return _bottom('external word/time requires Q1, Bd=0 and no external Q contract',
                           observation_kind, str(b_d_value))
        engine_request = copy.deepcopy(canon)
        engine_request['task']['observation'] = {'kind': 'completion_time_continuous'}
    try:
        result = solve_continuous(engine_request)
    except (InputError, InvalidInput, Unsupported, ValueError, AssertionError) as exc:
        return _bottom('continuous engine rejected the request: %s' % exc,
                       observation_kind, str(b_d_value))

    evidence = {'schema': SCHEMA,
                'observation_kind': observation_kind,
                'b_d': str(b_d_value),
                'horizon': str(horizon),
                'engine': _engine_record(result, include_region_records)}
    if result.get('input_status') in ('INVALID_INPUT', 'INVALID_MODEL', 'UNSUPPORTED',
                                      'INVALID_OR_UNSUPPORTED'):
        return _bottom('continuous engine rejected the request: %s'
                       % (result.get('reason') or result.get('input_status')),
                       observation_kind, str(b_d_value), evidence)
    spec = canon['spec']
    pi = [str(_rat(spec['pi0'], 'spec.pi0')), str(_rat(spec['pi1'], 'spec.pi1'))]
    epsilon = str(_rat(spec['epsilon'], 'spec.epsilon'))
    delta = str(_rat(spec['delta'], 'spec.delta'))
    gamma_target = str(_rat(spec['gamma'], 'spec.gamma'))
    evidence['frozen'] = _frozen_record(result)
    try:
        tree = _timed_tree(result, canon)
    except EntryError as exc:
        return _bottom('timed tree evidence is malformed: %s' % exc,
                       observation_kind, str(b_d_value), evidence)

    if word_separation:
        observation = {'schema': WORD_SEPARATION_SCHEMA, 'request': canon}
        try:
            if result.get('model_validity') != 'VALID' or result.get('execution_status') != 'EXHAUSTED':
                raise EvidenceError('native model validity or exhaustion is unresolved')
            proof_inputs = {'q': result['q'], 'pi': pi, 'a_P': 1, 'v_c': 1,
                            'pe': ['0', '0'], 'gamma': ['1', '1'], 'epsilon': epsilon,
                            'delta': delta, 'gamma_target': gamma_target,
                            'observation': observation, 'timed_tree': tree}
            decision = certify(proof_inputs)
        except (EvidenceError, ValueError, KeyError, TypeError) as exc:
            return _bottom('external word/time separation unresolved: %s' % exc,
                           observation_kind, str(b_d_value), evidence)
        _attach_decision(evidence, decision, tree)
        if decision['status'] != 'CERTIFIED':
            return _bottom('external word/time separation unresolved: %s' % decision['reason'],
                           observation_kind, str(b_d_value), evidence)
        evidence['observation'] = decision['word_separation_proof']
        evidence['word_separation_certificate_inputs'] = proof_inputs
        verdict = decision.get('v_P')
        return {'verdict': verdict if decision['status'] == 'CERTIFIED' and verdict in (0, 1) else BOTTOM,
                'a_p': 1, 'status': decision['status'], 'reason': decision['reason'],
                'pe': {'exact': '0', **decision['pe']},
                'gamma': {'exact': '1', **decision['gamma']},
                'evidence': evidence}

    if result.get('a_P') != 1:
        # No applicability means no *property* verdict.  The subject still asks
        # the frozen priority for a certificate: the engine's Pe/Gamma block is
        # a validated enclosure when one exists, and when the engine reports no
        # Pe/Gamma at all (a_P=0) the certificate falls back to the frozen
        # trivial interval [0, min(pi)] x [0, 1].  Every band remains bound to
        # the same timed tree; nothing is fabricated as a verdict.
        fallback_request = {'q': result.get('q'), 'pi': pi,
                            'a_P': result.get('a_P'), 'v_c': result.get('v_c'),
                            'epsilon': epsilon, 'gamma_target': gamma_target,
                            'timed_tree': tree}
        pe_block = _interval_out(result.get('Pe'))
        gamma_block = _interval_out(result.get('Gamma'))
        if pe_block is not None:
            fallback_request['pe'] = [pe_block['lower'], pe_block['upper']]
        if gamma_block is not None:
            fallback_request['gamma'] = [gamma_block['lower'],
                                         gamma_block['upper']]
        try:
            decision = certify(fallback_request)
        except (EvidenceError, ObservationError) as exc:
            return _bottom('risk certificate failed: %s' % exc,
                           observation_kind, str(b_d_value), evidence)
        _attach_decision(evidence, decision, tree)
        if decision.get('status') not in ('CERTIFIED',
                                          'PARTIAL_ARITHMETIC_ONLY'):
            return {'verdict': BOTTOM, 'pe': None, 'gamma': None,
                    'a_p': result.get('a_P'), 'evidence': evidence,
                    'reason': 'risk layer refused: %s'
                              % (decision.get('reason') or decision.get('status'))}
        pe_block = _interval_out(decision.get('pe'))
        gamma_block = _interval_out(decision.get('gamma'))
        return {'verdict': BOTTOM, 'pe': pe_block, 'gamma': gamma_block,
                'a_p': decision.get('a_P', result.get('a_P')),
                'evidence': evidence,
                'reason': ('no applicability (a_P=%r, input_status=%r); the frozen '
                           'priority issues no property verdict, but the valid '
                           'fallback interval is bound to the timed tree'
                           % (result.get('a_P'), result.get('input_status')))}

    joint = result.get('joint_window')
    empty_word_exact = (
        isinstance(joint, dict) and joint.get('status') == 'EXACT'
        and joint.get('unresolved_mass') == {'H0': '0', 'H1': '0'}
        and set(joint.get('word_mass') or {}) == {''}
        and bool(joint.get('leaves'))
        and all(leaf.get('status') == 'EXACT' and leaf.get('unresolved_mass') == '0'
                and {w['word'] for w in leaf.get('words', [])} == {''}
                for leaf in joint['leaves'])
    )
    if (observation_kind != 'Q1' and isinstance(joint, dict)
            and joint.get('status') in ('EXACT', 'OUTER_ENCLOSURE')
            and not empty_word_exact):
        if q_contract is not None:
            return _bottom('N04 joint_window external Q contracts are not verified',
                           observation_kind,str(b_d_value),evidence)
        try:
            marked = _marked_bin_arithmetic(result,observation_kind,horizon,pi,delta)
        except (ObservationError,ValueError,KeyError,TypeError) as exc:
            return _bottom('N04 joint_window projection unresolved: %s' % exc,
                           observation_kind,str(b_d_value),evidence)
        marked.update(schema='E4_MARKED_BIN_CERT_V1',kind=observation_kind,
                      window_leaves=copy.deepcopy(joint['leaves']))
        evidence['observation'] = marked
        certification_inputs = {'q':result['q'],'pi':pi,'a_P':result['a_P'],'v_c':result['v_c'],
                                'pe':[marked['pe']['exact']]*2,'gamma':[marked['gamma']['exact']]*2,
                                'epsilon':epsilon,'delta':delta,'gamma_target':gamma_target,
                                'observation':marked,'timed_tree':tree}
        decision = certify(certification_inputs)
        _attach_decision(evidence,decision,tree)
        evidence['marked_certificate_inputs'] = certification_inputs
        verdict = decision.get('v_P')
        return {'verdict':verdict if decision['status']=='CERTIFIED' and verdict in (0,1) else BOTTOM,
                'pe':marked['pe'],'gamma':marked['gamma'],'a_p':result.get('a_P'),
                'evidence':evidence,'status':decision['status'],'reason':decision['reason']}
    observation_evidence = None
    derived_boxes = None
    if observation_kind == 'Q1':
        pe_block = _interval_out(result.get('Pe'))
        gamma_block = _interval_out(result.get('Gamma'))
        if pe_block is None or gamma_block is None:
            return _bottom('engine did not report the Q1 continuous Pe/Gamma',
                           observation_kind, str(b_d_value), evidence)
        certify_request = {'q': result.get('q'), 'pi': pi, 'a_P': result.get('a_P'),
                           'v_c': result.get('v_c'),
                           'pe': [pe_block['lower'], pe_block['upper']],
                           'gamma': [gamma_block['lower'], gamma_block['upper']],
                           'epsilon': epsilon, 'gamma_target': gamma_target,
                           'timed_tree': tree}
    else:
        try:
            bins = observe_regions(result.get('regions') or [], observation_kind,
                                   str(horizon))
        except ObservationError as exc:
            return _bottom('quantized pushforward failed: %s' % exc,
                           observation_kind, str(b_d_value), evidence)
        atoms = bins.get('atoms') or {}
        unresolved = bins.get('unresolved') or []
        ledger = bins.get('mass_ledger') or {}
        coverage = bins.get('coverage') or {}
        evidence['observation'] = {
            'schema': bins.get('schema'),
            'map': copy.deepcopy(bins.get('map')),
            'bins': len(bins.get('bins') or []),
            'mass_by_bin': copy.deepcopy(bins.get('mass_by_bin')),
            'atoms': copy.deepcopy(atoms),
            'unresolved': copy.deepcopy(unresolved),
            'coverage': copy.deepcopy(coverage),
            'mass_ledger': copy.deepcopy(ledger),
            'total_joint_mass': bins.get('total_joint_mass'),
        }
        if empty_word_exact:
            evidence['observation']['window_projection'] = 'EXACT_CONSTANT_EMPTY_WORD'
        if atoms:
            return _bottom('Q%s observation is atom-only or partly atomic (%d atom '
                           'classes); observe_regions keeps atoms outside the bin '
                           'ledger, so no bin Pe/Gamma is claimed'
                           % (observation_kind[-1], len(atoms)),
                           observation_kind, str(b_d_value), evidence)
        if unresolved:
            return _bottom('Q%s pushforward left %d region(s) outside the bins'
                           % (observation_kind[-1], len(unresolved)),
                           observation_kind, str(b_d_value), evidence)
        if coverage.get('gaps'):
            return _bottom('Q%s bins do not cover the observation domain: %r'
                           % (observation_kind[-1], coverage.get('gaps')),
                           observation_kind, str(b_d_value), evidence)
        if str(ledger.get('error')) not in ('0', None):
            return _bottom('Q%s mass ledger is not conserved (error=%s)'
                           % (observation_kind[-1], ledger.get('error')),
                           observation_kind, str(b_d_value), evidence)
        if _rat(bins.get('total_joint_mass', '0'), 'total_joint_mass') != F(1):
            return _bottom('Q%s bins carry joint mass %s, not 1'
                           % (observation_kind[-1], bins.get('total_joint_mass')),
                           observation_kind, str(b_d_value), evidence)
        try:
            diag = diagnose_bins(bins, delta)
        except (EvidenceError, ObservationError) as exc:
            return _bottom('Q%s bin diagnosis failed: %s' % (observation_kind[-1], exc),
                           observation_kind, str(b_d_value), evidence)
        evidence['observation']['diagnosis'] = copy.deepcopy(diag)
        if diag.get('status') != 'EXACT':
            return _bottom('Q%s bin diagnosis is %s: %s'
                           % (observation_kind[-1], diag.get('status'), diag.get('reason')),
                           observation_kind, str(b_d_value), evidence)
        pe_block = {'exact': diag['pe']['exact'],
                    'lower': diag['pe']['lower'], 'upper': diag['pe']['upper']}
        gamma_block = {'exact': diag['gamma']['exact'],
                       'lower': diag['gamma']['lower'], 'upper': diag['gamma']['upper']}
        observation_evidence = bins
        derived_boxes = _derived_boxes(bins)
        certify_request = {'q': result.get('q'), 'pi': pi, 'a_P': result.get('a_P'),
                           'v_c': result.get('v_c'),
                           'pe': [pe_block['lower'], pe_block['upper']],
                           'gamma': [gamma_block['lower'], gamma_block['upper']],
                           'epsilon': epsilon, 'gamma_target': gamma_target,
                           'observation': observation_evidence,
                           'timed_tree': tree}

    if supplied_q is not None or supplied_boxes is not None:
        try:
            tightened, _tight_boxes, q_report = tighten_q(
                _engine_q(result), derived_boxes, supplied_q, supplied_boxes,
                boxes_complete=True)
        except QInfeasible as exc:
            return _q_refusal(exc, observation_kind, str(b_d_value), evidence)
        except QContractError as exc:
            return _bottom('Q contract is malformed: %s' % exc,
                           observation_kind, str(b_d_value), evidence)
        evidence['q_contract'] = q_report
        certify_request['q'] = _q_dict(tightened)

    try:
        decision = certify(certify_request)
    except (EvidenceError, ObservationError) as exc:
        return _bottom('risk certificate failed: %s' % exc,
                       observation_kind, str(b_d_value), evidence)

    _attach_decision(evidence, decision, tree)

    if decision.get('status') not in ('CERTIFIED', 'PARTIAL_ARITHMETIC_ONLY'):
        return {'verdict': BOTTOM, 'pe': pe_block, 'gamma': gamma_block,
                'a_p': decision.get('a_P', result.get('a_P')),
                'evidence': evidence,
                'reason': 'risk layer refused: %s' % (decision.get('reason')
                                                      or decision.get('status'))}
    if decision.get('status') == 'PARTIAL_ARITHMETIC_ONLY':
        return {'verdict': BOTTOM, 'pe': pe_block, 'gamma': gamma_block,
                'a_p': decision.get('a_P', result.get('a_P')),
                'evidence': evidence,
                'reason': 'arithmetic-only decision (summary-only evidence): %s'
                          % decision.get('reason')}

    v_p = decision.get('v_P')
    if v_p not in (0, 1):
        return {'verdict': BOTTOM, 'pe': pe_block, 'gamma': gamma_block,
                'a_p': decision.get('a_P', result.get('a_P')),
                'evidence': evidence,
                'reason': 'frozen priority leaves the verdict unresolved (%s)'
                          % decision.get('branch')}
    return {'verdict': int(v_p), 'pe': pe_block, 'gamma': gamma_block,
            'a_p': decision.get('a_P', result.get('a_P')),
            'evidence': evidence,
            'reason': 'certified by frozen Algorithm 4.1 (%s)' % decision.get('branch')}


__all__ = ['solve_subject', 'EntryError', 'KINDS', 'SCHEMA', 'BOTTOM']
