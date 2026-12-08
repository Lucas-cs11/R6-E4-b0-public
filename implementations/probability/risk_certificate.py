"""Applicability/risk certificate for the frozen Algorithm 4.1 priority.

Inputs are the verified hypothesis masses ``q``, decision priors ``pi``, the
record-level completion-support candidate ``v_c``, certified Pe/Gamma
intervals and the diagnostic thresholds ``epsilon``/``gamma``.  The output is
the frozen priority of ``eq:probability-verdict-priority`` (TeX lines
1975--2067) together with a replayable certificate:

* ``a_P != 1``                       -> ``v_P = None`` (no property verdict),
* ``v_c = 0`` or ``Pe^- > epsilon`` or ``Gamma^+ < gamma`` -> ``v_P = 0``,
* ``v_c = 1`` and ``Pe^+ <= epsilon`` and ``Gamma^- >= gamma`` -> ``v_P = 1``,
* otherwise                          -> ``v_P = bottom``.

The negative evidence gates are fail-closed: an inverted Pe interval, a
coverage value above one, contradictory hypothesis-mass intervals, or an
observation partition that does not cover the domain return
``INVALID_EVIDENCE`` and *no* verdict.  A certificate is self-digested and can
be replayed against its inputs; a tampered certificate is rejected.

This module deliberately reimplements the decision and imports no
continuous-engine verdict helper.
"""
from fractions import Fraction as F
import hashlib
import json

from .quantized_observation import ObservationError, coverage_of_bins, observe_regions

SCHEMA = 'E4_RISK_CERTIFICATE_V1'
PRIORITY_LAW = 'eq:probability-verdict-priority'
STATUS_CERTIFIED = 'CERTIFIED'
STATUS_PARTIAL = 'PARTIAL_ARITHMETIC_ONLY'
STATUS_REFUSED = 'REFUSED_APPLICABILITY'
DECISION_TABLE = 'tab:three-way-decision'


class EvidenceError(ValueError):
    """Malformed, contradictory or uncovered certificate evidence."""


# --------------------------------------------------------------------------
# rational / interval helpers
# --------------------------------------------------------------------------

def _rat(value, where):
    if isinstance(value, bool) or not isinstance(value, (str, int, F)):
        raise EvidenceError('%s must be a rational string or integer' % where)
    try:
        return F(value)
    except (ValueError, ZeroDivisionError):
        raise EvidenceError('%s is not a rational' % where)


def _interval(value, where):
    if value is None:
        return None
    if isinstance(value, dict):
        if 'lower' in value and 'upper' in value:
            low_raw, high_raw = value['lower'], value['upper']
        elif 'lo' in value and 'hi' in value:
            low_raw, high_raw = value['lo'], value['hi']
        else:
            raise EvidenceError('%s interval requires lower/upper' % where)
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        low_raw, high_raw = value
    elif isinstance(value, (str, int, F)) and not isinstance(value, bool):
        low_raw = high_raw = value
    else:
        raise EvidenceError('%s must be an interval' % where)
    low = _rat(low_raw, where + '.lower')
    high = _rat(high_raw, where + '.upper')
    return low, high


def _pair(value, where):
    if isinstance(value, dict):
        if 'H0' in value and 'H1' in value:
            return [value['H0'], value['H1']]
        if 'q0' in value and 'q1' in value:
            return [value['q0'], value['q1']]
        if 'pi0' in value and 'pi1' in value:
            return [value['pi0'], value['pi1']]
        if 'pi_0' in value and 'pi_1' in value:
            return [value['pi_0'], value['pi_1']]
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return [value[0], value[1]]
    raise EvidenceError('%s must provide H0/H1 (or q0/q1) values' % where)


def _hypothesis_intervals(value, where):
    pair = _pair(value, where)
    out = []
    for index, item in enumerate(pair):
        low, high = _interval(item, '%s[%d]' % (where, index))
        if low < 0 or high > 1 or low > high:
            raise EvidenceError('%s[%d] is outside a valid mass interval' % (where, index))
        out.append((low, high))
    return out


def _prior_pair(value):
    pair = _pair(value, 'pi')
    out = []
    for index, item in enumerate(pair):
        low, high = _interval(item, 'pi[%d]' % index)
        if low != high:
            raise EvidenceError('pi[%d] must be an exact decision prior' % index)
        if low < 0 or low > 1:
            raise EvidenceError('pi[%d] is outside [0, 1]' % index)
        out.append(low)
    if out[0] + out[1] != 1:
        raise EvidenceError('pi0 + pi1 must equal 1')
    return out


def _normalize_status(value, where, allow_none=True):
    if value is None and allow_none:
        return '⊥'
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, int) and value in (0, 1):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text in ('1',):
            return 1
        if text in ('0',):
            return 0
        if text in ('⊥', 'PERP', 'perp', 'BOTTOM', 'bottom', '?'):
            return '⊥'
    raise EvidenceError('%s must be 0, 1 or bottom' % where)


def _tighten(q0, q1):
    a0, b0 = q0
    a1, b1 = q1
    n0 = (max(a0, 1 - b1), min(b0, 1 - a1))
    n1 = (max(a1, 1 - b0), min(b1, 1 - a0))
    if n0[0] > n0[1] or n1[0] > n1[1]:
        raise EvidenceError('hypothesis-mass intervals are contradictory after '
                            'q0 + q1 = 1 tightening')
    return n0, n1


def _applicability(q0, q1):
    if q0[1] == 0 or q1[1] == 0:
        return 0
    if q0[0] > 0 and q1[0] > 0:
        return 1
    return '⊥'


def _s(value):
    return None if value is None else str(value)


# --------------------------------------------------------------------------
# trivial fallback intervals
# --------------------------------------------------------------------------

def fallback_intervals(pi0, pi1):
    """Always-valid fallback: Pe in [0, min(pi0, pi1)], Gamma in [0, 1]."""
    p0 = _rat(pi0, 'pi0')
    p1 = _rat(pi1, 'pi1')
    if p0 < 0 or p1 < 0 or p0 + p1 != 1:
        raise EvidenceError('fallback priors must be nonnegative and sum to 1')
    return {'pe': {'lower': '0', 'upper': _s(min(p0, p1))},
            'gamma': {'lower': '0', 'upper': '1'},
            'source': 'trivial_fallback_TeX_lines_1969_1972'}


# --------------------------------------------------------------------------
# certificate
# --------------------------------------------------------------------------

def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True)


def _digest(value):
    try:
        payload = _canonical(value)
    except (TypeError, ValueError) as exc:
        raise EvidenceError('evidence is not JSON-serializable: %s' % exc)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _raw_entries(value, where):
    """Return the raw entries of a ledger-ish value, or None for a summary."""
    if value is None:
        return None
    if isinstance(value, dict):
        entries = value.get('entries')
        if entries is None:
            return None
        if not isinstance(entries, (list, tuple)):
            raise EvidenceError('%s.entries must be a list' % where)
        return list(entries)
    if isinstance(value, (list, tuple)):
        return list(value)
    raise EvidenceError('%s must be a list or a dict with entries' % where)


def _entry_interval(entry, where):
    raw = entry.get('interval') if isinstance(entry, dict) else entry
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise EvidenceError('%s interval must be a pair' % where)
    lo = _rat(raw[0], where + '.lo')
    hi = None if raw[1] is None else _rat(raw[1], where + '.hi')
    if hi is not None and lo >= hi:
        raise EvidenceError('%s interval is empty or inverted' % where)
    return lo, hi


def _observation_domain(observation, horizon, intervals):
    raw = observation.get('domain', observation.get('horizon', horizon))
    if raw is None:
        if not intervals:
            return None
        closed = [hi for _, hi in intervals if hi is not None]
        if not closed:
            return None
        return max(closed)
    if isinstance(raw, (list, tuple)):
        if len(raw) != 2:
            raise EvidenceError('observation.domain must be a pair')
        lo = _rat(raw[0], 'domain.lo')
        hi = _rat(raw[1], 'domain.hi')
        if lo != 0 or hi <= 0:
            raise EvidenceError('observation.domain must start at 0 and be positive')
        return hi
    value = _rat(raw, 'domain')
    if value <= 0:
        raise EvidenceError('observation.domain must be positive')
    return value


def _recompute_coverage(intervals, domain, where):
    if domain is None:
        raise EvidenceError('%s coverage domain is unknown' % where)
    gaps = []
    covered = F(0)
    cursor = F(0)
    for lo, raw_hi in sorted(intervals, key=lambda item: (item[0], item[1] or 0)):
        hi = domain if raw_hi is None else raw_hi
        if lo < 0 or hi > domain:
            raise EvidenceError('%s interval [%s, %s] is outside [0, %s]'
                                % (where, _s(lo), _s(hi), _s(domain)))
        if lo >= domain:
            continue
        if lo < cursor:
            raise EvidenceError('%s intervals overlap at %s' % (where, _s(lo)))
        if lo > cursor:
            gaps.append([_s(cursor), _s(lo)])
        covered += hi - max(lo, cursor)
        cursor = max(cursor, hi)
    if cursor < domain:
        gaps.append([_s(cursor), _s(domain)])
    return {'covers': not gaps,
            'gaps': gaps,
            'domain': [_s(F(0)), _s(domain)],
            'covered': _s(covered),
            'fraction': _s(covered / domain)}


def _bins_mass(bins, where):
    sums = {'H0': F(0), 'H1': F(0), 'total': F(0)}
    class_mass = False
    mixture_mass = False
    for index, entry in enumerate(bins):
        if not isinstance(entry, dict):
            raise EvidenceError('%s[%d] must be a dict' % (where, index))
        raw_class = entry.get('class_mass')
        if isinstance(raw_class, dict) and ('H0' in raw_class or 'H1' in raw_class):
            h0 = _rat(raw_class.get('H0', '0'), '%s[%d].class_mass.H0' % (where, index))
            h1 = _rat(raw_class.get('H1', '0'), '%s[%d].class_mass.H1' % (where, index))
            if h0 < 0 or h1 < 0:
                raise EvidenceError('%s[%d] has negative class mass' % (where, index))
            if 'mass' in entry:
                declared = _rat(entry['mass'], '%s[%d].mass' % (where, index))
                if declared != h0 + h1:
                    raise EvidenceError('%s[%d] mass %s is not the class-mass sum %s'
                                        % (where, index, _s(declared), _s(h0 + h1)))
            sums['H0'] += h0
            sums['H1'] += h1
            sums['total'] += h0 + h1
            class_mass = True
        elif 'mass' in entry:
            mass = _rat(entry['mass'], '%s[%d].mass' % (where, index))
            if mass < 0:
                raise EvidenceError('%s[%d] has negative mass' % (where, index))
            sums['total'] += mass
            mixture_mass = True
    return sums, class_mass, mixture_mass


def _ledger_mass(entries, where):
    sums = {'H0': F(0), 'H1': F(0), 'total': F(0)}
    class_mass = False
    mixture_mass = False
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise EvidenceError('%s[%d] must be a dict' % (where, index))
        mass = _rat(entry.get('mass', '0'), '%s[%d].mass' % (where, index))
        if mass < 0:
            raise EvidenceError('%s[%d] has negative mass' % (where, index))
        hypothesis = entry.get('hypothesis')
        if hypothesis in ('H0', 'H1'):
            sums[hypothesis] += mass
            sums['total'] += mass
            class_mass = True
        elif hypothesis in (None, 'total', 'mixture'):
            sums['total'] += mass
            mixture_mass = True
        else:
            raise EvidenceError('%s[%d].hypothesis must be H0, H1 or total'
                                % (where, index))
    return sums, class_mass, mixture_mass


def _inspect_observation(observation, horizon, pi0, pi1):
    """Independently recompute coverage and mass conservation from raw ledgers.

    A summary such as ``coverage.covers`` or ``mass_ledger.conserved`` is never
    treated as proof on its own: raw coverage intervals and raw mass entries are
    recomputed and cross-checked against every summary the caller supplied.
    """
    info = {'present': False, 'raw_coverage': False, 'raw_mass': False,
            'raw_evidence': False, 'positive_hypothesis_mass': False,
            'coverage': None, 'digest': None, 'raw_digest': None,
            'recomputed_coverage': None, 'recomputed_mass': None,
            'inconsistent': []}
    if observation is None:
        return info
    if not isinstance(observation, dict):
        raise EvidenceError('observation evidence must be a dict')
    if not observation:
        return info
    info['present'] = True
    info['digest'] = _digest(observation)

    coverage_summary = observation.get('coverage')
    if coverage_summary is not None:
        if not isinstance(coverage_summary, dict):
            raise EvidenceError('observation.coverage must be a dict')
        if coverage_summary.get('covers') is False:
            raise EvidenceError('observation bins do not cover the domain: gaps %r'
                                % (coverage_summary.get('gaps'),))
        if coverage_summary.get('gaps'):
            raise EvidenceError('observation bins do not cover the domain: gaps %r'
                                % (coverage_summary.get('gaps'),))

    bins = observation.get('bins')
    if bins is not None and not isinstance(bins, (list, tuple)):
        raise EvidenceError('observation.bins must be a list')
    bins = list(bins or [])
    for index, entry in enumerate(bins):
        if not isinstance(entry, dict):
            raise EvidenceError('observation.bins[%d] must be a dict' % index)

    coverage_entries = _raw_entries(observation.get('coverage_ledger'),
                                  'coverage_ledger')
    coverage_intervals = None
    if coverage_entries is not None:
        coverage_intervals = [
            _entry_interval(entry, 'coverage_ledger[%d]' % index)
            for index, entry in enumerate(coverage_entries)]
    bin_intervals = None
    if bins and all(isinstance(entry, dict) and 'interval' in entry for entry in bins):
        bin_intervals = [_entry_interval(entry, 'bins[%d]' % index)
                         for index, entry in enumerate(bins)]
    intervals = coverage_intervals if coverage_intervals is not None else bin_intervals
    domain = _observation_domain(observation, horizon, intervals or [])
    if intervals is not None:
        info['raw_coverage'] = True
        recomputed_coverage = _recompute_coverage(intervals, domain, 'coverage')
        info['recomputed_coverage'] = recomputed_coverage
        info['coverage'] = recomputed_coverage
        if (coverage_summary is not None
                and coverage_summary.get('covers') is True
                and recomputed_coverage['gaps']):
            info['inconsistent'].append(
                'summary claims coverage but raw intervals leave gaps %r'
                % (recomputed_coverage['gaps'],))
        summary_fraction = None
        if coverage_summary is not None:
            for key in ('fraction', 'covered_fraction'):
                if key in coverage_summary:
                    summary_fraction = _rat(coverage_summary[key],
                                            'coverage.%s' % key)
        if (summary_fraction is not None
                and summary_fraction != _rat(recomputed_coverage['fraction'],
                                             'coverage.fraction')):
            info['inconsistent'].append(
                'summary coverage fraction %s != recomputed %s'
                % (_s(summary_fraction), _s(recomputed_coverage['fraction'])))
    else:
        info['coverage'] = coverage_summary

    if coverage_entries is not None and bin_intervals is not None:
        resolved_domain = domain if domain is not None else F(0)
        def _resolved(pair):
            lo, hi = pair
            return (lo, resolved_domain if hi is None else hi)
        if sorted(_resolved(pair) for pair in coverage_intervals) != sorted(
                _resolved(pair) for pair in bin_intervals):
            info['inconsistent'].append(
                'coverage ledger intervals disagree with bin intervals')

    ledger_value = observation.get('mass_ledger')
    ledger_entries = _raw_entries(ledger_value, 'mass_ledger')
    bins_sums = None
    if bins:
        bins_sums = _bins_mass(bins, 'bins')
        if bins_sums[1] or bins_sums[2]:
            info['raw_mass'] = True
    ledger_sums = None
    if ledger_entries is not None:
        ledger_sums = _ledger_mass(ledger_entries, 'mass_ledger')
        info['raw_mass'] = True

    basis = observation.get('mass_basis', 'joint_mass')
    for entry in bins:
        basis = entry.get('mass_basis', basis) if isinstance(entry, dict) else basis
    if basis not in ('joint_mass', 'model_mass'):
        raise EvidenceError('unknown observation mass basis %r' % (basis,))
    expected_H0 = pi0 if basis == 'joint_mass' else F(1)
    expected_H1 = pi1 if basis == 'joint_mass' else F(1)
    expected_total = F(1) if basis == 'joint_mass' else F(2)

    for label, sums in (('bins', bins_sums), ('mass_ledger', ledger_sums)):
        if sums is None:
            continue
        class_mass = sums[1]
        mixture_mass = sums[2]
        if class_mass:
            if sums[0]['H0'] != expected_H0:
                info['inconsistent'].append(
                    '%s H0 mass %s != expected %s'
                    % (label, _s(sums[0]['H0']), _s(expected_H0)))
            if sums[0]['H1'] != expected_H1:
                info['inconsistent'].append(
                    '%s H1 mass %s != expected %s'
                    % (label, _s(sums[0]['H1']), _s(expected_H1)))
            if sums[0]['total'] != expected_total:
                info['inconsistent'].append(
                    '%s total mass %s != expected %s'
                    % (label, _s(sums[0]['total']), _s(expected_total)))
        elif mixture_mass:
            if sums[0]['total'] != expected_total:
                info['inconsistent'].append(
                    '%s total mass %s != expected %s'
                    % (label, _s(sums[0]['total']), _s(expected_total)))
    if bins_sums is not None and ledger_sums is not None:
        if bins_sums[0] != ledger_sums[0]:
            info['inconsistent'].append(
                'mass ledger totals disagree with bin masses')

    chosen = bins_sums if bins_sums is not None else ledger_sums
    if chosen is not None:
        info['recomputed_mass'] = {
            'H0': _s(chosen[0]['H0']),
            'H1': _s(chosen[0]['H1']),
            'total': _s(chosen[0]['total']),
            'basis': basis,
        }
        if chosen[1]:
            info['positive_hypothesis_mass'] = (chosen[0]['H0'] > 0
                                                and chosen[0]['H1'] > 0)
    if (info['raw_coverage'] and info['raw_mass']
            and not info['inconsistent']):
        info['raw_evidence'] = True

    if isinstance(ledger_value, dict):
        if ledger_value.get('conserved') is False:
            info['inconsistent'].append('mass ledger summary says not conserved')
        error = ledger_value.get('error', '0')
        if error is not None and _rat(error, 'mass_ledger.error') != 0:
            info['inconsistent'].append('mass ledger summary has nonzero error')
        if 'total' in ledger_value and info['recomputed_mass'] is not None:
            declared_total = _rat(ledger_value['total'], 'mass_ledger.total')
            if declared_total != _rat(info['recomputed_mass']['total'],
                                      'recomputed.total'):
                info['inconsistent'].append(
                    'mass ledger summary total %s != recomputed %s'
                    % (_s(declared_total), info['recomputed_mass']['total']))

    unresolved = observation.get('unresolved') or []
    unresolved_mass = F(0)
    for index, entry in enumerate(unresolved):
        unresolved_mass += _rat(entry.get('mass', '0') if isinstance(entry, dict)
                                else entry, 'unresolved[%d]' % index)
    if 'unresolved_mass' in observation:
        unresolved_mass += _rat(observation['unresolved_mass'], 'unresolved_mass')
    if unresolved_mass > 0:
        info['inconsistent'].append(
            'unresolved mass %s is mixed into the observation' % _s(unresolved_mass))

    raw_payload = {'coverage_ledger': coverage_entries, 'bins': bins,
                   'mass_ledger': ledger_entries}
    if info['raw_coverage'] or info['raw_mass']:
        info['raw_digest'] = _digest(raw_payload)
    summary = observation.get('summary')
    if isinstance(summary, dict):
        summary_digest = None
        for key in ('digest', 'sha256', 'hash'):
            if key in summary:
                summary_digest = summary[key]
        if summary_digest is not None and info['raw_digest'] is not None:
            if summary_digest != info['raw_digest']:
                info['inconsistent'].append(
                    'summary digest %s != raw evidence digest %s'
                    % (summary_digest, info['raw_digest']))
    return info


WORD_TIME_KIND = 'external_word_first_completion_time'
WORD_SEPARATION_SCHEMA = 'E4_EXTERNAL_WORD_SEPARATION_V1'


def _word_path_place(marking):
    if (not isinstance(marking, dict) or len(marking) != 1
            or any(not isinstance(place, str) or not place or type(tokens) is not int or tokens != 1
                   for place, tokens in marking.items())):
        raise ValueError('requires singleton one-token markings')
    return next(iter(marking))


def _word_path_support(t):
    if t['kind'] == 'immediate' and t['delay'] is None and F(t['weight']) > 0:
        return F(0), F(0)
    if t['kind'] == 'uniform' and 'density' not in t and t['weight'] is None:
        lo, hi = map(F, t['delay'])
        if 0 <= lo < hi:
            return lo, hi
    raise ValueError('requires uniform clocks or positive immediate weights')


def prove_word_separation(observation, tree):
    """Check all possible histories, including either outcome of the root tie."""
    request = observation['request']
    task, domain = request['task'], request['domain']
    if (task['observation'] != {'kind': WORD_TIME_KIND} or F(domain['B_d']) != 0
            or task.get('normal_termination_markings')
            or task.get('external_termination')):
        raise ValueError('requires public word/time at completion and no other stop or suffix')
    h_psi, b_c, horizon = (F(domain[k]) for k in ('H_psi', 'B_c', 'horizon'))
    if h_psi < 0 or b_c <= 0 or horizon != h_psi + b_c:
        raise ValueError('requires the frozen analysis horizon formula')
    model = request['model']
    root = _word_path_place(model['initial'])
    completions = set(task['completion_transitions'])
    completion_places = {_word_path_place(marking) for marking in task['completion_markings']}
    faults = set(task['fault_transitions'])
    outgoing = {}
    by_id = {}
    for t in model['transitions']:
        source, target = _word_path_place(t['pre']), _word_path_place(t['post'])
        if t['label'] is not None and (not isinstance(t['label'], str) or not t['label']):
            raise ValueError('external labels must be nonempty strings')
        if t['id'] in by_id or (t['id'] in faults and t['label'] is not None):
            raise ValueError('duplicate transition or externally labelled fault')
        by_id[t['id']] = (t, target, _word_path_support(t))
        outgoing.setdefault(source, []).append(t['id'])
    choices = outgoing.get(root, [])
    if (root in completion_places or len(choices) != 2
            or not faults <= by_id.keys() or not completions <= by_id.keys()):
        raise ValueError('requires exactly two supported root choices and declared events')
    choices = sorted(choices, key=lambda ident: ident in faults)
    normal, fault = choices
    if (normal in faults or fault not in faults
            or any(by_id[ident][0]['kind'] != 'uniform' for ident in choices)
            or by_id[normal][2] != by_id[fault][2]
            or by_id[fault][2][1] > h_psi):
        raise ValueError('requires a symmetric uniform root race with one timely fault')
    visited_places, visited_transitions = {root}, set()
    observed = []
    for h, first in enumerate(choices):
        path, word, lower, upper = [], [], F(0), F(0)
        ident = first
        while True:
            transition, target, (lo, hi) = by_id[ident]
            if target in visited_places or (h == 0 and ident in faults):
                raise ValueError('requires disjoint acyclic branches and a fault-free normal path')
            visited_places.add(target)
            visited_transitions.add(ident)
            path.append(ident)
            lower, upper = lower + lo, upper + hi
            if transition['label'] is not None:
                word.append(transition['label'])
            if ident in completions:
                if target not in completion_places or target in outgoing:
                    raise ValueError('completion must reach a declared terminal marking')
                break
            successors = outgoing.get(target, [])
            if target in completion_places or len(successors) != 1:
                raise ValueError('each branch must have a unique complete suffix')
            ident = successors[0]
        root_lo, root_hi = by_id[first][2]
        delay_bounds = (lower - root_lo, upper - root_hi) if h == 1 else None
        if upper > horizon or (delay_bounds is not None and delay_bounds[1] > b_c):
            raise ValueError('completion support exceeds the closed time bound')
        observed.append({'hypothesis': h, 'history': path, 'external_word': word,
                         'closed_completion_support': [str(lower), str(upper)],
                         'first_fault_support': [str(x) for x in by_id[first][2]] if h else None,
                         'fault_to_completion_support': list(map(str, delay_bounds)) if h else None,
                         'Q_word': '1/2', 'P_word': '1'})
    if (visited_transitions != by_id.keys() or len(completions) != 2
            or len(completion_places) != 2 or observed[0]['external_word'] == observed[1]['external_word']):
        raise ValueError('requires complete reachability and two different public words')
    if (tree['frontier'] or tree['windows'] or F(tree['horizon']) != horizon or F(tree['B_d']) != 0
            or tree['v_c'] != 1 or tree['a_P'] != 1):
        raise ValueError('subject tree is not exhausted and bounded at first completion')
    leaves = tree['leaves']
    if len(leaves) != 2:
        raise ValueError('requires two complete native leaves')
    for record in observed:
        h = record['hypothesis']
        leaf, = (leaf for leaf in leaves if leaf['hypothesis'] == h)
        if (leaf['history'] != record['history'] or leaf['termination'] != 'z_c'
                or not leaf['completed'] or F(leaf['mass']) != F(1, 2)
                or leaf['h1_window'] != ('H1' if h else 'H0_for_window')
                or (h and (leaf['b_c_status'] != 'satisfied'
                           or leaf['b_c_delay'] != record['fault_to_completion_support']))):
            raise ValueError('native timed history does not substantiate the word cell')
    return {'basis': 'symmetric independent continuous root race; two closed branch paths',
            'word_cells': observed, 'outside_cells_probability': '0',
            'joint_time_measures': 'NOT_COMPUTED', 'support_overlap': False,
            'Pe': '0', 'Gamma': '1'}


def _inspect_marked_bins(observation, tree, q0, q1, pi0, pi1, delta):
    """Replay marked bins from exact engine window densities and timed path masses."""
    if not tree or tree['frontier'] or any(r['termination'] != 'z_c' for r in tree['leaves']):
        raise EvidenceError('marked bins require a closed first-completion tree')
    if q0[0] != q0[1] or q1[0] != q1[1] or min(q0[0],q1[0])<=0:
        raise EvidenceError('marked bins require exact positive q')
    kind = observation['kind']
    if kind not in ('Q2','Q3'):
        raise EvidenceError('marked bins require Q2 or Q3')
    horizon = tree['horizon']
    records = observation['window_leaves']
    windows = {r['leaf']:r for r in tree['windows']}
    leaves = {r['index']:r for r in tree['leaves']}
    seen = set()
    grouped = {}
    for rec in records:
        index = rec['leaf']
        if index in seen or index not in windows or rec['status']!='EXACT':
            raise EvidenceError('marked window leaf not exact or duplicate')
        seen.add(index)
        leaf,window = leaves[index],windows[index]
        h = leaf['hypothesis']
        if (rec['hypothesis']!=h or rec['completion_time']!=leaf['completion_time']
                or F(rec['leaf_mass'])!=F(leaf['mass']) or F(rec['unresolved_mass'])
                or F(window['unresolved_mass'])):
            raise EvidenceError('marked window does not bind to frozen leaf')
        by_word = {}
        for path in window['paths']:
            word = path['word']
            by_word[word] = by_word.get(word,F(0)) + F(path['mass'])
        scale = (pi0/q0[0],pi1/q1[0])[h]
        marked = {}
        for word_record in rec['words']:
            word = word_record['word']
            if word in marked:
                raise EvidenceError('duplicate word on a marked leaf')
            pieces = word_record['pieces']
            mass = F(0)
            group = grouped.setdefault(word,[])
            for lo,hi,poly in pieces:
                a,b = F(lo),F(hi)
                if not 0 <= a < b <= F(horizon):
                    raise EvidenceError('marked density interval outside horizon')
                mass += sum(F(c)*(b**(i+1)-a**(i+1))/(i+1) for i,c in enumerate(poly))
                group.append({'interval':[lo,hi],'density_lambda':{
                    'H0' if h==0 else 'H1':[str(F(c)*scale) for c in poly]}})
            if mass != F(word_record['mass']):
                raise EvidenceError('marked density disagrees with its word mass')
            marked[word] = mass
        if {w:m for w,m in marked.items() if m} != {w:m for w,m in by_word.items() if m}:
            raise EvidenceError('marked density word masses disagree with timed window paths')
    if seen != set(windows) or not grouped:
        raise EvidenceError('marked window coverage incomplete')
    coverage_ledger = None
    replayed, bins = [], []
    pe = gamma = F(0)
    for word,regions in sorted(grouped.items()):
        projections = observe_regions(regions,kind,horizon)
        if projections['status']!='EXACT' or projections['coverage'].get('gaps'):
            raise EvidenceError('marked bin coverage incomplete')
        entries = projections['bins']
        coverage_ledger = [{'interval':b['interval']} for b in entries]
        for b in entries:
            masses = b['class_mass']
            u,w = F(masses['H0']),F(masses['H1'])
            if min(u,w)<0:
                raise EvidenceError('negative marked bin mass')
            if u+w:
                replayed.append({'word':word,'bin':b['label'],'interval':b['interval'],'class_mass':masses})
                bins.append({'label':json.dumps([word,b['label']]),'class_mass':masses})
                pe += min(u,w)
                if min(u,w)<=delta*(u+w):
                    gamma += u+w
    if replayed != observation['cells']:
        raise EvidenceError('marked bin ledger disagrees with replay from exact densities')
    evidence = _inspect_observation({'horizon':horizon,'coverage_ledger':coverage_ledger,'bins':bins},
                                    horizon,pi0,pi1)
    evidence['digest'] = _digest(observation)
    return evidence,pe,gamma


def _evidence_report(info):
    """Serializable view of the recomputation, without internal Fraction objects."""
    return {'present': info['present'],
            'raw_evidence': info['raw_evidence'],
            'summary_only': info['present'] and not info['raw_evidence'],
            'coverage_recomputed': info['recomputed_coverage'],
            'mass_recomputed': info['recomputed_mass'],
            'positive_hypothesis_mass': info['positive_hypothesis_mass'],
            'raw_digest': info['raw_digest'],
            'inconsistent': list(info['inconsistent'])}


TIMED_TREE_SCHEMA = 'E4_TIMED_TREE_V1'


def _tree_affine(value, where):
    """Normalise an affine time record (engine ``{coord: coefficient}``)."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise EvidenceError(where + ' must be an affine dict or null')
    out = {}
    for key, coeff in value.items():
        if not isinstance(key, str) or not key:
            raise EvidenceError(where + ' keys must be nonempty strings')
        out[key] = _s(_rat(coeff, '%s[%s]' % (where, key)))
    return dict(sorted(out.items()))


def _tree_str_list(value, where):
    if not isinstance(value, (list, tuple)) or any(
            not isinstance(item, str) or not item for item in value):
        raise EvidenceError(where + ' must be a list of nonempty strings')
    return list(value)


def _inspect_timed_tree(tree, q0, q1, a_p, v_c):
    """Consume the continuous engine's timed tree as certificate evidence.

    The tree is the raw record of one ``continuous_v2.solve`` run (leaves with
    mass/hypothesis/termination/first-fault/first-completion/B_c status, the
    frontier, the post-completion window paths with their clock events, and
    the engine's own q/a_P/v_c).  This function does not re-run the engine; it
    enforces the invariants a certificate needs before the supplied Pe/Gamma
    numbers may be bound to that tree:

    * the leaf + frontier mass ledger is exact and sums to one;
    * each leaf's class mass lies inside the supplied (possibly tightened) q;
    * the declared ``a_P``/``v_c`` equal the engine record;
    * every ``B_d > 0`` window belongs to a frozen ``z_c`` leaf, closes with
      exact mass conservation and no window exists for ``B_d == 0``;
    * the frozen hypothesis / first-completion / B_c fields are hashed
      separately, so a ``B_d`` window that moved Pe/Gamma cannot also move
      the frozen record without changing that digest.

    Returns a compact report with the tree digest and the frozen digest; those
    digests are the actual binding the certificate carries.
    """
    report = {'present': False}
    if tree is None:
        return report
    if not isinstance(tree, dict):
        raise EvidenceError('timed_tree evidence must be a dict')
    required = ('schema', 'wire', 'B_d', 'horizon', 'leaves', 'frontier',
                'windows', 'mass', 'q', 'a_P', 'v_c')
    missing = [key for key in required if key not in tree]
    if missing:
        raise EvidenceError('timed_tree is missing %r' % (missing,))
    if tree['schema'] != TIMED_TREE_SCHEMA:
        raise EvidenceError('timed_tree schema must be %r' % TIMED_TREE_SCHEMA)
    if tree['wire'] != 'e4-continuous/v2':
        raise EvidenceError('timed_tree wire must be e4-continuous/v2')
    b_d = _rat(tree['B_d'], 'timed_tree.B_d')
    if b_d < 0:
        raise EvidenceError('timed_tree.B_d must be nonnegative')
    horizon = _rat(tree['horizon'], 'timed_tree.horizon')
    if horizon <= 0:
        raise EvidenceError('timed_tree.horizon must be positive')

    raw_leaves = tree['leaves']
    raw_frontier = tree['frontier']
    if not isinstance(raw_leaves, list) or not raw_leaves:
        raise EvidenceError('timed_tree.leaves must be a nonempty list')
    if not isinstance(raw_frontier, list):
        raise EvidenceError('timed_tree.frontier must be a list')
    if not isinstance(tree['windows'], list):
        raise EvidenceError('timed_tree.windows must be a list')

    leaves = []
    leaf_mass = F(0)
    class_mass = [F(0), F(0)]
    for index, entry in enumerate(raw_leaves):
        where = 'timed_tree.leaves[%d]' % index
        if not isinstance(entry, dict):
            raise EvidenceError(where + ' must be a dict')
        for key in ('history', 'mass', 'hypothesis', 'termination', 'completed',
                    'fault_before_completion', 'first_fault_time',
                    'completion_time', 'b_c_status', 'b_c_delay', 'h1_window'):
            if key not in entry:
                raise EvidenceError(where + ' is missing %r' % key)
        history = _tree_str_list(entry['history'], where + '.history')
        mass = _rat(entry['mass'], where + '.mass')
        if mass < 0 or mass > 1:
            raise EvidenceError(where + '.mass must lie in [0,1]')
        hypothesis = entry['hypothesis']
        if type(hypothesis) is not int or hypothesis not in (0, 1):
            raise EvidenceError(where + '.hypothesis must be 0 or 1')
        faulted = entry['fault_before_completion']
        if not isinstance(faulted, bool):
            raise EvidenceError(where + '.fault_before_completion must be a bool')
        if hypothesis != int(faulted):
            raise EvidenceError(where + ' hypothesis contradicts '
                                'fault_before_completion')
        if entry['termination'] not in ('z_c', 'z_d', 'z_e', 'z_h'):
            # A zero-mass competition-boundary record is not a probabilistic
            # leaf; the engine records it with a null termination and mass 0.
            if not (mass == 0 and entry['termination'] is None):
                raise EvidenceError(where + '.termination is not a frozen type')
        if not isinstance(entry['completed'], bool):
            raise EvidenceError(where + '.completed must be a bool')
        if entry['b_c_status'] is not None and entry['b_c_status'] not in (
                'satisfied', 'violation', 'unresolved', '⊥', 'not_applicable'):
            raise EvidenceError(where + '.b_c_status is not a known status')
        if entry['b_c_delay'] is not None:
            delay = entry['b_c_delay']
            if (not isinstance(delay, (list, tuple)) or len(delay) != 2
                    or _rat(delay[0], where + '.b_c_delay[0]')
                    > _rat(delay[1], where + '.b_c_delay[1]')):
                raise EvidenceError(where + '.b_c_delay must be an ordered pair')
        normalized = {
            'index': index,
            'history': history,
            'mass': _s(mass),
            'hypothesis': hypothesis,
            'termination': entry['termination'],
            'completed': entry['completed'],
            'fault_before_completion': faulted,
            'first_fault_time': _tree_affine(entry['first_fault_time'],
                                             where + '.first_fault_time'),
            'completion_time': _tree_affine(entry['completion_time'],
                                            where + '.completion_time'),
            'b_c_status': entry['b_c_status'],
            'b_c_delay': (None if entry['b_c_delay'] is None
                          else [_s(_rat(x, where + '.b_c_delay'))
                                for x in entry['b_c_delay']]),
            'h1_window': entry['h1_window'],
        }
        leaves.append(normalized)
        leaf_mass += mass
        class_mass[hypothesis] += mass

    frontier = []
    frontier_mass = F(0)
    for index, entry in enumerate(raw_frontier):
        where = 'timed_tree.frontier[%d]' % index
        if not isinstance(entry, dict):
            raise EvidenceError(where + ' must be a dict')
        for key in ('history', 'mass', 'possible_hypotheses'):
            if key not in entry:
                raise EvidenceError(where + ' is missing %r' % key)
        possible = entry['possible_hypotheses']
        if (not isinstance(possible, (list, tuple)) or not possible
                or any(type(x) is not int or x not in (0, 1) for x in possible)
                or len(set(possible)) != len(possible)):
            raise EvidenceError(where + '.possible_hypotheses is invalid')
        mass = _rat(entry['mass'], where + '.mass')
        if mass < 0 or mass > 1:
            raise EvidenceError(where + '.mass must lie in [0,1]')
        frontier.append({'index': index,
                         'history': _tree_str_list(entry['history'],
                                                   where + '.history'),
                         'mass': _s(mass),
                         'possible_hypotheses': list(possible)})
        frontier_mass += mass

    total = leaf_mass + frontier_mass
    if total != 1:
        raise EvidenceError('timed_tree leaf+frontier mass is %s, not 1' % total)
    mass_block = tree['mass']
    if not isinstance(mass_block, dict) or not {'leaf', 'frontier'} <= set(mass_block):
        raise EvidenceError('timed_tree.mass requires leaf and frontier')
    if _rat(mass_block['leaf'], 'timed_tree.mass.leaf') != leaf_mass:
        raise EvidenceError('timed_tree.mass.leaf disagrees with the leaf ledger')
    if _rat(mass_block['frontier'], 'timed_tree.mass.frontier') != frontier_mass:
        raise EvidenceError('timed_tree.mass.frontier disagrees with the '
                            'frontier ledger')

    tree_q = tree['q']
    if not isinstance(tree_q, dict) or any(
            key not in tree_q for key in ('H0', 'H1')):
        raise EvidenceError('timed_tree.q requires H0 and H1')
    tree_intervals = []
    for key, recomputed in (('H0', class_mass[0]), ('H1', class_mass[1])):
        interval = _interval(tree_q[key], 'timed_tree.q.%s' % key)
        tree_intervals.append(interval)
        if not (interval[0] <= recomputed <= interval[1]):
            raise EvidenceError('timed_tree.q.%s %r does not contain the '
                                'recomputed class mass %s'
                                % (key, tree_q[key], recomputed))
    for supplied, recorded, key in ((q0, tree_intervals[0], 'H0'),
                                    (q1, tree_intervals[1], 'H1')):
        if supplied[0] < recorded[0] or supplied[1] > recorded[1]:
            raise EvidenceError('supplied q.%s %r is not a tightening of the '
                                'timed tree interval %r'
                                % (key, supplied, recorded))

    tree_a = _normalize_status(tree['a_P'], 'timed_tree.a_P')
    tree_vc = _normalize_status(tree['v_c'], 'timed_tree.v_c')
    if tree_a != a_p:
        raise EvidenceError('timed_tree.a_P=%r contradicts declared a_P=%r'
                            % (tree_a, a_p))
    if tree_vc != v_c:
        raise EvidenceError('timed_tree.v_c=%r contradicts declared v_c=%r'
                            % (tree_vc, v_c))
    if a_p == 1 and (class_mass[0] == 0 or class_mass[1] == 0):
        raise EvidenceError('timed_tree has zero class mass but a_P=1')

    zc = [leaf for leaf in leaves if leaf['termination'] == 'z_c']
    if b_d == 0:
        if tree['windows']:
            raise EvidenceError('timed_tree has post-completion windows but '
                                'B_d=0')
        window_mass = F(0)
        window_unresolved = F(0)
        window_report = []
    else:
        if not zc:
            raise EvidenceError('B_d>0 but the timed tree has no frozen z_c leaf')
        if len(tree['windows']) != len(zc):
            raise EvidenceError('B_d>0 needs one window per frozen z_c leaf '
                                '(%d windows for %d leaves)'
                                % (len(tree['windows']), len(zc)))
        seen = set()
        window_mass = F(0)
        window_unresolved = F(0)
        window_report = []
        zc_index = {leaf['index']: leaf for leaf in zc}
        for index, rec in enumerate(tree['windows']):
            where = 'timed_tree.windows[%d]' % index
            if not isinstance(rec, dict):
                raise EvidenceError(where + ' must be a dict')
            for key in ('leaf', 'completion_history', 'window', 'paths',
                        'unresolved_mass'):
                if key not in rec:
                    raise EvidenceError(where + ' is missing %r' % key)
            target = rec['leaf']
            if type(target) is not int or target not in zc_index or target in seen:
                raise EvidenceError(where + '.leaf must uniquely reference a '
                                    'frozen z_c leaf')
            seen.add(target)
            leaf = zc_index[target]
            if _tree_str_list(rec['completion_history'],
                              where + '.completion_history') != leaf['history']:
                raise EvidenceError(where + ' completion history moved after '
                                    'the window')
            if rec['window'] is not None:
                bounds = rec['window']
                if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                    raise EvidenceError(where + '.window must be a pair')
                try:
                    if (_rat(bounds[0], where + '.window[0]')
                            > _rat(bounds[1], where + '.window[1]')):
                        raise EvidenceError(where + '.window is not ordered')
                except EvidenceError:
                    # The engine writes ['affine', 'affine'] when the window
                    # endpoints are affine expressions, not constants.
                    if any(not isinstance(item, str) or not item
                           for item in bounds):
                        raise EvidenceError(where + '.window is malformed')
            paths = rec['paths']
            if not isinstance(paths, list):
                raise EvidenceError(where + '.paths must be a list')
            closed = F(0)
            for p_index, path in enumerate(paths):
                p_where = '%s.paths[%d]' % (where, p_index)
                if not isinstance(path, dict):
                    raise EvidenceError(p_where + ' must be a dict')
                for key in ('history', 'mass', 'word', 'close_reason', 'events'):
                    if key not in path:
                        raise EvidenceError(p_where + ' is missing %r' % key)
                p_mass = _rat(path['mass'], p_where + '.mass')
                if p_mass < 0:
                    raise EvidenceError(p_where + '.mass must be nonnegative')
                _tree_str_list(path['history'], p_where + '.history')
                if not isinstance(path['word'], str):
                    raise EvidenceError(p_where + '.word must be a string')
                if not isinstance(path['close_reason'], str):
                    raise EvidenceError(p_where + '.close_reason must be a string')
                events = path['events']
                if not isinstance(events, list):
                    raise EvidenceError(p_where + '.events must be a list')
                for e_index, event in enumerate(events):
                    e_where = '%s.events[%d]' % (p_where, e_index)
                    if not isinstance(event, dict):
                        raise EvidenceError(e_where + ' must be a dict')
                    for key in ('transition', 'label', 'time_affine'):
                        if key not in event:
                            raise EvidenceError(e_where + ' is missing %r' % key)
                    if not isinstance(event['transition'], str):
                        raise EvidenceError(e_where + '.transition must be a string')
                    if event['label'] is not None and not isinstance(
                            event['label'], str):
                        raise EvidenceError(e_where + '.label must be null or a string')
                    _tree_affine(event['time_affine'],
                                 e_where + '.time_affine')
                closed += p_mass
            unresolved = _rat(rec['unresolved_mass'],
                              where + '.unresolved_mass')
            if unresolved < 0:
                raise EvidenceError(where + '.unresolved_mass must be nonnegative')
            if closed + unresolved != _rat(leaf['mass'], 'leaf mass'):
                raise EvidenceError(where + ' closed+unresolved window mass '
                                    'does not conserve the frozen leaf mass')
            window_mass += closed
            window_unresolved += unresolved
            window_report.append({'leaf': target,
                                  'paths': len(paths),
                                  'mass': _s(closed),
                                  'unresolved_mass': _s(unresolved)})

    frozen = [{key: leaf[key] for key in (
        'history', 'mass', 'hypothesis', 'termination', 'completed',
        'fault_before_completion', 'first_fault_time', 'completion_time',
        'b_c_status', 'b_c_delay', 'h1_window')} for leaf in leaves]
    frozen_digest = _digest(frozen)
    tree_digest = _digest(tree)
    report.update({
        'present': True,
        'schema': TIMED_TREE_SCHEMA,
        'wire': tree['wire'],
        'B_d': _s(b_d),
        'horizon': _s(horizon),
        'a_P': tree_a,
        'v_c': tree_vc,
        'leaves': len(leaves),
        'frontier': len(frontier),
        'windows': len(window_report),
        'leaf_mass': _s(leaf_mass),
        'frontier_mass': _s(frontier_mass),
        'window_mass': _s(window_mass),
        'window_unresolved_mass': _s(window_unresolved),
        'class_mass': {'H0': _s(class_mass[0]), 'H1': _s(class_mass[1])},
        'frozen_digest': frozen_digest,
        'digest': tree_digest,
        'window_records': window_report,
    })
    return report


def certify(request=None, **kwargs):
    """Return the frozen Algorithm 4.1 verdict and its replayable certificate.

    ``request`` may be a dict or omitted in favor of keyword arguments.  The
    recognized keys are ``q``, ``pi``, ``a_P``, ``v_c``, ``pe``, ``gamma``,
    ``epsilon``, ``gamma_target`` (alias ``gamma_threshold``/``gamma_star``)
    and optional ``observation`` and ``timed_tree``.  ``timed_tree`` is the
    raw record of one ``continuous_v2.solve`` run; when present its mass,
    hypothesis, first-completion/B_c and window ledgers are validated and its
    digest (together with the frozen-record digest) is bound into the
    certificate, so the Pe/Gamma intervals are consumed end-to-end from a
    timed tree rather than asserted in isolation.
    """
    if request is None:
        request = dict(kwargs)
    elif kwargs:
        raise EvidenceError('pass either a request dict or keyword arguments')
    if not isinstance(request, dict):
        raise EvidenceError('request must be a dict')

    def get(*names, **options):
        default = options.get('default')
        for name in names:
            if name in request:
                return request[name]
        return default

    try:
        q_raw = get('q', 'hypothesis_mass', 'q_mass')
        pi_raw = get('pi', 'prior', 'priors')
        if q_raw is None:
            raise EvidenceError('q hypothesis-mass intervals are required')
        if pi_raw is None:
            raise EvidenceError('pi decision priors are required')
        q_intervals = _hypothesis_intervals(q_raw, 'q')
        q0, q1 = _tighten(q_intervals[0], q_intervals[1])
        pi0, pi1 = _prior_pair(pi_raw)
        derived_a = _applicability(q0, q1)
        a_p = _normalize_status(
            get('a_P', 'aP', 'applicability', default='⊥'), 'a_P')
        # Reject only definite contradictions; a supplied a_P premise whose q
        # interval is merely wider than the proof stays a premise, and the
        # certificate records that the derivation is not independently closed.
        if a_p == 1 and (q0[1] == 0 or q1[1] == 0):
            raise EvidenceError('a_P=1 contradicts a proven zero hypothesis mass')
        if a_p == 0 and (q0[0] > 0 and q1[0] > 0):
            raise EvidenceError('a_P=0 contradicts proven positive hypothesis mass')
        v_c = _normalize_status(
            get('v_c', 'vC', 'v_completion', 'completion', default='⊥'), 'v_c')
        # End-to-end binding: when the caller supplies the continuous engine's
        # timed tree, validate its mass/hypothesis/window ledger and bind its
        # digest (plus the frozen-record digest) into the certificate.  The
        # supplied Pe/Gamma are then numerically tied to a tree the certificate
        # actually consumed, not to a free-floating pair of numbers.
        timed_tree_report = _inspect_timed_tree(
            get('timed_tree'), q0, q1, a_p, v_c)

        observation = get('observation')
        horizon = get('horizon')
        marked = isinstance(observation,dict) and observation.get('schema')=='E4_MARKED_BIN_CERT_V1'
        word_separation = isinstance(observation, dict) and observation.get('schema') == WORD_SEPARATION_SCHEMA
        if word_separation:
            try:
                delta = _rat(get('delta'), 'delta')
                if not 0 <= delta < F(1, 2) or q0 != (F(1, 2), F(1, 2)) or q1 != q0:
                    raise EvidenceError('word separation requires valid delta and the exact root masses')
                proof = prove_word_separation(observation, get('timed_tree'))
            except (KeyError, ValueError, TypeError, ZeroDivisionError, AttributeError) as exc:
                raise EvidenceError('invalid external word separation payload: %s' % exc) from exc
            evidence = _inspect_observation(None, horizon, pi0, pi1)
            evidence.update(present=True, raw_evidence=True, positive_hypothesis_mass=True,
                            digest=_digest(observation), raw_digest=_digest(proof),
                            recomputed_coverage={'exhaustive_separated_word_cells': True},
                            recomputed_mass={'H0': '1/2', 'H1': '1/2'})
        elif marked:
            try:
                delta = _rat(get('delta'),'delta')
                if not 0 <= delta < F(1,2):
                    raise EvidenceError('marked bin delta outside [0,1/2)')
                evidence,marked_pe,marked_gamma = _inspect_marked_bins(
                    observation,get('timed_tree'),q0,q1,pi0,pi1,delta)
            except (KeyError,ValueError,TypeError,ZeroDivisionError) as exc:
                raise EvidenceError('invalid marked bin payload: %s' % exc) from exc
        else:
            evidence = _inspect_observation(observation, horizon, pi0, pi1)
        evidence_report = _evidence_report(evidence)
        q_proves_positive = q0[0] > 0 and q1[0] > 0
        positive_proved = q_proves_positive or evidence['positive_hypothesis_mass']
        if a_p == 1 and evidence['inconsistent']:
            return {'status': STATUS_REFUSED, 'valid': False, 'a_P': a_p,
                    'v_c': v_c, 'v_P': None, 'pe': None, 'gamma': None,
                    'certificate': None, 'evidence': evidence_report,
                    'reason': 'applicability refused: raw observation ledger is '
                              'inconsistent: ' + '; '.join(evidence['inconsistent'])}
        if evidence['inconsistent']:
            raise EvidenceError('observation ledger inconsistent: '
                                + '; '.join(evidence['inconsistent']))
        if a_p == 1 and not positive_proved:
            return {'status': STATUS_REFUSED, 'valid': False, 'a_P': a_p,
                    'v_c': v_c, 'v_P': None, 'pe': None, 'gamma': None,
                    'certificate': None, 'evidence': evidence_report,
                    'reason': 'applicability refused: a_P=1 is declared but '
                              'positive-hypothesis mass is not independently '
                              'proven by q or by raw class masses'}
        # Ruling item 4: a summary-only observation can never support a
        # formal certificate, whatever the declared applicability is.
        partial = evidence['present'] and not evidence['raw_evidence']

        epsilon = _rat(get('epsilon', 'eps'), 'epsilon')
        gamma_target_raw = get('gamma_target', 'gamma_threshold', 'gamma_star',
                               'target_gamma')
        pe_raw = get('pe', 'Pe', 'pe_interval')
        gamma_raw = get('gamma', 'Gamma', 'gamma_interval', 'coverage_interval')
        if pe_raw is None and 'pe_lower' in request and 'pe_upper' in request:
            pe_raw = [request['pe_lower'], request['pe_upper']]
        if gamma_raw is None and 'gamma_lower' in request and 'gamma_upper' in request:
            gamma_raw = [request['gamma_lower'], request['gamma_upper']]
        if (gamma_target_raw is None and gamma_raw is not None
                and not isinstance(gamma_raw, (list, tuple, dict))):
            # A scalar ``gamma`` is the coverage target; the Gamma interval is
            # then absent and falls back to [0, 1].
            gamma_target_raw = gamma_raw
            gamma_raw = None
        if gamma_target_raw is None:
            raise EvidenceError('gamma_target is required')
        gamma_target = _rat(gamma_target_raw, 'gamma_target')
        if epsilon < 0 or epsilon > 1:
            raise EvidenceError('epsilon must lie in [0, 1]')
        if gamma_target < 0 or gamma_target > 1:
            raise EvidenceError('gamma_target must lie in [0, 1]')
        min_pi = min(pi0, pi1)
        if pe_raw is None:
            pe_lo, pe_hi = F(0), min_pi
            pe_source = 'trivial_fallback'
        else:
            pe_lo, pe_hi = _interval(pe_raw, 'pe')
            pe_source = 'supplied'
        if gamma_raw is None:
            ga_lo, ga_hi = F(0), F(1)
            ga_source = 'trivial_fallback'
        else:
            ga_lo, ga_hi = _interval(gamma_raw, 'gamma')
            ga_source = 'supplied'
        if pe_lo < 0 or pe_hi > 1 or pe_lo > pe_hi:
            raise EvidenceError('Pe interval is inverted or outside [0, 1]')
        if ga_lo < 0 or ga_hi > 1 or ga_lo > ga_hi:
            raise EvidenceError('Gamma interval is inverted or outside [0, 1]')
        if marked:
            if (pe_lo,pe_hi,ga_lo,ga_hi)!=(marked_pe,marked_pe,marked_gamma,marked_gamma):
                raise EvidenceError('marked intervals disagree with replayed arithmetic')
            pe_source = ga_source = 'replayed_marked_window_bins'
        if word_separation:
            if (pe_lo, pe_hi, ga_lo, ga_hi) != (0, 0, 1, 1):
                raise EvidenceError('word separation requires exact zero risk and unit coverage')
            pe_source = ga_source = 'replayed_exhaustive_external_word_separation'

        coverage = evidence['coverage']
        observation_digest = evidence['digest']

        comparisons = {
            'v_c_is_zero': v_c == 0,
            'pe_lower_gt_epsilon': pe_lo > epsilon,
            'gamma_upper_lt_target': ga_hi < gamma_target,
            'v_c_is_one': v_c == 1,
            'pe_upper_le_epsilon': pe_hi <= epsilon,
            'gamma_lower_ge_target': ga_lo >= gamma_target,
        }
        if a_p == 0:
            v_p = None
            branch = 'A0_ZERO_HYPOTHESIS_MASS'
        elif a_p != 1:
            v_p = None
            branch = 'A_PERP_APPLICABILITY_UNRESOLVED'
        elif comparisons['v_c_is_zero']:
            v_p = 0
            branch = 'V0_COMPLETION_WITNESS'
        elif comparisons['pe_lower_gt_epsilon']:
            v_p = 0
            branch = 'V0_PE_STRICT_VIOLATION'
        elif comparisons['gamma_upper_lt_target']:
            v_p = 0
            branch = 'V0_GAMMA_STRICT_VIOLATION'
        elif (comparisons['v_c_is_one'] and comparisons['pe_upper_le_epsilon']
              and comparisons['gamma_lower_ge_target']):
            v_p = 1
            branch = 'V1_ALL_THREE_PROVEN'
        else:
            v_p = '⊥'
            branch = 'VP_UNRESOLVED'

        normalized_inputs = {
            'q': {'H0': [_s(q0[0]), _s(q0[1])],
                  'H1': [_s(q1[0]), _s(q1[1])]},
            'pi': [_s(pi0), _s(pi1)],
            'a_P': a_p,
            'v_c': v_c,
            'pe': [_s(pe_lo), _s(pe_hi)],
            'gamma': [_s(ga_lo), _s(ga_hi)],
            'epsilon': _s(epsilon),
            'gamma_target': _s(gamma_target),
            'observation_digest': observation_digest,
            'timed_tree_digest': timed_tree_report.get('digest'),
        }
        if marked or word_separation:
            normalized_inputs['delta'] = _s(delta)
        certificate = {
            'schema': SCHEMA,
            'law': PRIORITY_LAW,
            'table': DECISION_TABLE,
            'input_digest': _digest(normalized_inputs),
            'inputs': normalized_inputs,
            'applicability': {
                'a_P': a_p,
                'derived_from_q': derived_a,
                'q_after_complementary_tightening': normalized_inputs['q'],
                'basis': 'q0 + q1 = 1 tightening (TeX eq:complementary-hypothesis-mass-tightening)',
            },
            'v_c': v_c,
            'interval_basis': {
                'pe': {'lower': _s(pe_lo), 'upper': _s(pe_hi), 'source': pe_source},
                'gamma': {'lower': _s(ga_lo), 'upper': _s(ga_hi), 'source': ga_source},
                'comparisons': comparisons,
                'rule': ('exact rational comparisons; lower/upper are certified '
                         'enclosures and the verdict uses only the stated inequalities'),
            },
            'decision': {
                'v_P': v_p,
                'branch': branch,
                'priority_order': ['v_c=0', 'Pe^- > epsilon', 'Gamma^+ < gamma',
                                   'v_c=1 and Pe^+ <= epsilon and Gamma^- >= gamma'],
            },
            'observation': {'checked': evidence['present'],
                            'coverage': coverage,
                            'raw_evidence': evidence['raw_evidence'],
                            'summary_only': evidence['present'] and not evidence['raw_evidence'],
                            'recomputed': evidence_report},
            'timed_tree': timed_tree_report,
        }
        certificate['certificate_digest'] = _digest(certificate)
        result = {'status': STATUS_CERTIFIED, 'valid': True, 'a_P': a_p,
                  'v_c': v_c, 'v_P': v_p,
                  'pe': {'lower': _s(pe_lo), 'upper': _s(pe_hi)},
                  'gamma': {'lower': _s(ga_lo), 'upper': _s(ga_hi)},
                  'Pe': {'lower': _s(pe_lo), 'upper': _s(pe_hi)},
                  'Gamma': {'lower': _s(ga_lo), 'upper': _s(ga_hi)},
                  'q': normalized_inputs['q'], 'pi': normalized_inputs['pi'],
                  'branch': branch, 'certificate': certificate,
                  'evidence': evidence_report,
                  'timed_tree': timed_tree_report,
                  'reason': 'frozen Algorithm 4.1 priority applied to certified intervals'}
        if word_separation:
            result['word_separation_proof'] = proof
        if partial:
            result['status'] = STATUS_PARTIAL
            result['valid'] = False
            result['certificate'] = None
            result['arithmetic_only'] = True
            result['reason'] = ('arithmetic verdict computed from summary-only '
                                'evidence; raw coverage and mass ledgers are '
                                'required for CERTIFIED')
        return result
    except (EvidenceError, ObservationError) as exc:
        return {'status': 'INVALID_EVIDENCE', 'valid': False, 'a_P': None,
                'v_c': None, 'v_P': None, 'pe': None, 'gamma': None,
                'certificate': None, 'reason': str(exc)}


# Compatibility aliases: a caller may use the module as a decision function.
def decide(request=None, **kwargs):
    return certify(request, **kwargs)


def risk_certificate(request=None, **kwargs):
    return certify(request, **kwargs)


def certify_risk(request=None, **kwargs):
    return certify(request, **kwargs)


def verify_certificate(certificate, request=None, **kwargs):
    """Replay a certificate against its self-digest and, optionally, inputs."""
    reasons = []
    if not isinstance(certificate, dict):
        return {'status': 'INVALID_EVIDENCE', 'valid': False,
                'reasons': ['certificate is not a dict']}
    digest = certificate.get('certificate_digest')
    body = {key: value for key, value in certificate.items()
            if key != 'certificate_digest'}
    try:
        body_digest = _digest(body)
    except EvidenceError as exc:
        return {'status': 'INVALID_EVIDENCE', 'valid': False,
                'reasons': ['certificate body is not serializable: %s' % exc]}
    if not isinstance(digest, str) or digest != body_digest:
        reasons.append('certificate_digest does not match the certificate body')
    if reasons:
        return {'status': 'INVALID_EVIDENCE', 'valid': False, 'reasons': reasons}
    if request is not None or kwargs:
        request_value = request if request is not None else kwargs
        expected = certify(request_value)
        if expected['status'] != 'CERTIFIED':
            reasons.append('inputs no longer produce a certified result: %s'
                           % expected.get('reason'))
        elif _canonical(certificate) != _canonical(expected['certificate']):
            reasons.append('certificate does not match a fresh replay of the inputs')
    valid = not reasons
    return {'status': 'VALID' if valid else 'INVALID_EVIDENCE',
            'valid': valid, 'reasons': reasons}


# --------------------------------------------------------------------------
# finite bin diagnosis (joint or model mass)
# --------------------------------------------------------------------------

def diagnose_bins(evidence, delta, mass_basis=None, pi=None, q=None):
    """Exact finite-observation Pe/Gamma from a bin ledger.

    ``evidence`` may be the dict returned by ``observe``/``observe_regions``
    or a bare bin list.  Bins carry per-hypothesis ``class_mass``.  With
    ``mass_basis='joint_mass'`` those are ``pi_h * P_h(bin)``; with
    ``'model_mass'`` they are raw model masses and ``pi``/``q`` are required.
    An unresolved mass or a coverage gap returns the always-valid fallback
    intervals instead of an exact value.
    """
    delta = _rat(delta, 'delta')
    if delta < 0 or delta > F(1, 2):
        raise EvidenceError('delta must lie in [0, 1/2]')
    if isinstance(evidence, dict):
        bins = evidence.get('bins')
        basis = mass_basis or evidence.get('mass_basis')
        unresolved = evidence.get('unresolved') or []
        out_of_domain = evidence.get('out_of_domain') or []
        coverage = evidence.get('coverage') or {}
    else:
        bins = evidence
        basis = mass_basis
        unresolved, out_of_domain, coverage = [], [], {}
    if not isinstance(bins, list):
        raise EvidenceError('bins must be a list')
    basis = basis or (bins[0].get('mass_basis') if bins else None) or 'joint_mass'
    if basis not in ('joint_mass', 'model_mass'):
        raise EvidenceError('unknown bin mass basis %r' % (basis,))
    if basis == 'model_mass':
        if q is None or pi is None:
            raise EvidenceError('model-mass bins require q and pi')
        q_pair = _pair(q, 'q')
        q_exact = [_rat(item, 'q[%d]' % index) for index, item in enumerate(q_pair)]
        pi0, pi1 = _prior_pair(pi)
        if q_exact[0] <= 0 or q_exact[1] <= 0:
            raise EvidenceError('model-mass bin diagnosis requires positive q')
    else:
        q_exact = pi0 = pi1 = None

    def joint(entry):
        raw0 = F(entry.get('class_mass', {}).get('H0', entry.get('mass', '0')))
        raw1 = F(entry.get('class_mass', {}).get('H1', '0'))
        if basis == 'joint_mass':
            return raw0, raw1
        return pi0 * raw0 / q_exact[0], pi1 * raw1 / q_exact[1]

    cells = []
    pe = F(0)
    gamma = F(0)
    for index, entry in enumerate(bins):
        if not isinstance(entry, dict):
            raise EvidenceError('bin[%d] must be a dict' % index)
        u0, u1 = joint(entry)
        mix = u0 + u1
        if mix < 0:
            raise EvidenceError('bin[%d] has negative mass' % index)
        if mix == 0:
            continue
        error = min(u0, u1)
        reliable = error <= delta * mix
        pe += error
        if reliable:
            gamma += mix
        cells.append({'index': index, 'label': entry.get('label'),
                      'interval': entry.get('interval'),
                      'joint_mass': [_s(u0), _s(u1)],
                      'mixture_mass': _s(mix),
                      'bayes_error': _s(error),
                      'reliable': reliable})
    unresolved_mass = sum((F(entry.get('mass', '0')) for entry in unresolved), F(0))
    out_mass = sum((F(entry.get('mass', '0')) for entry in out_of_domain), F(0))
    gap = coverage.get('gaps') or []
    pending = unresolved_mass > 0 or out_mass > 0 or bool(gap)
    if pending:
        min_pi = min(pi0, pi1) if pi0 is not None else F(1, 2)
        return {'status': 'UNRESOLVED',
                'pe': {'lower': '0', 'upper': _s(min_pi), 'exact': None},
                'gamma': {'lower': '0', 'upper': '1', 'exact': None},
                'delta': _s(delta), 'basis': basis, 'cells': cells,
                'reason': 'unresolved or uncovered observation mass; trivial fallback used'}
    return {'status': 'EXACT',
            'pe': {'lower': _s(pe), 'upper': _s(pe), 'exact': _s(pe)},
            'gamma': {'lower': _s(gamma), 'upper': _s(gamma), 'exact': _s(gamma)},
            'delta': _s(delta), 'basis': basis, 'cells': cells,
            'reason': 'finite bin Bayes error and reliable coverage'}
