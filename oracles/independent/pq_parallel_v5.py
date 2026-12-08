"""Independent exact Q2/Q3 reference for the frozen A2 parallel topology.

This module consumes only frozen input definitions. It neither calls the subject
nor uses engine path samples, quantized bins, or risk certificates.
"""
from fractions import Fraction as F

from .a2_support_v1 import prove

TIMING = {'H_psi': '1', 'B_c': '5', 'B_d': '1', 'H_A': '7'}
WEIGHTS = {'W1': (1, 1), 'W2': (2, 1), 'W3': (1, 2)}
WIDTHS = {'Q2': F(1, 2), 'Q3': F(1)}
SPEC_AXES = tuple(tuple(map(F, axis)) for axis in (
    ('1/3', '1/2', '2/3'), ('0', '1/8', '1/4'),
    ('1/16', '1/8', '3/16', '1/4', '3/8'), ('1/2', '3/4', '1')))


def model_inputs(model):
    """Check fixed arcs, labels, clocks, grid identity, and A1 branch weights."""
    proof = prove(model)
    pn = model['pn']
    transitions = {row['id']: row for row in pn['transitions']}
    k, family, weight = model['k'], model['family'], model['weight_scheme']
    a = F(model['a4'])
    if (type(k) is not int or not 0 <= k <= 20 or a != 3 + F(k, 20)
            or weight not in WEIGHTS or model['net_id'] != f'P{k:02d}_{family}_{weight}'
            or sorted(pn['places']) != [f'p{i}' for i in range(1, 8)]):
        raise ValueError('model identity or grid differs from A2 scope')
    root_weights = tuple(F(transitions[t]['weight']) for t in ('t1', 't2'))
    if root_weights != WEIGHTS[weight] or F(transitions['t6']['weight']) != 1:
        raise ValueError('transition weights differ from A1')
    if any('density' in transitions[t] for t in ('t1', 't2', 't3', 't5', 't6')):
        raise ValueError('unexpected extra density declaration')
    density = transitions['t4']['density']
    if family == 'F1' and (density['kind'] != 'uniform' or density['pieces']
                           or tuple(map(F, density['support'])) != (a, 5)):
        raise ValueError('F1 redundant density declaration does not match delay')
    q = tuple(w / sum(root_weights) for w in root_weights)
    return a, q, transitions, proof


def clock_pieces(transition):
    if transition['kind'] == 'uniform':
        lo, hi = map(F, transition['delay'])
        return [(lo, hi, (1 / (hi - lo),))]
    return [(F(piece['interval'][0]), F(piece['interval'][1]), tuple(map(F, piece['coeffs'])))
            for piece in transition['density']['pieces']]


def cdf(pieces, t):
    # A left-closed/right-open observation interval uses the same CDF
    # difference as (lo,hi], because every clock here is absolutely continuous.
    return sum((c * (min(t, hi)**(i + 1) - lo**(i + 1)) / (i + 1)
                for lo, hi, poly in pieces if lo < t
                for i, c in enumerate(poly)), F(0))


def quantize(t, kind):
    step = WIDTHS[kind]
    return (F(t) // step) * step


def observation_law(model, observation, parsed=None):
    """Construct exact P/Q box masses and separate support over [0,H_A]."""
    a, q, transitions, proof = model_inputs(model) if parsed is None else parsed
    kind = observation['quantization']
    if kind not in WIDTHS:
        raise ValueError('observation is outside P-Q scope')
    step = WIDTHS[kind]
    config = f"{model['net_id']}_{kind}"
    if (observation['net_id'] != model['net_id'] or observation['config_id'] != config
            or observation['observation_id'] != f'E4-P-M|{config}'
            or observation['observable'] != {'label': 'c', 'quantity': 'first completion time', 'transition': 't6'}
            or tuple(map(F, observation['edges'])) != tuple(k * step for k in range(int(5 / step) + 1))
            or F(observation['bin_width']) != step or observation['outer_tail'] is not True
            or observation['observation_class'] != 'DISCRETE_QUANTIZED'
            or tuple(map(F, observation['support']['H0_normal'])) != (2, 4)
            or tuple(map(F, observation['support']['H1_fault'])) != (a, 5)):
        raise ValueError('observation mapping differs from frozen Q2/Q3')
    normal, fault, verification = (clock_pieces(transitions[t]) for t in ('t3', 't4', 't5'))
    if any(cdf(pieces, F(7)) != 1 for pieces in (normal, fault, verification)):
        raise ValueError('clock laws do not conserve mass')
    edges = [step * j for j in range(int(F(TIMING['H_A']) / step) + 1)]
    supports = ((F(2), F(4)), (a, F(5)))
    bins = []
    for left, right in zip(edges, edges[1:] + [None]):
        p = ((0, 0) if right is None else
             tuple(cdf(clock, right) * cdf(verification, right)
                   - cdf(clock, left) * cdf(verification, left) for clock in (normal, fault)))
        feasible = [left <= hi and (right is None or lo < right) for lo, hi in supports]
        if any(mass < 0 or (mass > 0 and not possible) for mass, possible in zip(p, feasible)):
            raise ValueError('observation support inconsistent with its measure')
        bins.append({'label': str(left), 'right': None if right is None else str(right),
                     'P': list(map(str, p)), 'Q': [str(mass * prior) for mass, prior in zip(p, q)],
                     'support': feasible})
    if [sum(F(row['P'][i]) for row in bins) for i in (0, 1)] != [1, 1]:
        raise ValueError('first-completion laws do not conserve mass')
    common = [row for row in bins if all(row['support'])]
    if [row['label'] for row in common if '0' in row['P']] != ['4']:
        raise ValueError('expected exactly one common bin with one zero class mass')
    return {'q': list(map(str, q)), 'timing': TIMING, 'bins': bins, 'v_c': 1, 'a_P': 1,
            'first_fault': [None, '0'], 'completion_support': [list(map(str, pair)) for pair in supports],
            'continuous_shared_support': proof['common_completion_interval'],
            'continuous_shared_single_point': proof['zero_width'],
            'shared_box_support': [row['label'] for row in common],
            'endpoint_witness': {'H0': ['t1@0', 't5@1', 't3@4', 't6@4'],
                                 'H1': ['t2@0', 't5@1', 't4@4', 't6@4'],
                                 'observed_word': ['c'], 'bin': str(quantize(4, kind))},
            'first_completion_external_label': 'c', 'postcompletion_word': [],
            'postcompletion_enabled': [], 'termination': {'z_c': '1', 'z_e': '0', 'z_d': '0', 'z_h': '0'}}


def spec_inputs(spec):
    pi0, pi1, epsilon, delta, gamma = (F(spec[k]) for k in ('pi0', 'pi1', 'epsilon', 'delta', 'gamma'))
    values = pi0, epsilon, delta, gamma
    if pi1 != 1 - pi0 or any(value not in axis for value, axis in zip(values, SPEC_AXES)):
        raise ValueError('numeric spec outside P-Q scope')
    spec_id = 'S_' + '_'.join(f'{name}{value}'.replace('/', 'd')
                              for name, value in zip(('pi', 'e', 'd', 'g'), values))
    if spec['spec_id'] != spec_id:
        raise ValueError('numeric spec identity mismatch')
    return pi0, pi1, epsilon, delta, gamma


def decide(law, spec):
    """Algorithm 4.1 on exact box measurements, with independent priors."""
    pi0, pi1, epsilon, delta, target = spec_inputs(spec)
    risks = {}
    pe = gamma = F(0)
    for row in law['bins']:
        p0, p1 = map(F, row['P'])
        weighted = pi0 * p0, pi1 * p1
        error, mass = min(weighted), sum(weighted)
        reliable = bool(mass and error <= delta * mass)
        pe += error
        if reliable:
            gamma += mass
        risks[row['label']] = {'weighted': list(map(str, weighted)), 'mixture': str(mass),
                               'Pe': str(error), 'reliable': reliable}
    return {'Pe': str(pe), 'Gamma': str(gamma), 'v_c': 1, 'a_P': 1,
            'v_P': int(pe <= epsilon and gamma >= target), 'risks': risks}
