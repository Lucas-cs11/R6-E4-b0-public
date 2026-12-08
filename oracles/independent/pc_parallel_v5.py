"""Exact continuous P/Q laws and risk boundaries for the frozen A2 nets."""
from fractions import Fraction as F

from .pq_parallel_v5 import TIMING, clock_pieces, model_inputs, spec_inputs


def primitive(coefficients, x):
    return sum((c * x**i / i for i, c in enumerate(coefficients, 1)), F(0))


def cdf_coefficients(pieces, interior):
    """CDF polynomial on an open cell with no clock density cut."""
    result = [F(0), F(0), F(0)]
    for left, right, poly in pieces:
        if interior >= right:
            result[0] += primitive(poly, right) - primitive(poly, left)
        elif interior > left:
            result[0] -= primitive(poly, left)
            for i, coefficient in enumerate(poly, 1):
                result[i] += coefficient / i
    return result


def maximum_density(service_cdf, verification_cdf):
    product = [F(0)] * 5
    for i, left in enumerate(service_cdf):
        for j, right in enumerate(verification_cdf):
            product[i + j] += left * right
    if any(product[3:]):
        raise ValueError('higher-order completion density outside the frozen continuous family')
    return product[1], 2 * product[2]


def continuous_law(model, observation):
    a, q, transitions, support = model_inputs(model)
    config_id = f"{model['net_id']}_Q1"
    if (observation['config_id'] != config_id or observation['net_id'] != model['net_id']
            or observation['observation_id'] != f'E4-P-M|{config_id}'
            or observation['quantization'] != 'Q1' or observation['continuous_gate'] != 'M1-P-CONT_REQUIRED'
            or observation['observation_class'] != 'CONTINUOUS_IDENTITY'
            or observation['observable'] != {'label': 'c', 'quantity': 'first completion time', 'transition': 't6'}
            or observation['edges'] or observation['outer_tail'] is not False or observation['bin_width'] is not None
            or tuple(map(F, observation['support']['H0_normal'])) != (2, 4)
            or tuple(map(F, observation['support']['H1_fault'])) != (a, 5)):
        raise ValueError('observation outside the frozen P-C identity')
    normal, fault, verify = (clock_pieces(transitions[t]) for t in ('t3', 't4', 't5'))
    cuts = sorted({F(0), F(TIMING['H_A']), *(x for pieces in (normal, fault, verify)
                                           for piece in pieces for x in piece[:2])})
    pieces = []
    cumulative = [F(0), F(0)]
    endpoints = [{'time': str(cuts[0]), 'P_singleton': ['0', '0'], 'Q_singleton': ['0', '0'],
                  'P_cumulative': ['0', '0'], 'Q_cumulative': ['0', '0'], 'feasible': [False, False]}]
    for left, right in zip(cuts, cuts[1:]):
        middle = (left + right) / 2
        verification_cdf = cdf_coefficients(verify, middle)
        densities = [maximum_density(cdf_coefficients(clock, middle), verification_cdf)
                     for clock in (normal, fault)]
        if any(c + point * slope < 0 for c, slope in densities for point in (left, right)):
            raise ValueError('negative continuous reference density')
        masses = [primitive(poly, right) - primitive(poly, left) for poly in densities]
        cumulative = [acc + mass for acc, mass in zip(cumulative, masses)]
        pieces.append({'interval': [str(left), str(right)], 'P_density': [list(map(str, poly)) for poly in densities],
                       'Q_density': [[str(c * w) for c in poly] for w, poly in zip(q, densities)],
                       'P': list(map(str, masses)), 'Q': [str(p * w) for p, w in zip(masses, q)]})
        endpoints.append({'time': str(right), 'P_singleton': ['0', '0'], 'Q_singleton': ['0', '0'],
                          'P_cumulative': list(map(str, cumulative)),
                          'Q_cumulative': [str(p * w) for p, w in zip(cumulative, q)],
                          'feasible': [2 <= right <= 4, a <= right <= 5]})
    if cumulative != [1, 1]:
        raise ValueError('conditional distributions do not normalize')
    return {'timing': TIMING, 'q': list(map(str, q)), 'P_Q_density_pieces': pieces, 'endpoints': endpoints,
            'support_H0': ['2', '4'], 'support_H1': [str(a), '5'], 'shared_support': [str(a), '4'],
            'shared_singleton': support['zero_width'], 'support_witness': support['constructive_sufficiency'],
            'endpoint_witness': {boundary: {'normal': ['t1@0', 't5@1', f't3@{boundary}', f't6@{boundary}'],
                                           'fault': ['t2@0', 't5@1', f't4@{boundary}', f't6@{boundary}']}
                                 for boundary in dict.fromkeys((str(a), '4'))},
            'v_c': 1, 'a_P': 1, 'external_word': ['c'], 'postcompletion_word': [], 'termination': 'z_c'}


def risk_cells(law, spec):
    pi0, pi1, epsilon, delta, target = spec_inputs(spec)
    cells, roots = [], []
    pe = gamma = F(0)
    for piece in law['P_Q_density_pieces']:
        left, right = map(F, piece['interval'])
        densities = [[F(c) * pi for c in poly] for pi, poly in zip((pi0, pi1), piece['P_density'])]
        m0, m1 = densities
        equations = {'bayes_tie': [x - y for x, y in zip(m0, m1)],
                     'H0_reliability': [(1 - delta) * x - delta * y for x, y in zip(m0, m1)],
                     'H1_reliability': [(1 - delta) * y - delta * x for x, y in zip(m0, m1)]}
        root_labels = {}
        for reason, (offset, slope) in equations.items():
            if slope and left < (point := -offset / slope) < right:
                root_labels.setdefault(point, []).append(reason)
        roots.extend({'time': str(r), 'equations': root_labels[r]} for r in sorted(root_labels))
        cuts = [left, *sorted(root_labels), right]
        for lo, hi in zip(cuts, cuts[1:]):
            middle = (lo + hi) / 2
            values = [p0 + p1 * middle for p0, p1 in densities]
            if not sum(values):
                continue
            error_class = int(values[1] < values[0])
            masses = [primitive(poly, hi) - primitive(poly, lo) for poly in densities]
            error = masses[error_class]
            reliable = values[error_class] <= delta * sum(values)
            pe += error
            gamma += sum(masses) if reliable else 0
            cells.append({'interval': [str(lo), str(hi)], 'weighted_mass': list(map(str, masses)),
                          'reliable': reliable, 'Pe': str(error)})
    if sum(F(x) for cell in cells for x in cell['weighted_mass']) != 1:
        raise ValueError('risk cells do not conserve prior-weighted mass')
    return {'Pe': str(pe), 'Gamma': str(gamma), 'v_P': int(pe <= epsilon and gamma >= target),
            'a_P': 1, 'v_c': 1, 'roots': roots, 'cells': cells}
