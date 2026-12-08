"""Exact constructive support proof for the frozen A2 parallel net only.

Uses no subject, critical-pair, Petri-net parser, or solver code.  The proof
is a rational elimination of t3/t4/t5 support inequalities, not a probability
mass calculation and not a general LSTPN support algorithm.
"""
from fractions import Fraction as F


def prove(model):
    pn = model['pn']
    task = pn['task']
    transitions = {item['id']: item for item in pn['transitions']}
    arcs = {'t1': ({'p1': 1}, {'p2': 1}), 't2': ({'p1': 1}, {'p3': 1}),
            't3': ({'p2': 1}, {'p4': 1}), 't4': ({'p3': 1}, {'p4': 1}),
            't5': ({'p5': 1}, {'p6': 1}), 't6': ({'p4': 1, 'p6': 1}, {'p7': 1})}
    if (len(transitions) != len(pn['transitions']) or set(transitions) != set(arcs) or pn['initial_marking'] != {'p1': 1, 'p5': 1}
            or task['fault_transitions'] != ['t2'] or task['completion_transitions'] != ['t6']
            or task['completion_markings'] != [{'p7': 1}] or task['external_completion_time'] is not True):
        raise ValueError('outside fixed parallel net scope')
    for identifier, (pre, post) in arcs.items():
        if transitions[identifier]['pre'] != pre or transitions[identifier]['post'] != post:
            raise ValueError('fixed topology mismatch: ' + identifier)
    if any(transitions[identifier]['kind'] != 'immediate' for identifier in ('t1', 't2', 't6')):
        raise ValueError('instantaneous transition mismatch')
    if any(transitions[identifier].get('delay') is not None for identifier in ('t1', 't2', 't6')):
        raise ValueError('instantaneous transition delay must be null')
    if any(F(transitions[identifier]['weight']) <= 0 for identifier in ('t1', 't2', 't6')):
        raise ValueError('immediate transition weight must be positive')
    if any(transitions[identifier].get('label') is not None for identifier in ('t1', 't2', 't3', 't4', 't5')) or transitions['t6'].get('label') != 'c':
        raise ValueError('transition observation labels outside frozen scope')
    if transitions['t3']['kind'] != 'uniform' or transitions['t5']['kind'] != 'uniform':
        raise ValueError('normal or verification clock unsupported')
    if any(transitions[identifier].get('weight') is not None for identifier in ('t3', 't4', 't5')):
        raise ValueError('timed transition weight must be null')
    normal_bounds = tuple(map(F, transitions['t3']['delay']))
    verification_bounds = tuple(map(F, transitions['t5']['delay']))
    fault_transition = transitions['t4']
    if fault_transition['kind'] == 'uniform':
        fault_bounds = tuple(map(F, fault_transition['delay']))
    elif fault_transition['kind'] == 'piecewise_polynomial':
        fault_bounds = tuple(map(F, fault_transition['density']['support']))
    else:
        raise ValueError('fault completion clock unsupported')
    a = F(model['a4'])
    if normal_bounds != (F(2), F(4)) or verification_bounds != (F(1), F(3)) or fault_bounds != (a, F(5)) or not F(3) <= a <= F(4):
        raise ValueError('support bounds outside frozen family')
    family, width = model['family'], F(5) - a
    if family == 'F1':
        if fault_transition['kind'] != 'uniform':
            raise ValueError('F1 density mismatch')
    else:
        if (fault_transition['kind'] != 'piecewise_polynomial' or fault_transition.get('delay') is not None
                or fault_transition['density'].get('kind') != 'piecewise_polynomial'):
            raise ValueError('piecewise density mismatch')
        pieces = [(tuple(map(F, piece['interval'])), tuple(map(F, piece['coeffs'])))
                  for piece in fault_transition['density']['pieces']]
        if family == 'F2':
            expected = [((a, F(5)), (F(10) / width**2, -F(2) / width**2))]
        elif family == 'F3':
            midpoint = (a + 5) / 2
            expected = [((a, midpoint), (F(3) / (2*width),)),
                        ((midpoint, F(5)), (F(1) / (2*width),))]
        else:
            raise ValueError('unsupported density family')
        if pieces != expected:
            raise ValueError('density pieces do not match frozen positive normalized law')
    if task.get('observation_labels') != {'t6': 'c'}:
        raise ValueError('observation mapping mismatch')

    # Necessity: T=max(X3,X5)=max(X4,X5') implies T>=a and T<=4.
    # Sufficiency for every rational T in [a,4]: choose X3=X4=T and
    # X5=X5'=1, all within closed supports; t1/t2 fire at 0 and t6 at T.
    # Hpsi=0 includes t2@0; Bc=5 contains T, HA=5 and Bd=0.
    return {'schema': 'A2_INDEPENDENT_SUPPORT_V1', 'status': 'CONSTRUCTIVE_ALGEBRAIC_CANDIDATE',
            'scope': 'fixed topology; Hpsi=0 Bc=5 Bd=0 HA=5; continuous completion observation',
            'common_completion_interval': [str(a), '4'], 'zero_width': a == 4,
            'necessary_constraints': ['T >= a4', 'T <= 4'],
            'constructive_sufficiency': {'T_range': [str(a), '4'], 'X3': 'T', 'X4': 'T',
                                         'X5_normal': '1', 'X5_fault': '1',
                                         'root_firing_time': '0', 'completion_firing_time': 'T'},
            'chosen_rational_witness': {'T': str(a), 'normal_history': ['t1', 't5', 't3', 't6'],
                                         'fault_history': ['t2', 't5', 't4', 't6'],
                                         'times': ['0', '1', str(a), str(a)], 'observation': ['c', str(a)]},
            'point_mass': '0 for the chosen exact continuous-clock values; not the mass of the common interval',
            'limitations': ['fixed topology and one timing configuration only',
                            'independent algebraic feasibility; model legality and formal signing remain separate']}
