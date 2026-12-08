"""Independent replay for raw A2 continuous probability evidence."""
from fractions import Fraction as F

from .pc_parallel_v5 import risk_cells
from .pq_parallel_v5 import TIMING


def compare_metrics(subject, reference):
    out = {'Pe': subject['pe']['exact'], 'Gamma': subject['gamma']['exact'], 'a_P': subject['a_p'],
           'v_P': subject['verdict'], 'v_c': subject['evidence']['timed_tree']['v_c']}
    if any(F(value) != F(reference[key]) for key, value in out.items()):
        raise ValueError(f'risk metrics differ: {out}')
    return out


def coefficients(raw):
    if len(raw) > 2:
        raise ValueError('higher-order archive density')
    return tuple([*map(F, raw), *([F(0)] * (2 - len(raw)))])


def compare_ruled(subject, law, spec):
    engine = subject['evidence']['engine']
    window = engine['joint_window']
    q = law['q']
    if (window['status'] != 'EXACT' or window['B_d'] != TIMING['B_d'] or engine['atoms']
            or any(F(value) for value in window['unresolved_mass'].values())
            or window['word_mass'] != {'': {h: [mass, mass] for h, mass in zip(('H0', 'H1'), q)}}):
        raise ValueError('archived ruled-window mass, atoms, or external word differ')
    pieces = [[], []]
    for leaf in window['leaves']:
        if leaf['status'] != 'EXACT' or F(leaf['unresolved_mass']):
            raise ValueError('archived ruled-window leaf is unresolved')
        for row in leaf['words']:
            if row['word'] != '':
                raise ValueError('archived ruled-window word differs')
            pieces[leaf['hypothesis']].extend((F(lo), F(hi), coefficients(poly))
                                             for lo, hi, poly in row['pieces'])
    cuts = sorted({*(F(cut) for piece in law['P_Q_density_pieces'] for cut in piece['interval']),
                   *(cut for group in pieces for lo, hi, _ in group for cut in (lo, hi))})
    for lo, hi in zip(cuts, cuts[1:]):
        mid = (lo + hi) / 2
        [piece] = [piece for piece in law['P_Q_density_pieces']
                   if F(piece['interval'][0]) < mid < F(piece['interval'][1])]
        actual = [tuple(sum((poly[d] for left, right, poly in group if left < mid < right), F(0))
                        for d in (0, 1)) for group in pieces]
        if (actual != [coefficients(row) for row in piece['Q_density']]
                or [tuple(c / F(weight) for c in poly) for poly, weight in zip(actual, q)]
                != [coefficients(row) for row in piece['P_density']]):
            raise ValueError('new-time raw joint density differs from P/Q reference')
    return {'metrics': compare_metrics(subject, risk_cells(law, spec)), 'regions': len(cuts) - 1}


def certify(subject, law, spec):
    tree = subject['evidence']['timed_tree_raw']
    if (tree['v_c'], tree['a_P'], tree['frontier'], tree['B_d'], tree['horizon']) != (1, 1, [], '1', '7'):
        raise ValueError('expected closed first-completion tree on the frozen horizon')
    expected_q = {h:[F(weight)] * 2 for h, weight in zip(('H0','H1'), law['q'])}
    for record in (tree['q'], subject['evidence']['frozen']['q']):
        if {h:list(map(F, bounds)) for h,bounds in record.items()} != expected_q:
            raise ValueError('declared hypothesis masses differ from independent P/Q')
    if F(tree['mass']['leaf']) != 1 or F(tree['mass']['frontier']) != 0:
        raise ValueError('declared timed-tree mass differs from independent P/Q')
    leaves = {leaf['index']: leaf for leaf in tree['leaves'] if F(leaf['mass'])}
    windows = subject['evidence']['engine']['joint_window']['leaves']
    if len(windows) != len(leaves) or {window['leaf'] for window in windows} != set(leaves):
        raise ValueError('window densities do not partition the positive first-completion leaves')
    classes = [F(0), F(0)]
    for window in windows:
        leaf = leaves[window['leaf']]
        h = leaf['hypothesis']
        history = leaf['history']
        if (h not in (0, 1) or len(history) != 4 or history[0] != ('t1', 't2')[h]
                or set(history[1:3]) != {('t3', 't4')[h], 't5'} or history[-1] != 't6'
                or not leaf['completed'] or leaf['termination'] != 'z_c'
                or leaf['first_fault_time'] != ({} if h else None)
                or leaf['fault_before_completion'] != bool(h)
                or leaf['h1_window'] != ('H0_for_window', 'H1')[h]
                or leaf['b_c_status'] != ('not_applicable', 'satisfied')[h]
                or window['hypothesis'] != h or window['completion_time'] != leaf['completion_time']
                or F(window['leaf_mass']) != F(leaf['mass'])):
            raise ValueError('observed density is not bound to the expected timed history')
        if h and list(map(F, leaf['b_c_delay']))[1] > 5:
            raise ValueError('faulted leaf exceeds Bc')
        classes[h] += F(leaf['mass'])
        leaf_integral = F(0)
        for word in window['words']:
            mass = F(0)
            for lo, hi, coefficients in word['pieces']:
                a, b = F(lo), F(hi)
                low, high = map(F, law[f'support_H{h}'])
                if not low <= a < b <= high:
                    raise ValueError('density interval outside independent support')
                mass += sum(F(c) * (b**i-a**i)/i for i, c in enumerate(coefficients, 1))
            if mass != F(word['mass']):
                raise ValueError('word mass differs from its raw integral')
            leaf_integral += mass
        if leaf_integral != F(leaf['mass']):
            raise ValueError('window integrals do not conserve timed leaf mass')
    if classes != list(map(F, law['q'])):
        raise ValueError('hypothesis mass differs')
    return compare_ruled(subject, law, spec)
