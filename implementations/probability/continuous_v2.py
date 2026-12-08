"""Exact continuous-probability engine: V12/V13 through real LSTPN networks.

Candidate engineering evidence, not a signed or independently verified
certificate (execution_contract_v2.md section 2.2).  This module propagates
the frozen F1/F2 parallel-task LSTPNs (frozen TeX
``baseline_readonly/example_revised_theory_v2_theory_round6_candidate.tex``
SHA-256 a4196145...174c5a, lines 976-1006 and 2160-2228; F2 density from
execution contract section 7.3) as exact rational path events over joint
sample boxes and computes the Q1 continuous-observation quantities
(Pe*, Gamma_delta, q, a_P, v_c, v_P) through the real net semantics:

* immediate conflicts are normalized over ALL enabled immediate transitions
  (frozen TeX line 1734), never by exact-input-arc matching;
* uniform and piecewise-polynomial timed transitions draw one independent
  sample coordinate per new enabling; a persistent clock keeps its sampled
  absolute deadline and is never resampled while it stays enabled (frozen
  TeX lines 1736-1754); the fired transition is resampled if re-enabled;
* time competitions are resolved by CONSTRAINT-ALIGNED splitting: the sample
  box is cut exactly at the winner hyperplanes ``x_winner <= x_loser`` whose
  masses are exact one-dimensional polynomial integrals over the joint box,
  so rational boundaries terminate exactly.  There is no midpoint bisection
  and no geometrically shrinking frontier on diagonal competition faces;
* completion-time pushforwards are exact piecewise-polynomial densities
  obtained by slicing the path-event region at the completion coordinate;
* the diagnostic stage splits the observation axis at every decision
  hyperplane (Bayes posterior = 1/2 boundary, posterior = delta and
  posterior = 1-delta reliability boundaries, and all density breakpoints)
  using exact rational root isolation (Sturm root counts plus the rational
  root theorem), so every reported boundary -- including the F2 reliability
  threshold root y = 10/3 -- is an exact rational number and the reported
  Pe/Gamma are exact rationals whenever the whole history is resolved.

Honesty boundaries (everything outside the exact fragment is explicit
frontier or interval fallback, never a silent numeric guess):

* winner events whose deadlines are not single sample coordinates, regions
  accumulating two or more non-axis constraints, and completion times that
  are not a single coordinate or a constant are returned as frontier with
  exact rational mass (the mass ledger is always exact; only the observation
  pushforward may be unresolved);
* polynomial densities are accepted only with exact nonnegativity
  certificates (degree <= 2 per piece); higher degrees are UNSUPPORTED;
* a decision equation whose roots in a cell are not all rational leaves that
  cell unresolved and Pe/Gamma fall back to validated enclosures (never to
  floating point);
* any propagation frontier, missing fault-window bound, or mismatch between
  path-fault and window-fault classification gates applicability: a_P =
  bottom, v_P = None, q uses [0, 1] and diagnostic bounds are trivial;
* a positive-mass complete history can disprove universal bounded completion;
  proving it requires support-layer coverage including zero-measure histories.
  Every zero-measure competition boundary (an exact winner fraction of 0) is
  recorded as a record-level zero-mass boundary leaf (mass '0', reason
  'zero_mass_competition_boundary', ``not_a_probabilistic_witness``: it never
  enters Pe/Gamma/q), and its pairwise tie faces are explored over their
  WHOLE region by the exact partition from
  ``support_check._explore_face_split`` (pivot equality elimination, exact
  rational hyperplane cuts, child volumes summing to the parent volume; a
  violation verdict requires a certified rational face point replayed under
  the exact timed semantics).  Every terminal node records the affine
  first-fault and completion times of its path, and their exact rational
  bounds over the terminal region classify H1/H0-for-window membership
  (H_psi inclusive at hi == H_psi) and the B_c bound.  A faulted completion
  beyond B_c inside H1 is a face violation with the face point, first-fault
  time, completion time and B_c in the witness; a faulted noncompletion
  termination violates only inside H1; a terminal whose fault window or
  completion delay straddles its boundary, or a face whose fault window
  crosses H_psi between faulted terminals, is UNRESOLVED, never clean.  The
  coarse tie-walk is a violation-only fallback and can never upgrade an
  unresolved exact partition.  v_c composes three conditions: 0 on any
  positive-mass H1 violation or any certified H1-window face violation; 1
  only when every positive-mass leaf is clean, every tie face is proven
  clean and nothing is pending (frontier, unresolved window/B_c status,
  unresolved face, validity); bottom otherwise;
* with B_d > 0 the frozen z_c leaf is recorded FIRST and an independent
  post-completion observation window is then propagated over the closed
  interval [tau_c, min{tau_c+B_d, horizon}] (persistent clocks keep their
  sampled deadlines; events at exactly tau_c+B_d or the horizon are
  in-window).  Window events never change the fault hypothesis, the
  first-completion time or the B_c/v_c verdict; they refine the observation
  record and may therefore move the conditional distribution, Pe and Gamma.
  B_d = 0 is the plain first-completion truncation and produces leaves
  byte-identical to a run with the window channel absent;
* no release, approval or signature field is produced anywhere.

Wire ``e4-continuous/v2`` (all keys mandatory, extras rejected)::

    request = {
      'model': {'initial': {place: int}, 'transitions': [
          {'id', 'pre', 'post', 'label',
           'kind': 'immediate', 'weight': rat, 'delay': None} |
          {'id', 'pre', 'post', 'label',
           'kind': 'uniform', 'weight': None, 'delay': [rat, rat]} |
          {'id', 'pre', 'post', 'label',
           'kind': 'poly', 'weight': None,
           'density': {'support': [rat, rat],
                       'pieces': [{'interval': [rat, rat],
                                   'coeffs': [rat, ...]}, ...]}}]},
      'task': {'fault_transitions': [id], 'completion_transitions': [id],
               'completion_markings': [marking],
               'observation': {'kind': 'completion_time_continuous'},
               'normal_termination_markings': [marking]?},
      'domain': {'wire': 'e4-continuous/v2', 'horizon': rat, 'k_bound': int,
                 'H_psi': rat?, 'B_c': rat?, 'B_d': rat?},
      'spec': {'pi0': rat, 'pi1': rat, 'epsilon': rat,
               'delta': rat, 'gamma': rat},
      'budget': {'max_nodes': int, 'max_depth': int, 'max_splits': int}}

Rationals are exact strings ("3", "10/3"); floats and booleans are rejected.
The independent analytic oracle ``oracles/independent/probability_fixture_math.py``
is never imported here; hosted tests cross-check against it as a reference.
The completion-support tie-walk is reused from ``.support_check`` (the
designated home of tie-walk enumeration, per the F1/F2 fixture truth file);
the solver still never imports the oracle, ``timed_boxes`` or ``subject``
modules directly.
"""
from fractions import Fraction as F
from itertools import combinations, product
from math import gcd

from .support_check import _explore_face, _explore_face_split
from .critical_pair import certify_critical_pair

WIRE = 'e4-continuous/v2'

# Tie-walk complexity guards for zero-measure face exploration (mirrors the
# support_check defaults; the step budget is the request's max_nodes).
_FACE_MAX_DIMS = 16
_FACE_MAX_CANDIDATES = 512


class InputError(ValueError):
    pass


class InvalidInput(ValueError):
    """Malformed or out-of-contract spec/domain gate values."""


class Unsupported(ValueError):
    """Outside the certified exact fragment; never silently approximated."""


class InternalInconsistency(AssertionError):
    """An exactness invariant failed; this is a bug, never a verdict."""


# --------------------------------------------------------------------------
# strict rationals
# --------------------------------------------------------------------------

def frac(x):
    if not isinstance(x, str):
        raise InputError('rationals must be strings')
    try:
        return F(x)
    except (ValueError, ZeroDivisionError):
        raise InputError('invalid rational')


def _keys(value, expected, where):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise InputError(where + ' has missing or unknown fields')


def _marking(x):
    if not isinstance(x, dict) or any(
            not isinstance(p, str) or not p or type(n) is not int or n <= 0
            for p, n in x.items()):
        raise InputError('marking/arcs require positive integer entries')
    return dict(x)


# --------------------------------------------------------------------------
# affine expressions: {coord_index: coeff, -1: constant}
# --------------------------------------------------------------------------

def a_add(a, b, sign=1):
    r = dict(a)
    for k, v in b.items():
        r[k] = r.get(k, F(0)) + sign * v
        if not r[k]:
            del r[k]
    return r


def a_const(expr):
    if any(k != -1 for k in expr):
        return None
    return expr.get(-1, F(0))


def a_single_coord(expr):
    """Return the coordinate index iff expr is exactly x_i (coeff 1, no const)."""
    items = [(k, v) for k, v in expr.items() if k != -1 and v]
    if expr.get(-1, F(0)) != 0 or len(items) != 1:
        return None
    i, c = items[0]
    return i if c == 1 else None


def a_eval(expr, point):
    total = expr.get(-1, F(0))
    for k, v in expr.items():
        if k != -1:
            total += v * point[k]
    return total


def solve_linear(rows, rhs, d):
    """Exact rational solve of a d x d system; None when singular."""
    a = [[F(rows[i].get(j, F(0))) for j in range(d)] + [F(rhs[i])]
         for i in range(d)]
    for col in range(d):
        piv = None
        for r in range(col, d):
            if a[r][col]:
                piv = r
                break
        if piv is None:
            return None
        a[col], a[piv] = a[piv], a[col]
        inv = 1 / a[col][col]
        a[col] = [x * inv for x in a[col]]
        for r in range(d):
            if r != col and a[r][col]:
                factor = a[r][col]
                a[r] = [x - factor * y for x, y in zip(a[r], a[col])]
    return [a[i][d] for i in range(d)]


def region_bounds(expr, box, constraints):
    """Exact (min, max) of an affine expression over box + halfspace
    constraints [(j, i)] meaning x_j <= x_i, by rational vertex enumeration.
    Returns None when the fragment does not certify the bounds."""
    d = len(box)
    if d == 0:
        c = expr.get(-1, F(0))
        return (c, c)
    if d > 5 or len(constraints) > 8:
        return None
    ineqs = []  # (coeff dict, rhs) meaning coeffs . x <= rhs
    for i, (lo, hi) in enumerate(box):
        ineqs.append(({i: F(-1)}, -lo))
        ineqs.append(({i: F(1)}, hi))
    for (j, i) in constraints:
        ineqs.append(({j: F(1), i: F(-1)}, F(0)))
    verts = []
    for subset in combinations(range(len(ineqs)), d):
        rows = [ineqs[k][0] for k in subset]
        rhs = [ineqs[k][1] for k in subset]
        sol = solve_linear(rows, rhs, d)
        if sol is None:
            continue
        ok = True
        for coeffs, r in ineqs:
            if sum((coeffs.get(j, F(0)) * sol[j] for j in range(d)), F(0)) > r:
                ok = False
                break
        if ok:
            verts.append(sol)
    if not verts:
        return None
    vals = [a_eval(expr, v) for v in verts]
    return (min(vals), max(vals))


# --------------------------------------------------------------------------
# polynomials: coefficient lists, ascending powers, Fraction coefficients
# --------------------------------------------------------------------------

def p_trim(c):
    c = list(c)
    while c and c[-1] == 0:
        c.pop()
    return c


def p_add(a, b):
    n = max(len(a), len(b))
    return p_trim([(a[i] if i < len(a) else F(0)) + (b[i] if i < len(b) else F(0))
                   for i in range(n)])


def p_sub(a, b):
    n = max(len(a), len(b))
    return p_trim([(a[i] if i < len(a) else F(0)) - (b[i] if i < len(b) else F(0))
                   for i in range(n)])


def p_scale(a, s):
    return p_trim([x * s for x in a])


def p_mul(a, b):
    if not a or not b:
        return []
    out = [F(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return p_trim(out)


def p_eval(p, x):
    total = F(0)
    for c in reversed(p):
        total = total * x + c
    return total


def p_deriv(p):
    return p_trim([i * p[i] for i in range(1, len(p))])


def p_defint(p, a, b):
    total = F(0)
    for k, c in enumerate(p):
        total += c * (b ** (k + 1) - a ** (k + 1)) / (k + 1)
    return total


def p_divmod(a, b):
    """Exact polynomial division over the rationals."""
    a, b = p_trim(a), p_trim(b)
    if not b:
        raise InternalInconsistency('polynomial division by zero')
    r = list(a)
    q = [F(0)] * max(1, len(a) - len(b) + 1)
    while r and len(r) >= len(b):
        k = len(r) - len(b)
        c = r[-1] / b[-1]
        q[k] = c
        r = p_sub(r, [F(0)] * k + [x * c for x in b])
    return p_trim(q), p_trim(r)


def _sign(x):
    return (x > 0) - (x < 0)


def sturm_count(p, a, b):
    """Number of distinct real roots of p in (a, b] (exact Sturm)."""
    p = p_trim(p)
    if not p:
        return None  # identically zero
    if len(p) == 1:
        return 0
    seq = [p, p_deriv(p)]
    while seq[-1]:
        _, r = p_divmod(seq[-2], seq[-1])
        if not r:
            break
        seq.append(p_scale(r, -1))

    def variations(x):
        signs = [s for s in (_sign(p_eval(f, x)) for f in seq) if s]
        return sum(1 for i in range(len(signs) - 1) if signs[i] != signs[i + 1])
    return variations(a) - variations(b)


def rational_roots(p, a, b):
    """All rational roots of p strictly inside (a, b), exact."""
    p = p_trim(p)
    if not p or len(p) == 1:
        return []
    lcm = 1
    for c in p:
        lcm = lcm * c.denominator // gcd(lcm, c.denominator)
    ip = [int(c * lcm) for c in p]
    k = 0
    while ip[k] == 0:
        k += 1
    core = ip[k:]

    def divisors(n):
        n = abs(n)
        ds = set()
        i = 1
        while i * i <= n:
            if n % i == 0:
                ds.add(i)
                ds.add(n // i)
            i += 1
        return ds
    cands = set()
    if k:
        cands.add(F(0))
    for num in divisors(core[0]):
        for den in divisors(core[-1]):
            cands.add(F(num, den))
            cands.add(F(-num, den))
    return sorted({c for c in cands if a < c < b and p_eval(p, c) == 0})


def cell_roots(p, a, b):
    """('exact', sorted roots) or ('unresolved', count) or
    ('identically_zero', []) for p on the open cell (a, b)."""
    p = p_trim(p)
    if not p:
        return ('identically_zero', [])
    if len(p) == 1:
        return ('exact', [])
    n = sturm_count(p, a, b)
    if p_eval(p, b) == 0:
        n -= 1  # open interval: endpoint roots are already cell boundaries
    if n == 0:
        return ('exact', [])
    r = rational_roots(p, a, b)
    if len(r) == n:
        return ('exact', r)
    return ('unresolved', n)


# --------------------------------------------------------------------------
# delay densities (uniform and piecewise polynomial)
# --------------------------------------------------------------------------

def _nonneg_certified(poly, lo, hi):
    """Exact nonnegativity certificate on [lo, hi] for degree <= 2."""
    poly = p_trim(poly)
    deg = len(poly) - 1
    if deg <= 0:
        return not poly or poly[0] >= 0
    if deg == 1:
        return p_eval(poly, lo) >= 0 and p_eval(poly, hi) >= 0
    if deg == 2:
        if p_eval(poly, lo) < 0 or p_eval(poly, hi) < 0:
            return False
        if poly[2] > 0:
            xv = -poly[1] / (2 * poly[2])
            if lo < xv < hi and p_eval(poly, xv) < 0:
                return False
        return True
    return None  # no exact certificate implemented


def parse_density(t):
    """Validate a transition's delay law; return {'support': (lo, hi),
    'pieces': [(lo, hi, poly)]} with the density integrating to exactly 1."""
    if t['kind'] == 'uniform':
        if t['weight'] is not None or not isinstance(t['delay'], list) or len(t['delay']) != 2:
            raise InputError('uniform requires two delay bounds and null weight')
        lo, hi = frac(t['delay'][0]), frac(t['delay'][1])
        if lo < 0 or lo >= hi:
            raise InputError('uniform delay needs 0 <= lo < hi')
        return {'support': (lo, hi), 'pieces': [(lo, hi, p_trim([1 / (hi - lo)]))]}
    if t['kind'] == 'poly':
        if t['weight'] is not None or t['delay'] is not None:
            raise InputError('poly requires null weight and null delay')
        d = t['density']
        _keys(d, ('support', 'pieces'), 'density')
        if not isinstance(d['support'], list) or len(d['support']) != 2:
            raise InputError('density support must be [lo, hi]')
        slo, shi = frac(d['support'][0]), frac(d['support'][1])
        if slo < 0 or slo >= shi:
            raise InputError('density support needs 0 <= lo < hi')
        if not isinstance(d['pieces'], list) or not d['pieces']:
            raise InputError('density pieces required')
        pieces = []
        cursor = slo
        total = F(0)
        for raw in d['pieces']:
            _keys(raw, ('interval', 'coeffs'), 'density piece')
            if not isinstance(raw['interval'], list) or len(raw['interval']) != 2:
                raise InputError('piece interval must be [lo, hi]')
            plo, phi = frac(raw['interval'][0]), frac(raw['interval'][1])
            if plo != cursor or plo >= phi:
                raise InputError('density pieces must tile the support contiguously')
            if not isinstance(raw['coeffs'], list) or any(not isinstance(c, str) for c in raw['coeffs']):
                raise InputError('piece coeffs must be rational strings')
            poly = p_trim([frac(c) for c in raw['coeffs']])
            cert = _nonneg_certified(poly, plo, phi)
            if cert is None:
                raise Unsupported('polynomial density piece of degree >= 3 has no exact nonnegativity certificate')
            if not cert:
                raise InputError('density piece takes negative values on its interval')
            total += p_defint(poly, plo, phi)
            pieces.append((plo, phi, poly))
            cursor = phi
        if cursor != shi:
            raise InputError('density pieces must cover the whole support')
        if total != 1:
            raise InputError('density does not integrate to exactly 1 over its support')
        return {'support': (slo, shi), 'pieces': pieces}
    raise InputError('unsupported transition kind')


def coord_mass(density, interval):
    lo, hi = interval
    total = F(0)
    for plo, phi, poly in density['pieces']:
        a, b = max(lo, plo), min(hi, phi)
        if a < b:
            total += p_defint(poly, a, b)
    return total


def cdf_pieces(density, box):
    """Pieces [(lo, hi, poly)] of y -> integral of the density over
    [box.lo, y], for y in box (box inside the support)."""
    blo, bhi = box
    out = []
    carried = F(0)
    for plo, phi, poly in density['pieces']:
        a, b = max(blo, plo), min(bhi, phi)
        if a >= b:
            continue
        anti = [F(0)]
        for k, c in enumerate(poly):
            anti.append(c / (k + 1))
        base = p_eval(anti, a)
        out.append((a, b, p_add(anti, [carried - base])))
        carried += p_defint(poly, a, b)
    return out


def cdf_pieces_extended(density, box, domain):
    """CDF over the box, extended to `domain`: 0 below the box, full box mass
    above it.  Needed because competition/slice integrals range over another
    coordinate's box."""
    dlo, dhi = domain
    blo, bhi = box
    out = []
    if dlo < blo:
        out.append((dlo, min(blo, dhi), [F(0)]))
    for a, b, p in cdf_pieces(density, box):
        lo, hi = max(a, dlo), min(b, dhi)
        if lo < hi:
            out.append((lo, hi, p))
    m = coord_mass(density, box)
    if bhi < dhi:
        out.append((max(bhi, dlo), dhi, [m]))
    return out


def multiply_piecewise(pieces_a, pieces_b):
    """Product of two piecewise polynomials over their common domain."""
    cuts = sorted({x for lo, hi, _ in list(pieces_a) + list(pieces_b) for x in (lo, hi)})
    out = []
    for a, b in zip(cuts, cuts[1:]):
        pa = next((p for lo, hi, p in pieces_a if lo <= a and b <= hi), None)
        pb = next((p for lo, hi, p in pieces_b if lo <= a and b <= hi), None)
        if pa is None or pb is None:
            continue
        prod = p_mul(pa, pb)
        if prod:
            out.append((a, b, prod))
    return out


def integrate_piecewise(pieces):
    return sum((p_defint(poly, a, b) for a, b, poly in pieces), F(0))


# --------------------------------------------------------------------------
# regions: sample box + halfspace constraints [(j, i)] meaning x_j <= x_i
# --------------------------------------------------------------------------

def two_coord_leq_mass(densities, box, k, l):
    """Exact mass of {x_k <= x_l} inside box_k x box_l (product measure)."""
    cdfs = cdf_pieces_extended(densities[k], box[k], box[l])
    prod = multiply_piecewise(list(densities[l]['pieces']), cdfs)
    total = F(0)
    for a, b, poly in prod:
        if box[l][0] <= a and b <= box[l][1]:
            total += p_defint(poly, a, b)
    return total


def region_mass(densities, box, constraints):
    """Exact region mass for the certified fragment; None outside it."""
    if not constraints:
        m = F(1)
        for i, iv in enumerate(box):
            m *= coord_mass(densities[i], iv)
        return m
    if len(constraints) == 1:
        j, i = constraints[0]
        m = F(1)
        for c, iv in enumerate(box):
            if c not in (j, i):
                m *= coord_mass(densities[c], iv)
        return m * two_coord_leq_mass(densities, box, j, i)
    return None


def slice_pieces(densities, box, constraints, j):
    """Pieces of s(y) = mass of {x in region : x_j = y} w.r.t. the product
    measure of the other coordinates, for y in box_j; None outside fragment."""
    others = [i for i in range(len(box)) if i != j]
    if not constraints:
        m = F(1)
        for i in others:
            m *= coord_mass(densities[i], box[i])
        return [(box[j][0], box[j][1], p_trim([m]))] if m else []
    if len(constraints) == 1:
        u, v = constraints[0]
        if u == j or v == j:
            k = v if u == j else u
            cdfs = cdf_pieces_extended(densities[k], box[k], box[j])
            rest = F(1)
            for i in others:
                if i != k:
                    rest *= coord_mass(densities[i], box[i])
            if not rest:
                return []
            if u == j:
                # x_j <= x_k : s(y) = Pr(x_k >= y) * rest
                m_k = coord_mass(densities[k], box[k])
                surv = [(a, b, p_sub([m_k], p)) for a, b, p in cdfs]
                return multiply_piecewise(surv, [(box[j][0], box[j][1], p_trim([rest]))])
            # x_k <= x_j : s(y) = Pr(x_k <= y) * rest
            return multiply_piecewise(cdfs, [(box[j][0], box[j][1], p_trim([rest]))])
        # constraint among the other coordinates: constant slice
        m = two_coord_leq_mass(densities, box, u, v)
        for i in others:
            if i not in (u, v):
                m *= coord_mass(densities[i], box[i])
        return [(box[j][0], box[j][1], p_trim([m]))] if m else []
    return None


def competition_fractions(densities, box, constraints, coords):
    """Exact winner fractions for a competition whose deadlines are the given
    sample coordinates (coords[tid] = coordinate index).  Returns
    {tid: Fraction} summing to exactly 1, or None outside the fragment."""
    if constraints:
        return None  # nested competitions on constrained regions: not certified
    if len(set(coords.values())) != len(coords):
        return None
    # Other independent coordinates occur in both numerator and denominator
    # and cancel; including them only in the denominator changes fractions.
    m_box = F(1)
    for i in coords.values():
        m_box *= coord_mass(densities[i], box[i])
    if not m_box:
        return None
    comp = list(coords.values())
    out = {}
    for tid, j in coords.items():
        # integrand: p_j(y) * prod_{i in comp, i != j} Pr(x_i > y), y in box_j
        prod = [(box[j][0], box[j][1], [F(1)])]
        for i in comp:
            if i == j:
                continue
            m_i = coord_mass(densities[i], box[i])
            surv = [(a, b, p_sub([m_i], p))
                    for a, b, p in cdf_pieces_extended(densities[i], box[i], box[j])]
            prod = multiply_piecewise(prod, surv)
        integrand = multiply_piecewise(list(densities[j]['pieces']), prod)
        num = F(0)
        for a, b, poly in integrand:
            if box[j][0] <= a and b <= box[j][1]:
                num += p_defint(poly, a, b)
        out[tid] = num / m_box
    if sum(out.values(), F(0)) != 1:
        raise InternalInconsistency('competition fractions do not sum to 1')
    return out


# --------------------------------------------------------------------------
# model firing machinery
# --------------------------------------------------------------------------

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


def _activate(ts, densities, state, mid, fired=None):
    """Add one independent coordinate per newly enabled timed transition;
    persistent clocks keep their sampled absolute deadline."""
    old = state['clocks']
    clocks = {}
    for t in ts:
        if t['kind'] not in ('uniform', 'poly') or not enabled(state['m'], t):
            continue
        tid = t['id']
        if tid != fired and tid in old and enabled(mid, t):
            clocks[tid] = old[tid]
        else:
            i = len(state['box'])
            state['box'].append(densities[tid]['support'])
            clocks[tid] = a_add(state['time'], {i: F(1)})
            state['coord_density'].append(tid)
    state['clocks'] = clocks


# --------------------------------------------------------------------------
# structural completion-boundary validity pass (ruling A parity)
# --------------------------------------------------------------------------

def _structural_violations(ts, initial, cm, completions, k_bound, max_nodes, max_depth):
    from collections import deque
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


def _confirm_violation(ts, densities, by_id, initial, violation, max_splits):
    """Schedule-confirm one structural violation candidate by interval
    refinement of the sample box (feasibility search only, never mass)."""
    source, target, _mid_v, _after_v, sequence = violation
    state = {'m': dict(initial), 'time': {}, 'clocks': {}, 'box': [],
             'coord_density': [], 'constraints': [], 'splits': 0}
    _activate(ts, densities, state, {})

    def phase2(current, target_t):
        stack = [current]
        while stack:
            s = stack.pop()
            if any(x['kind'] == 'immediate' and enabled(s['m'], x) for x in ts):
                continue  # enabled immediates preempt every timed transition
            cands = [x for x in ts if x['kind'] in ('uniform', 'poly') and enabled(s['m'], x)]
            winners = []
            for t in cands:
                ok = True
                for u in cands:
                    if u is t:
                        continue
                    b = region_bounds(a_add(s['clocks'][t['id']], s['clocks'][u['id']], -1),
                                      s['box'], s['constraints'])
                    if b is None or b[1] > 0:
                        ok = False
                        break
                if ok:
                    winners.append(t)
            if len(winners) == 1:
                if winners[0]['id'] == target_t['id']:
                    return 'won', s
                continue  # target loses on this sub-box
            if not s['box'] or s['splits'] >= max_splits:
                return 'undecided', None
            i = max(range(len(s['box'])),
                    key=lambda j: s['box'][j][1] - s['box'][j][0])
            a, b = s['box'][i]
            c = (a + b) / 2
            for interval in ((a, c), (c, b)):
                child = dict(s, box=list(s['box']), clocks=dict(s['clocks']),
                             coord_density=list(s['coord_density']),
                             constraints=list(s['constraints']),
                             splits=s['splits'] + 1)
                child['box'][i] = interval
                stack.append(child)
        return 'lost', None

    for tid in sequence[:-1]:
        t = by_id[tid]
        if t['kind'] == 'immediate':
            if not any(x['kind'] == 'immediate' and enabled(state['m'], x) for x in ts):
                return 'infeasible', None  # defensive; the structural path guarantees it
            mid, m2 = fire(state['m'], t)
            state['m'] = m2
            _activate(ts, densities, state, mid, tid)
            continue
        status, won = phase2(state, t)
        if status != 'won':
            return ('infeasible', None) if status == 'lost' else ('undecided', None)
        when = won['clocks'][tid]
        mid, m2 = fire(won['m'], t)
        won['m'] = m2
        won['time'] = dict(when)
        _activate(ts, densities, won, mid, tid)
        state = won
    if tuple(sorted(state['m'].items())) != tuple(sorted(source.items())):
        return 'infeasible', None  # defensive: path simulation diverged
    if target['kind'] == 'immediate':
        if not any(x['kind'] == 'immediate' and enabled(state['m'], x) for x in ts):
            return 'infeasible', None
    else:
        if any(x['kind'] == 'immediate' and enabled(state['m'], x) for x in ts):
            return 'infeasible', None
        status, won = phase2(state, target)
        if status != 'won':
            return ('infeasible', None) if status == 'lost' else ('undecided', None)
        state = won
    mid, after = fire(state['m'], target)
    witness = {'kind': 'completion_boundary_biconditional',
               'sequence': list(sequence), 'transition': target['id'],
               'source_marking': dict(state['m']), 'middle_marking': mid,
               'after_marking': after,
               'sample_box': [[str(a), str(b)] for a, b in state['box']],
               'ruling': 'reports/v2_evidence/theory_ruling_boundary_20261202.md'}
    return 'confirmed', witness


def _validity_pass(ts, densities, initial, cm, completions, k_bound, budget):
    violations, complete = _structural_violations(
        ts, initial, cm, completions, k_bound, budget['max_nodes'], budget['max_depth'])
    infeasible = undecided = 0
    by_id = {t['id']: t for t in ts}
    for violation in violations[:budget['max_nodes']]:
        status, witness = _confirm_violation(ts, densities, by_id, initial,
                                             violation, budget['max_splits'])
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
        '(%d infeasible, %d undecided, %d untried)'
        % (len(violations), infeasible, undecided,
           max(0, len(violations) - budget['max_nodes'])))


# --------------------------------------------------------------------------
# frozen three-way decision priority (TeX eq:probability-verdict-priority)
# --------------------------------------------------------------------------

def _pe_upper_with_unresolved(pe_hi, pi0, pi1, u0, q0, u1, q1):
    """Validated Pe upper bound when ``u0``/``u1`` observation mass is
    unresolved (unbinned) in each hypothesis.

    The resolved part contributes at most ``pe_hi``.  Unresolved H0 mass can
    raise ``min(pi0 P0(Y), pi1 P1(Y))`` on observation bins where H1
    dominates, and unresolved H1 mass can raise it on different bins where H0
    dominates; the two share terms therefore ADD.  ``max(...)`` would account
    for only one side and can under-estimate the true error (two unresolved
    regions carrying their mass in different hypotheses).  The sum is capped
    by the trivial bound ``min(pi0, pi1)``.
    """
    return min(min(pi0, pi1), pe_hi + pi0 * u0 / q0 + pi1 * u1 / q1)


def decide_verdict(a_p, v_c, pe_lo, pe_hi, ga_lo, ga_hi, epsilon, gamma):
    """Frozen priority with validated intervals; v_P is None iff a_P != 1."""
    if a_p != 1:
        return None
    if v_c == 0 or pe_lo > epsilon or ga_hi < gamma:
        return 0
    if v_c == 1 and pe_hi <= epsilon and ga_lo >= gamma:
        return 1
    return '⊥'


# --------------------------------------------------------------------------
# H_psi window classification and endpoint closure analysis (frozen TeX
# modifications for exact path-event propagation)
# --------------------------------------------------------------------------

def compute_first_fault_time(leaf):
    """Extract first_fault_time affine expression from a completed leaf.
    
    Returns the affine expression representing the first fault trigger time,
    or None if no fault occurred on the path.
    
    Type signature: leaf: dict -> Affine | None
    where Affine = {coord_index: Fraction, -1: Fraction}
    """
    if not leaf['fault_before_completion']:
        return None
    f_expr = _decode_affine(leaf['first_fault_time'])
    return f_expr


def _classify_by_window(leaves, h_psi):
    """Classify completed leaves by first_fault_time vs H_psi window.
    
    Returns {'H1': [...], 'H0_for_window': [...], 'UNRESOLVED': [...]},
    where each list contains leaves with positive mass in that category.
    
    - H1: first_fault_time < H_psi (fault within window)
    - H0_for_window: no fault, or first_fault_time > H_psi (fault outside window)
    - UNRESOLVED: first_fault_time straddles H_psi or bounds not certified
    
    Type signature: leaves: [dict], h_psi: Fraction | None 
                    -> dict[str, [dict]]
    """
    groups = {'H1': [], 'H0_for_window': [], 'UNRESOLVED': []}
    
    if h_psi is None:
        return groups
    
    for x in leaves:
        m = F(x['mass'])
        if m == 0:
            continue
        
        faulted = x['fault_before_completion']
        if not faulted:
            groups['H0_for_window'].append(x)
            continue
        
        f_expr = compute_first_fault_time(x)
        if f_expr is None:
            groups['UNRESOLVED'].append(x)
            continue
        
        box = [(F(a), F(b)) for a, b in x['box']]
        cons = [tuple(c) for c in x['constraints']]
        b = region_bounds(f_expr, box, cons)
        
        if b is None:
            groups['UNRESOLVED'].append(x)
        elif b[1] <= h_psi:
            # Entire region has first_fault_time <= H_psi
            groups['H1'].append(x)
        elif b[0] > h_psi:
            # Entire region has first_fault_time > H_psi
            groups['H0_for_window'].append(x)
        else:
            # Straddles: first_fault_time within [b[0], b[1]] crosses H_psi
            groups['UNRESOLVED'].append(x)
    
    return groups


def _analyze_endpoint_closure(ts, densities, by_id, initial, state, b_c):
    """Check whether the endpoint zone (completion_time == B_c) supports
    a reachable path from initial to a legal completion marking.
    
    Returns True if closure succeeds, False if demonstrated infeasible,
    None if undecided (requires interval refinement or deeper analysis).
    
    Type signature: ts: [Transition], densities: dict, by_id: dict,
                    initial: Marking, state: dict, b_c: Fraction
                    -> bool | None
    
    Implements frozen TeX line 842 endpoint closure rule.
    """
    # Check if state is reachable with completion_time == B_c
    delay = a_add(_decode_affine(state.get('time_affine')), 
                  compute_first_fault_time(state) or {}, -1)
    box = [(F(a), F(b)) for a, b in state['box']]
    cons = [tuple(c) for c in state['constraints']]
    
    b = region_bounds(delay, box, cons)
    if b is None:
        return None  # undecided: bounds not certified
    
    # Check if completion_time == B_c is in the closure of the region
    if b[0] > b_c or b[1] < b_c:
        return False  # endpoint not in closure
    
    # Check if any reachable completion marking exists that supports the endpoint
    # This is a structural check: does the state's marking lead to completion?
    m = state.get('marking', {})
    cm = state.get('completion_markings', [])
    if any(m == c for c in cm):
        return True  # State is already in a completion marking
    
    # For now, we return None to signal that deeper schedule analysis is needed
    # (which the propagator's interval refinement can provide)
    return None


# --------------------------------------------------------------------------
# zero-measure competition boundaries: full-region tie-face support analysis
# --------------------------------------------------------------------------

def _support_ctx(ts, densities, initial, cm, nm, faults, completions, horizon):
    """Adapt the continuous model to the support_check tie-walk context.

    Timed transitions (uniform AND poly) are represented as pseudo-uniforms
    over their declared support interval: the support layer asks existence
    questions over the sample box, where only the interval matters, never the
    density shape (the density enters only through the exact mass fractions,
    which the engine has already computed before a boundary is analysed)."""
    s_ts = []
    for t in ts:
        if t['kind'] == 'immediate':
            s_ts.append({'id': t['id'], 'pre': dict(t['pre']),
                         'post': dict(t['post']), 'kind': 'immediate',
                         'w': t['w']})
        else:
            lo, hi = densities[t['id']]['support']
            s_ts.append({'id': t['id'], 'pre': dict(t['pre']),
                         'post': dict(t['post']), 'kind': 'uniform',
                         'lo': lo, 'hi': hi})
    return {'ts': s_ts, 'by_id': {t['id']: t for t in s_ts},
            'initial': dict(initial), 'cm': [dict(m) for m in cm],
            'nm': [dict(m) for m in nm], 'faults': set(faults),
            'completions': set(completions), 'horizon': horizon, 'cuts': []}


def _boundary_window(s, h_psi):
    """H_psi window class of a boundary parent's first fault (same rule as
    _classify_by_window); None when the parent path is not faulted."""
    if not s['fault']:
        return None
    f_expr = s['first_fault_time']
    if f_expr is None:
        return 'UNRESOLVED'
    b = region_bounds(f_expr, s['box'], s['constraints'])
    if b is None:
        return 'UNRESOLVED'
    if b[1] <= h_psi:
        return 'H1'
    if b[0] > h_psi:
        return 'H0_for_window'
    return 'UNRESOLVED'


def _analyze_zero_mass_boundary(support_ctx, s, t_zero, competitors, h_psi, b_c,
                                face_budget, max_steps):
    """Explore every pairwise tie face of a zero-measure competition winner
    over its whole region and classify the boundary for v_c.

    Preferred path: ``support_check._explore_face_split`` (exact partition,
    child volumes sum to the parent volume).  Every terminal node records the
    affine first-fault time and completion time of its path; their exact
    rational bounds over the terminal region give the H1/H0-for-window
    membership (H_psi inclusive at hi == H_psi) and the bounded-completion
    classification against B_c.  A faulted z_c completion whose delay exceeds
    B_c inside the H1 window is a violation with a concrete rational face
    point, the first-fault time, the completion time and B_c in the witness;
    a faulted noncompletion termination is a violation only inside H1; a
    terminal whose fault window or completion delay straddles its boundary is
    UNRESOLVED and never clean.

    The coarse ``_explore_face`` walk is a fallback ONLY for finding a
    violation witness: it carries no terminal window/B_c classification, so
    its clean sweep can never upgrade an unresolved exact partition.

    A zero-measure winner region is covered by the union of its pairwise tie
    faces: on a measure-zero closed region every point attains at least one
    deadline equality (a strict inequality would persist on a neighbourhood
    of positive measure).  A certified violation on any face therefore
    settles the whole boundary.

    Status mapping (v_c is a support-layer universal property gated to the
    H1 window, exactly like positive-mass leaves):
      any face violated                             -> 'violated' (v_c = 0)
      any face unresolved                            -> 'unresolved' (v_c = bottom)
      every faulted terminal in H0_for_window        -> 'observation_only'
      every face clean over its whole region         -> 'clean'
    """
    faces = []
    face_status = 'clean'
    terminals = []
    for u in competitors:
        diff = a_add(s['clocks'][t_zero['id']], s['clocks'][u['id']], -1)
        constant = a_const(diff)
        if constant is not None and constant != 0:
            # Empty tie face: the deadlines can never tie.  The walk would
            # explore the whole box and could only downgrade to unresolved,
            # so the empty face is filtered out before reuse.
            faces.append({'face_with': u['id'], 'verdict': 'infeasible',
                          'equality': {str(k): str(v)
                                       for k, v in sorted(diff.items())},
                          'reason': 'constant nonzero deadline difference; '
                                    'tie face is empty'})
            continue
        face = {'winner': u['id'], 'loser': t_zero['id'], 'diff': diff,
                'box': [tuple(iv) for iv in s['box']],
                'clocks': {k: dict(v) for k, v in s['clocks'].items()},
                'time': dict(s['time']), 'marking': dict(s['m']),
                'fault': s['fault'], 'done': s['done'],
                # First-fault affine time already fixed on the parent path;
                # the face explorer carries it to every terminal region.
                'first_fault': (dict(s['first_fault_time'])
                                if s['first_fault_time'] is not None else None),
                'history': list(s['history'])}
        tree = None
        try:
            # Preferred: exact partition with per-terminal H_psi/B_c
            # classification and completion-delay witnesses.
            verdict, payload, tree = _explore_face_split(
                support_ctx, face, face_budget, max_steps, _FACE_MAX_DIMS,
                h_psi, b_c)
        except (InputError, KeyError, TypeError, ValueError,
                ZeroDivisionError) as exc:
            verdict, payload, tree = 'unresolved', {'reason': str(exc)}, None
        if verdict == 'unresolved':
            # Coarse fallback exists ONLY to look for a violation witness: a
            # clean coarse sweep has no H_psi/B_c terminal classification and
            # must never upgrade the exact partition's unresolved verdict to
            # clean.
            try:
                cverdict, cpayload = _explore_face(support_ctx, face, face_budget,
                                                   max_steps, _FACE_MAX_DIMS,
                                                   _FACE_MAX_CANDIDATES)
            except (InputError, KeyError, TypeError, ValueError,
                    ZeroDivisionError) as exc:
                cverdict, cpayload = 'unresolved', {'reason': str(exc)}
            if cverdict == 'violated':
                verdict, payload = 'violated', cpayload
        entry = {'face_with': u['id'], 'verdict': verdict,
                 'equality': {str(k): str(v) for k, v in sorted(diff.items())}}
        if tree is not None:
            entry['terminal_analysis'] = _tree_terminals(tree)
            entry['split_tree'] = tree
            terminals.extend(entry['terminal_analysis'])
        if verdict == 'violated':
            entry['witness'] = payload
            face_status = 'violated'
        elif verdict == 'unresolved':
            entry['detail'] = payload
            if face_status != 'violated':
                face_status = 'unresolved'
        faces.append(entry)
    window = _boundary_window(s, h_psi)
    if face_status == 'violated':
        status = 'violated'
    elif face_status == 'unresolved':
        status = 'unresolved'
    else:
        faulted = [t for t in terminals if t.get('faulted')]
        if faulted and all(t.get('h1_window') == 'H0_for_window' for t in faulted):
            # Post-window faults are observation-only on positive-mass leaves;
            # the same boundary semantics applies to zero-measure faces.
            status = 'observation_only'
        else:
            status = 'clean'
    return {'boundary_transition': t_zero['id'], 'status': status,
            'h1_window': window, 'faces': faces, 'terminals': terminals}


def _replay_run(ts, initial, cm, faults, completions, run):
    """Structural replay of one recorded run against the request net.

    Every transition must exist, be enabled in sequence, respect the
    completion boundary, and reproduce the recorded marking and the recorded
    fault/completion flags.  Timing is not re-derived here: the timed point
    evidence for a zero-mass face is the witness's certified rational point;
    this replay establishes that the run is a real path of the net.
    """
    if not isinstance(run, dict) or not isinstance(run.get('history'), list):
        return False
    by_id = {t['id']: t for t in ts}
    m = dict(initial)
    fault = False
    done = False
    for tid in run['history']:
        t = by_id.get(tid)
        if t is None or done or not enabled(m, t):
            return False
        mid, m2 = fire(m, t)
        if not done and ((tid in completions) != (m2 in cm)):
            return False
        fault = fault or ((not done) and tid in faults)
        done = done or tid in completions
        m = m2
    if run.get('marking') is not None and dict(run['marking']) != m:
        return False
    if 'fault' in run and bool(run['fault']) != fault:
        return False
    if 'completed' in run and bool(run['completed']) != done:
        return False
    return True


def _fault_before_completion(history, faults, completions):
    """True iff the run's first fault transition precedes its completion.

    The structural replay already rejects a history whose recorded fault flag
    disagrees with it; this is the explicit ordering check that the fault is
    recorded before completion.  It is a structural index comparison; the
    timed binding is certified separately from ``firing_times``.
    """
    first_fault = first_completion = None
    for index, tid in enumerate(history):
        if first_completion is None and tid in completions:
            first_completion = index
        if first_fault is None and tid in faults:
            first_fault = index
    if first_fault is None or first_completion is None:
        return False
    return first_fault < first_completion


def _run_candidate(run):
    """Fields required to evaluate a recorded run; None when unevaluable.

    A run without explicit boolean ``fault`` and ``completed`` flags cannot be
    evaluated at all, so the certificate counts it as missing instead of
    inferring a default.
    """
    if not isinstance(run, dict) or not isinstance(run.get('history'), list):
        return None
    if not isinstance(run.get('fault'), bool):
        return None
    if not isinstance(run.get('completed'), bool):
        return None
    times = run.get('firing_times')
    if times is not None and not isinstance(times, list):
        times = None
    return {'history': list(run['history']), 'fault': run['fault'],
            'completed': run['completed'],
            'firing_times': list(times) if times else None}


def _observation_bin(observation):
    """Evaluable shared observation bin, else None.

    Requires a non-empty ``kind``, a non-empty location (``at`` for atoms and
    interval bins, ``interval`` for continuous bins) and strictly positive
    class_mass under both hypotheses.  A missing field is unevaluable and
    therefore counts as missing, never as a pass.
    """
    if not isinstance(observation, dict):
        return None
    kind = observation.get('kind')
    if not isinstance(kind, str) or not kind.strip():
        return None
    at = observation.get('at')
    interval = observation.get('interval')
    at_ok = at is not None and str(at).strip() != ''
    interval_ok = (isinstance(interval, (list, tuple)) and len(interval) == 2
                   and all(x is not None and str(x).strip() != ''
                           for x in interval))
    if not (at_ok or interval_ok):
        return None
    raw = observation.get('class_mass')
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    try:
        mass = [F(x) for x in raw]
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if not (mass[0] > 0 and mass[1] > 0):
        return None
    return {'kind': kind,
            'at': at if at_ok else None,
            'interval': list(interval) if interval_ok else None,
            'class_mass': [str(mass[0]), str(mass[1])]}


def _completion_instant(entry):
    """Normalize one completion-time entry for exact comparison.

    A concrete rational (a witness point evaluation, e.g. ``"3"``) is
    normalized to its Fraction so equivalent spellings compare equal.  An
    affine encoding (a leaf's symbolic firing time, e.g. ``{"0": "1"}``)
    stays symbolic: symbolic entries only compare equal to the identical
    symbolic form, and never to a concrete instant.
    """
    if isinstance(entry, dict):
        return ('expr', '|'.join('%s=%s' % (k, entry[k])
                                  for k in sorted(entry, key=str)))
    try:
        return ('value', F(str(entry)))
    except (TypeError, ValueError, ZeroDivisionError):
        return ('raw', str(entry))


def _run_timing(run, faults):
    """Concrete per-step instants and first-fault instant of a recorded run.

    Returns None unless every step carries a concrete rational firing time of
    the same length as the history.  Symbolic/affine entries are unevaluable
    here: the certificate binds concrete runs, never regions.
    """
    history = run.get('history') or []
    times = run.get('firing_times')
    if not times or len(times) != len(history):
        return None
    instants = []
    for entry in times:
        norm = _completion_instant(entry)
        if norm[0] != 'value':
            return None
        instants.append(norm[1])
    first_fault = None
    for index, tid in enumerate(history):
        if tid in faults:
            first_fault = instants[index]
            break
    return {'instants': instants,
            'completion': instants[-1] if instants else None,
            'first_fault': first_fault}


def _window_class(faulted, first_fault, h_psi):
    """H0/H1 class of one concrete run from its own first-fault instant.

    Boundary inclusive at H_psi (``first_fault <= H_psi`` is H1), matching
    ``_classify_by_window`` and ``_window_bounds``.  A faulted run with no
    concrete first-fault instant or no H_psi is unevaluable (None), never
    guessed.
    """
    if not faulted:
        return 'H0'
    if first_fault is None or h_psi is None:
        return None
    return 'H1' if first_fault <= h_psi else 'H0_for_window'


def _class_agrees(declared, computed):
    """A declared class may be absent, but if present it must agree."""
    if declared is None:
        return True
    if not isinstance(declared, str) or not declared.strip():
        return False
    declared = declared.strip()
    if computed == 'H0':
        return declared in ('H0', 'H0_for_window')
    return declared == computed


def _observation_membership(observation, instant):
    """'in' | 'out' | 'unavailable' for one concrete completion instant.

    Continuous bins are closed intervals ``[a, b]``.  An atom ``time:<q>``
    (optionally refined by ``|word``) is an exact instant.  Anything else is
    unevaluable and must not be counted as a match.
    """
    if observation is None or instant is None:
        return 'unavailable'
    kind = observation.get('kind')
    if kind == 'continuous':
        interval = observation.get('interval')
        if not isinstance(interval, (list, tuple)) or len(interval) != 2:
            return 'unavailable'
        try:
            lo, hi = F(str(interval[0])), F(str(interval[1]))
        except (TypeError, ValueError, ZeroDivisionError):
            return 'unavailable'
        return 'in' if lo <= instant <= hi else 'out'
    if kind == 'atom':
        at = observation.get('at')
        if not isinstance(at, str) or not at.startswith('time:'):
            return 'unavailable'
        try:
            exact = F(at[len('time:'):].split('|', 1)[0])
        except (TypeError, ValueError, ZeroDivisionError):
            return 'unavailable'
        return 'in' if exact == instant else 'out'
    return 'unavailable'


def _bc_status(first_fault, completion, b_c):
    """(status, delay) for the frozen bounded-postfault-completion rule."""
    if first_fault is None or completion is None or b_c is None:
        return None, None
    delay = completion - first_fault
    return ('satisfied' if 0 <= delay <= b_c else 'violation'), delay


def _note_missing(record, name):
    if name not in record['missing']:
        record['missing'].append(name)


def _critical_pair_certificate(ts, initial, cm, faults, completions,
                               normal_run, faulty_run, observation=None,
                               h_psi=None, b_c=None, b_d='0', horizon=None,
                               mass=None):
    """Compatibility entry for the pre-v5 unit tests.

    The certificate itself is :func:`critical_pair.certify_critical_pair`:
    both histories are replayed with exact rational firing times and the
    coupled feasibility is decided by an exact DBM.  ``observation`` is only
    a protocol hint (continuous interval / atom instant); the observation
    value compared is derived from each run, never supplied here.
    """
    protocol = _legacy_observation_protocol(observation)
    return certify_critical_pair(
        ts, initial, cm, faults, completions, normal_run, faulty_run,
        protocol=protocol, h_psi=h_psi, b_c=b_c, b_d=b_d,
        horizon=horizon, mass=mass, observation_hint=observation)


def _legacy_observation_protocol(observation):
    if isinstance(observation, dict):
        at = observation.get('at')
        if observation.get('kind') == 'atom' or (
                isinstance(at, str) and at.startswith('time:')):
            return {'kind': 'atom', 'at': at}
    return {'kind': 'completion_time_continuous'}


def _leaf_sample_point(box, constraints):
    """One concrete, strictly interior point of a leaf region, else None.

    ``constraints`` are ``(j, i)`` halfspaces meaning ``x_j < x_i`` (the
    winner fired strictly before every loser).  The midpoint is preferred;
    when it violates a constraint the search falls back to a small rational
    grid strictly inside the box, so a positive-mass leaf is instantiated by
    an actual run rather than by its boundary.
    """
    d = len(box)
    if d == 0:
        return {}
    mid = {i: (box[i][0] + box[i][1]) / 2 for i in range(d)}

    def ok(p):
        return (all(box[i][0] < p[i] < box[i][1] for i in range(d))
                and all(p[j] < p[i] for j, i in constraints))

    cands = [mid]
    if d <= 5:
        steps = [F(1, 8), F(1, 4), F(3, 8), F(1, 2), F(5, 8), F(3, 4), F(7, 8)]
        axes = [[box[i][0] + (box[i][1] - box[i][0]) * f for f in steps]
                for i in range(d)]
        # Cartesian product is bounded by 7**5 = 16807; keep it small.
        for combo in product(*axes):
            cands.append(dict(enumerate(combo)))
    for p in cands:
        if ok(p):
            return p
    return None


def _leaf_concrete_times(leaf):
    """Evaluate a positive leaf's per-step firing times at one concrete run.

    Leaves keep affine firing-time expressions because they denote a region
    of runs.  The critical pair binds concrete runs, so instantiate the leaf
    at a feasible interior point and evaluate every step there.  Returns an
    empty list when no feasible sample exists; the certificate then keeps
    ``time_binding=unavailable`` instead of inventing a time.
    """
    times = leaf.get('firing_times') or []
    box = [(F(a), F(b)) for a, b in (leaf.get('box') or [])]
    point = _leaf_sample_point(box, leaf.get('constraints') or [])
    if point is None:
        return []
    out = []
    for enc in times:
        expr = _decode_affine(enc) if enc else {}
        if any(k != -1 and k >= len(box) for k in expr):
            return []
        out.append(str(a_eval(expr, point)))
    return out


def _tree_terminals(node):
    """Terminal evidence records of an exact face partition."""
    out = []
    children = node.get('children') or []
    if children:
        for child in children:
            out.extend(_tree_terminals(child))
        return out
    out.append({k: node.get(k) for k in
                ('status', 'support_status', 'termination', 'faulted', 'h1_window',
                 'b_c_status', 'completion_delay', 'first_fault_time',
                 'completion_time', 'reason', 'history', 'region', 'replay')})
    return out


def _branch(a_p, v_c, pe_lo, pe_hi, ga_lo, ga_hi, epsilon, gamma, v_p):
    if a_p == 0:
        return 'A0_ZERO_HYPOTHESIS_MASS'
    if a_p != 1:
        return 'A_PERP_APPLICABILITY_UNRESOLVED'
    if v_p == 0:
        if v_c == 0:
            return 'V0_COMPLETION_WITNESS'
        if pe_lo > epsilon:
            return 'V0_PE_STRICT_VIOLATION'
        return 'V0_GAMMA_STRICT_VIOLATION'
    if v_p == 1:
        return 'V1_ALL_THREE_PROVEN'
    return 'VP_UNRESOLVED'


def _encode_affine(expr):
    if expr is None:
        return None
    return {str(k): str(v) for k, v in sorted(expr.items())}


def _decode_affine(enc):
    if enc is None:
        return None
    return {int(k): F(v) for k, v in enc.items()}


def _gate_rational(domain, key):
    if key not in domain:
        return None
    value = domain[key]
    if not isinstance(value, str):
        raise InvalidInput('domain.%s must be a rational string' % key)
    try:
        return F(value)
    except (ValueError, ZeroDivisionError):
        raise InvalidInput('domain.%s is not a rational' % key)


def _s(x):
    return None if x is None else str(x)


# --------------------------------------------------------------------------
# diagnostic stage: exact Pe / Gamma over piecewise-polynomial densities
# --------------------------------------------------------------------------

def diagnose(contribs, atoms, q0, q1, pi0, pi1, delta):
    """Exact Bayes error and reliable coverage from unnormalized conditional
    density contributions g_h (integrating to q_h) plus discrete atoms.

    Returns (pe, gamma, regions, boundaries) with pe = (lo, hi),
    gamma = (lo, hi); lo == hi whenever every decision equation on every
    cell has only rational roots (always the case for the F1/F2 fixtures).
    """
    breakpoints = set()
    for h in (0, 1):
        for a, b, _ in contribs[h]:
            breakpoints.add(a)
            breakpoints.add(b)
    cuts = sorted(breakpoints)
    cells = list(zip(cuts, cuts[1:]))

    def cell_polys(a, b):
        out = []
        for h in (0, 1):
            g = []
            for ca, cb, poly in contribs[h]:
                if ca <= a and b <= cb:
                    g = p_add(g, poly)
            out.append(g)
        return out

    final_cells = []
    boundaries = []
    work = list(cells)
    unresolved_cells = []
    while work:
        a, b = work.pop()
        g0, g1 = cell_polys(a, b)
        lam0 = p_scale(g0, pi0 / q0)
        lam1 = p_scale(g1, pi1 / q1)
        eqs = [('bayes_posterior_half', p_sub(lam0, lam1)),
               ('reliability_posterior_delta',
                p_sub(p_scale(lam1, 1 - delta), p_scale(lam0, delta))),
               ('reliability_posterior_one_minus_delta',
                p_sub(p_scale(lam0, 1 - delta), p_scale(lam1, delta)))]
        split_at = set()
        unresolved = False
        for kind, poly in eqs:
            status, roots = cell_roots(poly, a, b)
            if status == 'unresolved':
                unresolved = True
                break
            for r in roots:
                split_at.add(r)
        if unresolved:
            unresolved_cells.append((a, b, g0, g1))
            continue
        if split_at:
            pts = [a] + sorted(split_at) + [b]
            for u, v in zip(pts, pts[1:]):
                work.append((u, v))
            for r in sorted(split_at):
                for kind, poly in eqs:
                    if p_eval(poly, r) == 0:
                        boundaries.append({'y': str(r), 'kind': kind})
            continue
        final_cells.append((a, b, g0, g1, lam0, lam1))

    pe = F(0)
    ga = F(0)
    regions = []
    for a, b, g0, g1, lam0, lam1 in final_cells:
        mix = p_add(lam0, lam1)
        if not p_trim(mix):
            continue  # no observation mass on this cell
        m0 = p_defint(lam0, a, b)
        m1 = p_defint(lam1, a, b)
        mid = (a + b) / 2
        # Bayes winner = argmax_i pi_i * f_i(y) over the prior-weighted
        # conditional densities lam_i.  e1 = lam0 - lam1 < 0 means lam1 > lam0
        # (posterior favours the fault class) -> winner 'H1'.  The error
        # integrand is min(lam0, lam1) either way, so Pe is label-symmetric.
        e1 = p_sub(lam0, lam1)
        if not p_trim(e1):
            winner = 'tie'
            pe_cell = p_defint(lam0, a, b)
        elif p_eval(e1, mid) < 0:
            winner = 'H1'
            pe_cell = p_defint(lam0, a, b)
        else:
            winner = 'H0'
            pe_cell = p_defint(lam1, a, b)
        e2 = p_sub(p_scale(lam1, 1 - delta), p_scale(lam0, delta))
        e3 = p_sub(p_scale(lam0, 1 - delta), p_scale(lam1, delta))
        reliable = bool(p_eval(e2, mid) <= 0 or p_eval(e3, mid) <= 0)
        pe += pe_cell
        if reliable:
            ga += m0 + m1

        def posterior(y):
            mixv = p_eval(mix, y)
            if not mixv:
                return None
            return p_eval(lam1, y) / mixv

        def min_post(y):
            eta = posterior(y)
            if eta is None:
                return None
            return min(eta, 1 - eta)
        regions.append({'kind': 'continuous', 'interval': [str(a), str(b)],
                        'class_mass': [str(m0), str(m1)],
                        'joint_mass_Q': [str(p_defint(g0, a, b)), str(p_defint(g1, a, b))],
                        'conditional_mass_P': [str(p_defint(g0, a, b) / q0),
                                               str(p_defint(g1, a, b) / q1)],
                        'mixture_mass': str(m0 + m1),
                        'posterior_fault_midpoint': _s(posterior(mid)),
                        'min_posterior_midpoint': _s(min_post(mid)),
                        'min_posterior_endpoints': {str(a): _s(min_post(a)),
                                                    str(b): _s(min_post(b))},
                        'reliable': reliable, 'bayes_winner': winner,
                        'pe_contribution': str(pe_cell),
                        'density_lambda': {'H0': [str(c) for c in p_trim(lam0)],
                                           'H1': [str(c) for c in p_trim(lam1)]}})
    for key in sorted(atoms):
        a0, a1 = atoms[key]
        p0 = a0 / q0
        p1 = a1 / q1
        j0, j1 = pi0 * p0, pi1 * p1
        mix = j0 + j1
        err = min(j0, j1)
        pe += err
        reliable = bool(mix > 0 and err <= delta * mix)
        if reliable:
            ga += mix
        regions.append({'kind': 'atom', 'at': key,
                        'class_mass': [str(j0), str(j1)],
                        'joint_mass_Q': [str(a0), str(a1)],
                        'conditional_mass_P': [str(p0), str(p1)],
                        'mixture_mass': str(mix),
                        'posterior_fault': _s(j1 / mix) if mix else None,
                        'reliable': reliable,
                        'pe_contribution': str(err)})
    def _region_key(r):
        if isinstance(r.get('interval'), list):
            return (0, F(r['interval'][0]), F(r['interval'][1]))
        return (1, r.get('at', ''), '')
    regions.sort(key=_region_key)
    pe_lo, pe_hi = pe, pe
    ga_lo, ga_hi = ga, ga
    for a, b, g0, g1 in unresolved_cells:
        lam0 = p_scale(g0, pi0 / q0)
        lam1 = p_scale(g1, pi1 / q1)
        i0 = p_defint(lam0, a, b)
        i1 = p_defint(lam1, a, b)
        pe_hi += min(i0, i1)
        ga_hi += i0 + i1
    # deduplicate boundaries, keep deterministic order
    seen = set()
    uniq = []
    for b in boundaries:
        key = (b['y'], b['kind'])
        if key not in seen:
            seen.add(key)
            uniq.append(b)
    uniq.sort(key=lambda b: (F(b['y']), b['kind']))
    return (pe_lo, pe_hi), (ga_lo, ga_hi), regions, uniq


def _pieces_record(pieces):
    """Serializable exact piecewise-polynomial record (rational strings)."""
    return [[str(a), str(b), [str(c) for c in poly]] for a, b, poly in pieces]


def _joint_window_density(leaf, rec, densities):
    """Exact joint pushforward of (completion instant, post-completion word).

    A frozen ``z_c`` leaf whose completion time is a single sample coordinate
    has a piecewise-polynomial density over that coordinate.  The ``B_d``
    window refines the leaf into closed sub-regions, each carrying the
    deterministic post-completion word.  The JOINT measure is the completion
    density restricted to each labelled sub-region::

        dmu(t, w) = sum_paths 1{word(path) = w} * g_leaf(t | path box) dt

    It is NOT ``P(word) * f_completion(t)``.  The word is correlated with the
    completion instant (persistent post-completion clocks are sampled from or
    disabled by that instant), so multiplying the word marginal by the time
    marginal is a different measure whenever the word depends on the region.

    Post-completion coordinates appended after the freeze are independent of
    the completion coordinate; a split on one of them only rescales the path
    mass, which ``scale = path_mass / total`` restores exactly.

    Returns ``(by_word, unresolved_mass, reasons)``.  ``by_word`` maps a word
    to exact pieces integrating to that word's exact path mass.  Any path the
    certified fragment cannot represent is returned in ``unresolved_mass``
    (never merged into a marginal), so the caller keeps a valid outer
    enclosure and may not claim exactness.
    """
    mass = F(leaf['mass'])
    tau = _decode_affine(leaf['time_affine'])
    j = a_single_coord(tau)
    if j is None:
        return None, mass, ['joint_completion_time_not_single_coordinate']
    leaf_box = [(F(a), F(b)) for a, b in leaf['box']]
    cons = [tuple(c) for c in leaf['constraints']]
    dens = [densities[tid] for tid in leaf['coord_density']]
    if j >= len(leaf_box) or j >= len(dens):
        return None, mass, ['joint_completion_coordinate_out_of_range']
    by_word = {}
    # Partial window paths already carry their exact residual mass in the
    # window ledger; they stay in the enclosure instead of being closed by a
    # guessed word or by a marginal multiplication.
    unresolved = F(rec.get('unresolved_mass', '0'))
    reasons = []
    if unresolved:
        partial = rec.get('partial_paths') or []
        reason = partial[0].get('close_reason') if partial else 'unknown'
        reasons.append('joint_window_partial_paths:%s' % reason)
    for path in rec.get('paths') or []:
        path_mass = F(path.get('mass', '0'))
        if path_mass == 0:
            continue
        word = path.get('word') or ''
        pbox = [(F(a), F(b)) for a, b in (path.get('box') or [])]
        if len(pbox) < len(leaf_box):
            unresolved += path_mass
            reasons.append('joint_window_box_rank_mismatch')
            continue
        pbox = pbox[:len(leaf_box)]
        if any(pbox[i][0] < leaf_box[i][0] or pbox[i][1] > leaf_box[i][1]
               for i in range(len(leaf_box))):
            unresolved += path_mass
            reasons.append('joint_window_box_outside_leaf')
            continue
        slices = slice_pieces(dens, pbox, cons, j)
        if slices is None:
            unresolved += path_mass
            reasons.append('joint_region_not_certified')
            continue
        prod = multiply_piecewise(list(dens[j]['pieces']), slices)
        total = integrate_piecewise(prod)
        if total == 0:
            unresolved += path_mass
            reasons.append('joint_path_density_zero')
            continue
        scale = path_mass / total
        pieces = [(a, b, p_scale(poly, scale)) for a, b, poly in prod]
        if integrate_piecewise(pieces) != path_mass:
            unresolved += path_mass
            reasons.append('joint_path_mass_not_conserved')
            continue
        by_word.setdefault(word, []).extend(pieces)
    covered = sum((integrate_piecewise(v) for v in by_word.values()), F(0))
    if covered + unresolved != mass:
        # Never silently misstate the joint: the whole leaf is unresolved.
        return None, mass, sorted(set(reasons + ['joint_window_mass_not_conserved']))
    return by_word, unresolved, reasons


def _diagnose_by_mark(contribs_by_mark, atoms, q0, q1, pi0, pi1, delta):
    """Exact Pe/Gamma over disjoint observation marks (post-completion words).

    Two observation values with different window words are distinct even at
    the same completion instant, so the Bayes and reliability integrals
    decompose over words: ``Pe = sum_w Pe_w`` and ``Gamma = sum_w Gamma_w``.
    Discrete atoms already carry their full observation key and are consumed
    exactly once (in the unmarked bucket).
    """
    pe_lo = pe_hi = ga_lo = ga_hi = F(0)
    regions = []
    boundaries = []
    for mark in sorted(contribs_by_mark):
        bucket = contribs_by_mark[mark]
        bucket_atoms = atoms if mark == '' else {}
        if not bucket[0] and not bucket[1] and not bucket_atoms:
            continue
        (blo, bhi), (glo, ghi), bregions, bboundaries = diagnose(
            bucket, bucket_atoms, q0, q1, pi0, pi1, delta)
        pe_lo += blo
        pe_hi += bhi
        ga_lo += glo
        ga_hi += ghi
        if mark:
            for region in bregions:
                region['word'] = mark
            for boundary in bboundaries:
                boundary['word'] = mark
        regions.extend(bregions)
        boundaries.extend(bboundaries)
    return (pe_lo, pe_hi), (ga_lo, ga_hi), regions, boundaries


def _joint_window_report(records, unresolved, b_d):
    """Record-level joint/enclosure report of the B_d window propagation.

    ``records`` are the non-atomic windowed leaves.  Closed word paths are
    exact; residual unresolved mass bounds the unknown share of every word:
    word mass in ``[closed, closed + residual]``.  Pe/Gamma keep the validated
    outer bounds computed by the diagnostic stage.  Exactness is claimed only
    when nothing is residual.
    """
    closed = {'H0': {}, 'H1': {}}
    reasons = set()
    exact = True
    for rec in records:
        hypothesis = 'H1' if rec['hypothesis'] == 1 else 'H0'
        if rec['status'] != 'EXACT':
            exact = False
        reasons.update(rec.get('reasons') or [])
        for entry in rec['words']:
            word = entry['word']
            closed[hypothesis][word] = (closed[hypothesis].get(word, F(0))
                                        + F(entry['mass']))
    words = sorted(set(closed['H0']) | set(closed['H1']))
    word_mass = {}
    for word in words:
        word_mass[word] = {
            'H0': [str(closed['H0'].get(word, F(0))),
                   str(closed['H0'].get(word, F(0)) + unresolved[0])],
            'H1': [str(closed['H1'].get(word, F(0))),
                   str(closed['H1'].get(word, F(0)) + unresolved[1])],
        }
    if not records:
        status = 'ATOMIC_ONLY'
    elif exact and not unresolved[0] and not unresolved[1]:
        status = 'EXACT'
    else:
        status = 'OUTER_ENCLOSURE'
    return {
        'schema': 'E4_JOINT_WINDOW_V1',
        'B_d': str(b_d),
        'status': status,
        'basis': ('joint (completion instant, post-completion word) measure over '
                  'the closed window paths; the word is a deterministic mark of '
                  'a completion-time sub-region and its density pieces are '
                  'restricted to that sub-region, never word_mass times the '
                  'marginal completion density'),
        'word_mass': word_mass,
        'unresolved_mass': {'H0': str(unresolved[0]), 'H1': str(unresolved[1])},
        'leaves': records,
        'reasons': sorted(reasons),
        'enclosure_note': ('closed word paths are exact; residual joint mass is '
                           'carried as an unknown share, so word mass stays in '
                           '[closed, closed+residual] and Pe/Gamma keep the '
                           'validated outer bounds'),
    }


# --------------------------------------------------------------------------
# main entry
# --------------------------------------------------------------------------

def solve(request):
    result = {'input_status': 'UNKNOWN', 'support_status': 'NOT_ANALYZED',
              'execution_status': 'NOT_STARTED', 'math_verdict': None,
              'evidence_status': 'UNVERIFIED',
              'a_P': '⊥', 'v_c': '⊥', 'v_P': None,
              'model_validity': 'NOT_EVALUATED',
              'verdict_capability': 'NONE_RECORD_LEVEL_ONLY'}
    try:
        _keys(request, ('model', 'task', 'domain', 'spec', 'budget'), 'request')
        model, task, domain, spec, budget = (request[k] for k in
                                             ('model', 'task', 'domain', 'spec', 'budget'))
        _keys(model, ('initial', 'transitions'), 'model')
        task_required = ('fault_transitions', 'completion_transitions',
                         'completion_markings', 'observation')
        if (not isinstance(task, dict) or not set(task_required) <= set(task)
                or not set(task) <= set(task_required + ('normal_termination_markings',))):
            raise InputError('task has missing or unknown fields')
        domain_required = ('wire', 'horizon', 'k_bound')
        if (not isinstance(domain, dict) or not set(domain_required) <= set(domain)
                or not set(domain) <= set(domain_required + ('H_psi', 'B_c', 'B_d'))):
            raise InputError('domain has missing or unknown fields')
        _keys(spec, ('pi0', 'pi1', 'epsilon', 'delta', 'gamma'), 'spec')
        _keys(budget, ('max_nodes', 'max_depth', 'max_splits'), 'budget')
        if domain['wire'] != WIRE:
            raise InputError('unknown wire')
        horizon = frac(domain['horizon'])
        if horizon <= 0 or type(domain['k_bound']) is not int or domain['k_bound'] < 1:
            raise InputError('positive horizon and k_bound required')
        h_psi = _gate_rational(domain, 'H_psi')
        b_c = _gate_rational(domain, 'B_c')
        b_d = _gate_rational(domain, 'B_d')
        if h_psi is not None and h_psi < 0:
            raise InvalidInput('domain.H_psi must be nonnegative')
        if b_c is not None and b_c <= 0:
            raise InvalidInput('domain.B_c must be positive (frozen TeX def:bounded-postfault-completion)')
        if b_d is not None and b_d < 0:
            raise InvalidInput('domain.B_d must be nonnegative')
        # The supplied horizon is not an independent extension of Omega_HA.
        if h_psi is None or b_c is None or b_d is None:
            raise Unsupported('H_psi, B_c and B_d are required to determine H_A')
        if horizon != h_psi + b_c + b_d:
            raise Unsupported('horizon must equal H_psi + B_c + B_d')
        # Ruling yi item 3 (implemented for the continuous engine): B_d > 0
        # propagates an independent post-completion observation window over
        # [tau_c, min{tau_c+B_d, horizon}] AFTER the frozen z_c leaf is
        # recorded.  The frozen leaves, the fault hypotheses, the
        # first-completion times and the B_c/v_c verdict are fixed at the
        # completing firing; window events only extend/refine the observation
        # record (and may therefore move the distribution, Pe and Gamma).
        # Explicit B_d == 0 is exactly the existing first-completion
        # truncation and is indistinguishable from an absent B_d.
        if any(type(budget[k]) is not int or budget[k] < 1 for k in budget):
            raise InputError('positive integer budget required')
        pi0, pi1 = frac(spec['pi0']), frac(spec['pi1'])
        epsilon, delta, gamma_thr = frac(spec['epsilon']), frac(spec['delta']), frac(spec['gamma'])
        if pi0 <= 0 or pi1 <= 0 or pi0 + pi1 != 1:
            raise InvalidInput('spec priors must be positive rationals summing to 1')
        if not (0 <= epsilon <= 1):
            raise InvalidInput('spec.epsilon must lie in [0, 1]')
        if not (0 < delta < F(1, 2)):
            raise InvalidInput('spec.delta must lie in (0, 1/2)')
        if not (0 <= gamma_thr <= 1):
            raise InvalidInput('spec.gamma must lie in [0, 1]')
        initial = _marking(model['initial'])
        if any(n > domain['k_bound'] for n in initial.values()):
            raise InputError('initial marking exceeds k_bound')
        if not isinstance(model['transitions'], list) or not model['transitions']:
            raise InputError('nonempty transition list required')
        ts, densities, ids = [], {}, set()
        for raw in model['transitions']:
            if not isinstance(raw, dict) or not {'id', 'pre', 'post', 'kind', 'label'} <= set(raw):
                raise InputError('transition has missing fields')
            # M0 model artifacts carry ``role`` as provenance metadata.  It is
            # deliberately not part of the solver semantics: fault and
            # completion membership are recomputed from ``task`` below.  The
            # wire accepts a non-empty role string, validates it, then drops it
            # before constructing the internal transition record.
            extra = set(raw) - {'id', 'pre', 'post', 'kind', 'label', 'weight',
                                'delay', 'density', 'role'}
            if extra:
                raise InputError('transition has unknown fields: %s' % sorted(extra))
            if ('role' in raw and
                    (not isinstance(raw['role'], str) or not raw['role'])):
                raise InputError('transition role metadata must be a nonempty string')
            wire_raw = dict(raw)
            wire_raw.pop('role', None)
            # M0's frozen F2/F3 artifacts use the long density-kind spelling.
            # Normalize only that exact representation; the polynomial parser
            # below still validates support, coefficients and normalization.
            if wire_raw['kind'] == 'piecewise_polynomial':
                density = wire_raw.get('density')
                if not isinstance(density, dict) or density.get('kind') != 'piecewise_polynomial':
                    raise InputError('piecewise_polynomial density kind mismatch')
                density = dict(density)
                density.pop('kind')
                wire_raw['kind'] = 'poly'
                wire_raw['density'] = density
            tid = wire_raw['id']
            if not isinstance(tid, str) or not tid or tid in ids:
                raise InputError('invalid or duplicate transition id')
            ids.add(tid)
            if (wire_raw['label'] is not None and
                    (not isinstance(wire_raw['label'], str) or not wire_raw['label'])):
                raise InputError('invalid label')
            kind = wire_raw['kind']
            if kind == 'immediate':
                if ('weight' not in wire_raw or 'delay' not in wire_raw or
                        wire_raw['delay'] is not None):
                    raise InputError('immediate requires weight and null delay')
                t = dict(wire_raw, pre=_marking(wire_raw['pre']),
                         post=_marking(wire_raw['post']),
                         w=frac(wire_raw['weight']))
                if t['w'] <= 0:
                    raise InputError('invalid immediate weight')
            elif kind in ('uniform', 'poly'):
                t = dict(wire_raw, pre=_marking(wire_raw['pre']),
                         post=_marking(wire_raw['post']))
                densities[tid] = parse_density(t)
            else:
                raise InputError('unsupported transition kind')
            ts.append(t)
        for k in ('fault_transitions', 'completion_transitions'):
            if (not isinstance(task[k], list) or any(not isinstance(x, str) for x in task[k])
                    or len(set(task[k])) != len(task[k]) or not set(task[k]) <= ids):
                raise InputError('invalid ' + k)
        faults, completions = set(task['fault_transitions']), set(task['completion_transitions'])
        if not completions:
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
        _keys(obs, ('kind',), 'observation')
        if obs['kind'] != 'completion_time_continuous':
            raise InputError('only continuous completion-time observation is supported')

        validity_status, validity_payload = _validity_pass(
            ts, densities, initial, cm, completions, domain['k_bound'], budget)
        if validity_status == 'INVALID_MODEL':
            result.update({'input_status': 'INVALID_MODEL', 'execution_status': 'NOT_EXECUTED',
                           'model_validity': 'INVALID',
                           'reason': 'reachable completion-boundary biconditional violation with a feasible schedule (ruling A)',
                           'boundary_witness': validity_payload,
                           'verdict_capability': 'NONE_INVALID_MODEL'})
            return result

        # ---------------- exact path-event propagation ----------------
        def snapshot(s, reason, termination=None):
            return {'reason': reason, 'termination': termination,
                    'marking': {p: n for p, n in s['m'].items()},
                    'history': list(s['history']),
                    'fault_before_completion': s['fault'], 'completed': s['done'],
                    'first_fault_time': _encode_affine(s['first_fault_time']),
                    'mass': str(s['mass']),
                    'box': [[str(a), str(b)] for a, b in s['box']],
                    'constraints': [[j, i] for (j, i) in s['constraints']],
                    'coord_density': list(s['coord_density']),
                    'time_affine': _encode_affine(s['time']),
                    'firing_times': [_encode_affine(x) for x in (s.get('history_times') or [])],
                    'clock_deadlines': {k: _encode_affine(v) for k, v in s['clocks'].items()}}

        root = {'m': initial, 'time': {}, 'clocks': {}, 'box': [], 'history_times': [],
                'coord_density': [], 'constraints': [],
                'weight': F(1), 'mass': F(1), 'fault': False, 'done': False,
                'history': [], 'splits': 0, 'depth': 0, 'first_fault_time': None}
        _activate(ts, densities, root, {})
        queue = [root]
        leaves, frontier, edges = [], [], []
        count = 0
        # Support-layer tie-walk context for zero-measure competition
        # boundaries; one shared step budget across all face explorations.
        support_ctx = _support_ctx(ts, densities, initial, cm, nm, faults,
                                   completions, horizon)
        face_budget = {'steps': 0}
        zero_mass_boundaries = []

        def clone(s):
            return dict(s, m=dict(s['m']), clocks=dict(s['clocks']),
                        box=list(s['box']), coord_density=list(s['coord_density']),
                        constraints=list(s['constraints']), history=list(s['history']),
                        history_times=list(s.get('history_times') or []))

        def record_frontier(s, reason):
            entry = snapshot(s, reason)
            entry['mass_bounds'] = [str(s['mass']), str(s['mass'])]
            frontier.append(entry)

        def record_leaf(s, reason, termination, extra=None):
            leaf = snapshot(s, reason, termination)
            if extra:
                leaf.update(extra)
            leaves.append(leaf)

        def box_cut(s, coord, cut, reason):
            """Split AT an axis-aligned rational boundary (never a midpoint)."""
            a, b = s['box'][coord]
            dens = densities[s['coord_density'][coord]]
            whole = coord_mass(dens, (a, b))
            out = []
            for interval in ((a, cut), (cut, b)):
                part = coord_mass(dens, interval)
                child = clone(s)
                child['box'][coord] = interval
                child['mass'] = s['mass'] * (part / whole)
                child['splits'] += 1
                out.append(child)
            edges.append({'kind': 'split', 'parent_mass': str(s['mass']),
                          'child_masses': [str(c['mass']) for c in out],
                          'coordinate': coord, 'cut': str(cut), 'reason': reason})
            queue.extend(out)

        def fire_transition(s, t, when):
            child = clone(s)
            child['time'] = dict(when)
            mid, child['m'] = fire(s['m'], t)
            if any(n > domain['k_bound'] for n in child['m'].values()):
                raise InputError('reachable marking exceeds k_bound')
            if not s['done'] and ((t['id'] in completions) != (child['m'] in cm)):
                raise InputError('completion boundary mismatch')
            child['fault'] = s['fault'] or (not s['done'] and t['id'] in faults)
            if not s['fault'] and not s['done'] and t['id'] in faults:
                child['first_fault_time'] = dict(when)
            child['done'] = s['done'] or t['id'] in completions
            child['history'].append(t['id'])
            child.setdefault('history_times', []).append(dict(when))
            child['depth'] += 1
            _activate(ts, densities, child, mid, t['id'])
            return child

        def single_winner_fire(s, t, deadline):
            """Fire the unique timed winner; horizon handling included."""
            b = region_bounds(a_add(deadline, s['time'], -1), s['box'], s['constraints'])
            if b is None:
                record_frontier(s, 'firing_time_bounds_not_certified')
                return
            if b[0] < 0:
                raise InternalInconsistency('timed firing before current time on region')
            hb = region_bounds(deadline, s['box'], s['constraints'])
            if hb is None:
                record_frontier(s, 'horizon_bounds_not_certified')
                return
            if hb[0] > horizon:
                record_leaf(s, 'analysis_horizon', 'z_h')
                return
            if hb[1] > horizon:
                coord = a_single_coord(deadline)
                # Marginal box proportions are invalid after a competition
                # has correlated the coordinates.
                if coord is not None and not s['constraints'] and s['splits'] < budget['max_splits']:
                    cut = horizon - deadline.get(-1, F(0))
                    if s['box'][coord][0] < cut < s['box'][coord][1]:
                        box_cut(s, coord, cut, 'analysis horizon boundary')
                        return
                    if (cut == s['box'][coord][0] and t['id'] in completions
                            and t['id'] not in faults and not s['fault']):
                        # A continuous clock reaches the closed horizon only
                        # on this face. Keep its feasible completion at zero
                        # mass and assign the interior to the horizon leaf.
                        face = clone(s)
                        face['box'][coord] = (cut, cut)
                        face['mass'] = F(0)
                        completed = fire_transition(face, t, {-1: horizon})
                        queue.append(completed)
                        record_leaf(s, 'analysis_horizon_after_zero_mass_completion_face', 'z_h',
                                    {'strict_horizon_residual': {
                                        'coordinate': coord, 'lower_exclusive': str(cut)}})
                        edges.append({'kind': 'horizon_endpoint',
                                      'parent_history': list(s['history']),
                                      'parent_mass': str(s['mass']),
                                      'transitions': [t['id']],
                                      'child_masses': ['0', str(s['mass'])],
                                      'coordinate': coord, 'cut': str(cut)})
                        return
                record_frontier(s, 'horizon_straddle_not_axis_aligned')
                return
            child = fire_transition(s, t, deadline)
            edges.append({'kind': 'fire', 'parent_history': list(s['history']),
                          'parent_mass': str(s['mass']), 'transitions': [t['id']],
                          'child_masses': [str(child['mass'])]})
            queue.append(child)

        while queue:
            s = queue.pop()
            if count >= budget['max_nodes'] or s['depth'] >= budget['max_depth']:
                record_frontier(s, 'budget')
                continue
            count += 1
            en = [t for t in ts if enabled(s['m'], t)]
            immediate = [t for t in en if t['kind'] == 'immediate']
            if s['done']:
                record_leaf(s, 'first_completion', 'z_c')
                continue
            if s['m'] in nm:
                record_leaf(s, 'normal_termination', 'z_e',
                            {'unexplored_continuations': bool(en)})
                continue
            if not en:
                record_leaf(s, 'deadlock', 'z_d')
                continue
            if immediate:
                total = sum((t['w'] for t in immediate), F(0))
                children = []
                for t in immediate:
                    child = clone(s)
                    child['weight'] = s['weight'] * (t['w'] / total)
                    child['mass'] = s['mass'] * (t['w'] / total)
                    mid, child['m'] = fire(s['m'], t)
                    if any(n > domain['k_bound'] for n in child['m'].values()):
                        raise InputError('reachable marking exceeds k_bound')
                    if not s['done'] and ((t['id'] in completions) != (child['m'] in cm)):
                        raise InputError('completion boundary mismatch')
                    child['fault'] = s['fault'] or (not s['done'] and t['id'] in faults)
                    if not s['fault'] and not s['done'] and t['id'] in faults:
                        child['first_fault_time'] = dict(s['time'])
                    child['done'] = s['done'] or t['id'] in completions
                    child['history'].append(t['id'])
                    child.setdefault('history_times', []).append(dict(s['time']))
                    child['depth'] += 1
                    _activate(ts, densities, child, mid, t['id'])
                    children.append(child)
                edges.append({'kind': 'fire', 'parent_history': list(s['history']),
                              'parent_mass': str(s['mass']),
                              'transitions': [t['id'] for t in immediate],
                              'child_masses': [str(c['mass']) for c in children]})
                queue.extend(children)
                continue
            timed = [t for t in en if t['kind'] in ('uniform', 'poly')]
            if len(timed) == 1:
                single_winner_fire(s, timed[0], s['clocks'][timed[0]['id']])
                continue
            # competition: try a region-uniform winner proof, else exact split
            winners = []
            strict_winner = False
            certified = True
            for t in timed:
                ok = True
                strict = True
                for u in timed:
                    if u is t:
                        continue
                    b = region_bounds(a_add(s['clocks'][t['id']], s['clocks'][u['id']], -1),
                                      s['box'], s['constraints'])
                    if b is None:
                        certified = False
                        break
                    if b[1] > 0:
                        ok = False
                        break
                    if b[1] == 0:
                        strict = False  # tie on a zero-mass face
                if not certified:
                    break
                if ok:
                    winners.append(t)
                    strict_winner = strict
            if not certified:
                record_frontier(s, 'competition_bounds_not_certified')
                continue
            if len(winners) == 1 and (strict_winner or s['constraints']):
                # A non-strict winner on an already constrained positive-mass
                # region is unique almost surely only when every possible tie
                # is a proper hyperplane.  Identical deadlines are not one.
                winner = winners[0]
                diffs = [a_add(s['clocks'][winner['id']], s['clocks'][u['id']], -1)
                         for u in timed if u is not winner]
                if strict_winner or all(d for d in diffs):
                    single_winner_fire(s, winner, s['clocks'][winner['id']])
                else:
                    record_frontier(s, 'competition_identical_deadlines')
                continue
            coords = {}
            for t in timed:
                coord = a_single_coord(s['clocks'][t['id']])
                if coord is None:
                    coords = None
                    break
                coords[t['id']] = coord
            if coords is None:
                if len(winners) == 1 and all(
                        a_add(s['clocks'][winners[0]['id']], s['clocks'][u['id']], -1)
                        for u in timed if u is not winners[0]):
                    # A nonidentical affine equality is a null hyperplane.
                    single_winner_fire(s, winners[0], s['clocks'][winners[0]['id']])
                    continue
                record_frontier(s, 'competition_deadlines_not_axis_aligned')
                continue
            if s['splits'] >= budget['max_splits']:
                record_frontier(s, 'split_budget')
                continue
            fracs = competition_fractions(
                [densities[tid] for tid in s['coord_density']],
                s['box'], s['constraints'], coords)
            if fracs is None:
                record_frontier(s, 'competition_region_not_in_exact_fragment')
                continue
            children = []
            for t in timed:
                frac_t = fracs[t['id']]
                child = clone(s)
                child['mass'] = s['mass'] * frac_t
                child['splits'] += 1
                j = coords[t['id']]
                child['constraints'] = list(s['constraints']) + [
                    (j, coords[u['id']]) for u in timed if u is not t]
                if frac_t == 0:
                    # Zero measure alone does not establish that the winner's
                    # constraint region is nonempty, and it is never a
                    # probabilistic witness.  It IS a support-layer boundary:
                    # explore every pairwise tie face over its whole region
                    # (full-region tie-walk, never a single representative
                    # point) and record a zero-mass boundary leaf carrying the
                    # conclusion.  The leaf adds no probability mass and never
                    # enters Pe/Gamma/q; only the support layer (v_c) may
                    # consume it.  A zero-probability boundary is not an
                    # unreachable one: feasibility comes from the face
                    # analysis, never from the zero mass.
                    report = _analyze_zero_mass_boundary(
                        support_ctx, s, t, [u for u in timed if u is not t],
                        h_psi, b_c, face_budget, budget['max_nodes'])
                    zero_mass_boundaries.append(report)
                    record_leaf(s, 'zero_mass_competition_boundary', None, {
                        'mass': '0',
                        'zero_mass_boundary': True,
                        'not_a_probabilistic_witness': True,
                        'support_feasibility': {
                            'status': report['status'],
                            'faces': report['faces'],
                            'terminals': report['terminals'],
                            'analysis': 'support_check._explore_face_split '
                                        'exact partition with per-terminal '
                                        'H_psi/B_c classification'},
                        'event_order': {
                            'competition': [x['id'] for x in timed],
                            'recorded_winners': [x['id'] for x in timed
                                                 if fracs[x['id']] > 0],
                            'boundary_transition': t['id'],
                            'order_on_face': [t['id']] + [x['id'] for x in timed
                                                          if x is not t]},
                        'witness_attributes': {
                            # Never unconditional: the certificate is filled
                            # in after propagation from a replayable normal
                            # run, a replayable faulted run and a shared
                            # visible word/observation bin.
                            'support_layer_critical_pair': False,
                            'bounded_completion_violation_witness':
                                report['status'] == 'violated',
                            'probabilistic_witness': False}})
                    continue
                children.append(child)
            edges.append({'kind': 'competition_split', 'parent_history': list(s['history']),
                          'parent_mass': str(s['mass']),
                          'winners': {t['id']: str(fracs[t['id']]) for t in timed},
                          'zero_mass_boundary_transitions': [t['id'] for t in timed
                                                             if fracs[t['id']] == 0],
                          'child_masses': [str(c['mass']) for c in children]})
            queue.extend(children)

        # ---------------- mass ledger ----------------
        lm = sum((F(x['mass']) for x in leaves), F(0))
        fm = sum((F(x['mass']) for x in frontier), F(0))
        if lm + fm != 1:
            raise InternalInconsistency('mass conservation failed: %s + %s != 1' % (lm, fm))
        q = {0: F(0), 1: F(0)}
        for x in leaves:
            q[1 if x['fault_before_completion'] else 0] += F(x['mass'])
        # Frontier histories are prefixes, not completed hypotheses: a fault
        # may still occur.  Their class is therefore not assigned here.
        if q[0] + q[1] + fm != 1:
            raise InternalInconsistency('leaf and frontier masses do not sum to 1')

        # ---------------- B_d post-completion observation window ----------------
        # The frozen z_c leaf is recorded BEFORE this channel spawns, so a
        # B_d>0 run's frozen leaves are byte-identical to a B_d=0 run.  Window
        # events never change the fault hypothesis, the first-completion time
        # or the B_c/v_c verdict; they refine the observation distribution
        # only (and can therefore move Pe/Gamma).  The window is the CLOSED
        # interval [tau_c, min{tau_c+B_d, horizon}].
        window_records = []
        window_partial = False
        window_violation = None
        window_by_leaf = {}
        b_d_active = b_d is not None and b_d > 0
        if b_d_active:
            wqueue = []
            wcount = 0

            def _window_completeness(w):
                b = region_bounds(a_add(w['window_end_expr'], {-1: horizon}, -1),
                                  w['box'], w['constraints'])
                if b is None:
                    return 'unresolved'
                if b[1] <= 0:
                    return 'yes'
                if b[0] > 0:
                    return 'no'
                return 'unresolved'

            def _wevent(t, when):
                c = a_const(when)
                return {'transition': t['id'], 'label': t['label'],
                        'time': str(c) if c is not None else None,
                        'time_affine': _encode_affine(when)}

            def _wclose(w, reason, note=None, partial=False):
                nonlocal window_partial
                rec = w['window_record']
                word = '|'.join(e['label'] for e in w['window_events']
                                if e['label'] is not None)
                entry = {'history': list(w['history']),
                         'window_events': [dict(e) for e in w['window_events']],
                         'window_faults': list(w['window_faults']),
                         'fault_in_window': bool(w['window_faults']),
                         'close_reason': reason,
                         'mass': str(w['mass']),
                         'box': [[str(a), str(b)] for a, b in w['box']],
                         'word': word,
                         'window_complete': _window_completeness(w)}
                if note:
                    entry['note'] = note
                if partial:
                    window_partial = True
                    rec['status'] = 'PARTIAL'
                    rec['unresolved_mass'] = str(F(rec['unresolved_mass']) + w['mass'])
                    rec['partial_paths'].append(entry)
                else:
                    rec['paths'].append(entry)

            def _wchild(w):
                return dict(w, m=dict(w['m']), time=dict(w['time']),
                            clocks=dict(w['clocks']), box=list(w['box']),
                            coord_density=list(w['coord_density']),
                            constraints=list(w['constraints']),
                            history=list(w['history']),
                            window_events=list(w['window_events']),
                            window_faults=list(w['window_faults']))

            def _wsplit(w, coord, cut, reason):
                if w['constraints'] or w['window_splits'] >= budget['max_splits']:
                    return False
                a, b = w['box'][coord]
                if not (a < cut < b):
                    return False
                dens = densities[w['coord_density'][coord]]
                whole = coord_mass(dens, (a, b))
                if whole == 0:
                    return False
                children = []
                for interval in ((a, cut), (cut, b)):
                    child = _wchild(w)
                    part = coord_mass(dens, interval)
                    child['box'][coord] = interval
                    child['mass'] = w['mass'] * (part / whole)
                    child['window_splits'] = w['window_splits'] + 1
                    children.append(child)
                w['window_record']['edges'].append(
                    {'kind': 'window_split', 'parent_mass': str(w['mass']),
                     'child_masses': [str(x['mass']) for x in children],
                     'coordinate': coord, 'cut': str(cut), 'reason': reason})
                wqueue.extend(children)
                return True

            def _wsubdivide(w, reason):
                if (not w['box'] or w['constraints']
                        or w['window_splits'] >= budget['max_splits']):
                    _wclose(w, 'unresolved_window_boundary', partial=True,
                            note='window competition unresolved within the split budget')
                    return
                i = max(range(len(w['box'])),
                        key=lambda j: w['box'][j][1] - w['box'][j][0])
                a, b = w['box'][i]
                if not _wsplit(w, i, (a + b) / 2, reason):
                    _wclose(w, 'unresolved_window_boundary', partial=True,
                            note='window competition unresolved within the split budget')

            def _wviolation(t, source, mid, after, w):
                timing = [{'transition': e['transition'], 'time_affine': e['time_affine']}
                          for e in w['window_events']]
                return {'kind': 'completion_boundary_biconditional',
                        'discovery': 'observation-window propagation',
                        'sequence': list(w['history']) + [t['id']],
                        'transition': t['id'], 'timing': timing,
                        'source_marking': dict(source), 'middle_marking': mid,
                        'after_marking': after,
                        'sample_box': [[str(a), str(b)] for a, b in w['box']],
                        'ruling': 'reports/v2_evidence/theory_ruling_boundary_20261202.md'}

            def _expand_window(w):
                nonlocal window_violation
                rec = w['window_record']
                m = w['m']
                if m in nm:
                    _wclose(w, 'normal_termination')
                    return
                en = [t for t in ts if enabled(m, t)]
                if not en:
                    _wclose(w, 'deadlock')
                    return
                imm = [t for t in en if t['kind'] == 'immediate']
                if imm:
                    expr = a_add(w['time'], w['window_end_expr'], -1)
                    be = region_bounds(expr, w['box'], w['constraints'])
                    if be is None:
                        _wclose(w, 'window_bound_not_certified', partial=True)
                        return
                    if be[0] > 0:
                        _wclose(w, 'window_end',
                                note='immediate event strictly after tau_c+B_d')
                        return
                    if be[1] > 0:
                        coord = a_single_coord(expr)
                        ok = False
                        if coord is not None and not w['constraints']:
                            ok = _wsplit(w, coord, -expr.get(-1, F(0)) / expr[coord],
                                         'b_d window boundary')
                        if not ok:
                            _wclose(w, 'unresolved_window_boundary', partial=True)
                        return
                    total = sum((t['w'] for t in imm), F(0))
                    children = []
                    for t in imm:
                        child = _wchild(w)
                        child['mass'] = w['mass'] * (t['w'] / total)
                        mid, m2 = fire(m, t)
                        if m not in cm and ((t['id'] in completions) != (m2 in cm)):
                            window_violation = _wviolation(t, m, mid, m2, w)
                            return
                        child['m'] = m2
                        child['history'].append(t['id'])
                        child['window_events'] = w['window_events'] + [_wevent(t, w['time'])]
                        if t['id'] in faults:
                            child['window_faults'] = w['window_faults'] + [t['id']]
                        _activate(ts, densities, child, mid, t['id'])
                        children.append(child)
                    rec['edges'].append(
                        {'kind': 'window_fire', 'parent_mass': str(w['mass']),
                         'transitions': [t['id'] for t in imm],
                         'child_masses': [str(x['mass']) for x in children]})
                    wqueue.extend(children)
                    return
                unis = [t for t in en if t['kind'] in ('uniform', 'poly')]
                winners = []
                for t in unis:
                    ok = True
                    for u in unis:
                        if u is t:
                            continue
                        b = region_bounds(
                            a_add(w['clocks'][t['id']], w['clocks'][u['id']], -1),
                            w['box'], w['constraints'])
                        if b is None or b[1] > 0:
                            ok = False
                            break
                    if ok:
                        winners.append(t)
                if len(winners) != 1:
                    _wsubdivide(w, 'window competition unresolved')
                    return
                t = winners[0]
                d = w['clocks'][t['id']]
                be = region_bounds(a_add(d, w['window_end_expr'], -1),
                                   w['box'], w['constraints'])
                bd = region_bounds(d, w['box'], w['constraints'])
                if be is None or bd is None:
                    _wclose(w, 'window_bound_not_certified', partial=True)
                    return
                if be[0] > 0:
                    _wclose(w, 'window_end')
                    return
                if bd[0] > horizon:
                    _wclose(w, 'window_horizon')
                    return
                if be[1] > 0 or bd[1] > horizon:
                    if be[0] == 0:
                        _wclose(w, 'window_end',
                                note='zero-mass endpoint face at tau_c+B_d is in-window; '
                                     'positive-mass interior beyond the window')
                        return
                    if bd[0] == horizon and bd[1] > horizon:
                        _wclose(w, 'window_horizon',
                                note='zero-mass endpoint face at the horizon is in-window; '
                                     'positive-mass interior beyond the horizon')
                        return
                    if be[1] > 0:
                        expr = a_add(d, w['window_end_expr'], -1)
                        reason = 'b_d window boundary'
                    else:
                        expr = a_add(d, {-1: horizon}, -1)
                        reason = 'b_d horizon boundary'
                    coord = a_single_coord(expr)
                    ok = False
                    if coord is not None and not w['constraints']:
                        ok = _wsplit(w, coord, -expr.get(-1, F(0)) / expr[coord], reason)
                    if not ok:
                        _wclose(w, 'unresolved_window_boundary', partial=True)
                    return
                child = _wchild(w)
                child['time'] = dict(d)
                mid, m2 = fire(m, t)
                if m not in cm and ((t['id'] in completions) != (m2 in cm)):
                    window_violation = _wviolation(t, m, mid, m2, w)
                    return
                child['m'] = m2
                child['history'].append(t['id'])
                child['window_events'] = w['window_events'] + [_wevent(t, d)]
                if t['id'] in faults:
                    child['window_faults'] = w['window_faults'] + [t['id']]
                _activate(ts, densities, child, mid, t['id'])
                rec['edges'].append(
                    {'kind': 'window_fire', 'parent_mass': str(w['mass']),
                     'transitions': [t['id']],
                     'child_masses': [str(child['mass'])]})
                wqueue.append(child)

            for idx, leaf in enumerate(leaves):
                if leaf['reason'] != 'first_completion' or leaf['termination'] != 'z_c':
                    continue
                if F(leaf['mass']) == 0:
                    continue
                tau = _decode_affine(leaf['time_affine'])
                end = a_add(tau, {-1: b_d})
                c_start, c_end = a_const(tau), a_const(end)
                rec = {'leaf': idx,
                       'completion_history': list(leaf['history']),
                       'window_start': _encode_affine(tau),
                       'window_end': _encode_affine(end),
                       'window': [str(c_start) if c_start is not None else 'affine',
                                  str(c_end) if c_end is not None else 'affine'],
                       'horizon': str(horizon), 'status': 'COMPLETE',
                       'paths': [], 'partial_paths': [], 'edges': [],
                       'unresolved_mass': '0',
                       'word_rule': 'visible labels of the post-completion events, in order'}
                w = {'m': {p: int(n) for p, n in leaf['marking'].items()},
                     'time': dict(tau),
                     'clocks': {k: _decode_affine(v)
                                for k, v in leaf['clock_deadlines'].items()},
                     'box': [(F(a), F(b)) for a, b in leaf['box']],
                     'coord_density': list(leaf['coord_density']),
                     'constraints': [tuple(c) for c in leaf['constraints']],
                     'mass': F(leaf['mass']),
                     'fault': bool(leaf['fault_before_completion']),
                     'done': True, 'history': list(leaf['history']),
                     'window_open': True, 'window_record': rec,
                     'window_events': [], 'window_faults': [],
                     'window_end_expr': end, 'window_splits': 0}
                window_records.append(rec)
                window_by_leaf[idx] = rec
                wqueue.append(w)
            while wqueue:
                w = wqueue.pop()
                if window_violation is not None:
                    break
                if wcount >= budget['max_nodes']:
                    _wclose(w, 'budget', partial=True,
                            note='window work exceeded max_nodes')
                    continue
                wcount += 1
                _expand_window(w)
            for rec in window_records:
                leaf_mass = F(leaves[rec['leaf']]['mass'])
                closed = sum((F(x['mass']) for x in rec['paths']), F(0))
                partial = sum((F(x['mass']) for x in rec['partial_paths']), F(0))
                if closed + partial != leaf_mass:
                    raise InternalInconsistency(
                        'window mass does not conserve the frozen leaf mass')
                if F(rec['unresolved_mass']) != partial:
                    raise InternalInconsistency(
                        'window partial mass does not match unresolved mass')
            if window_violation is not None:
                result.update({'input_status': 'INVALID_MODEL',
                               'execution_status': 'NOT_EXECUTED',
                               'model_validity': 'INVALID',
                               'reason': 'reachable completion-boundary biconditional violation '
                                         'with a feasible schedule (ruling A)',
                               'boundary_witness': window_violation,
                               'verdict_capability': 'NONE_INVALID_MODEL'})
                return result

        # [PUA-DIAGNOSIS] 目标一：H_psi 窗口分类精确化
        # 问题是：原直接遍历分类会混淆窗口覆盖情况；证据是原 1413-1427 中对 first_fault_time
        # 的分类是事后的，不能保证完成路径的分组准确性。
        # 下一步动作是用 _classify_by_window 前置分组，记录每组完成对的原子与支撑。
        
        # Classify completed leaves by H_psi window (modified TeX lines 826-835, 1537)
        window_groups = _classify_by_window(leaves, h_psi)
        
        bc_status_mass = {'satisfied': F(0), 'violation': F(0),
                          'unresolved': F(0), 'not_applicable': F(0)}
        witnesses = []
        v_c = '⊥'
        h1_window_mass = {'H1': F(0), 'H0_for_window': F(0), 'UNRESOLVED': F(0)}
        
        # Mark window classification on each leaf (from pre-grouped classification)
        for group, leaves_in_group in window_groups.items():
            for x in leaves_in_group:
                x['h1_window'] = group
                h1_window_mass[group] += F(x['mass'])
        
        # [PUA-DIAGNOSIS] 目标二：z_h 端点先闭包判断
        # 问题是：原 1435-1442 直接违反判决不考虑端点区的可达性；证据是未检查
        # completion_time == B_c 的端点支持。下一步动作是用 _analyze_endpoint_closure 
        # 判决，三值结果决定记录状态。
        
        # Apply endpoint closure analysis before B_c violation detection (modified TeX line 842)
        by_id = {t['id']: t for t in ts}  # z_h endpoint closure lookup
        for x in leaves:
            m = F(x['mass'])
            if m == 0:
                continue
            faulted = x['fault_before_completion']
            box = [(F(a), F(b)) for a, b in x['box']]
            cons = [tuple(c) for c in x['constraints']]
            f_expr = _decode_affine(x['first_fault_time'])
            
            if b_c is not None:
                if not faulted:
                    x['b_c_status'] = 'not_applicable'
                elif x['termination'] in ('z_d', 'z_e'):
                    x['b_c_status'] = 'violation'
                    x['b_c_note'] = 'faulted noncompletion termination (frozen TeX line 1615)'
                elif x['termination'] == 'z_h':
                    # [PUA生效 🔥] 新增端点闭包判决：completion_time == B_c 的可达性检查
                    theta = a_add({-1: horizon}, f_expr or {}, -1)
                    b = region_bounds(theta, box, cons)
                    x['b_c_delay'] = [str(b[0]), str(b[1])] if b else None
                    
                    # Endpoint closure analysis (frozen TeX line 842)
                    closure_ok = _analyze_endpoint_closure(ts, densities, by_id, initial, x, b_c)
                    
                    if closure_ok is None:
                        # Undecided: cannot determine closure
                        x['b_c_status'] = '⊥'
                        x['b_c_note'] = 'endpoint_pending: closure analysis inconclusive'
                    elif closure_ok is False:
                        # Closure failed: endpoint unreachable or unsupported
                        x['b_c_status'] = 'violation'
                        x['b_c_note'] = 'endpoint zone unreachable or unsupported (frozen TeX line 842)'
                    else:
                        # Closure succeeded: proceed with theta_f bounds check
                        if b and b[0] >= b_c:
                            x['b_c_status'] = 'violation'
                            x['b_c_note'] = ('theta_f(horizon) >= B_c with endpoint closure; '
                                           'endpoint equality violates (frozen TeX line 842)')
                        else:
                            x['b_c_status'] = 'unresolved'
                elif x['termination'] == 'z_c':
                    delay = a_add(_decode_affine(x['time_affine']), f_expr or {}, -1)
                    b = region_bounds(delay, box, cons)
                    if b is None:
                        x['b_c_status'] = 'unresolved'
                    else:
                        x['b_c_delay'] = [str(b[0]), str(b[1])]
                        if b[1] <= b_c:
                            x['b_c_status'] = 'satisfied'
                        elif b[0] > b_c:
                            x['b_c_status'] = 'violation'
                        else:
                            x['b_c_status'] = 'unresolved'
                else:
                    x['b_c_status'] = 'unresolved'
                
                bc_status_mass[x['b_c_status']] += m
                if x['b_c_status'] == 'violation':
                    # [PUA-DIAGNOSIS] 目标三：H_psi 后故障死锁隔离
                    # 问题是：原 1461-1465 的 witnesses 收集不区分 H1/H0-for-window；证据是
                    # 未在 H_psi 窗口后对死锁进行隔离分析。下一步动作是仅将 H1 窗口违反入 witnesses，
                    # H0 窗口仅作观察。
                    
                    # Only H1 window violations are entered as witnesses (modified TeX lines 1537, 1615)
                    if x.get('h1_window') == 'H1':
                        witnesses.append({'history': x['history'], 'termination': x['termination'],
                                          'marking': x['marking'], 'b_c_delay': x.get('b_c_delay'),
                                          'note': x.get('b_c_note'),
                                          'h1_window': 'H1'})
                        # H1 violations count toward v_c in the three-condition
                        # composition below (single source of truth).
                    else:
                        # H0-for-window violations: observe but do not enter witnesses
                        # Mark as observation only, not a counted witness
                        x['b_c_observation'] = {'window': x.get('h1_window', 'UNRESOLVED'),
                                                'termination': x['termination'],
                                                'note': 'outside H_psi window; deadlock not counted'}

        # [修改目标三] v_c 三条件合成（支持层语义，替代已删除的
        # all_global_support 分支——该分支在存在正质量 H1 违反记录时仍可能
        # 置 v_c=1，语义错误）：
        #   v_c = 0  : 存在正质量 H1 完成违反，或任一零测面相切验证出
        #              认证违反见证（v_c 是支持层全称性质，一个认证面上
        #              违反点即可判定）；
        #   v_c = 1  : 所有正质量叶干净 + 所有零测面全区域证明干净 +
        #              无未决（无 frontier、无未决窗口/B_c 状态、无未决
        #              面、有效性 VALID）；三条缺一保持 ⊥；
        #   v_c = '⊥': 其他一切情形。H0-for-window 违反仅观察，不计入。
        positive_leaves = [x for x in leaves if F(x['mass']) > 0]
        h1_violations = [x for x in positive_leaves
                         if x.get('b_c_status') == 'violation'
                         and x.get('h1_window') == 'H1']
        h1_pending = [x for x in positive_leaves
                      if x['fault_before_completion']
                      and (x.get('h1_window') == 'UNRESOLVED'
                           or (x.get('h1_window') == 'H1'
                               and x.get('b_c_status') in (None, 'unresolved', '⊥')))]
        face_violations = [r for r in zero_mass_boundaries
                           if r['status'] == 'violated']
        face_pending = [r for r in zero_mass_boundaries
                        if r['status'] == 'unresolved']
        if h1_violations or face_violations:
            v_c = 0
        elif (h1_pending or face_pending or frontier
              or validity_status != 'VALID'):
            v_c = '⊥'
        else:
            v_c = 1

        # Positive-mass counterexamples disprove universality; zero-measure
        # faces are covered by the full-region tie-walk above, so a clean
        # sweep here is a record-level support proof, never a certificate.

        # ---------------- observation pushforward ----------------
        # mark -> hypothesis -> [(a, b, poly)] unnormalized g_h.  The mark is
        # the post-completion window word ("" when the channel is absent), so
        # different words stay different observation values at the same time.
        contribs = {'': {0: [], 1: []}}
        atoms = {}                  # key -> [mass_h0, mass_h1]
        unresolved_push = {0: F(0), 1: F(0)}
        joint_records = []
        joint_unresolved = {0: F(0), 1: F(0)}
        for idx, x in enumerate(leaves):
            m = F(x['mass'])
            if m == 0:
                continue
            h = 1 if x['fault_before_completion'] else 0
            # B_d>0: the post-completion window word is a discrete mark on the
            # same frozen leaf.  Frozen leaves are never mutated here.
            word_mass = None
            word_unresolved = F(0)
            wrec = window_by_leaf.get(idx)
            if wrec is not None:
                word_mass = {}
                for path in wrec['paths']:
                    word_mass[path['word']] = (word_mass.get(path['word'], F(0))
                                               + F(path['mass']))
                word_unresolved = F(wrec['unresolved_mass'])
            if x['termination'] != 'z_c':
                # The wire exposes completion time, not internal termination
                # codes.  All noncompletion records have unavailable time.
                key = 'completion_time:unavailable'
                atoms.setdefault(key, [F(0), F(0)])[h] += m
                continue
            t_aff = _decode_affine(x['time_affine'])
            cst = a_const(t_aff)
            if cst is not None:
                if wrec is not None:
                    # Exact atoms per window word; a partial window keeps its
                    # unresolved share in the Pe upper bound only (never both
                    # an atom and unresolved mass for the same path).
                    for word, wm in sorted(word_mass.items()):
                        key = 'time:%s|%s' % (cst, word)
                        atoms.setdefault(key, [F(0), F(0)])[h] += wm
                    if word_unresolved:
                        unresolved_push[h] += word_unresolved
                else:
                    key = 'time:' + str(cst)
                    atoms.setdefault(key, [F(0), F(0)])[h] += m
                continue
            if word_mass is not None:
                # Non-atomic completion + B_d window: propagate the word
                # JOINTLY with the completion density.  The word labels a
                # sub-region of the completion box, so the joint measure is
                # the completion density restricted to each labelled region.
                # It is never P(word) * f_completion(t), and it is never an
                # atom at one chosen completion instant.  Paths outside the
                # exact fragment stay unresolved and only widen the certified
                # outer enclosure.
                by_word, joint_residual, joint_reasons = _joint_window_density(
                    x, wrec, densities)
                if by_word is None:
                    unresolved_push[h] += m
                    joint_unresolved[h] += m
                    x['pushforward'] = ('unresolved_joint_window:'
                                        + (joint_reasons[0] if joint_reasons
                                           else 'unknown'))
                    joint_records.append({
                        'leaf': idx, 'hypothesis': h, 'leaf_mass': str(m),
                        'status': 'UNRESOLVED', 'words': [],
                        'unresolved_mass': str(m),
                        'reasons': sorted(set(joint_reasons))})
                    continue
                for word, pieces in by_word.items():
                    contribs.setdefault(word, {0: [], 1: []})[h].extend(pieces)
                if joint_residual:
                    unresolved_push[h] += joint_residual
                    joint_unresolved[h] += joint_residual
                x['pushforward'] = ('exact_joint_window' if not joint_residual
                                    else 'partial_joint_window')
                word_entries = []
                for word in sorted(by_word):
                    pieces = by_word[word]
                    word_entries.append({
                        'word': word,
                        'mass': str(integrate_piecewise(pieces)),
                        'time_support': [str(min(a for a, _, _ in pieces)),
                                         str(max(b for _, b, _ in pieces))],
                        'pieces': _pieces_record(pieces)})
                joint_records.append({
                    'leaf': idx, 'hypothesis': h, 'leaf_mass': str(m),
                    'completion_time': _encode_affine(x['time_affine']),
                    'status': ('EXACT' if not joint_residual
                               else 'OUTER_ENCLOSURE'),
                    'words': word_entries,
                    'unresolved_mass': str(joint_residual),
                    'reasons': sorted(set(joint_reasons))})
                continue
            j = a_single_coord(t_aff)
            if j is None:
                unresolved_push[h] += m
                x['pushforward'] = 'unresolved_not_single_coordinate'
                continue
            dens_list = [densities[tid] for tid in x['coord_density']]
            box = [(F(a), F(b)) for a, b in x['box']]
            cons = [tuple(c) for c in x['constraints']]
            rm = region_mass(dens_list, box, cons)
            if rm is None or rm == 0:
                unresolved_push[h] += m
                x['pushforward'] = 'unresolved_region_mass'
                continue
            slices = slice_pieces(dens_list, box, cons, j)
            if slices is None:
                unresolved_push[h] += m
                x['pushforward'] = 'unresolved_multi_constraint_region'
                continue
            prod = multiply_piecewise(list(dens_list[j]['pieces']), slices)
            total = integrate_piecewise(prod)
            if total != rm:
                raise InternalInconsistency('slice mass does not match region mass')
            scale = m / total
            pieces = [(a, b, p_scale(poly, scale)) for a, b, poly in prod]
            if integrate_piecewise(pieces) != m:
                raise InternalInconsistency('pushforward does not integrate to leaf mass')
            contribs[''][h].extend(pieces)
            x['pushforward'] = 'exact'

        # ---------------- diagnostic stage ----------------
        q0, q1 = q[0], q[1]
        pe = ga = None
        regions, boundaries = [], []
        u_h = {0: unresolved_push[0], 1: unresolved_push[1]}
        for x in frontier:
            u_h[1 if x['fault_before_completion'] else 0] += F(x['mass'])
        unresolved_obs = u_h[0] + u_h[1]
        if not fm and q0 > 0 and q1 > 0:
            pe, ga, regions, boundaries = _diagnose_by_mark(
                contribs, atoms, q0, q1, pi0, pi1, delta)
            if unresolved_obs > 0:
                # validated enclosures (never below the trivial fallback of
                # frozen TeX line 1969): dropping unresolved mass lowers the
                # pointwise min, so the resolved-only integral is a valid Pe
                # lower bound.  For the upper bound BOTH hypothesis shares
                # can raise the Bayes error: unresolved H0 mass raises
                # min(pi0 P0, pi1 P1) on bins where H1 dominates, and
                # unresolved H1 mass raises it on different bins where H0
                # dominates.  A max(...) is therefore not valid in general
                # (it accounts for only one side); the two shares add, capped
                # by the trivial bound min(pi0, pi1).  Reliability cannot be
                # certified under an adversarial unresolved shift, so Gamma
                # falls back to the trivial [0, 1].
                pe = (pe[0], _pe_upper_with_unresolved(
                    pe[1], pi0, pi1, u_h[0], q0, u_h[1], q1))
                ga = (F(0), F(1))

        # ---------------- support-layer critical-pair certificate ----------
        # Independent replay + coupled DBM (N02 v5): both histories are
        # replayed with exact rational firing times, each run's own H0/H1 and
        # B_c are recomputed, Y is derived from the run (not supplied), and
        # the two path polytopes are coupled exactly.  Any missing field or
        # unsolved LP is fail-closed; zero leaf mass is NOT a rejection.
        normal_candidate = None
        for x in positive_leaves:
            if not x['fault_before_completion'] and x['termination'] == 'z_c':
                normal_candidate = {'history': list(x['history']),
                                    'marking': dict(x['marking']),
                                    'fault': False, 'completed': True,
                                    # Leaves denote a region; instantiate one
                                    # concrete normal run so the completion
                                    # instant is comparable (never inferred).
                                    'firing_times': _leaf_concrete_times(x),
                                    'h1_window': x.get('h1_window')}
                break
        zero_leaves = [x for x in leaves if x.get('zero_mass_boundary')]
        for x, report in zip(zero_leaves, zero_mass_boundaries):
            faulty_candidate = None
            for face in report['faces']:
                witness = face.get('witness')
                if witness and witness.get('boundary_history') is not None:
                    faulty_candidate = {
                        'history': list(witness['boundary_history']),
                        'marking': witness.get('marking'),
                        'fault': True,
                        'completed': witness.get('termination') == 'z_c',
                        'firing_times': list(witness.get('firing_times') or []),
                        'h1_window': witness.get('h1_window'),
                        'b_c_status': witness.get('b_c_status')}
                    break
            if faulty_candidate is None:
                for term in report['terminals']:
                    if term.get('faulted') and term.get('history'):
                        replay = term.get('replay') or {}
                        faulty_candidate = {
                            'history': list(term['history']), 'marking': None,
                            'fault': True,
                            'completed': term.get('termination') == 'z_c',
                            'firing_times': list(replay.get('firing_times') or []),
                            'h1_window': term.get('h1_window'),
                            'b_c_status': term.get('b_c_status')}
                        break
            ok, pair_record = certify_critical_pair(
                ts, initial, cm, faults, completions,
                normal_candidate, faulty_candidate,
                protocol={'kind': 'completion_time_continuous'},
                h_psi=h_psi, b_c=b_c, b_d=b_d, horizon=horizon,
                mass=x['mass'])
            attrs = x['witness_attributes']
            attrs['support_layer_critical_pair'] = ok
            attrs['critical_pair_record'] = pair_record
            # The four layers are recorded separately and never impersonate
            # each other: support feasibility, mass, the def:prob-critical-pair
            # status and the B_c completion-violation status.
            attrs['support_feasible'] = pair_record['support_feasible']
            attrs['mass'] = pair_record['mass']
            attrs['critical_pair_status'] = pair_record['critical_pair_status']
            attrs['completion_violation_status'] = (
                pair_record['completion_violation_status'])
            # A support-layer violation may be reported through the pair ONLY
            # when the certificate is complete; otherwise the violation (if
            # any) rests solely on the certified face witness above.
            attrs['critical_pair_support_violation'] = bool(
                ok and report['status'] == 'violated')

        # ---------------- applicability and verdict ----------------
        validity_proved = (not frontier and validity_status == 'VALID')
        # Until the window classification is implemented in propagation,
        # protect verdicts when a leaf's first fault is outside or straddles
        # H_psi.  Such leaves cannot be normalized using path-fault classes.
        window_unresolved = h_psi is None or any(
            F(x['mass']) > 0 and x.get('h1_window') !=
            ('H1' if x['fault_before_completion'] else 'H0_for_window')
            for x in leaves)
        if fm or window_unresolved:
            # Completed leaves with certified window class give lower bounds.
            # Prefixes and unresolved window membership remain unassigned.
            q0_lower = h1_window_mass['H0_for_window'] if h_psi is not None else F(0)
            q1_lower = h1_window_mass['H1'] if h_psi is not None else F(0)
            result['q'] = {'H0': [str(q0_lower), str(1 - q1_lower)],
                           'H1': [str(q1_lower), str(1 - q0_lower)]}
            pe, ga = (F(0), min(pi0, pi1)), (F(0), F(1))
            validity_proved = False
        else:
            result['q'] = {'H0': [str(q0), str(q0)], 'H1': [str(q1), str(q1)]}
        if not validity_proved:
            a_p = '⊥'
        elif q0 == 0 or q1 == 0:
            a_p = 0
        else:
            a_p = 1
        pe_out = ga_out = None
        v_p = None
        pe_lo = pe[0] if pe else F(0)
        pe_hi = pe[1] if pe else min(pi0, pi1)
        ga_lo = ga[0] if ga else F(0)
        ga_hi = ga[1] if ga else F(1)
        if a_p == 1:
            pe_out = {'lower': str(pe_lo), 'upper': str(pe_hi),
                      'exact': str(pe_lo) if pe_lo == pe_hi else None}
            ga_out = {'lower': str(ga_lo), 'upper': str(ga_hi),
                      'exact': str(ga_lo) if ga_lo == ga_hi else None}
            v_p = decide_verdict(1, v_c, pe_lo, pe_hi, ga_lo, ga_hi, epsilon, gamma_thr)
        elif a_p == '⊥':
            pe_out = {'lower': str(pe_lo), 'upper': str(pe_hi), 'exact': None}
            ga_out = {'lower': str(ga_lo), 'upper': str(ga_hi), 'exact': None}
        result.update({'a_P': a_p, 'v_c': v_c, 'v_P': v_p,
                       'math_verdict': v_p if a_p == 1 else None,
                       'decision': {'branch': _branch(a_p, v_c, pe_lo, pe_hi,
                                                      ga_lo, ga_hi,
                                                      epsilon, gamma_thr, v_p)},
                       'Pe': pe_out, 'Gamma': ga_out,
                       'regions': regions, 'decision_boundaries': boundaries,
                       'threshold_roots': {
                           'bayes': sorted({b['y'] for b in boundaries
                                            if b['kind'] == 'bayes_posterior_half'},
                                           key=F),
                           'reliability': sorted({b['y'] for b in boundaries
                                                  if b['kind'].startswith('reliability')},
                                                 key=F)},
                       'atoms': [{'key': k, 'class_mass': [str(v[0]), str(v[1])]}
                                 for k, v in sorted(atoms.items())],
                       'leaves': leaves, 'frontier': frontier, 'edges': edges,
                       'leaf_mass': str(lm), 'frontier_mass': str(fm),
                       'total_mass': str(lm + fm),
                       'unresolved_observation_mass': str(unresolved_obs),
                       'expanded_nodes': count,
                       'input_status': 'PARTIALLY_VALIDATED' if validity_status == 'VALID'
                                       else 'VALIDITY_UNRESOLVED',
                       'model_validity': validity_status,
                       'support_status': 'UNCERTIFIED',
                       'execution_status': ('EXHAUSTED' if not frontier and not window_partial
                                            else 'PARTIAL'),
                       'verdict_capability': 'CONTINUOUS_EXACT_FRAGMENT_V12_V13',
                       'spec': {k: str(v) for k, v in
                                (('pi0', pi0), ('pi1', pi1), ('epsilon', epsilon),
                                 ('delta', delta), ('gamma', gamma_thr))}})
        if validity_status != 'VALID':
            result['validity_detail'] = validity_payload
        if h_psi is not None:
            result['h_psi'] = {'H_psi': str(h_psi), 'basis': 'record_level_first_fault_time',
                               'h1_mass': str(h1_window_mass['H1']),
                               'h0_for_window_mass': str(h1_window_mass['H0_for_window']),
                               'unresolved_window_mass': str(h1_window_mass['UNRESOLVED'])}
        if b_c is not None:
            if v_c == 0:
                result['v_c_basis'] = (
                    'positive_mass_h1_completion_counterexample' if h1_violations
                    else 'zero_measure_face_violation_witness')
            else:
                result['v_c_basis'] = ('record_level_completion_support_candidate_'
                                       'not_a_certificate')
            result['b_c'] = {'B_c': str(b_c),
                             'status_mass': {k: str(v) for k, v in bc_status_mass.items()},
                             'witnesses': witnesses,
                             'endpoint_rule': ('z_h: theta_f(horizon) >= B_c violates with equality '
                                               'included (frozen TeX line 842)')}
        result['zero_mass_boundaries'] = zero_mass_boundaries
        if b_d_active:
            # Ruling yi items 3-4: the observation windows are record-level
            # evidence BESIDE the frozen leaves.  They never enter the
            # diagnostic leaf/frontier/edge ledger or the q/v_c computation;
            # only the observation distribution (and therefore Pe/Gamma) can
            # move.
            result['observation_windows'] = window_records
            result['b_d'] = {
                'B_d': str(b_d),
                'basis': 'record_level_observation_window_candidate',
                'window_rule': ('post-completion observation over '
                                '[tau_c, min{tau_c+B_d, horizon}], a closed interval '
                                '(frozen TeX lines 670-675); persistent clocks keep their '
                                'sampled absolute deadlines (no resampling); an event at '
                                'exactly tau_c+B_d or the horizon is in-window'),
                'isolation': ('frozen z_c leaves, fault hypotheses, first-completion '
                              'times and the B_c/v_c verdict are fixed at the completing '
                              'firing; window events only extend the observation record '
                              '(ruling yi item 4)'),
                'windows': len(window_records),
                'partial_windows': sum(1 for rec in window_records
                                       if rec['status'] == 'PARTIAL'),
                'unresolved_window_mass': str(sum(
                    (F(rec['unresolved_mass']) for rec in window_records), F(0))),
                'observation_effect': ('window words refine constant-time completion '
                                       'atoms; non-atomic completion times are propagated '
                                       'jointly with the word over each labelled window '
                                       'sub-region, and any path outside the exact '
                                       'fragment stays an outer enclosure (never word '
                                       'marginals multiplied by the time density)')}
            result['joint_window'] = _joint_window_report(
                joint_records, joint_unresolved, b_d)
        result['reason'] = ('exact rational path-event propagation with constraint-aligned '
                            'competition splits and exact piecewise-polynomial pushforward; '
                            'support certification, Q2/Q3 binning and independent replay remain open')
        return result
    except InvalidInput as exc:
        result.update({'input_status': 'INVALID_INPUT', 'execution_status': 'NOT_EXECUTED',
                       'reason': str(exc), 'verdict_capability': 'NONE_INPUT_REJECTED'})
        return result
    except Unsupported as exc:
        result.update({'input_status': 'UNSUPPORTED', 'execution_status': 'NOT_EXECUTED',
                       'reason': str(exc), 'verdict_capability': 'NONE_UNSUPPORTED_DOMAIN'})
        return result
    except (InputError, KeyError, TypeError, ValueError) as exc:
        result.update({'input_status': 'INVALID_OR_UNSUPPORTED', 'execution_status': 'NOT_EXECUTED',
                       'reason': str(exc), 'verdict_capability': 'NONE_INPUT_REJECTED'})
        return result
