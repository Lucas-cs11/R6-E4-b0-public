"""Exact Q2/Q3 observation pushforward from recorded path-event leaves.

The frozen observation maps are

* ``Q1(t) = t`` (continuous identity; no finite bin partition),
* ``Q2(t) = floor(2t)/2`` (half-unit half-open bins),
* ``Q3(t) = floor(t)`` (unit half-open bins).

A bin of width ``w`` is the half-open interval ``[k*w, (k+1)*w)``.  The outer
tail ``[ceil(H/w)*w, +infinity)`` is kept so a completion at exactly the
horizon is observed as the value it really has (``Q3(5) = 5``); values equal
to a cut belong to the bin on the right.  The constant-time atom rule and the
zero-mass boundary rule are deliberately different:

* a leaf whose ``time_affine`` is a constant ``c`` is an atom at ``c`` and is
  assigned to the bin whose half-open interval contains ``c``;
* a leaf whose ``time_affine`` is nonconstant contributes the closed interval
  ``[lo, hi]`` of its affine time over the sample box.  If that whole interval
  lies in one bin, the leaf mass is assigned there; the point at ``hi`` when
  ``hi`` is a cut has zero mass (the underlying sample densities are
  non-atomic), matching the timed engine's own rule.  If the interval crosses
  a cut the mass is recorded as an explicit unresolved interval and is never
  guessed into one bin.

This module is a candidate engineering component.  It does not produce a
risk verdict; ``risk_certificate`` consumes the bins only after checking the
coverage and mass ledger returned here.
"""
import math
from fractions import Fraction as F

WIDTHS = {'Q2': F(1, 2), 'Q3': F(1)}
KINDS = ('Q1', 'Q2', 'Q3')


class ObservationError(ValueError):
    """Malformed observation map or leaf evidence."""


# --------------------------------------------------------------------------
# strict rational helpers
# --------------------------------------------------------------------------

def _rat(value, where):
    if isinstance(value, bool) or not isinstance(value, (str, int, F)):
        raise ObservationError('%s must be a rational string or integer' % where)
    try:
        return F(value)
    except (ValueError, ZeroDivisionError):
        raise ObservationError('%s is not a rational' % where)


def _int(value, where):
    if type(value) is not int:
        raise ObservationError('%s must be an integer' % where)
    return value


def _s(value):
    return None if value is None else str(value)


def _decode_affine(encoded, where='time_affine'):
    if encoded is None:
        return None
    if not isinstance(encoded, dict):
        raise ObservationError('%s must be an affine dict' % where)
    expr = {}
    for key, value in encoded.items():
        if isinstance(key, bool) or not isinstance(key, (str, int)):
            raise ObservationError('%s has a non-integer coordinate key' % where)
        try:
            coord = int(key)
        except (TypeError, ValueError):
            raise ObservationError('%s has a non-integer coordinate key' % where)
        if coord < -1:
            raise ObservationError('%s has a negative coordinate' % where)
        coeff = _rat(value, '%s[%r]' % (where, key))
        if coeff:
            expr[coord] = expr.get(coord, F(0)) + coeff
    return {coord: coeff for coord, coeff in expr.items() if coeff}


def _constant_value(expr):
    if expr is None:
        return None
    for coord, coeff in expr.items():
        if coord != -1 and coeff:
            return None
    return expr.get(-1, F(0))


def _box(leaf):
    raw = leaf.get('box')
    if raw is None:
        raw = leaf.get('sample_support')
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise ObservationError('leaf box must be a list')
    box = []
    for index, interval in enumerate(raw):
        if not isinstance(interval, (list, tuple)) or len(interval) != 2:
            raise ObservationError('leaf box[%d] must be [lo, hi]' % index)
        lo = _rat(interval[0], 'box[%d].lo' % index)
        hi = _rat(interval[1], 'box[%d].hi' % index)
        if lo > hi:
            raise ObservationError('leaf box[%d] is inverted' % index)
        box.append((lo, hi))
    return box


def _affine_bounds(expr, box):
    if expr is None:
        return None
    constant = _constant_value(expr)
    if constant is not None:
        return constant, constant
    if box is None:
        return None
    low = high = expr.get(-1, F(0))
    for coord, coeff in expr.items():
        if coord == -1:
            continue
        if coord < 0 or coord >= len(box):
            return None
        a, b = box[coord]
        low += coeff * (a if coeff >= 0 else b)
        high += coeff * (b if coeff >= 0 else a)
    return low, high


# --------------------------------------------------------------------------
# observation maps and bins
# --------------------------------------------------------------------------

def _canonical_kind(text):
    value = text.strip().upper()
    if value in KINDS:
        return value
    compact = value.replace(' ', '')
    if 'FLOOR(2' in compact or 'HALF_UNIT' in compact:
        return 'Q2'
    if 'FLOOR(T)' in compact or 'UNIT' in compact:
        return 'Q3'
    if 'IDENTITY' in compact or 'CONTINUOUS' in compact:
        return 'Q1'
    return value


def _map_kind(spec):
    if isinstance(spec, str):
        kind = _canonical_kind(spec)
    elif isinstance(spec, dict):
        kind = None
        for key in ('kind', 'q', 'name', 'id', 'quantization'):
            if key in spec and isinstance(spec[key], str):
                kind = _canonical_kind(spec[key])
                break
        if kind is None:
            for candidate in KINDS:
                if candidate in spec:
                    kind = candidate
                    break
        if kind is None and 'width' in spec:
            width = _rat(spec['width'], 'map.width')
            if width == F(1, 2):
                kind = 'Q2'
            elif width == 1:
                kind = 'Q3'
            else:
                raise ObservationError('unsupported quantization width %s' % width)
    else:
        raise ObservationError('observation map must be a string or dict')
    if kind not in KINDS:
        raise ObservationError('unknown observation map %r' % (kind,))
    return kind


def _parse_interval(raw, where, allow_open_end=False):
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ObservationError('%s must be [lo, hi]' % where)
    lo = _rat(raw[0], where + '.lo')
    hi_raw = raw[1]
    if hi_raw is None or (isinstance(hi_raw, str)
                          and hi_raw.lower() in ('inf', '+inf', 'infinity', '+infinity')):
        if not allow_open_end:
            raise ObservationError('%s cannot have an open end' % where)
        hi = None
    else:
        hi = _rat(hi_raw, where + '.hi')
    if lo < 0:
        raise ObservationError('%s must be nonnegative' % where)
    if hi is not None and lo >= hi:
        raise ObservationError('%s must satisfy lo < hi' % where)
    return lo, hi


def _explicit_bins(raw_bins):
    bins = []
    for index, raw in enumerate(raw_bins):
        lo, hi = _parse_interval(raw, 'bins[%d]' % index, allow_open_end=True)
        bins.append((lo, hi))
    bins.sort(key=lambda pair: pair[0])
    for index in range(1, len(bins)):
        previous = bins[index - 1][1]
        current = bins[index][0]
        if previous is None or current < previous:
            raise ObservationError('explicit bins must be disjoint and sorted')
    return bins


def _default_bins(width, horizon):
    # ceil(H / w), exact for rationals.
    count = int(math.ceil(horizon / width))
    if count < 1:
        raise ObservationError('horizon must be positive')
    bins = [(k * width, (k + 1) * width) for k in range(count)]
    bins.append((count * width, None))
    return bins


def _parse_map(spec, horizon):
    if horizon <= 0:
        raise ObservationError('horizon must be positive')
    kind = _map_kind(spec)
    epsilon = None
    raw_bins = None
    raw_edges = None
    tail = True
    if isinstance(spec, dict):
        if 'epsilon' in spec:
            # Frozen semantics: epsilon bounds risk and never changes the
            # observation map.  It is accepted only so a caller cannot make
            # the assertion by silently changing the binning.
            epsilon = _rat(spec['epsilon'], 'map.epsilon')
        if 'bins' in spec:
            raw_bins = spec['bins']
        if 'edges' in spec:
            raw_edges = spec['edges']
        if 'tail' in spec:
            if type(spec['tail']) is not bool:
                raise ObservationError('map.tail must be a boolean')
            tail = spec['tail']
    if raw_bins is not None and raw_edges is not None:
        raise ObservationError('map cannot supply both bins and edges')
    if raw_bins is not None:
        if not isinstance(raw_bins, list) or not raw_bins:
            raise ObservationError('map.bins must be a nonempty list')
        bins = _explicit_bins(raw_bins)
    elif raw_edges is not None:
        if not isinstance(raw_edges, list) or len(raw_edges) < 2:
            raise ObservationError('map.edges must contain at least two edges')
        edges = [_rat(value, 'map.edges[%d]' % index)
                 for index, value in enumerate(raw_edges)]
        if any(edges[index] >= edges[index + 1] for index in range(len(edges) - 1)):
            raise ObservationError('map.edges must be strictly increasing')
        bins = [(edges[index], edges[index + 1]) for index in range(len(edges) - 1)]
        if tail:
            bins.append((edges[-1], None))
    elif kind == 'Q1':
        bins = []
    else:
        bins = _default_bins(WIDTHS[kind], horizon)
    labels = [lo for lo, _hi in bins]
    if len(set(labels)) != len(labels):
        raise ObservationError('duplicate bin lower edges')
    return {'kind': kind, 'width': WIDTHS.get(kind), 'epsilon': epsilon,
            'bins': bins, 'tail': tail}


def coverage_of_bins(bins, horizon):
    """Closed-cover view of a bin partition over the observation domain.

    Half-open bin membership is decided separately; coverage only asks
    whether the *intervals* of the reported bins tile ``[0, horizon]``.
    """
    intervals = []
    for entry in bins:
        raw = entry.get('interval') if isinstance(entry, dict) else entry
        if raw is None:
            continue
        lo = _rat(raw[0], 'coverage.lo')
        hi_raw = raw[1]
        hi = None if hi_raw is None else _rat(hi_raw, 'coverage.hi')
        if lo >= horizon:
            continue
        if hi is None:
            intervals.append((lo, horizon))
        else:
            intervals.append((lo, min(hi, horizon)))
    intervals = [(lo, hi) for lo, hi in intervals if lo < hi]
    intervals.sort()
    merged = []
    for lo, hi in intervals:
        if not merged or lo > merged[-1][1]:
            merged.append([lo, hi])
        else:
            merged[-1][1] = max(merged[-1][1], hi)
    gaps = []
    cursor = F(0)
    for lo, hi in merged:
        if lo > cursor:
            gaps.append([_s(cursor), _s(lo)])
        cursor = max(cursor, hi)
    if cursor < horizon:
        gaps.append([_s(cursor), _s(horizon)])
    return {'domain': [_s(F(0)), _s(horizon)], 'covers': not gaps,
            'covers_domain': not gaps, 'gaps': gaps,
            'merged': [[_s(lo), _s(hi)] for lo, hi in merged]}


def _find_bin(bins, point):
    for index, (lo, hi) in enumerate(bins):
        if lo <= point and (hi is None or point < hi):
            return index
    return None


def _contained_bin(bins, low, high):
    if low == high:
        return _find_bin(bins, low)
    for index, (lo, hi) in enumerate(bins):
        if not (lo <= low and (hi is None or low < hi)):
            continue
        if hi is None or high <= hi:
            # high == hi is the zero-mass boundary face of a non-atomic
            # affine time; the point itself is not counted there.
            return index
    return None


def _hypothesis(leaf):
    fault = leaf.get('fault_before_completion')
    if fault is True:
        return 'H1'
    if fault is False:
        return 'H0'
    return None


def _empty_bins(spec, horizon):
    out = []
    for index, (lo, hi) in enumerate(spec['bins']):
        out.append({'index': index, 'label': _s(lo),
                    'interval': [_s(lo), None if hi is None else _s(hi)],
                    'lower': _s(lo), 'upper': None if hi is None else _s(hi),
                    'mass': '0', 'class_mass': {'H0': '0', 'H1': '0'},
                    'sources': [], 'exact': True,
                    'kind': spec['kind'], 'mass_basis': 'model_mass'})
    return out


def _internal_bins(public):
    return [(F(entry['interval'][0]),
             None if entry['interval'][1] is None else F(entry['interval'][1]))
            for entry in public]


def _add(bin_entry, mass, hypothesis, index):
    bin_entry['mass'] = str(F(bin_entry['mass']) + mass)
    if hypothesis is not None:
        bin_entry['class_mass'][hypothesis] = str(
            F(bin_entry['class_mass'][hypothesis]) + mass)
    if index not in bin_entry['sources']:
        bin_entry['sources'].append(index)


def observe(leaves, map_spec, horizon):
    """Push recorded leaves forward to exact Q2/Q3 bins.

    ``leaves`` is an iterable of path-event leaves.  Recognized fields are
    ``mass`` (required rational string), ``time_affine`` (encoded affine
    expression, ``{}`` means time 0), ``box``/``sample_support`` (per-sample
    coordinate intervals), ``fault_before_completion`` and ``termination``.
    Non-``z_c`` leaves are kept as termination atoms; they are not completion
    times.  Completion leaves with an unresolved affine interval stay in the
    ``unresolved`` ledger instead of being guessed into a bin.
    """
    horizon_value = _rat(horizon, 'horizon')
    spec = _parse_map(map_spec, horizon_value)
    bins = _empty_bins(spec, horizon_value)
    internals = _internal_bins(bins)
    unresolved = []
    terminations = {}
    out_of_domain = []
    q = {'H0': F(0), 'H1': F(0)}
    leaf_mass = F(0)
    if leaves is None:
        leaves = []
    if not isinstance(leaves, (list, tuple)):
        leaves = list(leaves)

    dynamic_q1 = spec['kind'] == 'Q1' and not spec['bins']

    def add_q1_point(point, mass, hypothesis, index):
        label = _s(point)
        for entry in bins:
            if entry['label'] == label:
                _add(entry, mass, hypothesis, index)
                return
        entry = {'index': len(bins), 'label': label,
                 'interval': [label, label], 'lower': label, 'upper': label,
                 'mass': '0', 'class_mass': {'H0': '0', 'H1': '0'},
                 'sources': [], 'exact': True, 'kind': 'Q1',
                 'mass_basis': 'model_mass'}
        bins.append(entry)
        _add(entry, mass, hypothesis, index)

    for index, leaf in enumerate(leaves):
        if not isinstance(leaf, dict):
            raise ObservationError('leaf[%d] must be a dict' % index)
        if 'mass' not in leaf:
            raise ObservationError('leaf[%d] has no mass' % index)
        mass = _rat(leaf['mass'], 'leaf[%d].mass' % index)
        if mass < 0:
            raise ObservationError('leaf[%d].mass must be nonnegative' % index)
        leaf_mass += mass
        hypothesis = _hypothesis(leaf)
        if hypothesis is not None:
            q[hypothesis] += mass
        termination = leaf.get('termination')
        encoded = leaf.get('time_affine')
        if encoded is None and 'time' in leaf:
            encoded = leaf['time']
        if termination not in (None, 'z_c'):
            terminations[termination] = terminations.get(termination, F(0)) + mass
            continue
        if encoded is None:
            terminations['completion_time:unavailable'] = terminations.get(
                'completion_time:unavailable', F(0)) + mass
            continue
        expr = _decode_affine(encoded, 'leaf[%d].time_affine' % index)
        constant = _constant_value(expr)
        if constant is not None:
            if constant < 0:
                out_of_domain.append({'index': index, 'mass': _s(mass),
                                      'time': _s(constant),
                                      'reason': 'negative_time'})
                continue
            if dynamic_q1:
                add_q1_point(constant, mass, hypothesis, index)
                continue
            target = _find_bin(internals, constant)
            if target is None:
                out_of_domain.append({'index': index, 'mass': _s(mass),
                                      'time': _s(constant),
                                      'reason': 'outside_reported_bins'})
                continue
            _add(bins[target], mass, hypothesis, index)
            continue
        box = _box(leaf)
        bound = _affine_bounds(expr, box)
        if bound is None:
            unresolved.append({'index': index, 'mass': _s(mass),
                               'interval': None, 'reason': 'no_sample_box',
                               'hypothesis': hypothesis})
            continue
        low, high = bound
        target = _contained_bin(internals, low, high)
        if target is not None:
            _add(bins[target], mass, hypothesis, index)
        else:
            unresolved.append({'index': index, 'mass': _s(mass),
                               'interval': [_s(low), _s(high)],
                               'reason': 'affine_interval_straddles_bins',
                               'hypothesis': hypothesis})

    bin_mass = sum((F(entry['mass']) for entry in bins), F(0))
    termination_mass = sum(terminations.values(), F(0))
    unresolved_mass = sum((F(entry['mass']) for entry in unresolved), F(0))
    out_mass = sum((F(entry['mass']) for entry in out_of_domain), F(0))
    accounted = bin_mass + termination_mass + unresolved_mass + out_mass
    error = leaf_mass - accounted
    ledger = {'leaf_mass': _s(leaf_mass), 'bin_mass': _s(bin_mass),
              'termination_mass': _s(termination_mass),
              'unresolved_mass': _s(unresolved_mass),
              'out_of_domain_mass': _s(out_mass),
              'accounted_mass': _s(accounted),
              'error': _s(error),
              'bin_vs_leaf_error': _s(leaf_mass - bin_mass),
              'conserved': error == 0}
    # Every bin carries its assigned exact mass as a lower bound and the
    # global unresolved mass as a conservative upper bound.  The interval is
    # exact exactly when no unresolved mass can fall outside the assignment.
    for entry in bins:
        lower = F(entry['mass'])
        upper = lower + unresolved_mass
        entry['mass_lower'] = _s(lower)
        entry['mass_upper'] = _s(upper)
        entry['mass_interval'] = [_s(lower), _s(upper)]
        entry['exact'] = lower == upper
    coverage = coverage_of_bins(bins, horizon_value)
    return {'schema': 'E4_QUANTIZED_OBSERVATION_V1',
            'map': {'kind': spec['kind'],
                    'width': None if spec['width'] is None else _s(spec['width']),
                    'epsilon_ignored': None if spec['epsilon'] is None
                    else _s(spec['epsilon'])},
            'horizon': _s(horizon_value),
            'bins': bins,
            'mass_by_bin': {entry['label']: entry['mass'] for entry in bins},
            'coverage': coverage,
            'unresolved': unresolved,
            'terminations': {key: _s(value) for key, value in sorted(terminations.items())},
            'out_of_domain': out_of_domain,
            'q': {'H0': _s(q['H0']), 'H1': _s(q['H1'])},
            'mass_basis': 'model_mass',
            'mass_ledger': ledger,
            'status': ('IDENTITY_POINT_BINS' if dynamic_q1 and not unresolved
                       and not out_of_domain else
                       'EXACT' if not unresolved and not out_of_domain
                       else ('PARTIAL' if error == 0 else 'INCONSISTENT'))}


# --------------------------------------------------------------------------
# exact density-region pushforward (continuous F1/F2 real nets)
# --------------------------------------------------------------------------

def _poly_integral(coeffs, a, b):
    total = F(0)
    for degree, coeff in enumerate(coeffs):
        value = _rat(coeff, 'density coefficient')
        total += value * (b ** (degree + 1) - a ** (degree + 1)) / (degree + 1)
    return total


def _region_polys(region):
    raw = region.get('density_lambda')
    if raw is None:
        raw = region.get('density')
    if not isinstance(raw, dict):
        return None
    out = {}
    for key in ('H0', 'H1'):
        coeffs = raw.get(key, [])
        if not isinstance(coeffs, list):
            raise ObservationError('density_lambda.%s must be a list' % key)
        out[key] = coeffs
    return out


def observe_regions(regions, map_spec, horizon):
    """Quantize exact prior-weighted density regions to Q2/Q3 bins.

    This is the continuous-net companion of :func:`observe`: the real F1/F2
    engine already exports exact rational ``density_lambda`` pieces, so each
    Q2/Q3 bin mass is a finite sum of exact polynomial integrals.  The class
    masses in the returned bins are *joint* masses ``pi_h * P_h(bin)``.
    """
    horizon_value = _rat(horizon, 'horizon')
    spec = _parse_map(map_spec, horizon_value)
    bins = _empty_bins(spec, horizon_value)
    for entry in bins:
        entry['mass_basis'] = 'joint_mass'
    internals = _internal_bins(bins)
    unresolved = []
    atoms = {}
    total = F(0)
    if regions is None:
        regions = []
    for index, region in enumerate(regions):
        if not isinstance(region, dict):
            raise ObservationError('region[%d] must be a dict' % index)
        if region.get('kind') == 'atom' or 'at' in region:
            masses = region.get('class_mass') or [region.get('mass', '0'), '0']
            atom_mass = sum((_rat(value, 'atom class mass') for value in masses[:2]), F(0))
            atoms[str(region.get('at'))] = atoms.get(str(region.get('at')), F(0)) + atom_mass
            total += atom_mass
            continue
        raw_interval = region.get('interval')
        if not isinstance(raw_interval, (list, tuple)) or len(raw_interval) != 2:
            raise ObservationError('region[%d] has no interval' % index)
        a = _rat(raw_interval[0], 'region[%d].lo' % index)
        b = _rat(raw_interval[1], 'region[%d].hi' % index)
        if a > b:
            raise ObservationError('region[%d] interval is inverted' % index)
        polys = _region_polys(region)
        if polys is None:
            masses = region.get('class_mass') or ['0', '0']
            region_mass = sum((_rat(value, 'region class mass') for value in masses[:2]), F(0))
            total += region_mass
            unresolved.append({'index': index, 'mass': _s(region_mass),
                               'interval': [_s(a), _s(b)],
                               'reason': 'no_exact_density'})
            continue
        expected = sum((_poly_integral(polys[key], a, b) for key in ('H0', 'H1')), F(0))
        total += expected
        assigned = F(0)
        for bin_index, (lo, hi) in enumerate(internals):
            left = max(a, lo)
            right = b if hi is None else min(b, hi)
            if left >= right:
                continue
            for hypothesis in ('H0', 'H1'):
                value = _poly_integral(polys[hypothesis], left, right)
                if value:
                    bins[bin_index]['class_mass'][hypothesis] = str(
                        F(bins[bin_index]['class_mass'][hypothesis]) + value)
                    assigned += value
            if bin_index not in bins[bin_index]['sources']:
                bins[bin_index]['sources'].append(index)
        # Region mass not in any reported bin (explicit gap map) is explicit.
        if assigned != expected:
            unresolved.append({'index': index, 'mass': _s(expected - assigned),
                               'interval': [_s(a), _s(b)],
                               'reason': 'region_outside_reported_bins'})
    for entry in bins:
        entry['mass'] = str(F(entry['class_mass']['H0'])
                            + F(entry['class_mass']['H1']))
    bin_mass = sum((F(entry['mass']) for entry in bins), F(0))
    atom_mass = sum(atoms.values(), F(0))
    unresolved_mass = sum((F(entry['mass']) for entry in unresolved), F(0))
    accounted = bin_mass + atom_mass + unresolved_mass
    error = total - accounted
    for entry in bins:
        lower = F(entry['mass'])
        upper = lower + unresolved_mass
        entry['mass_lower'] = _s(lower)
        entry['mass_upper'] = _s(upper)
        entry['mass_interval'] = [_s(lower), _s(upper)]
        entry['exact'] = lower == upper
    coverage = coverage_of_bins(bins, horizon_value)
    return {'schema': 'E4_QUANTIZED_OBSERVATION_REGIONS_V1',
            'map': {'kind': spec['kind'],
                    'width': None if spec['width'] is None else _s(spec['width']),
                    'epsilon_ignored': None if spec['epsilon'] is None
                    else _s(spec['epsilon'])},
            'horizon': _s(horizon_value),
            'bins': bins,
            'mass_by_bin': {entry['label']: entry['mass'] for entry in bins},
            'coverage': coverage,
            'unresolved': unresolved,
            'atoms': {key: _s(value) for key, value in sorted(atoms.items())},
            'mass_basis': 'joint_mass',
            'total_joint_mass': _s(total),
            'mass_ledger': {'leaf_mass': _s(total), 'bin_mass': _s(bin_mass),
                            'termination_mass': _s(atom_mass),
                            'unresolved_mass': _s(unresolved_mass),
                            'out_of_domain_mass': '0',
                            'accounted_mass': _s(accounted), 'error': _s(error),
                            'bin_vs_leaf_error': _s(total - bin_mass),
                            'conserved': error == 0},
            'status': 'EXACT' if not unresolved and error == 0 else 'PARTIAL'}
