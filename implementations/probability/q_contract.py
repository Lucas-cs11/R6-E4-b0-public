"""Explicit Q feasibility contract shared by the probability subject.

The frozen probability semantics constrain the hypothesis masses ``q_i`` and
the per-observation-box joint masses ``Q_i^Y``:

* natural domain: every mass interval lies in ``[0, 1]``;
* ``q0 + q1 = 1`` (complementary hypothesis masses);
* each box is nonnegative and located inside its own four-cell partition;
* multi-box sum: ``sum_Y Q_i^Y = q_i`` for each hypothesis ``i``.

A caller may supply its own interval enclosures for ``q`` and/or for per-box
``Q``.  They are *intersected* with the bounds derived by the subject.  If any
intersection is empty -- in particular an inverted interval ``Q^- > Q^+`` --
the result is a NAMED refusal ``Q_INFEASIBLE`` with no verdict.  No fabricated
number is emitted in that case.

Malformed contract values (wrong types, unknown keys) raise
``QContractError``; the callers turn that into their own fail-closed bottom
status.  Infeasibility is deliberately separate from malformedness so the
reason names the exact clause that failed.
"""
from fractions import Fraction as F

Q_STATUS = 'Q_INFEASIBLE'
Q_FEASIBLE = 'Q_FEASIBLE'
SCHEMA = 'E4_Q_CONTRACT_V1'


class QContractError(ValueError):
    """Malformed Q contract: wrong types, missing fields or unknown keys."""


class QInfeasible(QContractError):
    """The Q intervals have no feasible point (named refusal, no verdict)."""

    status = Q_STATUS

    def __init__(self, message, check=None):
        super().__init__(message)
        self.check = check or 'q_infeasible'
        self.status = Q_STATUS


def _rat(value, where):
    if isinstance(value, bool) or not isinstance(value, (str, int, F)):
        raise QContractError('%s must be an exact rational' % where)
    try:
        return F(value)
    except (ValueError, ZeroDivisionError):
        raise QContractError('%s is not a rational' % where)


def interval(value, where):
    """Normalise one supplied mass interval to ``(lower, upper)``.

    Inversion and out-of-domain values are named refusals, not parse errors.
    """
    if isinstance(value, dict):
        if 'lower' in value or 'upper' in value:
            if 'lower' not in value or 'upper' not in value:
                raise QContractError('%s requires both lower and upper' % where)
            low_raw, high_raw = value['lower'], value['upper']
        elif 'lo' in value or 'hi' in value:
            if 'lo' not in value or 'hi' not in value:
                raise QContractError('%s requires both lo and hi' % where)
            low_raw, high_raw = value['lo'], value['hi']
        else:
            raise QContractError('%s interval requires lower/upper' % where)
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        low_raw, high_raw = value
    elif isinstance(value, (str, int, F)) and not isinstance(value, bool):
        low_raw = high_raw = value
    else:
        raise QContractError('%s must be a rational or a two-ended interval' % where)
    low = _rat(low_raw, where + '.lower')
    high = _rat(high_raw, where + '.upper')
    if low < 0 or high > 1:
        raise QInfeasible('%s lies outside the natural domain [0, 1]: [%s, %s]'
                          % (where, low, high), check='natural_domain')
    if low > high:
        raise QInfeasible('%s is inverted: Q^- = %s > Q^+ = %s'
                          % (where, low, high), check='q_inverted')
    return low, high


def _pair(value, where):
    if isinstance(value, dict):
        if 'H0' in value and 'H1' in value:
            return [value['H0'], value['H1']]
        if 'q0' in value and 'q1' in value:
            return [value['q0'], value['q1']]
        raise QContractError('%s must provide H0/H1 (or q0/q1) intervals' % where)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return [value[0], value[1]]
    raise QContractError('%s must provide two hypothesis intervals' % where)


def parse_q_pair(value, where='q'):
    """Normalise a two-hypothesis interval pair to ``[(lo, hi), (lo, hi)]``."""
    return [interval(item, '%s[%s]' % (where, name))
            for name, item in zip(('H0', 'H1'), _pair(value, where))]


def parse_q_boxes(value, where='q_boxes'):
    """Normalise an ``{observation label: pair}`` mapping."""
    if not isinstance(value, dict):
        raise QContractError('%s must be a mapping from observation label to '
                             'two hypothesis intervals' % where)
    boxes = {}
    for label, item in value.items():
        if not isinstance(label, str) or not label:
            raise QContractError('%s labels must be nonempty strings' % where)
        boxes[label] = parse_q_pair(item, '%s[%r]' % (where, label))
    return boxes


def _s_pair(pair):
    return [[str(pair[0][0]), str(pair[0][1])],
            [str(pair[1][0]), str(pair[1][1])]]


def _s_boxes(boxes):
    if boxes is None:
        return None
    return {label: _s_pair(pair) for label, pair in sorted(boxes.items())}


def _intersect(a, b, check, where):
    low = max(a[0], b[0])
    high = min(a[1], b[1])
    if low > high:
        raise QInfeasible('%s has an empty intersection: [%s, %s] & [%s, %s]'
                          % (where, a[0], a[1], b[0], b[1]), check=check)
    return low, high


def _complementary(q, check):
    """Enforce q0 + q1 = 1 on a pair of intervals (safe, no over-tightening)."""
    q0, q1 = q
    if q0[0] + q1[0] > 1 or q0[1] + q1[1] < 1:
        raise QInfeasible('q0 + q1 = 1 is infeasible: q0=[%s, %s], q1=[%s, %s]'
                          % (q0[0], q0[1], q1[0], q1[1]), check=check)
    n0 = (max(q0[0], 1 - q1[1]), min(q0[1], 1 - q1[0]))
    n1 = (max(q1[0], 1 - q0[1]), min(q1[1], 1 - q0[0]))
    if n0[0] > n0[1] or n1[0] > n1[1]:
        raise QInfeasible('q0 + q1 = 1 leaves an empty mass interval',
                          check=check)
    return [n0, n1]


def _propagate_boxes(q, boxes, complete):
    """Tighten box intervals with the multi-box constraint until stable.

    For a COMPLETE partition (``sum_Y Q_i^Y = q_i`` exactly) both directions
    are valid: a box lower bound is at least ``q_i^-`` minus the other boxes'
    upper bounds, and a box upper bound is at most ``q_i^+`` minus the other
    boxes' lower bounds.  For a PARTIAL list (some observation atoms are still
    unresolved, e.g. a frontier atom) only the upper direction is valid: the
    listed boxes are a subset of the partition, so their sum is at most q.
    Bounds only move inward; the loop stops early when nothing changes.
    """
    labels = sorted(boxes)
    for _ in range(4):
        changed = False
        for hypothesis in (0, 1):
            for label in labels:
                other_hi = sum((boxes[other][hypothesis][1] for other in labels
                                if other != label), F(0))
                other_lo = sum((boxes[other][hypothesis][0] for other in labels
                                if other != label), F(0))
                low = boxes[label][hypothesis][0]
                if complete:
                    low = max(low, q[hypothesis][0] - other_hi)
                high = min(boxes[label][hypothesis][1],
                           q[hypothesis][1] - other_lo)
                if low > high:
                    raise QInfeasible(
                        'multi-box sum = q has no feasible allocation at box %r '
                        '(H%d): [%s, %s] vs other boxes [%s, %s]'
                        % (label, hypothesis, low, high, other_lo, other_hi),
                        check='multi_box_sum')
                if (low, high) != boxes[label][hypothesis]:
                    boxes[label][hypothesis] = (low, high)
                    changed = True
        if not changed:
            return boxes
    return boxes


def tighten_q(derived_q, derived_boxes, supplied_q=None, supplied_boxes=None,
              boxes_complete=False):
    """Intersect supplied Q enclosures with subject-derived bounds.

    ``derived_q`` is ``[(lo, hi), (lo, hi)]``.  ``derived_boxes`` is either
    ``None`` (no finite observation partition, e.g. Q1) or a mapping from a
    box label to the same pair shape.  ``supplied_q``/``supplied_boxes`` use
    the normalised shapes from :func:`parse_q_pair`/:func:`parse_q_boxes`.

    ``boxes_complete`` says whether the box mapping is a complete observation
    partition.  The subject's Q2/Q3 bin ledger is complete (coverage and total
    mass 1 were checked), so it passes ``True`` and the exact multi-box sum
    ``sum_Y Q_i^Y = q_i`` is enforced.  A partial list (e.g. the interval
    kernel with an unresolved frontier atom) only enforces the necessary
    subset condition ``sum of listed lowers <= q upper``.

    Returns ``(tightened_q, tightened_boxes, report)``.  Raises
    ``QInfeasible`` when any clause has an empty feasible set.
    """
    q = [(derived_q[0][0], derived_q[0][1]),
         (derived_q[1][0], derived_q[1][1])]
    checks = []

    if supplied_q is not None:
        for hypothesis in (0, 1):
            q[hypothesis] = _intersect(
                q[hypothesis], supplied_q[hypothesis], 'q_empty_intersection',
                'total q (H%d) supplied [%s, %s]' % (
                    hypothesis, supplied_q[hypothesis][0], supplied_q[hypothesis][1]))
        checks.append({'name': 'supplied_total_q_intersection', 'passed': True})
    q = _complementary(q, 'complementary_constraint')
    checks.append({'name': 'complementary_constraint', 'passed': True})

    report = {
        'schema': SCHEMA,
        'status': Q_FEASIBLE,
        'expression': ('Q^- <= Q^+; per-box Q intervals intersected; '
                       'sum_Y Q_i^Y = q_i; q0 + q1 = 1'),
        'derived': {'q': _s_pair(derived_q),
                    'boxes': _s_boxes(derived_boxes)},
        'supplied': {'q': None if supplied_q is None else _s_pair(supplied_q),
                     'boxes': _s_boxes(supplied_boxes)},
        'boxes_complete': bool(boxes_complete),
        'checks': checks,
    }

    if derived_boxes is None:
        if supplied_boxes:
            raise QContractError('per-box Q was supplied but the subject has no '
                                 'finite box partition')
        report['source'] = 'total_q_only'
        report['tightened'] = {'q': _s_pair(q), 'boxes': None}
        report['changed'] = (_s_pair(q) != _s_pair(derived_q))
        return q, None, report

    boxes = {}
    for label, pair in derived_boxes.items():
        boxes[label] = [(pair[0][0], pair[0][1]), (pair[1][0], pair[1][1])]
    checks.append({'name': 'derived_boxes_present', 'passed': True,
                   'count': len(boxes)})

    boxes = _propagate_boxes(q, boxes, boxes_complete)
    checks.append({'name': 'multi_box_sum_equals_q_propagation', 'passed': True})

    if supplied_boxes:
        unknown = sorted(set(supplied_boxes) - set(boxes))
        if unknown:
            raise QInfeasible('supplied box label(s) %r are not in the subject '
                              'partition %r' % (unknown, sorted(boxes)),
                              check='unknown_box')
        for label in sorted(supplied_boxes):
            for hypothesis in (0, 1):
                boxes[label][hypothesis] = _intersect(
                    boxes[label][hypothesis], supplied_boxes[label][hypothesis],
                    'box_empty_intersection',
                    'box %r (H%d)' % (label, hypothesis))
        checks.append({'name': 'per_box_intersection', 'passed': True,
                       'boxes': sorted(supplied_boxes)})

    # The multi-box constraint after the per-box intersections.
    if boxes_complete:
        for hypothesis in (0, 1):
            sum_lo = sum((boxes[label][hypothesis][0] for label in boxes), F(0))
            sum_hi = sum((boxes[label][hypothesis][1] for label in boxes), F(0))
            q[hypothesis] = _intersect(
                q[hypothesis], (sum_lo, sum_hi), 'multi_box_sum',
                'sum_Y Q_%d^Y over %d boxes' % (hypothesis, len(boxes)))
        # The boxes partition the completed mass: the joint total over both
        # hypotheses must be 1.  This is the multi-box complement of q0+q1=1
        # and is what makes a set of individually feasible boxes jointly
        # infeasible.
        total_lo = sum((boxes[label][h][0] for label in boxes
                        for h in (0, 1)), F(0))
        total_hi = sum((boxes[label][h][1] for label in boxes
                        for h in (0, 1)), F(0))
        if total_lo > 1 or total_hi < 1:
            raise QInfeasible(
                'multi-box joint mass is [%s, %s], which cannot equal 1'
                % (total_lo, total_hi), check='multi_box_sum')
        checks.append({'name': 'multi_box_sum_equals_q', 'passed': True})
    else:
        # The listed boxes are only a subset of the observation partition, so
        # their sum is at most q: a listed lower bound above q's upper bound is
        # already infeasible, but the remaining mass may sit in unseen atoms.
        for hypothesis in (0, 1):
            sum_lo = sum((boxes[label][hypothesis][0] for label in boxes), F(0))
            if sum_lo > q[hypothesis][1]:
                raise QInfeasible(
                    'listed multi-box lower mass %s (H%d) exceeds q upper %s'
                    % (sum_lo, hypothesis, q[hypothesis][1]),
                    check='multi_box_sum')
        total_lo = sum((boxes[label][h][0] for label in boxes
                        for h in (0, 1)), F(0))
        if total_lo > 1:
            raise QInfeasible(
                'listed multi-box lower mass %s exceeds 1' % (total_lo,),
                check='multi_box_sum')
        checks.append({'name': 'multi_box_sum_within_q', 'passed': True})
    q = _complementary(q, 'complementary_constraint')

    report['tightened'] = {'q': _s_pair(q), 'boxes': _s_boxes(boxes)}
    report['changed'] = (_s_pair(q) != _s_pair(derived_q)
                         or _s_boxes(boxes) != _s_boxes(derived_boxes))
    return q, boxes, report


def refusal_report(exc):
    """Serializable named-refusal witness for a ``QInfeasible``."""
    return {'schema': SCHEMA, 'status': Q_STATUS,
            'check': getattr(exc, 'check', 'q_infeasible'),
            'reason': str(exc), 'expression':
            'Q^- <= Q^+; per-box Q intervals intersected; sum_Y Q_i^Y = q_i; '
            'q0 + q1 = 1'}


__all__ = ['Q_STATUS', 'Q_FEASIBLE', 'SCHEMA', 'QContractError', 'QInfeasible',
           'interval', 'parse_q_pair', 'parse_q_boxes', 'tighten_q',
           'refusal_report']
