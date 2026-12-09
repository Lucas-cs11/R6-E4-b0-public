"""Explicit task-completion state-class graph (TCSCG) and its checks.

The graph formalises frozen-TeX def:scg / def:tcscg on top of the reviewed
exact age-zone successor:

* a node is a canonical class (marking, DBM zone) plus **every** firing
  history that reaches it, so lossy history merging cannot hide a normal or
  fault history;
* an edge is a feasible firing, labelled by the transition id;
* a class whose marking is a completion marking is terminal (first-completion
  truncation); no edge leaves it;
* resource refusals (depth / class budget) are recorded cutoffs, never a
  completeness claim.

``coverage`` compares the graph with ``state_classes.explore`` over the same
finite budget: every history-preserving explored state before its first
completion must map to one node with the identical marking and zone, every
explored edge must exist, and every explored history that runs past a
completion marking must be absent from the truncated graph.

Four ablations are real construction switches, not test macros:

``no_clock_constraints``  every firing interval becomes [0, +inf)
``no_invariants``         finite latest bounds are dropped (earliest kept)
``no_first_completion``   completion classes are expanded instead of terminal
``no_dedup``              one node per history instead of one node per class

``compose`` is the synchronous product of two component nets: transitions
sharing an id fire together (union of pre/post arcs, tightest interval),
all other transitions interleave.  ``verify_product`` compares the composed
graph with an independently written single-model graph.

No verdict or certificate is produced here.  ``screening`` only reports the
structural candidate-word result used by the timed stage.
"""
from collections import deque
from dataclasses import dataclass, replace
from functools import lru_cache
import heapq
from time import monotonic
from fractions import Fraction

from .state_classes import Net, StateClass, Transition, Zone, _enabled, explore, initial_class, successor

ABLATIONS = ('no_clock_constraints', 'no_invariants',
             'no_first_completion', 'no_dedup')


def _marks(raw):
    out = set()
    for marking in raw:
        if not isinstance(marking, dict):
            raise ValueError('completion markings must be dictionaries')
        out.add(tuple(sorted((p, n) for p, n in marking.items() if n)))
    return out


def _ablated_net(net, ablation):
    if ablation is None:
        return net
    if ablation not in ABLATIONS:
        raise ValueError('unknown ablation')
    if ablation == 'no_clock_constraints':
        transitions = [Transition.make(t.id, dict(t.pre), dict(t.post), 0, None, t.label, t.fault)
                       for t in net.transitions]
    elif ablation == 'no_invariants':
        transitions = [Transition.make(t.id, dict(t.pre), dict(t.post), t.earliest, None, t.label, t.fault)
                       for t in net.transitions]
    else:
        return net
    return Net.make(dict(net.initial), transitions)


@dataclass(frozen=True)
class Node:
    marking: tuple
    zone: Zone
    histories: tuple
    complete: bool


@dataclass(frozen=True)
class Edge:
    source: int
    transition: str
    target: int


@dataclass(frozen=True)
class TCSCG:
    nodes: tuple
    edges: tuple
    initial: int
    completions: tuple
    cutoffs: tuple
    word_pruned: int
    complete: bool
    history_index: tuple
    cutoff_successors: tuple = ()
    resume_binding: tuple = ()
    resume_budget: tuple = ()
    pending_histories: tuple = ()
    pending_reason: str | None = None
    expanded_histories: int = 0
    enabled_attempts: int = 0
    timed_successors: int = 0
    successor_computations: int = 0
    first_completion_seconds: tuple = (None, None)
    partial_history_offsets: tuple = ()
    deferred_successors: int = 0

    def node_for(self, history):
        for known, index in self.history_index:
            if known == history:
                return index
        return None

    def history_map(self):
        return dict(self.history_index)


def build(net, *, horizon, max_depth, max_states, L, completion_markings,
          ablation=None, previous=None, max_history_expansions=None, max_successor_attempts=None,
          search_order='fifo', progress_weights=()):
    """Construct the TCSCG for one finite (L, horizon) budget.

    ``max_depth`` bounds the firing-history length, ``max_states`` bounds the
    number of distinct classes kept.  Both refusals become cutoffs; only a
    cutoff-free construction is reported complete.

    Expansion invariant: every distinct firing history that reaches a class is
    expanded for its successors, not only the first history that creates the
    class.  Histories are queued once per ``(class, history)`` pair, so a
    merged class with ``k`` histories performs ``k`` expansions and each pair
    is visited at most once.  This is what makes the terminal path-record set
    history-complete: a history that reconverges into an existing class must
    still generate its own first-completion run, otherwise
    ``thm:path-record-coverage`` has a counterexample while the class-level
    edge set stays correct (the successor class depends only on the source
    class and the transition, so no edge is added or lost).

    The optional history and successor budgets stop at a whole-history
    boundary. The successor budget counts enabled edges considered per
    history, including cache hits, so caching never changes the budget.
    """
    if type(max_depth) is not int or max_depth < 0:
        raise ValueError('max_depth must be a nonnegative integer')
    if type(max_states) is not int or max_states < 1:
        raise ValueError('max_states must be positive')
    if type(L) is not int or L < 0:
        raise ValueError('L must be a nonnegative integer')
    for cap in (max_history_expansions, max_successor_attempts):
        if cap is not None and (type(cap) is not int or cap < 1):
            raise ValueError('history and successor limits must be positive integers')
    horizon = Fraction(horizon)
    if horizon < 0:
        raise ValueError('horizon must be nonnegative')
    marks = _marks(completion_markings)
    base = _ablated_net(net, ablation)
    first_completion = ablation != 'no_first_completion'
    dedup = ablation != 'no_dedup'

    if search_order not in ('fifo', 'depth_first', 'progress', 'lazy_progress'):
        raise ValueError('unknown TCSCG search order')
    lazy = search_order == 'lazy_progress'
    if (search_order in ('progress', 'lazy_progress')) != bool(progress_weights):
        raise ValueError('progress ordering requires scoped weights')
    progress_weights = tuple(sorted(tuple(pair) for pair in progress_weights))
    weights = dict(progress_weights)
    binding = (net, horizon, L, frozenset(marks), ablation, search_order, progress_weights)
    started = monotonic()
    first_times = [None, None]
    queue = deque() if search_order == 'fifo' else []

    def offer(state):
        if search_order == 'fifo':
            queue.append(state)
        else:
            progress = sum(weights.get(p, 0) * n for p, n in state.marking) if weights else 0
            heapq.heappush(queue, (-progress, -len(state.history), state.history, state))

    def peek():
        return queue[0] if search_order == 'fifo' else queue[0][-1]

    def discard():
        if search_order == 'fifo':
            queue.popleft()
        else:
            heapq.heappop(queue)

    def pending():
        return tuple(queue) if search_order == 'fifo' else tuple(row[-1] for row in sorted(queue))

    expansion_count = enabled_attempts = timed_successors = previous_computations = 0
    pending_reason = None
    offsets = {}

    @lru_cache(maxsize=4096)
    def enabled(marking):
        eligible = tuple(tr for tr in base.transitions if _enabled(marking, tr))
        if not lazy:
            return eligible

        def priority(tr):
            increment = sum(weights.get(p, 0) * n for p, n in tr.post)
            increment -= sum(weights.get(p, 0) * n for p, n in tr.pre)
            return (-increment, tr.id)

        return tuple(sorted(eligible, key=priority))

    @lru_cache(maxsize=4096)
    def timed_target(marking, zone, transition_id):
        neutral = StateClass(marking, zone, (), (), False)
        return successor(base, neutral, transition_id, horizon)

    if previous is None:
        root = initial_class(base)
        nodes = [{'marking': root.marking, 'zone': root.zone,
                  'histories': {root.history}, 'complete': root.marking in marks}]
        history_to_node = {root.history: 0}
        offer(root)
        edges = set()
        word_pruned = 0
    else:
        if previous.resume_binding != binding:
            raise ValueError('TCSCG checkpoint has different model or observation bounds')
        old_depth, old_states, *old_caps = previous.resume_budget
        for requested, old in zip((max_history_expansions, max_successor_attempts), old_caps):
            if requested is not None and (old is None or requested < old):
                raise ValueError('TCSCG resume budgets cannot decrease')
        if max_depth < old_depth or max_states < old_states:
            raise ValueError('TCSCG resume budgets cannot decrease')
        if len(previous.cutoffs) != len(previous.cutoff_successors):
            raise ValueError('TCSCG checkpoint frontier is inconsistent')
        if not dedup:
            raise ValueError('TCSCG continuation requires class deduplication')
        nodes = [{'marking': node.marking, 'zone': node.zone,
                  'histories': set(node.histories), 'complete': node.complete} for node in previous.nodes]
        history_to_node = previous.history_map()
        for state in previous.pending_histories:
            offer(state)
        offsets = dict(previous.partial_history_offsets)
        by_history = {row.history:row for row in previous.pending_histories}
        if (len(offsets) != len(previous.partial_history_offsets)
                or (offsets and not lazy) or any(
                    h not in by_history or type(cursor) is not int or not 0 < cursor < len(enabled(by_history[h].marking))
                    for h, cursor in offsets.items())):
            raise ValueError('invalid TCSCG successor cursor')
        first_times = list(previous.first_completion_seconds)
        expansion_count = previous.expanded_histories
        enabled_attempts = previous.enabled_attempts
        timed_successors = previous.timed_successors
        previous_computations = previous.successor_computations
        if len({row.history for row in pending()}) != len(queue) or any(
                row.history not in history_to_node for row in pending()):
            raise ValueError('TCSCG pending histories differ from the graph')
        edges = set(previous.edges)
        word_pruned = previous.word_pruned
    index = {(node['marking'], node['zone']): i for i, node in enumerate(nodes)}
    expanded = {(i, history) for history, i in history_to_node.items()}
    cutoffs = []
    cutoff_successors = []

    def retain(source, transition, nxt):
        if len(nxt.history) > max_depth:
            cutoffs.append((source, transition, 'max_depth'))
            cutoff_successors.append(nxt)
            return
        key = (nxt.marking, nxt.zone) if dedup else (nxt.history, nxt.marking, nxt.zone)
        target = index.get(key)
        if target is None:
            if len(nodes) >= max_states:
                cutoffs.append((source, transition, 'max_states'))
                cutoff_successors.append(nxt)
                return
            target = len(nodes)
            index[key] = target
            nodes.append({'marking': nxt.marking, 'zone': nxt.zone,
                          'histories': set(), 'complete': nxt.marking in marks})
        if nodes[target]['complete'] and first_times[int(nxt.faulty)] is None and previous is None:
            first_times[int(nxt.faulty)] = monotonic() - started
        nodes[target]['histories'].add(nxt.history)
        history_to_node[nxt.history] = target
        edges.add(Edge(source, transition, target))
        pair = (target, nxt.history)
        if pair not in expanded:
            expanded.add(pair)
            offer(nxt)

    if previous is not None:
        for (source, transition, _), nxt in zip(previous.cutoffs, previous.cutoff_successors):
            if (not nxt.history or nxt.history[-1] != transition
                    or history_to_node.get(nxt.history[:-1]) != source):
                raise ValueError('TCSCG checkpoint frontier history differs')
            retain(source, transition, nxt)
    while queue:
        state = peek()
        source = history_to_node[state.history]
        if first_completion and nodes[source]['complete']:
            discard()
            continue
        eligible = enabled(state.marking)
        cursor = offsets.get(state.history, 0)
        if not cursor and max_history_expansions is not None and expansion_count >= max_history_expansions:
            pending_reason = 'max_history_expansions'
            break
        attempts = min(1, len(eligible)) if lazy else len(eligible)
        if max_successor_attempts is not None and enabled_attempts + attempts > max_successor_attempts:
            pending_reason = 'max_successor_attempts'
            break
        discard()
        if not cursor:
            expansion_count += 1
        enabled_attempts += attempts
        if lazy:
            following = cursor + attempts
            if following < len(eligible):
                offsets[state.history] = following
                offer(state)
            else:
                offsets.pop(state.history, None)
            eligible = eligible[cursor:following]
        for tr in eligible:
            target = timed_target(state.marking, state.zone, tr.id)
            if target is None:
                continue
            timed_successors += 1
            nxt = replace(target, history=state.history + (tr.id,),
                          word=state.word + target.word, faulty=state.faulty or target.faulty)
            if len(nxt.word) > L:
                word_pruned += 1
                continue
            retain(source, tr.id, nxt)
    queued = pending()
    deferred = (sum(len(enabled(state.marking)) - offsets.get(state.history, 0)
                    for state in queued if not (first_completion and nodes[history_to_node[state.history]]['complete']))
                if lazy else 0)
    frozen = tuple(Node(node['marking'], node['zone'],
                        tuple(sorted(node['histories'])), node['complete'])
                   for node in nodes)
    completion_nodes = tuple(i for i, node in enumerate(frozen) if node.complete)
    return TCSCG(frozen, tuple(sorted(edges, key=lambda e: (e.source, e.transition, e.target))), 0, completion_nodes, tuple(cutoffs),
                 word_pruned, not cutoffs and not queue,
                 tuple(sorted(history_to_node.items(), key=lambda item: item[1])),
                 tuple(cutoff_successors), binding,
                 (max_depth, max_states, max_history_expansions, max_successor_attempts),
                 queued, pending_reason, expansion_count, enabled_attempts, timed_successors,
                 previous_computations + timed_target.cache_info().misses, tuple(first_times),
                 tuple(sorted(offsets.items())), deferred)


def coverage(tcscg, net, *, horizon, max_depth, max_states, completion_markings, L):
    """Mechanically compare a TCSCG with ``state_classes.explore``.

    The comparison is over the same finite budget.  It checks history
    retention, marking/zone identity, edge preservation before completion,
    and first-completion truncation.  Post-completion explored histories are
    expected to be absent, not treated as missing coverage.
    """
    marks = _marks(completion_markings)
    exploration = explore(net, horizon=Fraction(horizon), max_depth=max_depth,
                          max_states=max_states)
    history_map = tcscg.history_map()
    edge_set = {(e.source, e.transition, e.target) for e in tcscg.edges}
    issues = []
    checked = post_completion = word_pruned = missing = mismatched = edge_missing = 0
    for state in exploration.states:
        history = state.history
        if len(state.word) > L:
            word_pruned += 1
            if history in history_map:
                issues.append('word-pruned history retained: %r' % (history,))
            continue
        first = None
        for length in range(1, len(history) + 1):
            node = history_map.get(history[:length])
            if node is not None and tcscg.nodes[node].complete:
                first = length
                break
        if first is not None and first < len(history):
            post_completion += 1
            if history in history_map:
                issues.append('post-completion history retained: %r' % (history,))
            continue
        node = history_map.get(history)
        if node is None:
            missing += 1
            issues.append('missing history: %r' % (history,))
            continue
        checked += 1
        if tcscg.nodes[node].marking != state.marking:
            mismatched += 1
            issues.append('marking mismatch: %r' % (history,))
        elif tcscg.nodes[node].zone != state.zone:
            mismatched += 1
            issues.append('zone mismatch: %r' % (history,))
    for source, transition, target in exploration.edges:
        if len(exploration.states[source].word) > L:
            continue
        source_node = history_map.get(exploration.states[source].history)
        if source_node is None:
            continue
        if tcscg.nodes[source_node].complete:
            # The truncated graph must not expand completion classes; the
            # full exploration legitimately does, so this is expected.
            continue
        if len(exploration.states[target].word) > L:
            continue
        target_node = history_map.get(exploration.states[target].history)
        if target_node is None:
            missing += 1
            issues.append('missing edge target: %r' % (transition,))
            continue
        if (source_node, transition, target_node) not in edge_set:
            edge_missing += 1
            issues.append('missing edge: %r' % (transition,))
    for e in tcscg.edges:
        if e.source in tcscg.completions:
            issues.append('edge leaves completion class: %r' % (e.transition,))
        if tcscg.nodes[e.target].complete != (tcscg.nodes[e.target].marking in marks):
            issues.append('completion flag mismatch at node %d' % e.target)
    for node in tcscg.nodes:
        if node.marking in marks and not node.complete:
            issues.append('completion marking not terminal')
        if not node.histories:
            issues.append('node without history')
    return {'ok': not issues,
            'exploration_complete': exploration.complete,
            'exploration_cutoffs': len(exploration.cutoffs),
            'tcscg_complete': tcscg.complete,
            'tcscg_cutoffs': len(tcscg.cutoffs),
            'tcscg_nodes': len(tcscg.nodes),
            'tcscg_edges': len(tcscg.edges),
            'states_checked': checked,
            'post_completion_histories': post_completion,
            'word_pruned_histories': word_pruned,
            'missing': missing,
            'mismatched': mismatched,
            'edge_mismatches': edge_missing,
            'word_pruned': tcscg.word_pruned,
            'issues': issues[:20]}


def screening(tcscg, net, *, L, max_configurations, truncate_completions=True):
    """Structural candidate-word result over the TCSCG; never a timed verdict."""
    from .synchronizer import synchronize
    by_id = {t.id: t for t in net.transitions}
    edge_map = {}
    for e in tcscg.edges:
        tr = by_id[e.transition]
        edge_map.setdefault(e.source, []).append((tr.label, tr.fault, e.target))
    alphabet = tuple(sorted({t.label for t in net.transitions if t.label is not None}))
    result = synchronize(edge_map=edge_map, initial=tcscg.initial,
                         completions=frozenset(tcscg.completions),
                         alphabet=alphabet, L=L,
                         max_configurations=max_configurations,
                         truncate_completions=truncate_completions)
    if not tcscg.complete or not result.complete:
        verdict = 'INCOMPLETE'
    elif result.candidates:
        verdict = 'HAS_CANDIDATES'
    else:
        verdict = 'NO_CANDIDATE'
    return {'verdict': verdict,
            'candidates': [list(word) for word in result.candidates],
            'nodes': len(tcscg.nodes),
            'edges': len(tcscg.edges),
            'histories': sum(len(node.histories) for node in tcscg.nodes),
            'completion_nodes': len(tcscg.completions),
            'configurations': result.configurations,
            'cutoffs': len(tcscg.cutoffs),
            'synchronizer_complete': result.complete}


def _places(net):
    out = {p for p, _ in net.initial}
    for tr in net.transitions:
        out.update(p for p, _ in tr.pre)
        out.update(p for p, _ in tr.post)
    return out


def compose(left, right):
    """Synchronous product of two component TPNs.

    Components must use disjoint place names.  Transitions with the same id
    fire together: arcs are united and the firing interval is the tightest
    common one; other transitions interleave.  This is the standard product
    over a shared synchronisation alphabet (the transition id).
    """
    if not isinstance(left, Net) or not isinstance(right, Net):
        raise ValueError('expected Net components')
    shared_places = _places(left) & _places(right)
    if shared_places:
        raise ValueError('component places must be disjoint: %r' % sorted(shared_places))
    grouped = {}
    for tr in left.transitions + right.transitions:
        grouped.setdefault(tr.id, []).append(tr)
    transitions = []
    for ident in sorted(grouped):
        parts = grouped[ident]
        pre, post = {}, {}
        lo = None
        hi = None
        label = None
        fault = False
        for part in parts:
            for place, count in part.pre:
                pre[place] = pre.get(place, 0) + count
            for place, count in part.post:
                post[place] = post.get(place, 0) + count
            lo = part.earliest if lo is None else max(lo, part.earliest)
            if part.latest is not None:
                hi = part.latest if hi is None else min(hi, part.latest)
            if part.label is not None:
                if label is not None and label != part.label:
                    raise ValueError('synchronised transitions disagree on label')
                label = part.label
            fault = fault or part.fault
        transitions.append(Transition.make(ident, pre, post, lo, hi, label, fault))
    initial = {}
    for net in (left, right):
        for place, count in net.initial:
            initial[place] = initial.get(place, 0) + count
    return Net.make(initial, transitions)


def _signature(graph):
    nodes = [(node.marking, node.zone.clocks, node.zone.matrix) for node in graph.nodes]
    edges = {(nodes[e.source], e.transition, nodes[e.target]) for e in graph.edges}
    return tuple(nodes), edges


def verify_product(left, right, single, **build_kwargs):
    """Compose two components and compare with an independent single model.

    ``build_kwargs`` is forwarded to :func:`build` (horizon, max_depth,
    max_states, L, completion_markings).  Equality is over class signatures
    (marking, clock names, closed DBM) and labelled edges; histories are
    checked separately against the coverage helper when needed.
    """
    product = compose(left, right)
    composed = build(product, **build_kwargs)
    standalone = build(single, **build_kwargs)
    product_nodes, product_edges = _signature(composed)
    single_nodes, single_edges = _signature(standalone)
    reasons = []
    if set(product_nodes) != set(single_nodes):
        reasons.append('class signatures differ: product=%d single=%d'
                       % (len(set(product_nodes)), len(set(single_nodes))))
    if product_edges != single_edges:
        reasons.append('labelled edges differ: product=%d single=%d'
                       % (len(product_edges), len(single_edges)))
    if composed.complete != standalone.complete:
        reasons.append('completeness differs')
    product_done = {product_nodes[i] for i in composed.completions}
    single_done = {single_nodes[i] for i in standalone.completions}
    if product_done != single_done:
        reasons.append('completion classes differ')
    return {'ok': not reasons, 'reasons': reasons,
            'product': composed, 'single': standalone,
            'product_nodes': len(composed.nodes),
            'single_nodes': len(standalone.nodes),
            'product_edges': len(composed.edges),
            'single_edges': len(standalone.edges)}
