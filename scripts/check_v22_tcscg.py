"""Verify timed-cache results against direct full scans on fixed nets."""
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

from implementations.logic import state_classes as sc, tcscg, tcscg_disk


def full_scan(net, horizon, L, depth, complete):
    root = sc.initial_class(net)
    queue = deque([root])
    terminal = set()
    while queue:
        state = queue.popleft()
        if dict(state.marking) == complete:
            terminal.add(state)
            continue
        if len(state.history) == depth:
            continue
        for tr in net.transitions:
            nxt = sc.successor(net, state, tr.id, horizon)
            if nxt is not None and len(nxt.word) <= L:
                queue.append(nxt)
    return terminal


def graph_terminals(graph, net, horizon):
    result = set()
    for index in graph.completions:
        node = graph.nodes[index]
        for history in node.histories:
            state = sc.initial_class(net)
            for tid in history:
                state = sc.successor(net, state, tid, horizon)
            assert (node.marking, node.zone) == (state.marking, state.zone)
            result.add(state)
    return result


def make_transition(tid, source, target, lo=0, hi=0, label=None, fault=False):
    return sc.Transition.make(tid, {source: 1}, {target: 1}, lo, hi, label, fault)


def run():
    diamond = sc.Net.make({'p':1}, [
        make_transition('a', 'p', 'x'), make_transition('b', 'p', 'y', fault=True),
        make_transition('c', 'x', 'q'), make_transition('d', 'y', 'q'),
        make_transition('end', 'q', 'done', 1, 1, 'end'),
        make_transition('disabled', 'unused', 'done'),
    ])
    options = dict(horizon=1, L=1, max_depth=5, max_states=30, completion_markings=[{'done':1}])
    complete = tcscg.build(diamond, **options)
    actual = graph_terminals(complete, diamond, 1)
    assert actual == full_scan(diamond, 1, 1, 5, {'done':1})
    assert {(s.word, s.faulty, s.zone.bound('time', '0')) for s in actual} == {
        (('end',), False, 1), (('end',), True, 1),
    }
    assert complete.complete and complete.enabled_attempts > complete.successor_computations
    assert complete.expanded_histories * len(diamond.transitions) > complete.enabled_attempts
    for limits in (dict(max_history_expansions=1), dict(max_successor_attempts=2)):
        partial = tcscg.build(diamond, **options, **limits)
        assert not partial.complete and partial.pending_histories and partial.pending_reason in limits
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'graph.json'
            tcscg_disk.save(path, partial)
            restored = tcscg_disk.load(path, net=diamond, horizon=1, L=1,
                                       completion_markings=[{'done':1}])
        assert partial == restored
        resumed = tcscg.build(diamond, **options, previous=restored)
        assert resumed.nodes == complete.nodes and resumed.edges == complete.edges
        assert resumed.cutoffs == complete.cutoffs and resumed.complete
        assert resumed.expanded_histories == complete.expanded_histories
        assert resumed.enabled_attempts == complete.enabled_attempts

    concurrent = sc.Net.make({'p':1, 'r':1}, [
        make_transition('loop', 'p', 'p', 0, 1),
        make_transition('finish', 'p', 'done', 1, 2, 'finish'),
        make_transition('side', 'r', 's', 0, 1, fault=True),
    ])
    options = dict(horizon=2, L=1, max_depth=4, max_states=100,
                   completion_markings=[{'done':1,'s':1}])
    result = tcscg.build(concurrent, **options)
    assert graph_terminals(result, concurrent, 2) == full_scan(
        concurrent, 2, 1, 4, {'done':1, 's':1})
    loop = sc.Net.make({'p':1}, [make_transition('loop', 'p', 'p')])
    stopped = tcscg.build(loop, horizon=0, L=0, max_depth=30, max_states=1,
                         completion_markings=[{'done':1}], max_history_expansions=3)
    assert len(stopped.nodes) == 1 and not stopped.complete
    assert [s.history for s in stopped.pending_histories] == [('loop',) * 3]
    print('MATCH: full-scan timed histories; cache; zero-time closure; FIFO budget and disk resume')


if __name__ == '__main__':
    run()
