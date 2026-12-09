"""Small hosted regression for ordering, frontier identity and evidence gates."""
from pathlib import Path
from tempfile import TemporaryDirectory

from implementations.logic import engine, state_classes as sc, tcscg, tcscg_disk
from scripts.check_v22_tcscg import full_scan, graph_terminals, make_transition


def main():
    net = sc.Net.make({'p':1}, [
        make_transition('a', 'p', 'slow'), make_transition('b', 'p', 'near', fault=True),
        make_transition('c', 'slow', 'near'), make_transition('end', 'near', 'done', 1, 1, 'end'),
    ])
    params = dict(net=net, horizon=1, L=1, completion_markings=[{'done':1}])
    expected = full_scan(net, 1, 1, 5, {'done':1})
    for order in ('fifo','depth_first','progress'):
        weights = (('near', 2), ('done', 3)) if order == 'progress' else ()
        options = params | {'search_order':order, 'progress_weights':weights}
        graph = tcscg.build(**options, max_depth=5, max_states=30)
        assert graph.complete and graph_terminals(graph, net, 1) == expected
        assert all(t is not None for t in graph.first_completion_seconds)
        partial = tcscg.build(**options, max_depth=5, max_states=30, max_history_expansions=1)
        assert not partial.complete and len(partial.pending_histories) == 2
        assert partial.pending_histories[0].history == (('b',) if order == 'progress' else ('a',))
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'graph'
            tcscg_disk.save(path, partial)
            restored = tcscg_disk.load(path, **options)
            resumed = tcscg.build(**options, max_depth=5, max_states=30, previous=restored)
            assert resumed.complete and graph_terminals(resumed, net, 1) == expected
            if order != 'fifo':
                try:
                    tcscg_disk.load(path, **params)
                except ValueError:
                    pass
                else:
                    raise AssertionError('checkpoint accepted a different search order')
    unresolved = {'math_verdict':'PERP', 'U_L':[{'reason':'MAX_STATES'}]}
    routed = engine._route_qualification_evidence({}, unresolved)
    assert routed['U_L'] == [{'reason':'MAX_STATES'}]
    assert routed['cross_engine']['status'] == 'NOT_RUN_SUBJECT_UNRESOLVED'
    assert routed['cross_engine']['state_class_verdict'] is None
    unsupported_one = {'math_verdict':1, 'U_L':[{'reason':'MAX_STATES'}],
                       'E_L':{'exhaustion':{'exploration_complete':True}},
                       'independent_crosscheck':{'agree':True}}
    assert engine._route_qualification_evidence({}, unsupported_one)['math_verdict'] == 'PERP'
    print('MATCH: order changes priority only; timed histories and checkpoint frontier preserved; evidence gate enforced')


if __name__ == '__main__':
    main()
