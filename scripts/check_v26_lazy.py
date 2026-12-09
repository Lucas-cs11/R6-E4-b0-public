"""Check lazy graph coverage and disk restoration against a direct scan."""
from pathlib import Path
from tempfile import TemporaryDirectory
from implementations.logic import state_classes as sc, tcscg, tcscg_disk
from scripts.check_v22_tcscg import full_scan, graph_terminals, make_transition


def check(net, weights, depth, horizon, word):
    options = dict(net=net, horizon=horizon, L=word, completion_markings=[{'done':1}],
                   search_order='lazy_progress', progress_weights=tuple(weights.items()))
    reference = full_scan(net, horizon, word, depth, {'done':1})
    limits = dict(max_depth=depth, max_states=100)
    full = tcscg.build(**options, **limits)
    assert full.complete and graph_terminals(full, net, horizon) == reference
    partial_seen = False
    for cap in range(1, full.enabled_attempts):
        partial = tcscg.build(**options, **limits, max_successor_attempts=cap)
        partial_seen |= bool(partial.partial_history_offsets)
        assert not partial.complete and partial.enabled_attempts == cap
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'graph'
            tcscg_disk.save(path, partial)
            loaded = tcscg_disk.load(path, **options)
        assert loaded == partial
        resumed = tcscg.build(**options, **limits, previous=loaded)
        assert resumed.complete and graph_terminals(resumed, net, horizon) == reference
        assert (resumed.nodes, resumed.edges, resumed.enabled_attempts, resumed.expanded_histories) == (
            full.nodes, full.edges, full.enabled_attempts, full.expanded_histories)
    assert partial_seen
    return options


if __name__ == '__main__':
    route = ('p','one','two','three','done')
    transitions = [make_transition(f'z{i}', 'p', f'side{i}') for i in range(5)]
    transitions += [make_transition(f'a{i}', a, b) for i,(a,b) in enumerate(zip(route,route[1:]))]
    chain = sc.Net.make({'p':1}, transitions)
    options = check(chain, dict(zip(route,range(5))), 4, 0, 0)
    lazy = tcscg.build(**options, max_depth=4, max_states=5)
    eager = tcscg.build(**(options | {'search_order':'progress'}), max_depth=4, max_states=5)
    assert lazy.completions and not lazy.complete and len(lazy.cutoffs) == 5
    assert not eager.completions
    restored = tcscg.build(**options, max_depth=4, max_states=100, previous=lazy)
    assert restored.complete and graph_terminals(restored, chain, 0) == full_scan(chain, 0, 0, 4, {'done':1})

    diamond = sc.Net.make({'p':1}, [
        make_transition('normal','p','q'), make_transition('fault','p','q',fault=True),
        make_transition('late','p','q',2,2), make_transition('end','q','done',1,1,'done'),
    ])
    options = check(diamond, {'p':0,'q':1,'done':2}, 3, 1, 1)
    graph = tcscg.build(**options, max_depth=3, max_states=100)
    assert {(s.word,s.faulty,s.zone.bound('time','0')) for s in graph_terminals(graph,diamond,1)} == {
        (('done',),False,1), (('done',),True,1)}
    print('MATCH: direct scan, partial cursor and replay, state quota and exact first completion')
