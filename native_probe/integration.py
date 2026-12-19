"""Compare full generic verify calls on synthetic chains, never research tasks."""
from time import perf_counter
from unittest.mock import patch
from statistics import median
import json
from implementations.logic import engine, synchronizer
from adapter import cpu_backend


def fixture(length, method, fault_min):
    def event(name, start, end, lo, hi, label=None):
        return dict(id=name, pre={start:1}, post={end:1}, label=label,
                    earliest=lo, latest=hi)
    transitions = [event('normal','initial','p1',0,2),
                   event('fault','initial','p1',fault_min,2)]
    transitions += [event('stage'+str(i), 'p'+str(i), 'p'+str(i+1), 1, 2)
                    for i in range(1, length-1)]
    transitions.append(event('finish','p'+str(length-1),'done',0,0,'done'))
    return dict(model=dict(initial={'initial':1},transitions=transitions),
                task=dict(fault_transitions=['fault'],completion_transitions=['finish'],
                          completion_markings=[{'done':1}],external_completion_time=True),
                domain=dict(L=1,H=2*length),
                budget=dict(engine='tcscg', ablation=method, max_states=150,
                            max_depth=length, max_configurations=180, max_pairs=100,
                            max_paths=500,max_history_expansions=2000,max_successor_attempts=20000))


def run(request):
    start = perf_counter()
    result = engine.verify(request)
    elapsed = perf_counter() - start
    fields = {key:result[key] for key in ('math_verdict','execution_status','statistics','U_L','cross_engine')}
    fields['witness'] = result['E_L'].get('candidate_witness')
    assert fields['math_verdict'] == 0 and fields['witness'], str(result)[:600]
    return fields, elapsed


native = cpu_backend(engine._closure)
records = []
for length in (8, 32, 64):
    for method in ('S1E1','S1E0','S0E1','S0E0'):
        request = fixture(length, method, 2)
        original, accelerated = [], []
        for repeat in range(3):
            expected, baseline = run(request)
            with patch.object(engine, '_closure', native), patch.object(synchronizer, 'difference_closure', native):
                actual, fast = run(request)
            assert expected == actual
            original.append(baseline)
            accelerated.append(fast)
        records.append(dict(length=length, method=method, result=expected['math_verdict'],
                            original=original, native=accelerated, ratio=median(original)/median(accelerated)))
print(json.dumps(records, indent=2))
