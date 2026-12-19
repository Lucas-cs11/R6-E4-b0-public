import json
import platform
import random
import statistics
import sys
from fractions import Fraction
from time import perf_counter
from adapter import cpu_backend, gpu_backend
from implementations.logic.engine import _closure
from implementations.logic.synchronizer import difference_closure

rng = random.Random(20261219)
cpu = cpu_backend(_closure)
gpu = gpu_backend(cpu) if '--gpu' in sys.argv else None
report = dict(machine=platform.machine(), python=platform.python_version(),
              gpu_runtime=bool(gpu), passed=0, timings=[])


def check(n, systems):
    results = gpu(n, systems) if gpu else [cpu(n, case) for case in systems]
    assert len(results) == len(systems)
    for case, result in zip(systems, results):
        assert result == _closure(n, case) == difference_closure(n, case)
        report['passed'] += 1


check(2, [[], [(0, 1, Fraction(1, 3)), (1, 0, Fraction(-1, 3))],
          [(1, 0, -1), (0, 1, 0)], [(0, 0, -1)]])
check(2, [[(0, 1, 1 << 70)], [(1, 0, Fraction(1, 1 << 70))]])
for n in (3, 6, 12, 20):
    for _ in range(4):
        systems = []
        for trial in range(16):
            edges = [(rng.randrange(n), rng.randrange(n), Fraction(rng.randint(-2, 11), rng.randint(1, 5)))
                     for _ in range(n*2)]
            systems.append(edges)
        check(n, systems)

for n in (9, 31, 80, 152):
    edges = [(i, i-1, -1) for i in range(1, n)]
    edges += [(i-1, i, Fraction(5, 2)) for i in range(1, n)]
    edges += [(0, i, 2*n) for i in range(1, n)]
    ref = _closure(n, edges)
    assert ref is not None and cpu(n, edges) == ref
    report['passed'] += 1
    times = {}
    for name, fn in [('python', _closure), ('cpu', cpu)]:
        samples = []
        for _ in range(3):
            start = perf_counter()
            result = fn(n, edges)
            samples.append(perf_counter() - start)
            assert result == ref
        times[name] = statistics.median(samples)
    if gpu:
        for count in (1, 16, 64):
            assert gpu(n, [edges]*count) == [ref]*count
            samples = []
            for _ in range(3):
                start = perf_counter()
                results = gpu(n, [edges]*count)
                samples.append((perf_counter()-start)/count)
                assert results == [ref]*count
            times[f'gpu_batch_{count}'] = statistics.median(samples)
    report['timings'].append(dict(n=n, seconds=times, ratio=times['python']/times['cpu']))
print(json.dumps(report, indent=2))
