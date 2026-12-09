"""Compare v21 exact DBMs and timed successors with the frozen Floyd baseline."""
from collections import deque
from fractions import Fraction
import json
from pathlib import Path
from random import Random
import subprocess
import sys
from types import ModuleType

from implementations.logic import state_classes as new

BASELINE = '8093ee4243d2e859982ff05aad63dd317eee38c8'


def baseline():
    module = ModuleType('frozen_state_classes')
    sys.modules[module.__name__] = module
    raw = subprocess.check_output(
        ['git', 'show', f'{BASELINE}:implementations/logic/state_classes.py'])
    exec(compile(raw, 'frozen_state_classes.py', 'exec'), module.__dict__)
    return module


def compare_edges(old):
    rng = Random(221)
    inserts = 0
    for size in (2, 3, 6, 12):
        for _ in range(30):
            potential = [Fraction(rng.randrange(-12, 13), rng.randrange(1, 5)) for _ in range(size)]
            rows = [[(Fraction(0) if i == j else
                      potential[i] - potential[j] + Fraction(rng.randrange(6), 3)
                      if rng.randrange(3) else None)
                     for j in range(size)] for i in range(size)]
            matrix = old._close(rows)
            for _ in range(32):
                i, j = rng.randrange(size), rng.randrange(size)
                old_bound = matrix[i][j]
                bound = (Fraction(rng.randrange(-20, 21), 6) if old_bound is None
                         else old_bound + Fraction(rng.randrange(-12, 13), 6))
                expected = old._constrain(matrix, i, j, bound)
                actual = new._constrain(matrix, i, j, bound)
                assert actual == expected, (i, j, bound, matrix, expected, actual)
                inserts += 1
                if actual is not None:
                    matrix = actual
    return inserts


def compare_successors(old):
    # A firing can preserve a clock, disable it, or consume and restore its
    # enabling token. Inclusive horizons include zero and firing endpoints.
    transitions = (
        ('a', {'p':1}, {'q':1}, 0, 2, 'a', False),
        ('b', {'q':1}, {'p':1}, '1/2', 3, None, True),
        ('c', {'r':1}, {'s':1}, 0, 1, 'c', False),
        ('d', {'p':1, 's':1}, {'p':1, 'r':1}, 0, None, None, False),
    )
    left, right = [m.Net.make({'p':1, 'r':1}, [m.Transition.make(*t) for t in transitions])
                   for m in (old, new)]
    examined = 0
    for horizon in (None, 0, Fraction(1, 2), 1, 6):
        queue = deque([(old.initial_class(left), new.initial_class(right))])
        while queue:
            a, b = queue.popleft()
            if len(a.history) == 5:
                continue
            for t in transitions:
                u, v = old.successor(left, a, t[0], horizon), new.successor(right, b, t[0], horizon)
                assert (u is None) == (v is None), (a, t, horizon, u, v)
                if u is not None:
                    assert (u.marking, u.zone.clocks, u.zone.matrix, u.history, u.word, u.faulty) == (
                        v.marking, v.zone.clocks, v.zone.matrix, v.history, v.word, v.faulty)
                    queue.append((u, v))
                examined += 1
    return examined


if __name__ == '__main__':
    old = baseline()
    data = {'baseline_commit': BASELINE, 'exact_edge_insertions': compare_edges(old),
            'timed_successor_comparisons': compare_successors(old), 'status': 'MATCH'}
    Path(sys.argv[1]).write_text(json.dumps(data, indent=2) + '\n')
    print(json.dumps(data))
