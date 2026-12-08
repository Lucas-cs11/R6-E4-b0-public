"""Inclusive timings and progress snapshots for the isolated v20 worker."""
from collections import defaultdict
from functools import wraps
from time import monotonic, process_time

from implementations.logic import engine, state_classes, synchronizer, tcscg
from implementations.logic import rmt_scope
from scripts.review_probability_matrix_v7 import write

PHASES = (
    (rmt_scope, 'prove'), (rmt_scope, 'pinned'), (rmt_scope, 'make_request'),
    (engine, '_parse'), (engine, '_verify_tcscg_primary'), (tcscg, 'build'),
    (tcscg, 'initial_class'), (engine, '_explore_state_classes'),
    (engine, '_verify_state_class'), (engine, '_record_from_history'),
    (engine, '_class_graph_verdict'), (engine, '_total_time_envelope'),
    (engine, '_closure'), (engine, '_replay_pair'),
    (engine, '_independent_verdict1_crosscheck'), (engine, '_convert'),
    (state_classes, 'successor'), (state_classes, '_close'), (state_classes, '_constrain'),
    (synchronizer, 'synchronize'), (synchronizer, 'couple_at_completion'),
    (synchronizer, 'difference_closure'),
)


def install(unit):
    """Install in the task subprocess only. Nested times are inclusive."""
    phases = defaultdict(lambda: {'entered': 0, 'completed': 0, 'wall_seconds': 0., 'cpu_seconds': 0.})
    active = []
    last = 0.

    def save(force=False):
        nonlocal last
        now = monotonic()
        if force or now - last >= 1:
            write(unit / 'profile_phases.json', {
                'inclusive': True, 'phases': dict(phases),
                'active': [dict(item, elapsed_seconds=now-item['start']) for item in active],
            })
            last = now

    def wrap(original, name):
        @wraps(original)
        def timed(*args, **kwargs):
            start, cpu = monotonic(), process_time()
            row = phases[name]
            row['entered'] += 1
            frame = {'phase':name, 'start':start}
            if name.endswith('.successor'):
                frame.update(transition_id=args[2], history_depth=len(args[1].history),
                             clock_count=len(args[1].zone.clocks))
            if name.endswith('._close'):
                frame['matrix_dimension'] = len(args[0])
            if name.endswith('._record_from_history'):
                frame['history_depth'] = len(args[3])
            active.append(frame)
            save(name.endswith(('.build', '._explore_state_classes', '.synchronize',
                                '._independent_verdict1_crosscheck')))
            try:
                value = original(*args, **kwargs)
                row['completed'] += 1
                return value
            finally:
                row['wall_seconds'] += monotonic() - start
                row['cpu_seconds'] += process_time() - cpu
                active.pop()
        return timed

    for module, name in PHASES:
        setattr(module, name, wrap(getattr(module, name), f'{module.__name__}.{name}'))
    tcscg.successor = state_classes.successor
    return save
