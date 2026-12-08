"""Frozen matrix request and bounded local decision qualification."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
from zipfile import ZipFile

from implementations.probability.a2_scoped_entry import A2Scope
from implementations.probability.quantized_observation import WIDTHS
from implementations.probability.subject_entry import solve_subject
from scripts.review_pc_local_v6 import ARCHIVE, DIGEST, ROOT, SPEC, compare_quantized, compare_ruled, write

ENTRY = 'implementations.probability.subject_entry.solve_subject'
CONFIGS = ('P00_F2_W3_Q1', 'P10_F3_W3_Q2', 'P20_F1_W3_Q3')
LOCK = Path('/tmp/r6-e4-v6-research-compute.lock')
THREADS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def bind(scope, task_id):
    request, kind = scope.request(task_id)
    width = WIDTHS.get(kind)
    return {'schema': 'r6-e4-matrix-request-v7', 'task_id': task_id, 'entrypoint': ENTRY,
            'request': request, 'observation': {'kind': kind, 'width': str(width) if width else None,
            'partition': 'half_open_right_cut_with_outer_tail' if width else 'identity'},
            'runtime': {'B_d': request['domain']['B_d'], 'include_region_records': kind == 'Q1',
                        'threads': 1}}


def verify(scope, envelope, expected_digest):
    if digest(envelope) != expected_digest or envelope != bind(scope, envelope['task_id']):
        raise ValueError('execution request differs from pinned task or digest')


def negative_checks(scope, envelope, other_id):
    cases = {}
    for field in ('quantization', 'time', 'task_id'):
        altered = deepcopy(envelope)
        if field == 'quantization':
            altered['observation'].update(kind='Q3', width='1')
        elif field == 'time':
            altered['runtime']['B_d'] = '0'
        else:
            altered['task_id'] = other_id
        refused = []
        for candidate_digest in (digest(envelope), digest(altered)):
            try:
                verify(scope, altered, candidate_digest)
            except ValueError:
                refused.append(True)
            else:
                refused.append(False)
        cases[field] = refused
    if any(result != [True, True] for result in cases.values()):
        raise ValueError('request mutation was accepted')
    return cases


_scope = None


def run_one(args):
    output, task_id, law = args
    global _scope
    if _scope is None:
        _scope = A2Scope()
    started, cpu = time.time(), time.process_time()
    record = {'task_id': task_id, 'started_epoch': started, 'worker_pid': os.getpid()}
    try:
        envelope = bind(_scope, task_id)
        key = digest(envelope)
        verify(_scope, envelope, key)
        record.update(execution_request=envelope, execution_request_sha256=key)
        request = envelope['request']
        kind = envelope['observation']['kind']
        result = solve_subject(request, kind, envelope['runtime']['B_d'],
                               include_region_records=envelope['runtime']['include_region_records'])
        record['subject'] = result
        comparator = compare_ruled if kind == 'Q1' else compare_quantized
        record['comparison'] = comparator(result, law, {**request['spec'], 'spec_id': task_id.split('|')[2]})
    except Exception as exc:
        record['error'] = repr(exc)
    record.update(finished_epoch=time.time(), cpu_seconds=time.process_time()-cpu,
                  process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write(output, record)
    return 'error' not in record


def load_laws(path, expected, name):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('independent reference digest mismatch')
    with ZipFile(path) as archive:
        return json.loads(archive.read(name))


def main(output):
    for key in THREADS:
        os.environ[key] = '1'
    scope = A2Scope()
    laws = load_laws(ARCHIVE, DIGEST, 'continuous_laws.json')
    pq_hash = '93c5b7218cc8ae6eaae9dc2396c403d3790fd31618df40e19adff4c73a457f28'
    quantized = load_laws(ROOT / 'runs/pq_independent_domain_47663201084/platform_artifact.zip',
                         pq_hash, 'observation_laws.json')
    roster = sorted(scope._bindings)
    counts = {kind: sum(task.split('|')[1].endswith('_'+kind) for task in roster)
              for kind in ('Q1', 'Q2', 'Q3')}
    if counts != dict.fromkeys(('Q1', 'Q2', 'Q3'), 25515):
        raise ValueError('matrix roster mismatch')
    tasks = [key for key in roster if key.split('|')[1] in CONFIGS and not key.endswith('|'+SPEC)]
    if len(tasks) != 402:
        raise ValueError('qualification roster mismatch')
    base = next(task for task in tasks if '_Q2|' in task)
    other = next(task for task in tasks if '_Q3|' in task)
    meta = {'environment': 'LOCAL_V7_CANDIDATE', 'formal_units': 0, 'workers': 6,
            'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'platform': platform.platform(), 'python': sys.version, 'seed': None, 'threads': 1,
            'reference_archives': [DIGEST, pq_hash], 'roster_counts': counts,
            'roster_sha256': digest(roster), 'tasks': tasks,
            'mutation_refusals_old_and_recomputed_digest': negative_checks(scope, bind(scope, base), other)}
    output.mkdir(parents=True, exist_ok=True)
    identity = output / 'identity.json'
    if identity.exists() and json.loads(identity.read_text()) != meta:
        raise ValueError('resume identity differs')
    write(identity, meta)
    jobs = []
    for i, task in enumerate(tasks):
        config = task.split('|')[1]
        file = output / f'{i:04}.json'
        if not file.exists():
            jobs.append((file, task, quantized[config] if config in quantized else laws[config[:-3]]))
    with ProcessPoolExecutor(max_workers=6) as workers:
        list(workers.map(run_one, jobs))
    records = [json.loads((output / f'{i:04}.json').read_text()) for i in range(len(tasks))]
    failures = [r['task_id'] for r in records if 'error' in r]
    write(output / 'receipt.json', {'formal_units': 0, 'compared': len(records), 'failures': failures,
          'verdicts': {kind: {str(v): sum(r.get('subject', {}).get('verdict') == v for r in records
                                        if '_'+kind+'|' in r['task_id']) for v in (0, 1)}
                       for kind in counts}})
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args.output)
