"""Compare fresh Q1 candidate returns with archived independent continuous laws."""
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZipFile

from implementations.probability.a2_pc_entry import A2PCScope
from implementations.probability.a2_scoped_entry import A2PQScope
from oracles.independent.pq_parallel_v5 import decide
from implementations.probability.subject_entry import solve_subject
from scripts.check_pc_independent_domain_v5 import compare_ruled

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'runs/pc_independent_domain_47663935287/platform_artifact.zip'
DIGEST = '4454d937190dbde5c30fc4a586c89b9488a6f8073d6617f1cb6c95b382417cca'
POINTS = ('P05_F1_W3', 'P13_F2_W2', 'P18_F3_W1')
SPEC = 'S_pi1d2_e0_d1d16_g1'


def write(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, sort_keys=True, indent=2) + '\n')
    temporary.replace(path)


def compare_quantized(subject, law, spec):
    expected = decide(law, spec)
    tree = subject['evidence']['timed_tree']
    obs = subject['evidence']['observation']
    cells = {c['label']: c for c in obs['diagnosis']['cells']}
    active = {label for label, risk in expected['risks'].items() if risk['mixture'] != '0'}
    if (list(tree['class_mass'][h] for h in ('H0', 'H1')) != law['q']
            or tree['v_c'] != expected['v_c'] or subject['a_p'] != expected['a_P']
            or subject['verdict'] != expected['v_P'] or subject['pe']['exact'] != expected['Pe']
            or subject['gamma']['exact'] != expected['Gamma'] or set(cells) != active
            or obs['mass_by_bin'] != {label: risk['mixture'] for label, risk in expected['risks'].items()}):
        raise ValueError('quantized risk, applicability or bin mass mismatch')
    for label in active:
        cell, ref = cells[label], expected['risks'][label]
        if (cell['joint_mass'], cell['bayes_error'], cell['reliable']) != (ref['weighted'], ref['Pe'], ref['reliable']):
            raise ValueError('quantized class mass or reliability mismatch: ' + label)
    return expected


def review_model(args):
    out, model, law, pq = args
    global worker_scope
    if worker_scope is None:
        worker_scope = A2PQScope() if pq else A2PCScope()
    scope = worker_scope
    config = model if pq else model + '_Q1'
    task_id = f'E4-P|{config}|{SPEC}'
    request, kind = scope.request(task_id)
    started, clock, cpu = time.time(), time.monotonic(), time.process_time()
    data = {'worker_pid': os.getpid(), 'task_id': task_id, 'request': request, 'reference': law,
            'input_sha256': hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest(),
            'started_epoch': started}
    try:
        data['subject'] = solve_subject(request, kind, '1', include_region_records=not pq)
        comparator = compare_quantized if pq else compare_ruled
        data['comparison'] = comparator(data['subject'], law, {**request['spec'], 'spec_id': SPEC})
    except Exception as exc:
        data['error'] = repr(exc)

    data.update(finished_epoch=time.time(), wall_seconds=time.monotonic()-clock,
                cpu_seconds=time.process_time()-cpu,
                process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write(out / f'{model}.json', data)
    return task_id if 'error' in data else None


worker_scope = None


def main(out, full=False, pq=False):
    if os.environ.get('GITHUB_ACTIONS') == 'true':
        raise ValueError('this entry records a local candidate')
    archive_path, digest, law_file = ARCHIVE, DIGEST, 'continuous_laws.json'
    if pq:
        archive_path = ROOT / 'runs/pq_independent_domain_47663201084/platform_artifact.zip'
        digest = '93c5b7218cc8ae6eaae9dc2396c403d3790fd31618df40e19adff4c73a457f28'
        law_file = 'observation_laws.json'
    if hashlib.sha256(archive_path.read_bytes()).hexdigest() != digest:
        raise ValueError('independent reference archive digest differs')
    with ZipFile(archive_path) as archive:
        laws = json.loads(archive.read(law_file))
        covered = set(json.loads(archive.read('archived_comparison.json')))
    if not pq:
        covered.update(POINTS)
    models = tuple(sorted(set(laws) - covered)) if full or pq else POINTS
    workers = min(6, len(models))
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[key] = '1'
    out.mkdir(parents=True, exist_ok=False)
    write(out / 'identity.json', {
        'environment': 'LOCAL_V6_CANDIDATE', 'formal_units': 0,
        'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'platform': platform.platform(), 'machine': platform.machine(),
        'cpu': subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip(),
        'memory_bytes': int(subprocess.check_output(['sysctl', '-n', 'hw.memsize'], text=True)),
        'python': sys.version, 'runtime_dependencies': 'Python standard library',
        'workers': workers, 'thread_limits': {key: os.environ.get(key) for key in
            ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')},
        'seed': None, 'reference_hash': digest, 'expected_models': models,
    })
    with ProcessPoolExecutor(max_workers=workers) as pool:
        failures = [item for item in pool.map(review_model, ((out, m, laws[m], pq) for m in models)) if item]
    write(out / 'receipt.json', {'formal_units': 0, 'comparisons': len(models), 'failures': failures})
    if failures:
        raise SystemExit('some candidate comparisons failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--remaining-models', action='store_true')
    parser.add_argument('--pq', action='store_true')
    args = parser.parse_args()
    with Path('/tmp/r6-e4-v6-research-compute.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args.output, args.remaining_models, args.pq)
