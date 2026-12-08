"""Bounded three-stratum qualification pilot on actual frozen task bindings."""
from concurrent.futures import ProcessPoolExecutor
import csv
import fcntl
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

from implementations.logic.engine import verify
from scripts.check_generated_logic_v7 import make_request, sha
from scripts.review_probability_matrix_v7 import LOCK, ROOT, THREADS, digest, write

BUDGET = {'engine':'tcscg','max_states':150,'max_paths':500,'max_pairs':100,
          'max_depth':30,'max_configurations':180}


def measure(args):
    out, task, request = args
    started, cpu = time.monotonic(), time.process_time()
    result = verify(request)
    record = {'task_id':task,'request':request,'request_sha256':digest(request),
              'result':result,'elapsed_seconds':time.monotonic()-started,
              'cpu_seconds':time.process_time()-cpu,
              'process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    write(out/(digest(task)+'.json'),record)
    return {key:record[key] for key in ('task_id','elapsed_seconds','cpu_seconds','process_peak_rss_bytes')} | {
              'verdict':result['math_verdict'],'status':result['execution_status']}


def main(root, out):
    for thread in THREADS:
        os.environ[thread] = '1'
    manifest = json.loads((root/'manifest.json').read_bytes())
    if digest(manifest) != digest(json.loads((ROOT/'runs/v7_authorized_index/logic_manifest.json').read_bytes())):
        raise ValueError('model manifest does not match the archived candidate')
    for name, expected in manifest['files'].items():
        if sha(root/name) != expected:
            raise ValueError('model index changed')
    selected = {}
    with (root/'config_index.csv').open(newline='') as src:
        for row in csv.DictReader(src):
            if not row['model_sha256'] or row['used_machine_count'] not in ('2','4','8'):
                continue
            selected.setdefault(row['used_machine_count'],row)
    if set(selected) != {'2','4','8'}:
        raise ValueError('complexity strata missing')
    by_id = {row['candidate_id']:row for row in selected.values()}
    out.mkdir(parents=True,exist_ok=False)
    jobs = []
    with (root/'task_binding.csv').open(newline='') as src:
        for bound in csv.DictReader(src):
            row = by_id.get(bound['candidate_id'])
            if row is None:
                continue
            if any(bound[key] != row[key] for key in ('L','H','model_sha256','spec_sha256')):
                raise ValueError('task binding differs from candidate')
            path = root/row['model_path']
            if sha(path) != row['model_sha256']:
                raise ValueError('model bytes differ')
            jobs.append((out,bound['task_id'],make_request(json.loads(path.read_bytes()),row,
                                                          {**BUDGET,'ablation':bound['method_id']})))
    if len(jobs) != 12:
        raise ValueError('unexpected pilot size')
    with ProcessPoolExecutor(max_workers=6) as pool:
        measured = list(pool.map(measure,jobs))
    write(out/'receipt.json',{'formal_units':0,'scope':'bounded candidate pilot, insufficient for full-domain extrapolation',
                              'commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                              'workers':6,'threads':1,'measurements':measured})


if __name__ == '__main__':
    with LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main(Path(sys.argv[1]),Path(sys.argv[2]))
