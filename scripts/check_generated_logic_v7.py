"""Verify generated model bytes and exercise the global boundary on fixed small assets."""
import argparse
from collections import Counter
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import time

from implementations.logic.engine import _parse, _timed_boundary, verify
from scripts.review_probability_matrix_v7 import LOCK, write

BUDGET = {'max_states': 300, 'max_paths': 1800, 'max_pairs': 1, 'max_depth': 50}


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def inspect_model(model):
    marker = 'task_done_place'
    arcs = model['arcs']
    marks = [dict(marking) for marking in model['completion_markings']]
    if (model['initial_marking'].get(marker, 0) or not marks
            or any(mark.get(marker) != 1 for mark in marks)
            or [a for a, b in arcs if b == marker] != ['t_task_done']
            or any(a == marker for a, _ in arcs)):
        raise ValueError('completion marker invariant differs')
    return marks


def make_request(model, row, budget):
    marks = inspect_model(model)
    pre, post = {}, {}
    for left, right in model['arcs']:
        arcs = pre if right in model['transitions'] else post
        node, place = (right, left) if arcs is pre else (left, right)
        arcs.setdefault(node, Counter())[place] += 1
    return {
        'model': {'initial': model['initial_marking'], 'transitions': [
            {'id': key, 'label': entry['label'] if entry['label'] != '' else None, 'pre': dict(pre.get(key, {})),
             'post': dict(post.get(key, {})), 'earliest': entry['interval'][0],
             'latest': entry['interval'][1]}
            for key, entry in model['transitions'].items()]},
        'task': {'fault_transitions': [key for key, entry in model['transitions'].items() if entry['is_fault']],
                 'completion_transitions': ['t_task_done'], 'completion_markings': marks,
                 'external_completion_time': True},
        'domain': {'L': int(row['L'].split('/')[0]), 'H': row['H']}, 'budget': budget,
    }


def boundary_case(model, row):
    request = make_request(model, row, BUDGET)
    start = time.monotonic()
    try:
        initial, trs, _, ends, markings, _, _, budget, mechanism = _parse(request)
        status, evidence = _timed_boundary(initial, trs, ends, markings, budget, mechanism)
    except ValueError as exc:
        status, evidence = 'INPUT_REJECTED', {'reason': str(exc)}
    return {'candidate_id': row['candidate_id'], 'status': status, 'evidence': evidence,
            'model_sha256': row['model_sha256'], 'request': request,
            'wall_seconds': time.monotonic()-start}


def main(root, out):
    manifest = json.loads((root/'manifest.json').read_bytes())
    for name, expected in manifest['files'].items():
        if sha(root/name) != expected:
            raise ValueError('generated index digest differs')
    seen, rows, samples, errors = set(), Counter(), [], []
    with (root/'config_index.csv').open(newline='') as source:
        for row in csv.DictReader(source):
            rows[row['binding_status']] += 1
            model_hash = row['model_sha256']
            if not model_hash or model_hash in seen:
                continue
            seen.add(model_hash)
            path = root/row['model_path']
            try:
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != model_hash:
                    raise ValueError('model bytes differ')
                model = json.loads(data)
                inspect_model(model)
                if len(samples) < 3:
                    samples.append(boundary_case(model, row))
            except (KeyError, ValueError) as exc:
                errors.append({'candidate_id': row['candidate_id'], 'reason': str(exc)})
    if len(seen) != manifest['canonical_model_content_count']:
        raise ValueError('unique content count differs')
    write(out, {'commit': subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
                'rows': dict(rows), 'unique_model_bytes_checked':len(seen), 'errors':errors,
                'boundary_samples':samples, 'formal_units':0,
                'scope':'structural marker precondition on all assets; full timed checks on fixed first three unique assets'})
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--samples-only', action='store_true')
    args = parser.parse_args()
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.samples_only:
            samples = []
            seen = set()
            with (args.root/'config_index.csv').open(newline='') as source:
                for row in csv.DictReader(source):
                    key = row['model_sha256']
                    if not key or key in seen:
                        continue
                    path = args.root/row['model_path']
                    if sha(path) != key:
                        raise ValueError('sample bytes changed')
                    samples.append(boundary_case(json.loads(path.read_bytes()), row))
                    seen.add(key)
                    if len(samples) == 3:
                        break
            four = {}
            for mode in ('S1E1', 'S1E0', 'S0E1', 'S0E0'):
                request = dict(samples[0]['request'])
                request['budget'] = {**request['budget'], 'engine':'tcscg', 'ablation':mode, 'max_pairs':300}
                four[mode] = {'request':request, 'result':verify(request)}
            write(args.out, {'formal_units':0, 'samples':samples, 'four_candidate_calls':four,
                             'commit':subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip()})
        else:
            main(args.root, args.out)
