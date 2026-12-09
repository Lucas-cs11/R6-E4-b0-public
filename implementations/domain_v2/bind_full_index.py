"""Candidate A-domain model binding; explicit invocation only, never a solver/runner.

Run only in an authorized hosted preparation environment. Output is candidate
material, not M0 approval, a model-validity proof, or an execution ledger.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from implementations.domain_generator import adapter

UNIVERSE = ROOT / 'contracts/full_domain/candidate_universe_143360.csv'
TASKS = ROOT / 'contracts/full_domain/task_ids_430080.csv'
PINNED = {
    UNIVERSE: '2e3ef8411e94397af6d411f3511d106747e7bfe574082242101a338c626db6a7',
    TASKS: '3b7aef4e7817b8d2882634511e934af2e43421570b3adbc205df092a55d933e0',
}
METHODS = {'S1E1': 'MAIN', 'S1E0': 'NO_ENVELOPE', 'S0E1': 'NO_SYNC', 'S0E0': 'FULL_HISTORY'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(',', ':')).encode('ascii')


def fraction(value):
    return f'{value.numerator}/{value.denominator}' if hasattr(value, 'numerator') else str(value)


def semantic_payload(net):
    transitions = {}
    for name, t in sorted(net.transitions.items()):
        a = t.authorized_range
        transitions[name] = {
            'label': t.label, 'is_fault': t.is_fault, 'is_adjustable': t.is_adjustable,
            'interval': [fraction(t.interval.earliest), fraction(t.interval.latest)],
            'admissible_intervals': [[fraction(i.earliest), fraction(i.latest)] for i in t.admissible_intervals],
            'authorized_range': None if a is None else {k: fraction(getattr(a, k)) for k in
                ('l_min', 'l_max', 'u_min', 'u_max', 'resolution')},
        }
    return {'places': sorted(net.places), 'initial_marking': dict(sorted(net.initial_marking.items())),
            'transitions': transitions, 'arcs': sorted((a.from_node, a.to_node) for a in net.arcs),
            'completion_markings': sorted(tuple(sorted(m.items())) for m in net.completion_markings)}


def load_generator():
    for path, expected in PINNED.items():
        if sha(path.read_bytes()) != expected:
            raise ValueError(f'input byte mismatch: {path}')
    return adapter.load_generator()


def params(row):
    return {'n_machines': int(row['machine_counts']), 'n_parts': int(row['part_type_counts']),
            'ops_per_part': int(row['operations_per_part']), 'wip_bound': int(row['wip_bounds']),
            'unobservable_ratio': float(row['unobservable_ratios']), 'fault_locations': int(row['fault_locations']),
            'interval_width_factor': float(row['interval_width_factors']), 'adjustable_ratio': float(row['adjustable_ratios']),
            'seed': int(row['seed']), 'machine_capacity': int(row['machine_capacity']),
            'n_configs': int(row['n_configs']), 'repair_domain': row['repair_domain']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--output', help='new directory under implementations/domain_v2/')
    mode.add_argument('--verify-source', action='store_true', help='verify rosters and load the pinned generator without generating models')
    args = parser.parse_args()
    if args.verify_source:
        generate = load_generator()
        print(f'verified roster pins and loaded {generate.__module__}.{generate.__name__}; models generated: 0')
        return
    output = Path(args.output).resolve()
    if not output.is_relative_to((ROOT / 'implementations/domain_v2').resolve()) or output == (ROOT / 'implementations/domain_v2').resolve():
        raise ValueError('output must be a new subdirectory of implementations/domain_v2')
    generate = load_generator()
    # Exclusive creation prevents replacement of existing evidence. Partial output is not an index.
    output.mkdir(parents=False, exist_ok=False)
    models = output / 'models'
    models.mkdir()
    identities = {}
    valid_count = invalid_count = saturated_count = 0
    with UNIVERSE.open(newline='', encoding='utf-8') as source, (output / 'config_index.csv').open('x', newline='', encoding='utf-8') as dest:
        reader = csv.DictReader(source)
        fields = reader.fieldnames + ['model_path', 'model_sha256', 'e3_semantic_sha256', 'spec_sha256', 'L', 'H', 'binding_status']
        writer = csv.DictWriter(dest, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        seen = set()
        for row in reader:
            cid = row['candidate_id']
            if cid in seen:
                raise ValueError(f'duplicate candidate: {cid}')
            seen.add(cid)
            if row['static_validity'] == 'VALID_BY_FROZEN_RULE':
                valid_count += 1
                saturated_count += int(row['saturated'])
                net, L, H = generate(**params(row))
                payload = semantic_payload(net)
                data = json_bytes(payload)
                model_hash = sha(data)
                # The E3 audit used json.dumps defaults, including whitespace.
                historical_hash = sha(json.dumps(payload, sort_keys=True).encode())
                spec = {'L': fraction(L), 'H': fraction(H), 'repair_domain': row['repair_domain']}
                spec_hash = sha(json_bytes(spec))
                path = models / (model_hash + '.json')
                if path.exists():
                    if path.read_bytes() != data:
                        raise ValueError('model hash collision')
                else:
                    path.write_bytes(data)
                identities[cid] = (model_hash, historical_hash, spec_hash, fraction(L), fraction(H))
                row.update(model_path='models/' + path.name, model_sha256=model_hash,
                           e3_semantic_sha256=historical_hash, spec_sha256=spec_hash,
                           L=fraction(L), H=fraction(H), binding_status='CANDIDATE_GENERATED_UNVALIDATED')
            elif row['static_validity'] == 'INVALID_BY_FROZEN_RULE':
                invalid_count += 1
                row['binding_status'] = 'INVALID_RETAINED_NO_MODEL'
            else:
                raise ValueError(f'unknown validity for {cid}: {row["static_validity"]}')
            writer.writerow(row)
    if (valid_count, invalid_count, saturated_count) != (107520, 35840, 3840):
        raise ValueError('candidate population count mismatch')
    with TASKS.open(newline='', encoding='utf-8') as source, (output / 'task_binding.csv').open('x', newline='', encoding='utf-8') as dest:
        reader = csv.DictReader(source)
        fields = reader.fieldnames + ['model_sha256', 'e3_semantic_sha256', 'spec_sha256', 'L', 'H', 'budget_status']
        writer = csv.DictWriter(dest, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        seen_tasks = set()
        for row in reader:
            cid, method = row['candidate_id'], row['method_id']
            tid = f'E4-A|{cid}|{method}'
            if cid not in identities or method not in METHODS or row['legacy_method_id'] != METHODS[method] or row['task_id'] != tid or tid in seen_tasks:
                raise ValueError(f'invalid task: {row["task_id"]}')
            seen_tasks.add(tid)
            model_hash, historical_hash, spec_hash, L, H = identities[cid]
            row.update(model_sha256=model_hash, e3_semantic_sha256=historical_hash,
                       spec_sha256=spec_hash, L=L, H=H, budget_status='UNSIGNED_NOT_BOUND')
            writer.writerow(row)
        if len(seen_tasks) != 430080:
            raise ValueError('task count mismatch')
    manifest = {'status': 'CANDIDATE_M0_UNSIGNED_NOT_EXECUTED', 'source_sha256': {
                    **{p.relative_to(ROOT).as_posix(): h for p, h in PINNED.items()},
                    **{(adapter.VENDOR / p).relative_to(ROOT).as_posix(): h
                       for p, h in adapter.PINNED.items()}},
                'python': sys.version, 'platform': platform.platform(), 'candidate_count': valid_count + invalid_count,
                'valid_count': valid_count, 'invalid_count': invalid_count, 'saturated_count': saturated_count,
                'task_count': len(seen_tasks), 'canonical_model_content_count': len({v[1] for v in identities.values()}),
                'files': {name: sha((output / name).read_bytes()) for name in ('config_index.csv', 'task_binding.csv')},
                'limitations': ['model legality and completion boundary unverified', 'L/H require independent approval',
                                'budget unbound', 'no solver run', 'model identity is content, not behavioral equivalence']}
    (output / 'manifest.json').write_bytes(json_bytes(manifest) + b'\n')


if __name__ == '__main__':
    main()
