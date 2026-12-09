"""Regenerate inherited E2 sensitivity networks and bind all frozen E4 tasks."""
import csv
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import os
import subprocess
import sys

from implementations.domain_generator import adapter
from implementations.domain_v2.bind_full_index import json_bytes, semantic_payload
from scripts.audit_rmt_completion_depth_v22 import bound_model
from scripts.audit_sensitivity_partition_v22 import EXPECTED_SHAS, METHODS, audit, read_rows
from scripts.prove_logic_family_boundary import prove

HISTORICAL_SHA = '50ca65907a19b4f1bc47891c9972e866519b57bd7da93e0bd236f924db5ab521'
SPLITS = ('task_ids_paper_12960.csv', 'task_ids_extension_45360.csv')


def parameters(row):
    return {'n_machines': int(row['m']), 'n_parts': int(row['j']), 'ops_per_part': 2,
            'wip_bound': int(row['wip']), 'unobservable_ratio': float(row['u']),
            'fault_locations': 1, 'interval_width_factor': float(row['w']),
            'adjustable_ratio': 0.1, 'seed': int(row['seed']), 'machine_capacity': 1,
            'n_configs': 2, 'repair_domain': 'standard'}


def historical_identity(net, params, L, H):
    """E2's actual generation receipt used fields distinct from E4's model bytes."""
    transitions = {}
    for name, tr in sorted(net.transitions.items()):
        authorized = tr.authorized_range
        transitions[name] = {'label': tr.label, 'is_fault': tr.is_fault,
                             'is_adjustable': tr.is_adjustable,
                             'interval': [str(tr.interval.earliest), str(tr.interval.latest)],
                             'admissible': [[str(iv.earliest), str(iv.latest)]
                                            for iv in tr.admissible_intervals],
                             'authorized': None if authorized is None else [
                                 str(authorized.l_min), str(authorized.l_max),
                                 str(authorized.u_min), str(authorized.u_max),
                                 str(authorized.resolution)]}
    value = {'parameters': params, 'places': sorted(net.places), 'transitions': transitions,
             'arcs': sorted([a.from_node, a.to_node] for a in net.arcs),
             'initial_marking': dict(sorted(net.initial_marking.items())),
             'completion_markings': [dict(sorted(m.items())) for m in net.completion_markings],
             'L': L, 'H': H}
    return sha256(json_bytes(value)).hexdigest()


def history_rows(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != HISTORICAL_SHA:
        raise ValueError('the historical E2 actual model receipt differs')
    rows = list(csv.DictReader(raw.decode().splitlines()))
    result = {row['sensitivity_id']: row for row in rows}
    if len(result) != 1620 or len(rows) != len(result):
        raise ValueError('historical model ID coverage differs')
    return result


def file_hash(path):
    with path.open('rb') as stream:
        return __import__('hashlib').file_digest(stream, 'sha256').hexdigest()


def generate_assets(out, historical):
    audit()
    generate = adapter.load_generator()
    bound = {}
    by_seed, by_wip = defaultdict(set), defaultdict(set)
    depth_counts = Counter()
    out.mkdir(exist_ok=False)
    (out / 'models').mkdir()
    (out / 'specs').mkdir()
    by_id = history_rows(historical)
    for row in read_rows('model_roster_1620.csv'):
        params = parameters(row)
        net, L, H = generate(**params)
        historical_hash = historical_identity(net, params, L, H)
        old = by_id.pop(row['e2_sensitivity_id'])
        if (historical_hash != old['model_sha256']
                or old['status'] != 'GENERATED_STRUCTURE_PASS'
                or tuple(map(int, (old['places'], old['transitions'], old['arcs']))) != (
                    len(net.places), len(net.transitions), len(net.arcs))
                or (Fraction(old['L']), Fraction(old['H'])) != (Fraction(L), Fraction(H))):
            raise ValueError(f"historic E2 model mismatch: {row['model_id']}")
        payload = semantic_payload(net)
        data = json_bytes(payload)
        model_hash = sha256(data).hexdigest()
        model_path = f'models/{model_hash}.json'
        target = out / model_path
        if target.exists():
            if target.read_bytes() != data:
                raise ValueError('model digest collision')
        else:
            target.write_bytes(data)
        prove(payload)
        lo, hi, routes = bound_model(payload)
        if routes != (2,) * int(row['j']):
            raise ValueError('unexpected route counts in generated sensitivity model')
        depth_counts[(lo, hi)] += 1
        by_seed[(row['config_id'], row['wip'])].add(model_hash)
        by_wip[(row['config_id'], row['seed'])].add(model_hash)
        bound[row['model_id']] = {
            'model_id': row['model_id'], 'model_sha256': model_hash, 'model_path': model_path,
            'historical_e2_model_sha256': historical_hash, 'e2_sensitivity_id': row['e2_sensitivity_id'],
            'parameters': params, 'lower_firings': lo, 'upper_firings': hi,
            'structural_completion_proof': 'DEFINITION6_INVARIANTS_AND_DUAL_POTENTIAL_VERIFIED',
        }
    if by_id or len(bound) != 1620:
        raise ValueError('sensitivity model domain incomplete')
    (out / 'models.json').write_bytes(json_bytes(list(bound.values())))
    counts, ids = {}, set()
    written_specs = set()
    for source in SPLITS:
        rows = read_rows(source)
        with (out / source.replace('task_ids', 'task_binding')).open('x', newline='', encoding='ascii') as stream:
            additions = ('model_path', 'model_sha256', 'spec_path', 'spec_sha256', 'depth_lower_firings',
                         'depth_upper_firings', 'binding_status')
            writer = csv.DictWriter(stream, fieldnames=[*rows[0], *additions], lineterminator='\n')
            writer.writeheader()
            for row in rows:
                spec = {'L': int(row['L_value']), 'H': str(Fraction(row['H_value'])),
                        'repair_domain': 'standard'}
                data = json_bytes(spec)
                spec_hash = sha256(data).hexdigest()
                spec_path = f'specs/{spec_hash}.json'
                if spec_hash not in written_specs:
                    (out / spec_path).write_bytes(data)
                    written_specs.add(spec_hash)
                model = bound[row['model_id']]
                if (row['task_id'] in ids or row['method_id'] not in METHODS
                        or row['legacy_method_id'] != METHODS[row['method_id']]):
                    raise ValueError(f"task identity differs: {row['task_id']}")
                ids.add(row['task_id'])
                writer.writerow(row | {
                    'model_path': model['model_path'], 'model_sha256': model['model_sha256'],
                    'spec_path': spec_path, 'spec_sha256': spec_hash,
                    'depth_lower_firings': model['lower_firings'], 'depth_upper_firings': model['upper_firings'],
                    'binding_status': 'CANDIDATE_MODEL_BYTES_BOUND',
                })
        counts[source] = len(rows)
    if len(ids) != 58320 or len(written_specs) != 18:
        raise ValueError('incomplete task or specification coverage')
    assets = [path for path in out.rglob('*') if path.is_file()]
    receipt = {
        'mode': 'MODEL_ASSET_GENERATION_ONLY', 'execution_units': 0,
        'authorization_status': 'CANDIDATE_UNSIGNED', 'binding_count': len(ids),
        'configurations': len(bound), 'distinct_model_bytes': len(list((out / 'models').iterdir())),
        'historical_e2_matches': len(bound), 'specifications': len(written_specs), 'bindings_by_split': counts,
        'depth_bounds': [{'lower': lo, 'upper': hi, 'models': n}
                         for (lo, hi), n in sorted(depth_counts.items())],
        'distinct_seed_model_hash_counts': dict(Counter(map(len, by_seed.values()))),
        'distinct_wip_model_hash_counts': dict(Counter(map(len, by_wip.values()))),
        'run_id': os.environ['GITHUB_RUN_ID'],
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'source_sha256': {**EXPECTED_SHAS, historical.name: HISTORICAL_SHA},
        'generator_sha256': adapter.PINNED,
        'asset_manifest': {p.relative_to(out).as_posix(): file_hash(p) for p in sorted(assets)},
    }
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in receipt.items() if k != 'asset_manifest'}, sort_keys=True))


if __name__ == '__main__':
    if os.environ.get('GITHUB_ACTIONS') != 'true' or os.environ.get('GITHUB_RUN_ATTEMPT') != '1':
        raise SystemExit('model generation requires the first attempt of the hosted workflow')
    generate_assets(*(Path(arg) for arg in sys.argv[1:]))
