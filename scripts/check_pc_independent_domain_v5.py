#!/usr/bin/env python3
"""Hosted independent P-C proof; the subject outputs are immutable comparisons."""
import itertools
import json
import os
import sys
from fractions import Fraction as F
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oracles.independent.pc_parallel_v5 import continuous_law, primitive, risk_cells
from oracles.independent.pq_parallel_v5 import SPEC_AXES, TIMING, spec_inputs
from scripts.check_pq_independent_domain_v5 import (
    FROZEN, MANIFEST_SHA, RECEIPT, RECEIPT_SHA, TEX_SHA, digest, pinned, read_group,
)

from oracles.independent.pc_evidence import compare_metrics, coefficients, compare_ruled

DIRECT = ROOT / 'runs/q1_direct_47600892041'
DIRECT_SPEC = 'S_pi1d2_e1d8_d3d8_g1d2'
RULED_SPEC = 'S_pi1d2_e0_d1d16_g1'
ROOT_SPEC = 'S_pi2d3_e1d8_d3d8_g1d2'
LEGACY_TIMING = {'H_psi': '0', 'B_c': '5', 'B_d': '0', 'H_A': '5'}


def check_request(request, model, spec, timing):
    pn = model['pn']
    task = {key: pn['task'][key] for key in ('fault_transitions', 'completion_transitions', 'completion_markings')}
    task['observation'] = {'kind': 'completion_time_continuous'}
    allowed_keys = ('pi0', 'pi1', 'epsilon', 'delta', 'gamma')
    expected_domain = {'wire': 'e4-continuous/v2', 'k_bound': 20, 'horizon': timing['H_A'],
                       **{key: timing[key] for key in ('H_psi', 'B_c', 'B_d')}}
    if (request['domain'] != expected_domain or request['task'] != task
            or request['model'] != {'initial': pn['initial_marking'], 'transitions': pn['transitions']}
            or request['spec'] != {key: spec[key] for key in allowed_keys}):
        raise ValueError(f"archived request does not bind to {model['net_id']}")


def compare_direct(archive, law, spec):
    ref = risk_cells(law, spec)
    subject = archive['subject']
    engine = subject['evidence']['engine']
    records = engine['region_records']
    if (engine['atoms'] or [row['interval'] for row in records] != [row['interval'] for row in ref['cells']]):
        raise ValueError('raw direct partitions or point masses differ')
    pi0, pi1, *_ = spec_inputs(spec)
    for row, cell in zip(records, ref['cells']):
        lo, hi = map(F, row['interval'])
        [piece] = [piece for piece in law['P_Q_density_pieces']
                   if F(piece['interval'][0]) <= lo < hi <= F(piece['interval'][1])]
        p = [primitive(coefficients(poly), hi) - primitive(coefficients(poly), lo)
             for poly in piece['P_density']]
        q = [p0 * F(q0) for p0, q0 in zip(p, law['q'])]
        density = [tuple(F(c) * pi for c in poly) for pi, poly in zip((pi0, pi1), piece['P_density'])]
        if (list(map(F, row['conditional_mass_P'])) != p or list(map(F, row['joint_mass_Q'])) != q
                or [coefficients(row['density_lambda'][label]) for label in ('H0', 'H1')] != density
                or row['reliable'] != cell['reliable'] or F(row['pe_contribution']) != F(cell['Pe'])):
            raise ValueError('archived direct P/Q or risk cell differs')
    return {'metrics': compare_metrics(subject, ref), 'regions': len(records)}


def main():
    if os.getenv('GITHUB_ACTIONS') != 'true' or os.getenv('GITHUB_EVENT_NAME') != 'workflow_dispatch':
        raise SystemExit('manual hosted workflow required')
    out = Path(os.environ['RUNNER_TEMP']) / 'pc-independent-domain-v5'
    out.mkdir()
    pinned(next((ROOT / 'baseline_readonly').glob('*.tex')), TEX_SHA)
    manifest = json.loads(pinned(FROZEN / 'MANIFEST.json', MANIFEST_SHA))['artifacts']
    models = read_group('models', manifest['models'], 'net_id')
    observations = read_group('observations', manifest['observations'], 'file')
    specs = read_group('specs', manifest['specs'], 'spec_id')
    specs_by_axes = {(pi0, epsilon, delta, gamma) for pi0, _, epsilon, delta, gamma in
                     (spec_inputs(row) for row, _ in specs.values())}
    if specs_by_axes != set(itertools.product(*SPEC_AXES)):
        raise ValueError('numeric spec grid is incomplete')
    q1 = {name: obs for name, obs in observations.items() if name.endswith('_Q1')}
    if len(models) != 189 or set(q1) != {f'{net}_Q1' for net in models}:
        raise ValueError('continuous model/observation binding differs')
    binding_ids = set()
    for line in pinned(FROZEN / 'task_index.jsonl', manifest['task_index']['sha256']).splitlines():
        row = json.loads(line)
        if row['quantization'] != 'Q1':
            continue
        net, config, spec = (row[k] for k in ('net_id', 'config_id', 'spec_id'))
        key = row['task_id']
        if (key in binding_ids or key != f'E4-P|{config}|{spec}' or config != f'{net}_Q1'
                or (row['net_sha256'], row['observation_sha256'], row['spec_sha256'])
                != (models[net][1], q1[config][1], specs[spec][1])):
            raise ValueError(f'continuous candidate roster binding differs: {key}')
        binding_ids.add(key)
    if len(binding_ids) != 25515:
        raise ValueError('continuous roster is incomplete')
    laws = {}
    for net, (model, model_sha) in sorted(models.items()):
        obs, obs_sha = q1[f'{net}_Q1']
        law = continuous_law(model, obs)
        laws[net] = dict(law, model_sha256=model_sha, observation_sha256=obs_sha,
                         check_spec=ROOT_SPEC, check_risk=risk_cells(law, specs[ROOT_SPEC][0]))
    pinned(RECEIPT, RECEIPT_SHA)
    with ZipFile(RECEIPT) as archive:
        ruled = json.loads(archive.read('review_receipt.json'))
    compared = {}
    for path in sorted(DIRECT.glob('P*.json')):
        net = path.stem
        model, model_sha = models[net]
        raw = path.read_bytes()
        old = json.loads(raw)
        if (old['model_sha256'] != model_sha or old['run_identity']['run_id'] != '47600892041'
                or old['run_identity']['sha'] != '53ea264d34ef8d206a13dbe5072a7ee56e24d28e'):
            raise ValueError(f'archived direct provenance differs: {net}')
        current = ruled['candidate_comparisons'][f'{net}_Q1']
        direct_spec, ruled_spec = specs[DIRECT_SPEC][0], specs[RULED_SPEC][0]
        check_request(old['request'], model, direct_spec, LEGACY_TIMING)
        check_request(current['request'], model, ruled_spec, TIMING)
        compared[net] = {'legacy_sha256': digest(raw), 'legacy_direct': compare_direct(old, laws[net], direct_spec),
                         'ruled_window': compare_ruled(current['subject'], laws[net], ruled_spec)}
    witness_example = laws['P00_F2_W3']
    old_pin = risk_cells(witness_example, specs[DIRECT_SPEC][0])
    if not any(root['time'] == '10/3' for root in old_pin['roots']):
        raise ValueError('independent exact reliability root 10/3 absent')
    singleton = sum(law['shared_singleton'] for law in laws.values())
    if singleton != 9 or len(compared) != 9 or not any(
            'bayes_tie' in root['equations'] for law in laws.values() for root in law['check_risk']['roots']):
        raise ValueError('continuous singleton or rational crossing evidence incomplete')
    receipt = {'conditioned_laws': len(laws), 'closed_singleton_overlap_models': singleton,
               'bound_specs': len(specs), 'Q1_roster_bindings': len(binding_ids),
               'subject_calls': 0, 'formal_units_executed': 0, 'rational_threshold_root_pin': '10/3',
               'legacy_archive_cases': len(compared), 'legacy_archive_run': '47600892041',
               'legacy_regions_compared': sum(row['legacy_direct']['regions'] for row in compared.values()),
               'ruled_archive_cases': len(compared), 'ruled_archive_run': ruled['run'],
               'ruled_poly_regions_compared': sum(row['ruled_window']['regions'] for row in compared.values()),
               'frozen_tex_sha256': TEX_SHA, 'manifest_sha256': MANIFEST_SHA,
               'hosted_run': {k: os.getenv(k) for k in ('GITHUB_RUN_ID', 'GITHUB_RUN_ATTEMPT', 'GITHUB_SHA', 'GITHUB_JOB')}}
    for file, payload in (('receipt', receipt), ('continuous_laws', laws), ('archived_comparison', compared)):
        (out / f'{file}.json').write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
