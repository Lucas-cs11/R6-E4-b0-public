#!/usr/bin/env python3
"""Set-level P-Q proof audit. This job executes no subject or formal task."""
import copy
import hashlib
import itertools
import json
import os
import sys
from fractions import Fraction as F
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oracles.independent.pq_parallel_v5 import (
    SPEC_AXES, TIMING, WEIGHTS, WIDTHS, decide, model_inputs, observation_law, quantize, spec_inputs,
)

FROZEN = ROOT / 'contracts/m0_binding/probability/artifacts'
MANIFEST_SHA = '355b36abb29856c81f7ae12986cb332b767cc98c17357864e862de1ea977b679'
TEX_SHA = 'a4196145c95812ff19376a5985b6a6f2cf469d432c80836071cad1c8ac174c5a'
RECEIPT = ROOT / 'runs/pq_review_47659365388/platform_artifact.zip'
RECEIPT_SHA = '28cfc18951ca7f80ce73cb5209f245c0a415e60bdeaa5531d5dbeb4dd785d1a7'
ARCHIVED_SPEC = 'S_pi1d2_e0_d1d16_g1'
PQ_SNAPSHOT_ROSTER = ROOT / 'runs/pq_review_47604598873/pq_task_ids.txt'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pinned(path, sha):
    raw = path.read_bytes()
    if digest(raw) != sha:
        raise ValueError(f'input digest differs: {path}')
    return raw


def read_group(group, entries, key):
    rows = {}
    for entry in entries:
        name = entry[key] if key == 'file' else entry[key] + '.json'
        path = FROZEN / group / name
        if path.stem in rows:
            raise ValueError(f'duplicate {group} identity')
        rows[path.stem] = json.loads(pinned(path, entry['sha256'])), entry['sha256']
    return rows


def index_bindings(manifest, models, observations, specs):
    roster = pinned(FROZEN / 'task_index.jsonl', manifest['task_index']['sha256'])
    pq_ids = set()
    observed = set()
    for line in roster.splitlines():
        row = json.loads(line)
        net, config, spec = (row[k] for k in ('net_id', 'config_id', 'spec_id'))
        kind = row['quantization']
        task_id = row['task_id']
        if (task_id in observed or task_id != f'E4-P|{config}|{spec}'
                or config != f'{net}_{kind}' or kind not in ('Q1', *WIDTHS)
                or (row['net_sha256'], row['observation_sha256'], row['spec_sha256'])
                != (models[net][1], observations[config][1], specs[spec][1])):
            raise ValueError(f'roster binding differs: {task_id}')
        observed.add(task_id)
        if kind in WIDTHS:
            pq_ids.add(task_id)
    expected = {f'E4-P|{model}_{kind}|{spec}' for model, kind, spec in
                itertools.product(models, WIDTHS, specs)}
    snapshot = PQ_SNAPSHOT_ROSTER.read_bytes()
    if (len(observed) != 76545 or len(expected) != 51030 or pq_ids != expected
            or snapshot != ('\n'.join(sorted(expected)) + '\n').encode('ascii')):
        raise ValueError('candidate P-Q roster is not the exact Cartesian domain')
    return {kind: sum(key.split('|')[1].endswith('_' + kind) for key in expected) for kind in WIDTHS}, digest(snapshot)


def compare_archived(laws, models, spec):
    pinned(RECEIPT, RECEIPT_SHA)
    with ZipFile(RECEIPT) as archive:
        prior = json.loads(archive.read('review_receipt.json'))
    cases = {}
    for config, row in prior['candidate_comparisons'].items():
        net, kind = config.rsplit('_', 1)
        if kind not in WIDTHS:
            continue
        request, observed = row['request'], row['subject']
        pn = models[net][0]['pn']
        expected_domain = {'wire': 'e4-continuous/v2', 'k_bound': 20, 'horizon': TIMING['H_A'],
                           **{key: TIMING[key] for key in ('H_psi', 'B_c', 'B_d')}}
        if (request['domain'] != expected_domain
                or request['model'] != {'initial': pn['initial_marking'], 'transitions': pn['transitions']}
                or any(request['spec'][key] != spec[key] for key in request['spec'])
                or request['task'] != {key: pn['task'][key] for key in
                                      ('fault_transitions', 'completion_transitions', 'completion_markings')}
                | {'observation': {'kind': 'completion_time_continuous'}}):
            raise ValueError(f'archived request binds different inputs: {config}')
        law = laws[config]
        ref = decide(law, spec)
        obs = observed['evidence']['observation']
        out_q = observed['evidence']['timed_tree']['class_mass']
        out_cells = {cell['label']: cell for cell in obs['diagnosis']['cells']}
        errors = []
        if (list(out_q[h] for h in ('H0', 'H1')) != law['q']
                or observed['evidence']['timed_tree']['v_c'] != ref['v_c']
                or observed['a_p'] != ref['a_P'] or observed['verdict'] != ref['v_P']
                or observed['pe']['exact'] != ref['Pe'] or observed['gamma']['exact'] != ref['Gamma']):
            errors.append('q/v_c/a_P/v_P/risk')
        if set(obs['mass_by_bin']) != set(ref['risks']):
            errors.append('bin label set')
        if set(out_cells) != {label for label, risk in ref['risks'].items() if risk['mixture'] != '0'}:
            errors.append('nonzero diagnosis cell set')
        for label, risk in ref['risks'].items():
            cell = out_cells.get(label)
            if (obs['mass_by_bin'].get(label) != risk['mixture']
                    or (cell is not None and (cell['joint_mass'] != risk['weighted']
                                              or cell['bayes_error'] != risk['Pe']
                                              or cell['reliable'] != risk['reliable']))):
                errors.append(label)
        cases[config] = {'errors': errors, 'reference': ref, 'output_fields': {'q': out_q,
                        'v_c': observed['evidence']['timed_tree']['v_c'], 'v_P': observed['verdict'],
                        'a_P': observed['a_p'], 'Pe': observed['pe'], 'Gamma': observed['gamma']},
                        'n_bins': len(law['bins'])}
    return prior['run'], cases


def check_mutations(model, observation):
    altered_arc = copy.deepcopy(model)
    next(t for t in altered_arc['pn']['transitions'] if t['id'] == 't2')['post']['p5'] = 1
    altered_word = copy.deepcopy(model)
    next(t for t in altered_word['pn']['transitions'] if t['id'] == 't4')['label'] = 'bad'
    altered_bin = dict(observation, bin_width='2')
    q1 = dict(observation, quantization='Q1')
    failures = {}
    for label, altered_model, altered_observation in (
            ('reset_or_duplicate_clock_token', altered_arc, observation),
            ('private_fault_information', altered_word, observation),
            ('wrong_box_width', model, altered_bin),
            ('Q1_observation_outside_scope', model, q1)):
        try:
            observation_law(altered_model, altered_observation)
        except ValueError as exc:
            failures[label] = str(exc)
        else:
            raise ValueError(f'mutated input admitted: {label}')
    if any(quantize(4, kind) != 4 or quantize(5, kind) != 5 for kind in WIDTHS):
        raise ValueError('right-bin boundary law differs')
    return failures


def main():
    if os.getenv('GITHUB_ACTIONS') != 'true' or os.getenv('GITHUB_EVENT_NAME') != 'workflow_dispatch':
        raise SystemExit('manual hosted workflow required')
    out = Path(os.environ['RUNNER_TEMP']) / 'pq-independent-domain-v5'
    out.mkdir()
    pinned(next((ROOT / 'baseline_readonly').glob('*.tex')), TEX_SHA)
    manifest = json.loads(pinned(FROZEN / 'MANIFEST.json', MANIFEST_SHA))['artifacts']
    models = read_group('models', manifest['models'], 'net_id')
    observations = read_group('observations', manifest['observations'], 'file')
    specs = read_group('specs', manifest['specs'], 'spec_id')
    expected_models = {f'P{k:02d}_F{family}_{weight}' for k, family, weight in
                       itertools.product(range(21), range(1, 4), WEIGHTS)}
    spec_grid = {(pi0, epsilon, delta, gamma) for pi0, _, epsilon, delta, gamma in
                 (spec_inputs(row) for row, _ in specs.values())}
    if (set(models) != expected_models or len(observations) != 567 or len(specs) != 135
            or spec_grid != set(itertools.product(*SPEC_AXES))):
        raise ValueError('candidate domain assets do not exhaust the frozen grid')
    counts, scope_sha = index_bindings(manifest, models, observations, specs)
    laws = {}
    for model_id, (model, model_sha) in sorted(models.items()):
        parsed = model_inputs(model)
        for kind in WIDTHS:
            config = f'{model_id}_{kind}'
            observation, observation_sha = observations[config]
            laws[config] = dict(observation_law(model, observation, parsed),
                                model_sha256=model_sha, observation_sha256=observation_sha)
    historic_run, compared = compare_archived(laws, models, specs[ARCHIVED_SPEC][0])
    receipt = {'formal_units_executed': 0, 'new_subject_executions': 0, 'model_count': len(models),
               'observation_laws': len(laws), 'risk_specs_bound': len(specs), 'task_binding_counts': counts,
               'controlled_scope_roster_sha256': scope_sha, 'frozen_tex_sha256': TEX_SHA,
               'manifest_sha256': MANIFEST_SHA, 'archived_subject_run': historic_run,
               'archived_subject_sha256': RECEIPT_SHA, 'archived_subject_spec': ARCHIVED_SPEC,
               'archived_quantized_configs': len(compared),
               'archived_quantized_bins_compared': sum(row['n_bins'] for row in compared.values()),
               'mutations_rejected': check_mutations(models['P00_F1_W1'][0], observations['P00_F1_W1_Q2'][0]),
               'hosted_run': {k: os.getenv(k) for k in ('GITHUB_RUN_ID', 'GITHUB_RUN_ATTEMPT', 'GITHUB_SHA', 'GITHUB_JOB')}}
    for name, payload in (('receipt', receipt), ('observation_laws', laws), ('archived_comparison', compared)):
        (out / f'{name}.json').write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    if len(compared) != 18 or any(case['errors'] for case in compared.values()):
        raise ValueError('archived P-Q independent comparison differs; see raw output')
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
