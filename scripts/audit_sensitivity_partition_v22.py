"""Reconstruct the A8/A9 sensitivity split from frozen axes, without a solver."""
from collections import Counter
import csv
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

DOMAIN = Path('contracts/sensitivity_domain')
METHODS = {'S1E1':'MAIN', 'S1E0':'NO_ENVELOPE', 'S0E1':'NO_SYNC', 'S0E0':'FULL_HISTORY'}
LEVELS = {'1':((4,6,8), ('16.5','18','19.5')), '2':((8,10,12), ('33','36','39'))}
MODEL_AXIS = ('m','j','u','w','seed','wip')
EXPECTED_SHAS = {
    'model_roster_1620.csv':'5eb0812df381b9c9eca47c83eb1b6aeb2b052176175ff55c262f7961d6a3be3d',
    'lh_tiers_18.csv':'07f25901e631f583f8668c2a60be1501a73e79f26207f339d7062fc3df6ee418',
    'task_ids_paper_12960.csv':'9ca0736692ca7e4c6fec694050de952a1580f656616e786a57affea9c365af45',
    'task_ids_extension_45360.csv':'f3aea4b034e1b6100f7b7dbd94752e68c4303621a75b261e42febe5ff8c08ee5',
}
PAPER = 'PAPER_REPRODUCTION_MATRIX'
EXTENSION = 'CONTRACT_EXTENSION_PENDING'


def read_rows(name):
    raw = (DOMAIN / name).read_bytes()
    if sha256(raw).hexdigest() != EXPECTED_SHAS[name]:
        raise ValueError(f'frozen digest differs: {name}')
    return list(csv.DictReader(raw.decode().splitlines()))


def audit():
    models = read_rows('model_roster_1620.csv')
    tiers = read_rows('lh_tiers_18.csv')
    axes = list(product(
        ('2','3','4'), ('1','2'), ('0.1','0.3','0.5'), ('0.5','1.0','1.5'),
        tuple(map(str, range(10))), ('1','2','3')))
    if Counter(tuple(row[key] for key in MODEL_AXIS) for row in models) != Counter(axes):
        raise ValueError('model axis coverage differs')
    by_model = {row['model_id']:row for row in models}
    expected_tiers = {
        (j, f'LH_L{ell}_H{horizon}'): (f'L{li}', ell, f'H{hi}', Fraction(horizon))
        for j, (lengths, horizons) in LEVELS.items()
        for li, ell in enumerate(lengths, 1) for hi, horizon in enumerate(horizons, 1)
    }
    actual_tiers = {
        (row['j'],row['spec_id']):(row['L_tier'],int(row['L_value']),row['H_tier'],Fraction(row['H_value']))
        for row in tiers
    }
    if len(by_model) != 1620 or len(tiers) != 18 or actual_tiers != expected_tiers:
        raise ValueError('model identity or exact L/H tier mismatch')
    expected = {PAPER:set(), EXTENSION:set()}
    distributions = Counter()
    observed = set()
    for model in models:
        for (j, spec_id), (_, ell, _, _) in expected_tiers.items():
            if j != model['j']:
                continue
            paper = (j == '1' and ell == 6) or (j == '2' and model['m'] == '2' and ell == 10)
            split = PAPER if paper else EXTENSION
            expected[split].update((model['model_id'],spec_id,method) for method in METHODS)
    for split, name in ((PAPER,'task_ids_paper_12960.csv'),(EXTENSION,'task_ids_extension_45360.csv')):
        pending = expected[split].copy()
        for row in read_rows(name):
            model = by_model[row['model_id']]
            spec, method = row['spec_id'],row['method_id']
            ell_tier, ell, h_tier, horizon = expected_tiers[model['j'], spec]
            prefix = f"{model['config_id']}|s{model['seed']}|w{model['wip']}|{spec}|"
            key = (row['model_id'], spec, method)
            if (
                key not in pending
                or row['task_id'] in observed
                or row['task_id'] != 'E4-S|' + prefix + method
                or row['source_e3_task_id'] != prefix + METHODS[method]
                or row['legacy_method_id'] != METHODS[method]
                or row['a8a9_status'] != split
                or any(row[k] != model[k] for k in (*MODEL_AXIS,'config_id','e2_sensitivity_id','domain_id'))
                or (row['L_tier'],int(row['L_value']),row['H_tier'],Fraction(row['H_value']))
                != (ell_tier,ell,h_tier,horizon)
                or (row['execution_status'],row['release_status'],row['m0_status'])
                != ('NOT_STARTED','NOT_SCHEDULED','UNSIGNED')
            ):
                raise ValueError(f"identity, authorization or L/H split differs: {row['task_id']}")
            pending.remove(key)
            observed.add(row['task_id'])
            distributions[f"{split}|j{model['j']}|m{model['m']}"] += 1
        if pending:
            raise ValueError(f'{split} incomplete')
    return {'result':'MATCH_A8_A9', 'input_sha256':EXPECTED_SHAS, 'models':len(models),
            'specifications':len(tiers), 'tasks_by_split':{k:len(v) for k,v in expected.items()},
            'tasks_by_split_j_m':dict(distributions), 'total_tasks':len(observed),
            'task_model_bytes_bound':sum(bool(m['model_sha256']) for m in models),
            'execution_units':0}


if __name__ == '__main__':
    Path(sys.argv[1]).write_text(json.dumps(audit(),indent=2,sort_keys=True)+'\n')
