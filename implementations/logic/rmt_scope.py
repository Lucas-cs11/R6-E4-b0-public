"""Candidate entry for Definition 6 certificates on frozen RMT assets."""
import csv
import hashlib
import json
from time import monotonic, process_time
from pathlib import Path
from types import MappingProxyType

from implementations.logic.engine import _verify
from scripts.check_generated_logic_v7 import make_request
from scripts.profile_logic_candidates_v9 import BUDGET
from scripts.prove_logic_family_boundary import prove

ROOT = Path(__file__).resolve().parents[2]
INDEX_SHA = '03b88b7704a0930aeeec7490f6880c34546d0a3818f3392ca5cdfb7cee426029'
TASK_SHA = '4e7a706c4a2eb91c9932951011b155e60f46f89793345b7e412d18910a6f58a5'
METHODS = ('S1E1','S1E0','S0E1','S0E0')
V26_ROSTER_SHA = '5da81d7cc4d128441bcd0cb8b049499b3d399f9da882a0738b10ecd2cf7124eb'
V24_ROSTER_SHA = '4873428c476fd389fd10c1e46f758e23bad6fb078e29f4d20af82d048b52f84b'
V23_ROSTER_SHA = 'a83eeda3d0bf0c0692144be68f3360a24ab0d5e6f05dbbfa12644892547e74d5'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pinned(path, checksum):
    data = path.read_bytes()
    if sha(data) != checksum:
        raise ValueError('frozen asset digest differs: ' + path.name)
    return data


def verified_rows(path, checksum, key, wanted):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        def lines():
            for raw in stream:
                digest.update(raw)
                yield raw.decode('utf-8')

        selected = {}
        for row in csv.DictReader(lines()):
            ident = row[key]
            if ident in wanted:
                if ident in selected:
                    raise ValueError('duplicate frozen index entry: ' + ident)
                selected[ident] = MappingProxyType(row)
    if digest.hexdigest() != checksum:
        raise ValueError('frozen index digest differs: ' + path.name)
    if selected.keys() != wanted or not wanted:
        raise ValueError('identity outside frozen RMT scope')
    return MappingProxyType(selected)


class RMTScope:
    def __init__(self, assets, task_ids, *, qualification_roster=None, comparison_roster=None):
        if qualification_roster is not None and sha(qualification_roster) != V23_ROSTER_SHA:
            raise ValueError('unapproved qualification roster')
        comparison_sha = sha(comparison_roster) if comparison_roster is not None else None
        if comparison_roster is not None and (
                qualification_roster is not None or comparison_sha not in (V24_ROSTER_SHA, V26_ROSTER_SHA)):
            raise ValueError('comparison roster must match the frozen profile')
        self.assets = assets
        ids = set(task_ids)
        self.tasks = verified_rows(assets/'task_binding.csv',TASK_SHA,'task_id',ids)
        config_ids = {row['candidate_id'] for row in self.tasks.values()}
        self.configs = verified_rows(assets/'config_index.csv',INDEX_SHA,'candidate_id',config_ids)
        self.receipts = {}
        self.qualification = None
        self.comparison = None
        self.comparison_sha = comparison_sha
        if qualification_roster is not None:
            qualified = {}
            for entry in json.loads(qualification_roster)['configurations']:
                for task in entry['tasks']:
                    task_id = task['task_id']
                    if self.tasks.get(task_id) != task or task_id in qualified:
                        raise ValueError('qualification task differs from frozen binding')
                    qualified[task_id] = (MappingProxyType(entry['proof']), MappingProxyType(entry['budget']))
            if qualified.keys() != ids or len(ids) != 40:
                raise ValueError('qualification must include the entire approved roster')
            self.qualification = MappingProxyType(qualified)

        if comparison_roster is not None:
            comparisons = {}
            for row in json.loads(comparison_roster)['calls']:
                ident, task = row['experiment_id'], row['task']
                if (self.tasks.get(row['task_id']) != task or ident in comparisons
                        or ident != row['search_strategy'] + '|' + row['task_id']
                        or row['reference_policy'] != 'evidence_only'):
                    raise ValueError('comparison case differs from its frozen task')
                comparisons[ident] = MappingProxyType(row)
            expected_count = 24 if comparison_sha == V26_ROSTER_SHA else 48
            if len(comparisons) != expected_count or {r['task_id'] for r in comparisons.values()} != ids:
                raise ValueError('comparison must bind the entire frozen scope')
            self.comparison = MappingProxyType(comparisons)

    def comparison_case(self, task_id, experiment_id, tier):
        if self.comparison is None:
            if experiment_id is not None:
                raise ValueError('search strategy override requires a frozen comparison')
            return None
        row = self.comparison.get(experiment_id)
        if row is None or row['task_id'] != task_id or tier != 'B0':
            raise ValueError('invalid comparison attempt or caller budget override')
        return row

    def budget_for(self, task_id, tier='B0', *, experiment_id=None):
        method = self.tasks[task_id]['method_id']
        comparison = self.comparison_case(task_id, experiment_id, tier)
        if comparison is not None:
            return {'engine':'tcscg', **comparison['budget'], 'ablation':method,
                    'candidate_search_order':comparison['search_strategy'],
                    'candidate_reference_policy':comparison['reference_policy']}
        if self.qualification is not None:
            if tier != 'B0':
                raise ValueError('qualification rejects caller budget overrides')
            return {'engine':'tcscg', **self.qualification[task_id][1], 'ablation':method}
        multiplier = {'B0':1, 'B1':2, 'B2':4}[tier]
        return {key:value * multiplier if key.startswith('max_') else value
                for key,value in BUDGET.items()} | {'ablation':method}

    def run(self, task_id, *, checkpoint=None, record_input=None, tier="B0", experiment_id=None):
        start, cpu = monotonic(), process_time()
        task = self.tasks[task_id]
        row = self.configs[task['candidate_id']]
        method = task['method_id']
        checksum = row['model_sha256']
        if (method not in METHODS or task_id != f"E4-A|{row['candidate_id']}|{method}"
                or any(task[k] != row[k] for k in ('L','H','spec_sha256','model_sha256'))
                or row['model_path'] != f'models/{checksum}.json'):
            raise ValueError('frozen RMT binding differs')
        model = json.loads(pinned(self.assets/row['model_path'],checksum))
        if checksum not in self.receipts:
            prove(model)
            self.receipts[checksum] = {
                'status':'PROVEN','method':'RMT_DEFINITION6_INDUCTIVE_V1',
                'model_sha256':checksum,
                'proof_source_sha256':sha((ROOT/'scripts/prove_logic_family_boundary.py').read_bytes()),
                'scope':'all reachable non-completed markings; no liveness or exhaustion claim'}
        comparison = self.comparison_case(task_id, experiment_id, tier)
        budget = self.budget_for(task_id, tier, experiment_id=experiment_id)
        request = make_request(model, row, budget)
        proof = self.receipts[checksum] | {
            'task_id':task_id, 'budget_tier':tier, 'spec_sha256':row['spec_sha256'], 'roster_sha256':TASK_SHA,
            'request_sha256':sha(json.dumps(request,sort_keys=True,separators=(',',':')).encode())}
        if self.qualification is not None or comparison is not None:
            from scripts.audit_rmt_completion_depth_v22 import bound_model, potential

            declared, approved = (self.qualification[task_id] if comparison is None
                                  else (comparison['proof'], comparison['budget']))
            lower, upper, _ = bound_model(model)
            if (declared['model_sha256'] != checksum or declared['config_id'] != row['candidate_id']
                    or (lower, upper) != (int(declared['minimum_firings']),
                                          int(declared['maximum_completion_firings']))
                    or budget['max_depth'] != upper or budget['max_states'] != max(150, upper + 1)
                    or any(request['budget'].get(k) != v for k, v in approved.items())):
                raise ValueError('actual request differs from certified qualification budget')
            proof.update(budget_tier='V23_QUALIFICATION' if comparison is None else ('V26_LAZY' if self.comparison_sha == V26_ROSTER_SHA else 'V24_COMPARISON'),
                         qualification_roster_sha256=V23_ROSTER_SHA if comparison is None else self.comparison_sha,
                         minimum_firings=lower, maximum_completion_firings=upper,
                         budget_sha256=sha(json.dumps(budget,sort_keys=True,separators=(',',':')).encode()))
        if comparison is not None:
            order = comparison['search_strategy']
            weights = sorted(potential(model['places'])[0].items()) if order in ('progress','lazy_progress') else ()
            proof.update(qualification_search_order=order,
                         qualification_progress_weights=[list(pair) for pair in weights],
                         qualification_reference_policy=comparison['reference_policy'],
                         experiment_id=experiment_id)
        timings = {'proof_and_request_wall_seconds':monotonic()-start,
                   'proof_and_request_cpu_seconds':process_time()-cpu}
        if record_input is not None:
            record_input(request,proof)
        result = _verify(request,checkpoint=checkpoint,scoped_boundary=proof)
        return {'request':request,'certificate':proof,'result':result,'timings':timings}
