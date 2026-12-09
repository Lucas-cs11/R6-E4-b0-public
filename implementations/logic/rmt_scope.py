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
    def __init__(self, assets, task_ids, *, qualification_roster=None):
        if qualification_roster is not None and sha(qualification_roster) != V23_ROSTER_SHA:
            raise ValueError('unapproved qualification roster')
        self.assets = assets
        ids = set(task_ids)
        self.tasks = verified_rows(assets/'task_binding.csv',TASK_SHA,'task_id',ids)
        config_ids = {row['candidate_id'] for row in self.tasks.values()}
        self.configs = verified_rows(assets/'config_index.csv',INDEX_SHA,'candidate_id',config_ids)
        self.receipts = {}
        self.qualification = None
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

    def budget_for(self, task_id, tier='B0'):
        method = self.tasks[task_id]['method_id']
        if self.qualification is not None:
            if tier != 'B0':
                raise ValueError('qualification rejects caller budget overrides')
            return {'engine':'tcscg', **self.qualification[task_id][1], 'ablation':method}
        multiplier = {'B0':1, 'B1':2, 'B2':4}[tier]
        return {key:value * multiplier if key.startswith('max_') else value
                for key,value in BUDGET.items()} | {'ablation':method}

    def run(self, task_id, *, checkpoint=None, record_input=None, tier="B0"):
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
        budget = self.budget_for(task_id, tier)
        request = make_request(model, row, budget)
        proof = self.receipts[checksum] | {
            'task_id':task_id, 'budget_tier':tier, 'spec_sha256':row['spec_sha256'], 'roster_sha256':TASK_SHA,
            'request_sha256':sha(json.dumps(request,sort_keys=True,separators=(',',':')).encode())}
        if self.qualification is not None:
            from scripts.audit_rmt_completion_depth_v22 import bound_model

            declared, approved = self.qualification[task_id]
            lower, upper, _ = bound_model(model)
            if (declared['model_sha256'] != checksum or declared['config_id'] != row['candidate_id']
                    or (lower, upper) != (int(declared['minimum_firings']),
                                          int(declared['maximum_completion_firings']))
                    or budget['max_depth'] != upper or budget['max_states'] != max(150, upper + 1)
                    or request['budget'] != {'engine':'tcscg', **approved, 'ablation':method}):
                raise ValueError('actual request differs from certified qualification budget')
            proof.update(budget_tier='V23_QUALIFICATION', qualification_roster_sha256=V23_ROSTER_SHA,
                         minimum_firings=lower, maximum_completion_firings=upper,
                         budget_sha256=sha(json.dumps(budget,sort_keys=True,separators=(',',':')).encode()))
        timings = {'proof_and_request_wall_seconds':monotonic()-start,
                   'proof_and_request_cpu_seconds':process_time()-cpu}
        if record_input is not None:
            record_input(request,proof)
        result = _verify(request,checkpoint=checkpoint,scoped_boundary=proof)
        return {'request':request,'certificate':proof,'result':result,'timings':timings}
