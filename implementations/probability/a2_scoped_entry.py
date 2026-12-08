"""Candidate entry for the explicitly ruled A2 parallel-model scope."""
import hashlib
import json
from pathlib import Path

from .subject_entry import solve_subject

ROOT = Path(__file__).resolve().parents[2] / 'contracts/m0_binding/probability/artifacts'
MANIFEST_SHA = '355b36abb29856c81f7ae12986cb332b767cc98c17357864e862de1ea977b679'
TIMING = {'H_psi':'1', 'B_c':'5', 'B_d':'1', 'H_A':'7'}


class OutOfScope(ValueError):
    pass


def read_pinned(path, digest):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise OutOfScope('frozen input digest differs: ' + path.name)
    return content


class A2Scope:
    """Build the request from pinned artifacts. Caller overrides are forbidden."""

    def __init__(self):
        manifest = json.loads(read_pinned(ROOT/'MANIFEST.json', MANIFEST_SHA))['artifacts']
        roster = read_pinned(ROOT/'task_index.jsonl', manifest['task_index']['sha256'])
        self._bindings = {}
        for line in roster.splitlines():
            row = json.loads(line)
            if row['task_id'] in self._bindings:
                raise OutOfScope('duplicate task ID')
            self._bindings[row['task_id']] = row
        if len(self._bindings) != 76545:
            raise OutOfScope('wrong roster size')

    def request(self, task_id):
        if not isinstance(task_id,str) or task_id not in self._bindings:
            raise OutOfScope('task ID is outside A2 main scope')
        row = self._bindings[task_id]
        model = json.loads(self._read_input(ROOT/'models'/f"{row['net_id']}.json",row['net_sha256']))
        observation = json.loads(self._read_input(ROOT/'observations'/f"{row['config_id']}.json",
                                             row['observation_sha256']))
        spec = json.loads(self._read_input(ROOT/'specs'/f"{row['spec_id']}.json",row['spec_sha256']))
        kind = row['quantization']
        if (kind not in ('Q1','Q2','Q3') or observation['quantization'] != kind
                or observation['net_id'] != row['net_id']):
            raise OutOfScope('observation binding differs')
        pn = model['pn']
        request = {'model':{'initial':pn['initial_marking'],'transitions':pn['transitions']},
                   'task':{k:pn['task'][k] for k in ('fault_transitions','completion_transitions',
                                                    'completion_markings')},
                   'domain':{'wire':'e4-continuous/v2','k_bound':20,'horizon':TIMING['H_A'],
                             **{k:TIMING[k] for k in ('H_psi','B_c','B_d')}},
                   'spec':{k:spec[k] for k in ('pi0','pi1','epsilon','delta','gamma')},
                   'budget':{'max_nodes':10000,'max_depth':100,'max_splits':1000}}
        request['task']['observation'] = {'kind':'completion_time_continuous'}
        return request, kind

    _read_input = staticmethod(read_pinned)

    def solve(self, task_id):
        request, kind = self.request(task_id)
        return solve_subject(request, observation_kind=kind, b_d=TIMING['B_d'])


class A2PQScope(A2Scope):
    """Candidate P-Q allowlist. The production runtime has not pinned this route."""

    def __init__(self):
        super().__init__()
        self._bindings = {key:row for key,row in self._bindings.items()
                          if row['quantization'] in ('Q2','Q3')}
        if len(self._bindings) != 51030:
            raise OutOfScope('wrong P-Q roster size')

    def task_ids(self):
        return tuple(sorted(self._bindings))

    @classmethod
    def from_snapshot(cls, files, roster_path):
        """Load the same Q2/Q3 ID bindings from immutable child input bytes."""
        root_name = 'contracts/m0_binding/probability/artifacts'
        manifest_bytes = files[f'{root_name}/MANIFEST.json']
        if hashlib.sha256(manifest_bytes).hexdigest() != MANIFEST_SHA:
            raise OutOfScope('snapshot manifest differs')
        manifest = json.loads(manifest_bytes)['artifacts']
        models = {r['net_id']:r['sha256'] for r in manifest['models']}
        observations = {r['file'][:-5]:r['sha256'] for r in manifest['observations']}
        specs = {r['spec_id']:r['sha256'] for r in manifest['specs']}
        result = cls.__new__(cls)
        result._bindings = {}
        for key in files[roster_path].decode('ascii').splitlines():
            prefix, config, spec = key.split('|')
            model, kind = config.rsplit('_',1)
            if prefix != 'E4-P' or kind not in ('Q2','Q3') or key in result._bindings:
                raise OutOfScope('invalid P-Q snapshot roster')
            result._bindings[key] = {'net_id':model,'config_id':config,'spec_id':spec,'quantization':kind,
                                     'net_sha256':models[model],'observation_sha256':observations[config],
                                     'spec_sha256':specs[spec]}
        if len(result._bindings) != 51030:
            raise OutOfScope('wrong P-Q snapshot roster size')

        def read(path,digest):
            name = f'{root_name}/{path.relative_to(ROOT).as_posix()}'
            data = files[name]
            if hashlib.sha256(data).hexdigest() != digest:
                raise OutOfScope('snapshot input digest differs')
            return data
        result._read_input = read
        return result
