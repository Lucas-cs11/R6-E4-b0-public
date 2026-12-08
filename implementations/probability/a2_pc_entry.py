"""Unsigned candidate entry for Q1 in the ruled A2 parallel domain."""
from hashlib import sha256
import json

from .a2_scoped_entry import A2Scope, OutOfScope, ROOT


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                             allow_nan=False).encode()).hexdigest()


class A2PCScope(A2Scope):
    """Bind Q1 candidate requests to the frozen manifest without overrides."""

    def __init__(self):
        super().__init__()
        self._bindings = {key: row for key, row in self._bindings.items()
                          if row['quantization'] == 'Q1'}
        if len(self._bindings) != 25515:
            raise OutOfScope('wrong P-C roster size')

    def task_ids(self):
        return tuple(sorted(self._bindings))

    def _binding(self, task_id, request, kind):
        return {'task_id':task_id, 'entrypoint':__name__ + '.A2PCScope.solve',
                'observation':{'kind':kind, 'map':'identity', 'B_d':request['domain']['B_d']},
                'request':request}

    def certify_result(self, task_id, result):
        """Replay raw P/Q and the closed support, from the pinned input bytes."""
        from oracles.independent.pc_evidence import certify
        from oracles.independent.pc_parallel_v5 import continuous_law

        request, kind = self.request(task_id)
        expected = _digest(self._binding(task_id, request, kind))
        if result.get('task_id') != task_id or result.get('execution_request_sha256') != expected:
            raise ValueError('result belongs to a different task or execution request')
        row = self._bindings[task_id]
        model = json.loads(self._read_input(ROOT/'models'/f"{row['net_id']}.json", row['net_sha256']))
        obs = json.loads(self._read_input(ROOT/'observations'/f"{row['config_id']}.json", row['observation_sha256']))
        law = continuous_law(model, obs)
        metrics = certify(result, law, {**request['spec'], 'spec_id': row['spec_id']})
        evidence = result['evidence']
        raw = {key: evidence[key] for key in ('timed_tree_raw',)}
        raw['joint_window'] = evidence['engine']['joint_window']
        return {'schema':'E4_A2_PC_CLOSED_SUPPORT_V2', 'task_id':task_id,
                'execution_request_sha256':expected, 'request_sha256':_digest(request),
                'raw_evidence_sha256':_digest(raw),
                'model_sha256':row['net_sha256'], 'observation_sha256':row['observation_sha256'],
                'law_sha256':_digest(law), 'spec_sha256':row['spec_sha256'],
                **{key:law[key] for key in ('support_H0','support_H1','shared_support','endpoint_witness',
                                            'endpoints','support_witness','shared_singleton')},
                'metrics':metrics, 'final_verdict':result['verdict']}

    def solve(self, task_id):
        from .a2_scoped_entry import solve_subject

        request, kind = self.request(task_id)
        binding = _digest(self._binding(task_id, request, kind))
        result = solve_subject(request, observation_kind=kind, b_d=request['domain']['B_d'])
        result.update(task_id=task_id, execution_request_sha256=binding,
                      scoped_certification='UNRESOLVED')
        if result.get('verdict') not in (0, 1):
            return result
        try:
            proof = self.certify_result(task_id, result)
        except (KeyError, ValueError, TypeError, IndexError, ZeroDivisionError) as exc:
            evidence = result.get('evidence')
            if not isinstance(evidence, dict):
                evidence = result['evidence'] = {}
            evidence['closed_support_refusal'] = str(exc)
            evidence.pop('certificate', None)
            evidence['risk'] = {'status':'SCOPED_REFUSED', 'valid':False, 'v_P':'⊥'}
            if isinstance(evidence.get('engine'), dict):
                evidence['engine'].update(engine_v_P='⊥', decision=None)
            result['verdict'] = '⊥'
            result['reason'] = 'raw P/Q or closed support certificate refused'
            result['scoped_certification'] = 'REFUSED'
        else:
            result['evidence']['generic_risk_certificate'] = result['evidence'].pop('certificate', None)
            result['evidence']['closed_support_certificate'] = proof
            result['scoped_certification'] = 'CERTIFIED_CANDIDATE'
        return result
