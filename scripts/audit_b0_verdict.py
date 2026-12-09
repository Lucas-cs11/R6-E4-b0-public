"""Validate the evidence of a determinate frozen B0 return."""

from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from implementations.logic.certificate import check_zero
from implementations.logic.rmt_scope import TASK_SHA, V23_ROSTER_SHA, V24_ROSTER_SHA, V26_ROSTER_SHA
from oracles.independent import verdict1_raw
from scripts.plan_b0_stage import B0


def _digest(payload):
    return sha256(payload).hexdigest()


def _canonical(document, *, ensure_ascii=False):
    return _digest(json.dumps(document, sort_keys=True, separators=(',', ':'),
                              ensure_ascii=ensure_ascii, allow_nan=False).encode())


def _read_record(path):
    raw = path.read_bytes()
    recorded_hash, separator, payload = raw.partition(b'\n')
    actual_hash = _digest(payload)
    if not separator or recorded_hash != actual_hash.encode():
        raise ValueError(path.name + ' payload checksum differs')
    return json.loads(payload), actual_hash, _digest(raw)


def _audit_exhaustion(unit, request, result):
    pairs = unit / 'pairs'
    binding, binding_hash, _ = _read_record(pairs / 'binding.json')
    budget = request['budget']
    if (binding['schema'] != 'E4_TCSCG_PAIR_V1'
            or binding['request'] != (request | {'budget': {
                key: value for key, value in budget.items() if key != 'max_pairs'}})):
        raise ValueError('exhaustion checkpoint belongs to a different request')
    oracle_sha = _digest(Path(verdict1_raw.__file__).read_bytes())
    if binding['source'].get('oracles/independent/verdict1_raw.py') != oracle_sha:
        raise ValueError('exhaustion checkpoint has a different independent verifier')

    raw_certificate, _, certificate_file_hash = _read_record(pairs / 'exhaustion-certificate.json')
    review, _, review_file_hash = _read_record(pairs / 'independent-review.json')
    if raw_certificate['binding'] != binding_hash or review['binding'] != binding_hash:
        raise ValueError('certificate and independent review differ from checkpoint binding')
    certificate = raw_certificate['outcome']
    if (certificate['format'] != verdict1_raw.CERTIFICATE_FORMAT
            or certificate['kind'] != verdict1_raw.VERDICT_1_KIND
            or certificate['model_digest'] != _canonical(request['model'])
            or certificate['spec_digest'] != _canonical({'task': request['task'],
                                                         'domain': request['domain']})):
        raise ValueError('stored exhaustion certificate differs from the model or specification')
    claim = certificate['exploration']
    if (claim['complete'] is not True or type(claim['cutoffs']) is not int or claim['cutoffs'] != 0
            or claim['max_states'] != budget['max_states']
            or claim['max_depth'] != budget['max_paths']
            or claim['horizon'] != str(Fraction(request['domain']['H']))):
        raise ValueError('stored certificate does not establish exhaustion for the request')

    certificate_sha256 = _canonical(certificate)
    outcome = review['outcome']
    if (outcome['request_sha256'] != _canonical(request)
            or outcome['certificate_sha256'] != certificate_sha256
            or outcome['status'] != 'AGREE' or outcome['result']['agree'] is not True
            or outcome['result']['reasons'] != []
            or result['independent_crosscheck'] != outcome['result']):
        raise ValueError('stored independent review did not pass for this request and certificate')
    return {'verified': True, 'reason': 'bound independent exhaustion review passed',
            'checkpoint_binding_sha256': binding_hash, 'certificate_sha256': certificate_sha256,
            'independent_verifier_sha256': oracle_sha,
            'certificate_file_sha256': certificate_file_hash,
            'independent_review_file_sha256': review_file_hash}


def audit_verdict(unit, task_id, *, qualification_budget=None, experiment_id=None):
    """Reconcile the determinate return with the bound independent evidence."""
    try:
        row = json.loads((unit / 'binding.json').read_bytes())
        request = json.loads((unit / 'request.json').read_bytes())
        proof = json.loads((unit / 'boundary_certificate.json').read_bytes())
        subject = json.loads((unit / 'subject.json').read_bytes())
        task = row['task']
        result = subject['result']
        request_sha = _canonical(request, ensure_ascii=True)
        verdict = result['math_verdict']
        frozen_budget = qualification_budget is not None
        lazy = (qualification_budget or {}).get('candidate_search_order') == 'lazy_progress'
        roster_sha = V23_ROSTER_SHA if experiment_id is None else V26_ROSTER_SHA if lazy else V24_ROSTER_SHA
        expected_tier = ('B0' if not frozen_budget else 'V23_QUALIFICATION' if experiment_id is None
                         else 'V26_LAZY' if lazy else 'V24_COMPARISON')
        budget_valid = (
            request['budget'] == qualification_budget
            and proof.get('qualification_roster_sha256') == roster_sha
            and proof.get('experiment_id') == experiment_id
            and proof.get('budget_sha256') == _canonical(request['budget'], ensure_ascii=True)
            if frozen_budget else all(request['budget'][k] == v for k, v in B0.items())
        )
        if (task['task_id'] != task_id or proof['task_id'] != task_id
                or request['budget']['ablation'] != task['method_id']
                or proof['spec_sha256'] != task['spec_sha256']
                or proof['model_sha256'] != task['model_sha256']
                or proof['status'] != 'PROVEN'
                or proof['method'] != 'RMT_DEFINITION6_INDUCTIVE_V1'
                or proof['budget_tier'] != expected_tier
                or proof['roster_sha256'] != TASK_SHA
                or not budget_valid
                or proof['request_sha256'] != request_sha
                or subject['request_sha256'] != request_sha
                or result['E_L']['boundary_check'] != proof
                or result['input_status'] != 'VALID'
                or type(verdict) is not int or verdict not in (0, 1)
                or result['v_L'] != verdict):
            raise ValueError('determinate result differs from task, proof or request binding')
        if verdict == 0:
            witness = result['E_L']['candidate_witness']
            passed, reason = check_zero(request, witness)
            receipt = {'verified': passed, 'reason': reason, 'witness_sha256': _canonical(witness)}
        else:
            if result['execution_status'] != 'EXHAUSTED':
                raise ValueError('verdict 1 return is not exhaustive')
            receipt = _audit_exhaustion(unit, request, result)
        return receipt | {'task_id': task_id, 'request_sha256': request_sha, 'math_verdict': verdict}
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ZeroDivisionError) as exc:
        return {'verified': False, 'reason': str(exc), 'task_id': task_id}
