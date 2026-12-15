"""Frozen five-family (L1/L2/P1/P2/P3) scale production for the 684 main calls.

Identity roster: contracts/scale_five_families/calls_684.csv
Model bytes: runs/scale_logic_47663701393 + runs/scale_probability_47663824221
  (byte-identical to the v36 per-model semantic verification).

Methods (design.json call_decomposition, 180 x methods = 684):
  logic (108 ids):      S1E1, S1E0, S0E1, S0E0          (subject tcscg)
                        INDEPENDENT_LOGIC_COMPARATOR     (audit_scale_logic_inputs)
  probability (72 ids): SUBJECT_PROBABILITY              (subject_entry.solve_subject)
                        INDEPENDENT_PROBABILITY_COMPARATOR (check_probability_scale_assets)

No solver is re-implemented here.  Engine limits and empty frontiers are
recorded as real production outcomes (PERP / INCOMPLETE / REFUSED), never
invented.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import resource
import signal
import time
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]

CONFIGS_CSV = ROOT / 'contracts/scale_five_families/configs_180.csv'
CALLS_CSV = ROOT / 'contracts/scale_five_families/calls_684.csv'
LOGIC_ZIP = ROOT / 'runs/scale_logic_47663701393/platform_artifact.zip'
PROB_ZIP = ROOT / 'runs/scale_probability_47663824221/platform_artifact.zip'
LOGIC_ZIP_SHA = '5b1f1e03efd2ff3d8ac8694fac87cabd58c52665251fc37a58d92dcaa806017a'
PROB_ZIP_SHA = '7e98d8364378f8a9d049d1212cc6b85685febb64b7448ab0e9dfe57562f5e624'

LOGIC_METHODS = ('S1E1', 'S1E0', 'S0E1', 'S0E0', 'INDEPENDENT_LOGIC_COMPARATOR')
PROB_METHODS = ('SUBJECT_PROBABILITY', 'INDEPENDENT_PROBABILITY_COMPARATOR')
ALL_METHODS = LOGIC_METHODS + PROB_METHODS

# Per-call safety hat.  Authoritative resource accounting is the receipt
# wall/cpu fields; this only stops a runaway single call.
CALL_WALL_SECONDS = float(os.environ.get('SCALE684_CALL_WALL', '90'))
CALL_CPU_SECONDS = float(os.environ.get('SCALE684_CALL_CPU', '90'))


def _jsonable(value):
    """Coerce Fractions and nested containers to JSON-safe values."""
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mkdir_p(path: Path) -> None:
    """Idempotent mkdir that survives sandbox shims which ignore exist_ok."""
    try:
        path.mkdir(parents=True, exist_ok=True)
    except FileExistsError:
        if not path.is_dir():
            raise
    except OSError:
        if not path.is_dir():
            os.makedirs(path, exist_ok=True)


def _digest(value) -> str:
    raw = json.dumps(_jsonable(value), sort_keys=True, separators=(',', ':'),
                     ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()


def load_configs() -> dict:
    with CONFIGS_CSV.open(newline='') as handle:
        return {row['config_id']: row for row in csv.DictReader(handle)}


def load_calls() -> list:
    with CALLS_CSV.open(newline='') as handle:
        return list(csv.DictReader(handle))


def verify_archives() -> None:
    if sha256_file(LOGIC_ZIP) != LOGIC_ZIP_SHA:
        raise ValueError('scale logic archive digest changed')
    if sha256_file(PROB_ZIP) != PROB_ZIP_SHA:
        raise ValueError('scale probability archive digest changed')


# ---------------------------------------------------------------------------
# budgets
# ---------------------------------------------------------------------------

def logic_budget(ablation: str, scale_parameter: int) -> dict:
    """Frozen production budget for one logic ablation call.

    Growth is linear in the family scale parameter k (tiers 1..8).
    The v22-style fixed caps are NOT reused here: five-family L2 k=8
    legitimately needs tens of thousands of completion records.
    """
    k = max(1, int(scale_parameter))
    return {
        'engine': 'tcscg',
        'ablation': ablation,
        'max_states': 400 * k,
        'max_paths': 1800 * k,
        'max_pairs': 400 * k,
        'max_depth': 40 * k,
    }


def probability_budget(scale_parameter: int) -> dict:
    k = max(1, int(scale_parameter))
    return {
        'max_nodes': 8000 * k,
        'max_depth': 40 * k,
        'max_splits': 1000 * k,
    }


# ---------------------------------------------------------------------------
# request builders
# ---------------------------------------------------------------------------

def logic_request(model_doc: dict, ablation: str, scale_parameter: int) -> dict:
    req = json.loads(json.dumps(model_doc))
    req['budget'] = logic_budget(ablation, scale_parameter)
    return req


def probability_request(model_doc: dict, scale_parameter: int) -> dict:
    """A2-wire request for subject_entry.solve_subject (continuous Q1).

    Scale model artefacts carry ``time`` + ``decision_prior``; the continuous
    wire wants ``domain`` + ``spec``.  task.observation is normalised to the
    continuous wire kind so the engine does not try to parse the designed
    external observation description (parity / cut / 64 bins) as a bin map.
    The designed observation is evaluated only by the independent comparator.
    """
    time_block = model_doc['time']
    prior = model_doc['decision_prior']
    task = model_doc['task']
    return {
        'model': {
            'initial': model_doc['model']['initial'],
            'transitions': model_doc['model']['transitions'],
        },
        'task': {
            'fault_transitions': task['fault_transitions'],
            'completion_transitions': task['completion_transitions'],
            'completion_markings': task['completion_markings'],
            'observation': {'kind': 'completion_time_continuous'},
        },
        'domain': {
            'wire': 'e4-continuous/v2',
            'k_bound': 20,
            'H_psi': time_block['H_psi'],
            'B_c': time_block['B_c'],
            'B_d': time_block['B_d'],
            'horizon': time_block['H_A'],
        },
        'spec': {
            'pi0': prior['pi0'],
            'pi1': prior['pi1'],
            # Equality-pressure thresholds are a separate decider pass
            # (appendix: threshold changes do not re-solve).  The 684 main
            # subject call uses the frozen default (epsilon=0, gamma=1/2).
            'epsilon': '0',
            'delta': prior['delta'],
            'gamma': '1/2',
        },
        'budget': probability_budget(scale_parameter),
    }


# ---------------------------------------------------------------------------
# measurement wrapper
# ---------------------------------------------------------------------------

class CallWallTimeout(Exception):
    """Raised by SIGALRM when a single call exceeds the safety hat."""


def _call_wall_alarm(signum, frame):
    raise CallWallTimeout(f'call safety hat exceeded wall={CALL_WALL_SECONDS}')


def measure(fn):
    """Run fn() with a hard wall-clock hat (SIGALRM), not a post-hoc flag.

    The previous implementation only compared wall/cpu AFTER return, so a
    hung solver call could burn the whole 180-minute job and the receipt was
    never written.  SIGALRM now interrupts the call so execute_shard can
    finish and persist evidence.
    """
    wall0 = time.monotonic()
    cpu0 = time.process_time()
    peak0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    error = None
    result = None
    old_handler = signal.signal(signal.SIGALRM, _call_wall_alarm)
    # Keep a tiny floor so setitimer never gets a zero interval.
    signal.setitimer(signal.ITIMER_REAL, max(0.001, CALL_WALL_SECONDS))
    try:
        result = fn()
    except CallWallTimeout as exc:
        error = str(exc)
    except Exception as exc:  # fail closed, never invent a verdict
        error = f'{type(exc).__name__}: {exc}'
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
    wall = time.monotonic() - wall0
    cpu = time.process_time() - cpu0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if wall > CALL_WALL_SECONDS or cpu > CALL_CPU_SECONDS:
        error = error or f'call safety hat exceeded wall={wall:.2f}s cpu={cpu:.2f}s'
    return {
        'result': result,
        'error': error,
        'wall_seconds': wall,
        'cpu_seconds': cpu,
        'peak_rss_kib': peak,
        'peak_delta_kib': max(0, peak - peak0),
    }


# ---------------------------------------------------------------------------
# logic methods
# ---------------------------------------------------------------------------

def run_logic_subject(model_doc: dict, scale_parameter: int, ablation: str) -> dict:
    from implementations.logic.engine import verify
    req = logic_request(model_doc, ablation, scale_parameter)
    raw = verify(req)
    verdict = raw.get('math_verdict')
    if verdict in (1, 0):
        status = 'DECIDED'
    elif verdict == 'PERP':
        status = 'PERP'
    else:
        status = str(raw.get('execution_status') or 'UNKNOWN')
    return {
        'method': ablation,
        'engine': 'tcscg',
        'math_verdict': verdict,
        'status': status,
        'execution_status': raw.get('execution_status'),
        'support_status': raw.get('support_status'),
        'statistics': raw.get('statistics'),
        'mechanism': raw.get('mechanism'),
        'v_L': raw.get('v_L'),
        'E_L': raw.get('E_L'),
        'U_L': raw.get('U_L'),
        'budget': req['budget'],
    }


def run_logic_independent(config_row: dict, model_doc: dict) -> dict:
    from scripts.audit_scale_logic_inputs import audit
    proof = _jsonable(audit(config_row, model_doc))
    expected = proof.get('expected_v_L')
    return {
        'method': 'INDEPENDENT_LOGIC_COMPARATOR',
        'expected_v_L': expected,
        'status': 'DECIDED' if expected in (0, 1) else 'UNRESOLVED',
        'normal_support': proof.get('normal_support'),
        'fault_support': proof.get('fault_support'),
        'proof_sha256': _digest(proof),
    }


# ---------------------------------------------------------------------------
# probability methods
# ---------------------------------------------------------------------------

def run_probability_subject(model_doc: dict, scale_parameter: int) -> dict:
    from implementations.probability.subject_entry import solve_subject
    req = probability_request(model_doc, scale_parameter)
    raw = solve_subject(req, observation_kind='Q1', b_d=req['domain']['B_d'])
    verdict = raw.get('verdict')
    if verdict in (0, 1):
        status = 'DECIDED'
    else:
        status = 'UNRESOLVED'
    pe = raw.get('pe')
    gamma = raw.get('gamma')
    return {
        'method': 'SUBJECT_PROBABILITY',
        'observation_map': 'Q1_continuous_identity',
        'designed_observation': model_doc['task'].get('observation'),
        'verdict': verdict,
        'status': status,
        'pe': pe,
        'gamma': gamma,
        'a_p': raw.get('a_p'),
        'reason': raw.get('reason'),
        'engine': {
            'execution_status': (raw.get('evidence') or {}).get('engine', {}).get('execution_status'),
            'support_status': (raw.get('evidence') or {}).get('engine', {}).get('support_status'),
            'model_validity': (raw.get('evidence') or {}).get('engine', {}).get('model_validity'),
            'leaf_mass': (raw.get('evidence') or {}).get('engine', {}).get('leaf_mass'),
            'frontier_mass': (raw.get('evidence') or {}).get('engine', {}).get('frontier_mass'),
            'expanded_nodes': (raw.get('evidence') or {}).get('engine', {}).get('expanded_nodes'),
        },
        'budget': req['budget'],
    }


def _pe_gamma_from_joint(joint: dict, pi0: str, pi1: str) -> dict:
    """Bayes Pe / Gamma from independent joint masses under the designed cells.

    joint[branch] is already prior-weighted by the root q (normal/fault).
    Decision priors pi0/pi1 weight H0/H1; H0=normal (no fault before
    completion), H1=fault-before-completion.  Gamma is the strict slack:
    max over cells of |pi0 P0 - pi1 P1| / 2, i.e. the equality-pressure
    width the decider is asked to freeze.
    """
    p0 = joint.get('normal') or joint.get('H0') or []
    p1 = joint.get('fault') or joint.get('H1') or []
    if not p0 or len(p0) != len(p1):
        return {'pe_exact': None, 'gamma_exact': None, 'cells': len(p0)}
    a, b = Fraction(pi0), Fraction(pi1)
    pe = Fraction(0)
    gamma = Fraction(0)
    for u, v in zip(p0, p1):
        pu, pv = Fraction(str(u)), Fraction(str(v))
        pe += min(a * pu, b * pv)
        gamma = max(gamma, abs(a * pu - b * pv) / 2)
    return {
        'pe_exact': str(pe),
        'gamma_exact': str(gamma),
        'cells': len(p0),
        'pe_exact_float': float(pe),
        'gamma_exact_float': float(gamma),
    }


def run_probability_independent(model_doc: dict, config_row: dict) -> dict:
    from scripts.check_probability_scale_assets import p1, p2, p3
    family = config_row['family']
    parameter = int(config_row['scale_parameter'])
    condition = config_row['condition']
    implementation = int(config_row['implementation'])
    q, laws, scope = {'P1': p1, 'P2': p2, 'P3': p3}[family](
        model_doc, parameter, condition, implementation)
    q = [str(q[0]), str(q[1])]
    laws = {k: [str(x) for x in v] for k, v in laws.items()}
    joint = {
        'normal': [str(Fraction(q[0]) * Fraction(x)) for x in laws['normal']],
        'fault': [str(Fraction(q[1]) * Fraction(x)) for x in laws['fault']],
    }
    pe_ga = _pe_gamma_from_joint(
        joint,
        model_doc['decision_prior']['pi0'],
        model_doc['decision_prior']['pi1'])
    return {
        'method': 'INDEPENDENT_PROBABILITY_COMPARATOR',
        'observation_map': 'designed_' + str((model_doc['task'].get('observation') or {}).get('kind')),
        'q': q,
        'conditional_mass': laws,
        'joint_mass': joint,
        'scope': _jsonable(scope),
        'pe_gamma': pe_ga,
        'status': 'DECIDED',
        'laws_sha256': _digest({'q': q, 'laws': laws, 'scope': scope}),
    }


# ---------------------------------------------------------------------------
# single-call dispatch
# ---------------------------------------------------------------------------

def execute_call(call: dict, config_row: dict, model_doc: dict) -> dict:
    method = call['method_id']
    family = call['family']
    scale_parameter = int(call['scale_parameter'])
    started = time.time()
    if method in ('S1E1', 'S1E0', 'S0E1', 'S0E0'):
        measured = measure(lambda: run_logic_subject(model_doc, scale_parameter, method))
    elif method == 'INDEPENDENT_LOGIC_COMPARATOR':
        measured = measure(lambda: run_logic_independent(config_row, model_doc))
    elif method == 'SUBJECT_PROBABILITY':
        measured = measure(lambda: run_probability_subject(model_doc, scale_parameter))
    elif method == 'INDEPENDENT_PROBABILITY_COMPARATOR':
        measured = measure(lambda: run_probability_independent(model_doc, config_row))
    else:
        measured = {'result': None, 'error': f'unknown method {method}',
                    'wall_seconds': 0.0, 'cpu_seconds': 0.0, 'peak_rss_kib': 0, 'peak_delta_kib': 0}

    if measured.get('result') is not None:
        measured['result'] = _jsonable(measured['result'])
    result = measured['result'] or {}
    outcome = result.get('status') or ('ERROR' if measured['error'] else 'UNKNOWN')
    verdict = result.get('math_verdict', result.get('verdict', result.get('expected_v_L')))
    return {
        'call_seq': call['call_seq'],
        'task_id': call['task_id'],
        'config_id': call['config_id'],
        'family': family,
        'tier': call['tier'],
        'scale_parameter': scale_parameter,
        'condition': call['condition'],
        'implementation': call['implementation'],
        'origin': call['origin'],
        'method_id': method,
        'design_status': call['design_status'],
        'execution_status': 'RETURNED' if not measured['error'] else 'ERROR',
        'outcome': outcome,
        'verdict': verdict,
        'error': measured['error'],
        'wall_seconds': measured['wall_seconds'],
        'cpu_seconds': measured['cpu_seconds'],
        'peak_rss_kib': measured['peak_rss_kib'],
        'source_model_sha256': hashlib.sha256(
            json.dumps(model_doc, sort_keys=True, separators=(',', ':'),
                       ensure_ascii=False).encode()).hexdigest(),
        'result': result,
        'started_at': started,
    }


def load_model(family: str, config_id: str) -> dict:
    if family in ('L1', 'L2'):
        archive, name = LOGIC_ZIP, f'models/{config_id}.json'
    else:
        archive, name = PROB_ZIP, f'models/{config_id}.json'
    with ZipFile(archive) as zf:
        return json.loads(zf.read(name))


def _load_evidence_record(evidence: Path, call_seq: int) -> dict | None:
    """Reload one already-executed call from incremental evidence (resume)."""
    d = evidence / f'{int(call_seq):04d}'
    call_path, result_path = d / 'call.json', d / 'result.json'
    if not (call_path.is_file() and result_path.is_file()):
        return None
    try:
        rec = json.loads(call_path.read_text())
        rec['result'] = json.loads(result_path.read_text())
        rec['resumed_from_evidence'] = True
        return rec
    except (OSError, json.JSONDecodeError):
        return None


def execute_shard(shard_index: int, shard_count: int, configs=None, calls=None,
                  out_dir: Path | None = None) -> list:
    verify_archives()
    configs = configs or load_configs()
    calls = calls or load_calls()
    selected = [c for i, c in enumerate(calls) if i % shard_count == shard_index]
    out = []
    model_cache = {}
    evidence = None
    if out_dir is not None:
        _mkdir_p(out_dir)
        evidence = out_dir / 'evidence'
        _mkdir_p(evidence)
    for call in selected:
        seq = int(call['call_seq'])
        # Same-config resume: never re-execute a call that already has evidence.
        # Mixed-config reuse is forbidden by the local takeover policy; this
        # only continues a shard that was interrupted under the same commit.
        prior = _load_evidence_record(evidence, seq) if evidence is not None else None
        if prior is not None:
            out.append(prior)
            continue
        cid = call['config_id']
        if cid not in model_cache:
            model_cache[cid] = load_model(call['family'], cid)
        rec = execute_call(call, configs[cid], model_cache[cid])
        out.append(rec)
        # Incremental evidence: survive job cancel/timeout with partial progress.
        if evidence is not None:
            d = evidence / f'{seq:04d}'
            _mkdir_p(d)
            (d / 'call.json').write_text(json.dumps(
                {k: rec[k] for k in rec if k != 'result'},
                sort_keys=True, indent=2, default=str) + '\n')
            (d / 'result.json').write_text(json.dumps(
                rec['result'], sort_keys=True, indent=2, default=str) + '\n')
            (out_dir / 'partial_progress.json').write_text(json.dumps({
                'shard_index': shard_index,
                'shard_count': shard_count,
                'completed': len(out),
                'expected': len(selected),
                'last_call_seq': rec['call_seq'],
                'resumed': sum(1 for r in out if r.get('resumed_from_evidence')),
            }, sort_keys=True, indent=2) + '\n')
    return out


def write_receipt(records: list, out_dir: Path, *, shard_index: int, shard_count: int,
                   commit: str, extra: dict | None = None) -> dict:
    _mkdir_p(out_dir)
    evidence = out_dir / 'evidence'
    _mkdir_p(evidence)
    for rec in records:
        d = evidence / f"{int(rec['call_seq']):04d}"
        _mkdir_p(d)
        (d / 'call.json').write_text(json.dumps({
            k: rec[k] for k in rec if k != 'result'
        }, sort_keys=True, indent=2, default=str) + '\n')
        (d / 'result.json').write_text(json.dumps(rec['result'], sort_keys=True, indent=2, default=str) + '\n')

    by_status = {}
    by_verdict = {}
    for rec in records:
        by_status[rec['outcome']] = by_status.get(rec['outcome'], 0) + 1
        key = str(rec['verdict'])
        by_verdict[key] = by_verdict.get(key, 0) + 1

    receipt = {
        'schema': 'E4_SCALE684_PRODUCTION_RECEIPT_V1',
        'shard_index': shard_index,
        'shard_count': shard_count,
        'expected': len(records),
        'returned': sum(1 for r in records if r['execution_status'] == 'RETURNED'),
        'errors': sum(1 for r in records if r['execution_status'] == 'ERROR'),
        'outcomes': by_status,
        'verdicts': by_verdict,
        'wall_seconds_total': sum(r['wall_seconds'] for r in records),
        'cpu_seconds_total': sum(r['cpu_seconds'] for r in records),
        'commit': commit,
        'logic_zip_sha256': LOGIC_ZIP_SHA,
        'prob_zip_sha256': PROB_ZIP_SHA,
        'configs_sha256': sha256_file(CONFIGS_CSV),
        'calls_sha256': sha256_file(CALLS_CSV),
        'call_wall_hat_seconds': CALL_WALL_SECONDS,
        'call_cpu_hat_seconds': CALL_CPU_SECONDS,
        'records': [{k: rec[k] for k in rec if k != 'result'} for rec in records],
        **(extra or {}),
    }
    (out_dir / 'receipt.json').write_text(
        json.dumps(receipt, sort_keys=True, indent=2, default=str) + '\n')
    return receipt
