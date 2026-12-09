"""Run a leased, immutable tranche on one GitHub-hosted runner."""
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import sys
import time

from implementations.logic.rmt_scope import RMTScope, V23_ROSTER_SHA, V24_ROSTER_SHA, V26_ROSTER_SHA
from scripts import run_logic_cost_v10 as runner
from scripts.audit_b0_verdict import audit_verdict
from scripts.b0_frozen_shards import verify_roster
from scripts.plan_b0_stage import B0
from scripts.review_probability_matrix_v7 import LOCK, ROOT, THREADS, digest, write

PARENTS = ROOT / 'runs/v15_preparation/planned_shards.json'
FIRST = ROOT / 'runs/full_b0_first_wave_v2/first_wave.json'
REPOSITORY = 'Lucas-cs11/R6-E4-b0-public'
UNIT_SECONDS = 60
PROFILE_SHA = 'f67502aece6d291f4b8425e17d4b46c315075608bf681bcc2a2df1075d7ff97e'
PROFILE_WALL_SECONDS = 2700
REPLAY_SHA = '49864bdd30a367050c051d9d112852c0680888acdbe727dac3ce569a0ba237e4'


def validate_lease(raw, rows, lease, *, parent, commit, now):
    """Validate the coordinator receipt before allocating any hosted resources."""
    ids = [row['task']['task_id'] for row in rows]
    deadline = datetime.fromisoformat(lease['campaign_deadline'].replace('Z', '+00:00'))
    coordinator_cap = lease['coordinator_cpu_seconds']
    if (not ids or len(ids) != len(set(ids)) or lease['task_ids'] != ids
            or not lease['lease_id'] or lease['parent_shard'] != parent
            or any(row['parent_shard'] != parent for row in rows)
            or lease['roster_sha256'] != sha256(raw).hexdigest()
            or lease['source_commit'] != commit or lease['search_caps'] != B0
            or lease['task_cpu_seconds'] != UNIT_SECONDS or lease['task_wall_seconds'] != UNIT_SECONDS
            or coordinator_cap != UNIT_SECONDS
            or lease['reserved_cpu_seconds'] != UNIT_SECONDS * len(ids) + coordinator_cap
            or deadline <= now):
        raise ValueError('lease does not authorize this immutable tranche')
    return ids, deadline.timestamp()


def monitor(unit, task, lock, scope, deadline):
    start = time.monotonic()
    worker = runner.start_scoped_worker(unit, lock.fileno(), start + UNIT_SECONDS, scope)
    peak = 0
    cap = runner.LIMITS['rss_mib'] << 20
    try:
        while True:
            completed = runner.reap(worker)
            peak = max(peak, runner.rss_readings([worker]).get(worker.pid, 0))
            reason = ('CAMPAIGN_DEADLINE' if time.time() >= deadline else
                      'TASK_WALL_TIMEOUT' if time.monotonic() >= start + UNIT_SECONDS else
                      'RSS_LIMIT' if peak > cap else
                      'DISK_RESERVE' if runner.shutil.disk_usage(unit).free <= runner.DISK_RESERVE else None)
            if completed is not None or reason is not None:
                if completed is not None and completed[0] == 0:
                    reason = None
                return runner.finish(worker, task, unit, start, peak, completed, reason)
            time.sleep(.10)
    finally:
        if not hasattr(worker, 'returncode'):
            runner.finish(worker, task, unit, start, peak, None, 'COORDINATOR_INTERRUPTED')


def run(roster_path, lease_path, out, lock):
    if (os.getenv('GITHUB_ACTIONS') != 'true' or os.getenv('GITHUB_RUN_ATTEMPT') != '1'
            or os.getenv('GITHUB_REPOSITORY') != REPOSITORY or sys.platform != 'linux'):
        raise ValueError('first attempt on the approved GitHub Actions Linux repository required')
    raw = roster_path.read_bytes()
    profile = os.getenv('B0_PARENT') == 'profile-v20'
    replay = os.getenv('B0_PARENT') == 'replay-v21'
    qualify = os.getenv('B0_PARENT') == 'qualify-v23'
    lazy = os.getenv('B0_PARENT') == 'lazy-v26'
    compare = os.getenv('B0_PARENT') == 'compare-v24' or lazy
    comparison_sha = V26_ROSTER_SHA if lazy else V24_ROSTER_SHA
    comparison_calls = 24 if lazy else 48
    comparison_cpu = 3600 if lazy else 5400
    lease = json.loads(lease_path.read_bytes())
    if profile:
        if sha256(raw).hexdigest() != PROFILE_SHA:
            raise ValueError('wrong frozen profiling roster')
        if (lease.get('approval') != '2026-12-08 user: 批准通过'
                or lease.get('roster_sha256') != PROFILE_SHA
                or lease.get('source_commit') != os.environ['GITHUB_SHA']):
            raise ValueError('profiling approval does not match roster and source')
        rows = [row for case in json.loads(raw)['cases'] for row in case['rows']]
        ids = [row['task']['task_id'] for row in rows]
        if len(ids) != 20 or len(set(ids)) != 20:
            raise ValueError('invalid profiling count')
        deadline = time.time() + PROFILE_WALL_SECONDS
    elif compare:
        if (sha256(raw).hexdigest() != comparison_sha
                or lease.get('roster_sha256') != comparison_sha
                or lease.get('source_commit') != os.environ['GITHUB_SHA']
                or lease.get('attempt_kind') != ('V26_APPROVED_LAZY' if lazy else 'V24_APPROVED_COMPARISON')):
            raise ValueError('authorization does not match the frozen v24 comparison')
        rows = [{'task':entry['task'], 'group':entry['group'], 'experiment_id':entry['experiment_id']}
                for entry in json.loads(raw)['calls']]
        ids = [row['experiment_id'] for row in rows]
        if len(ids) != comparison_calls or len(set(ids)) != comparison_calls:
            raise ValueError('invalid comparison count')
        deadline = time.time() + 7200
    elif qualify:
        if (sha256(raw).hexdigest() != V23_ROSTER_SHA
                or lease.get('roster_sha256') != V23_ROSTER_SHA
                or lease.get('source_commit') != os.environ['GITHUB_SHA']
                or lease.get('attempt_kind') != 'V23_APPROVED_QUALIFICATION'):
            raise ValueError('authorization does not match the approved qualification')
        rows = [{'task':task, 'group':entry['group']} for entry in json.loads(raw)['configurations']
                for task in entry['tasks']]
        ids = [row['task']['task_id'] for row in rows]
        if len(ids) != 40 or len(set(ids)) != 40:
            raise ValueError('invalid qualification count')
        deadline = time.time() + 7200
    elif replay:
        if (sha256(raw).hexdigest() != REPLAY_SHA
                or lease.get('roster_sha256') != REPLAY_SHA
                or lease.get('source_commit') != os.environ['GITHUB_SHA']
                or lease.get('attempt_kind') != 'V21_POST_OPTIMIZATION'):
            raise ValueError('repair evidence must match the original 64-task roster')
        rows = json.loads(raw)
        ids = [row['task']['task_id'] for row in rows]
        if len(ids) != 64 or len(set(ids)) != 64:
            raise ValueError('invalid repair attempt count')
        deadline = time.time() + 80 * 60
    else:
        rows = json.loads(raw)
        ids, deadline = validate_lease(raw, rows, lease, parent=os.environ['B0_PARENT'],
                                       commit=os.environ['GITHUB_SHA'], now=datetime.now(timezone.utc))
    started = time.monotonic()
    resource.setrlimit(resource.RLIMIT_CPU, (UNIT_SECONDS, UNIT_SECONDS))
    out.mkdir(exist_ok=False)
    (out / 'roster.json').write_bytes(raw)
    (out / 'lease.json').write_bytes(lease_path.read_bytes())
    records = []
    halted = 'INITIALIZING'
    in_flight = None

    def save():
        write(out / 'batch_state.json', {'records': records, 'unexecuted': ids[len(records):],
              'in_flight': in_flight, 'halted': halted, 'total_wall_seconds': time.monotonic() - started,
              'coordinator_cpu_seconds': time.process_time(), 'formal_units': 0, 'profile_only': profile, 'repair_replay': replay, 'v23_qualification': qualify, 'v24_comparison': compare and not lazy, 'v26_lazy': lazy})

    save()
    try:
        if profile or qualify or compare:
            os.environ['RMT_B0_PROFILE_PHASES'] = '1'
        else:
            verify_roster(runner.ASSETS, PARENTS, FIRST, rows)
            if replay:
                os.environ['RMT_B0_PROFILE_PHASES'] = '1'
        runner.configure_v13()
        os.environ['RMT_B0_TRACE_TIMEOUT'] = '1'
        if runner.hardware_bytes() < 6 << 30:
            raise ValueError('insufficient runner memory')
        scope = RMTScope(runner.ASSETS, [row['task']['task_id'] for row in rows],
                         qualification_roster=raw if qualify else None,
                         comparison_roster=raw if compare else None)
        if qualify:
            negative_checks = (
                ('modified_roster', lambda: RMTScope(runner.ASSETS, ids, qualification_roster=raw + b' ')),
                ('tier_override', lambda: scope.budget_for(ids[0], 'B1')),
            )
            for label, check in negative_checks:
                try:
                    check()
                except ValueError:
                    continue
                raise ValueError('qualification guard failed: ' + label)
            write(out / 'budget_binding.json', {
                'roster_sha256': V23_ROSTER_SHA,
                'negative_checks': [label for label, _ in negative_checks],
                'requests': {ident: scope.budget_for(ident) for ident in ids},
                'subject_caps': 'frozen request including v22 history and enabled-attempt limits',
                'state_class_reference_caps': 'request max_depth, max_states, max_configurations and max_pairs',
                'independent_exhaustion_caps': 'request max_paths as certificate depth, max_states; shared worker limit',
            })
        if compare:
            write(out / 'budget_binding.json', {
                'roster_sha256': comparison_sha,
                'requests': {ident:scope.budget_for(row['task']['task_id'], experiment_id=ident)
                             for ident, row in zip(ids, rows)},
                'external_caps':{'calls':comparison_calls, 'task_cpu_seconds':60, 'task_wall_seconds':60,
                                 'batch_cpu_seconds':comparison_cpu, 'batch_wall_seconds':7200},
                'hard_cpu_envelope_seconds': UNIT_SECONDS * (len(ids) + 1),
            })
        write(out / 'identity.json', runner.source_identity() | {
              'formal_units': 0, 'mode': ('v26 lazy search' if lazy else 'v24 comparison' if compare else 'v23 qualification' if qualify else 'v20 profiling only' if profile else
                       'v21 repair replay' if replay else 'full-domain B0 candidate tranche'),
              'init_wall_seconds': time.monotonic() - started,
              'init_cpu_seconds': time.process_time(), 'wave_sha256': lease['roster_sha256'],
              'parent_shard': lease['parent_shard'], 'lease_id': lease['lease_id']})
        halted = None
        for task, row in zip(ids, rows):
            if runner.shutil.disk_usage(out).free <= runner.DISK_RESERVE:
                halted = 'DISK_RESERVE'
                break
            if time.time() + UNIT_SECONDS >= deadline:
                halted = 'CAMPAIGN_DEADLINE'
                break
            if time.process_time() >= UNIT_SECONDS - 5:
                halted = 'COORDINATOR_CPU_RESERVE'
                break
            unit = out / digest(task)[:20]
            unit.mkdir()
            write(unit / 'binding.json', row)
            in_flight = task
            save()
            record = monitor(unit, task, lock, scope, deadline)
            if record['status'] == 'RETURNED':
                result = json.loads((unit / 'subject.json').read_bytes())['result']
                if result['math_verdict'] in (0, 1) and not compare:
                    audit_start, audit_cpu = time.monotonic(), time.process_time()
                    task_id = row['task']['task_id']
                    experiment_id = row.get('experiment_id')
                    expected_budget = scope.budget_for(task_id, experiment_id=experiment_id) if qualify or compare else None
                    evidence = audit_verdict(unit, task_id, qualification_budget=expected_budget,
                                             experiment_id=experiment_id)
                    write(unit / 'independent_status.json', evidence | {
                        'audit_wall_seconds': time.monotonic() - audit_start,
                        'audit_cpu_seconds': time.process_time() - audit_cpu,
                    })
                    if not evidence['verified'] and not (qualify or compare):
                        halted = 'INDEPENDENT_CERTIFICATE_FAILED'
                if compare and not (unit / 'independent_status.json').is_file():
                    raise ValueError('comparison worker returned without bounded audit receipt')
                cross = result.get('cross_engine', {})
                if {cross.get('tcscg_verdict'), cross.get('state_class_verdict')} == {0, 1}:
                    halted = 'MATHEMATICAL_CONFLICT'
            if record['status'] in {'DISK_RESERVE', 'CAMPAIGN_DEADLINE'}:
                halted = record['status']
            records.append(record)
            in_flight = None
            save()
            if halted:
                break
    except BaseException:
        halted = 'COORDINATOR_ERROR'
        raise
    finally:
        save()


if __name__ == '__main__':
    for name in THREADS:
        os.environ[name] = '1'
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(*(Path(value) for value in sys.argv[1:]), lock)
