"""Run the v10 candidate-only roster after matching explicit researcher approval."""
import argparse
from collections import deque
import fcntl
import hashlib
import importlib.metadata
import math
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import signal
import subprocess
import sys
import time

from implementations.logic.engine import verify
from scripts.check_generated_logic_v7 import make_request
from scripts.profile_logic_candidates_v9 import BUDGET
from scripts.review_probability_matrix_v7 import LOCK, ROOT, THREADS, digest, write

ROSTER = ROOT/'runs/v10_logic_asset_review_final/measurement_roster.json'
ROSTER_SHA = 'acf885e2fc1e21e93e18f198c32b4ea883babaf0e7cdb8f8119afc1965d292d3'
REQUEST_LIMITS = {'memory_reserve_gib':4, 'workers_on_16gib':3}
DISK_RESERVE = 4 << 30
ASSETS = ROOT/'implementations/domain_v2/v7_logic_candidate_assets'
LIMITS = {'cpu_seconds':60, 'wall_seconds':60, 'rss_mib':4096, 'batch_wall_seconds':10800,
          'workers_max':6, 'threads':1, 'retry':False, 'search_limits':BUDGET}


MODE = 'v11'
ROSTER_COUNT = 384


def configure_v13():
    global MODE, ROSTER, ROSTER_SHA, ROSTER_COUNT, LIMITS
    MODE = 'v13'
    ROSTER = ROOT/'runs/v12_qualification_request/roster.json'
    ROSTER_SHA = '6a2e64979edd609e41b7ce692437befc9be15469218032b44fe724f071f6b740'
    ROSTER_COUNT = 184
    LIMITS = LIMITS | {'batch_wall_seconds':7200,'workers_max':3}

def configure_v14(mode):
    global MODE, ROSTER, ROSTER_SHA, ROSTER_COUNT, LIMITS
    configure_v13()
    MODE = mode
    is_ladder = mode == 'v14-ladder'
    ROSTER = ROOT/'runs/v14_frozen_requests'/('ladder.json' if is_ladder else 'supplemental.json')
    ROSTER_SHA = ('6ac7893196b750ed3580f71cf11cf35f9be5e25734235078f9d52202a4ced6f2' if is_ladder else
                  'a5ee3b30935169f4e2f3a2b6f335617f3cac699be0c00aa5dd74d115461ea2d6')
    ROSTER_COUNT = 288 if is_ladder else 3
    LIMITS = LIMITS | {'batch_wall_seconds':10800 if is_ladder else 240,
                       'batch_cpu_seconds':18000 if is_ladder else 240}


def job_id(row):
    return row.get('job_id',row['task']['task_id'])


class ForkWorker:
    def __init__(self, pid):
        self.pid = pid


def start_scoped_worker(unit, lock_fd, deadline, scope):
    pid = os.fork()
    if pid == 0:
        import traceback
        try:
            with (unit/'stdout.log').open('wb') as log:
                os.dup2(log.fileno(), 1)
                os.dup2(log.fileno(), 2)
                run_one(unit,lock_fd,deadline,scope=scope)
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
    return ForkWorker(pid)


def run_one(unit, lock_fd, deadline, scope=None):
    if os.fstat(lock_fd).st_ino != LOCK.stat().st_ino:
        raise ValueError('worker must inherit the shared research lock')
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    signal.setitimer(signal.ITIMER_REAL, max(.001, deadline - time.monotonic()))
    cpu_limit = LIMITS['cpu_seconds']
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
    record = json.loads((unit/'binding.json').read_bytes())
    rss_limit = LIMITS['rss_mib'] << 20
    if sys.platform == 'linux':
        resource.setrlimit(resource.RLIMIT_AS, (rss_limit, rss_limit))
    start, cpu = time.monotonic(), time.process_time()
    profile_save = None
    if os.environ.get('RMT_B0_PROFILE_PHASES') == '1':
        from scripts.b0_profile_phases import install

        profile_save = install(unit)
    checkpoint = {'graph_out':unit/'graph.checkpoint','pairs':unit/'pairs'}
    if record['task']['method_id'].startswith('S1'):
        checkpoint['sync_out'] = unit/'sync.checkpoint'
    if MODE != 'v11':
        task_id = record['task']['task_id']
        if scope is None:
            raise ValueError('scoped worker must inherit the verified batch index')
        if scope.tasks[task_id] != record['task']:
            raise ValueError('qualification row differs from verified task binding')

        def save_input(request, proof):
            write(unit/'request.json',request)
            write(unit/'boundary_certificate.json',proof)

        run_options = {'checkpoint':checkpoint, 'record_input':save_input, 'tier':record.get('tier','B0')}
        if 'experiment_id' in record:
            run_options['experiment_id'] = record['experiment_id']
        if os.environ.get('RMT_B0_TRACE_TIMEOUT') == '1':
            import faulthandler

            with (unit / 'worker_stacks.log').open('wb') as trace:
                faulthandler.dump_traceback_later(15, repeat=True, file=trace)
                try:
                    run = scope.run(task_id, **run_options)
                finally:
                    faulthandler.cancel_dump_traceback_later()
        else:
            run = scope.run(task_id, **run_options)
        request, result = run['request'], run['result']
        write(unit/'phase_resources.json', run['timings'] | {'scope_index_wall_seconds':0})
    else:
        row = record['configuration']
        raw = (ASSETS/row['model_path']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row['model_sha256']:
            raise ValueError('model content digest differs')
        request = make_request(json.loads(raw), row, BUDGET | {'ablation':record['task']['method_id']})
        write(unit/'request.json',request)
        result = verify(request,checkpoint=checkpoint)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    serialization_start = time.monotonic()
    write(unit/'subject.json', {'result':result,'request_sha256':digest(request),
                                'wall_seconds':time.monotonic()-start,'cpu_seconds':time.process_time()-cpu,
                                'peak_rss_bytes':peak if sys.platform == 'darwin' else 1024*peak})
    if profile_save is not None:
        write(unit / 'serialization_timing.json', {
            'subject_write_wall_seconds': time.monotonic() - serialization_start,
        })
        profile_save(force=True)

    if 'experiment_id' in record:
        from scripts.audit_b0_verdict import audit_verdict

        verdict = result['math_verdict']
        start_audit, cpu_audit = time.monotonic(), time.process_time()
        evidence = (audit_verdict(unit, task_id, qualification_budget=request['budget'],
                                  experiment_id=record['experiment_id'])
                    if verdict in (0, 1) else {'verified':False, 'reason':'SUBJECT_UNRESOLVED'})
        write(unit / 'independent_status.json', evidence | {
            'candidate_verdict':verdict if evidence['verified'] else 'PERP',
            'audit_wall_seconds':time.monotonic() - start_audit,
            'audit_cpu_seconds':time.process_time() - cpu_audit,
            'certification_completion_wall_seconds':time.monotonic() - start if evidence['verified'] else None,
            'inside_task_resource_limit':True,
        })


def rss_readings(processes):
    if not processes:
        return {}
    pids = ','.join(str(proc.pid) for proc in processes)
    out = subprocess.run(['ps','-o','pid=','-o','rss=','-p',pids],
                         check=False, capture_output=True, text=True)
    return {int(pid):int(rss)*1024 for pid,rss in map(str.split,out.stdout.splitlines())}


def hardware_bytes():
    if sys.platform == 'darwin':
        return int(subprocess.check_output(['sysctl','-n','hw.memsize'],text=True))
    return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')


def reap(child, *, block=False):
    """Only wait4 reaps the child, so signals and per-process CPU stay attributable."""
    pid, status, usage = os.wait4(child.pid, 0 if block else os.WNOHANG)
    if not pid:
        return None
    child.returncode = os.waitstatus_to_exitcode(status)
    return child.returncode, usage


def finish(child, task, unit, start, peak, completed, stop):
    if completed is None:
        try:
            os.kill(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        completed = reap(child, block=True)
    code, usage = completed
    cpu = usage.ru_utime + usage.ru_stime
    kernel_peak = usage.ru_maxrss * (1 if sys.platform == 'darwin' else 1024)
    if stop is None:
        if code == -signal.SIGALRM:
            stop = 'TASK_WALL_TIMEOUT'
        elif code == -signal.SIGXCPU or (code == -signal.SIGKILL and cpu >= LIMITS['cpu_seconds'] - .1):
            stop = 'CPU_LIMIT'
        elif code != 0:
            stop = 'PROCESS_FAILURE'
        elif max(peak, kernel_peak) > LIMITS['rss_mib'] << 20:
            stop = 'RSS_LIMIT_OBSERVED_AT_EXIT'
    result_path = unit/'subject.json'
    if stop is None:
        try:
            subject = json.loads(result_path.read_bytes())
            request = json.loads((unit/'request.json').read_bytes())
            if (subject['request_sha256'] != digest(request)
                    or not {'input_status','execution_status','math_verdict'} <= subject['result'].keys()
                    or not math.isfinite(subject['cpu_seconds'])):
                raise ValueError('subject return is unbound or incomplete')
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            stop = 'MISSING_OR_INVALID_SUBJECT_RETURN'
    elapsed = time.monotonic()-start
    record = {'task_id':task, 'directory':unit.name, 'pid':child.pid, 'status':stop or 'RETURNED',
              'external_wall_seconds':elapsed, 'sampled_peak_rss_bytes':peak,
              'kernel_peak_rss_bytes':kernel_peak, 'returncode':code, 'cpu_seconds':cpu,
              'cpu_user_seconds':usage.ru_utime, 'cpu_system_seconds':usage.ru_stime,
              'resource_source':'wait4 per process, including forced termination',
              'evidence_bytes_before_receipt':sum(p.stat().st_size for p in unit.rglob('*') if p.is_file())}
    write(unit/'process.json', record)
    return record


def source_identity():
    git = lambda *args: subprocess.check_output(['git',*args], text=True).strip()
    if git('status','--porcelain','--untracked-files=no'):
        raise ValueError('tracked execution source must match a fixed commit')
    paths = git('ls-files','implementations/logic','oracles/independent','scripts','implementations/baselines')
    return {'commit':git('rev-parse','HEAD'), 'source_tree':git('rev-parse','HEAD^{tree}'),
            'source_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths.splitlines()},
            'dependencies_visible':sorted((dist.metadata.get('Name',''),dist.version)
                                          for dist in importlib.metadata.distributions()),
            'python_executable':sys.executable,
            'python_executable_sha256':hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest(),
            'scheduler_pid':os.getpid(), 'uid':os.getuid(), 'executable_argv':sys.argv,
            'thread_environment':{key:os.environ.get(key) for key in THREADS}}

def main(out, approval_path, lock_fd, prior=None):
    payload = ROSTER.read_bytes()
    if hashlib.sha256(payload).hexdigest() != ROSTER_SHA:
        raise ValueError('unauthorized roster bytes')
    authorization = approval_path.read_bytes()
    approved = json.loads(authorization)
    if (approved.get('roster_sha256') != ROSTER_SHA or approved.get('limits') != LIMITS
            or approved.get('decision') != 'APPROVED_CANDIDATE_MEASUREMENT'
            or approved.get('host_limits') != REQUEST_LIMITS
            or not approved.get('researcher_message_reference')
            or approved.get('approval_excerpt_sha256') != hashlib.sha256(
                approved.get('approval_excerpt','').encode()).hexdigest()
            or not approved.get('approval_excerpt')):
        raise ValueError('explicit research-owner approval of this candidate roster and limits is required')
    roster = json.loads(payload)
    if len(roster) != ROSTER_COUNT or len({job_id(r) for r in roster}) != len(roster):
        raise ValueError('unexpected roster')
    elapsed_prior = 0
    original_roster = payload
    if prior is not None:
        if MODE != 'v13' or (prior/'roster.json').read_bytes() != original_roster:
            raise ValueError('prior run does not use the frozen v13 roster')
        state = json.loads((prior/'batch_state.json').read_bytes())
        identity_prior = json.loads((prior/'identity.json').read_bytes())
        if state['halted'] != 'DISK_RESERVE':
            raise ValueError('only disk-stopped v13 work can resume')
        unexecuted = set(state['unexecuted'])
        launched = {row['task_id'] for row in state['records']}
        if launched & unexecuted or launched | unexecuted != {r['task']['task_id'] for r in roster}:
            raise ValueError('prior roster partition does not reconcile')
        roster = [r for r in roster if r['task']['task_id'] in unexecuted]
        elapsed_prior = state['ended_epoch'] - identity_prior['started_epoch']
        if not 0 <= elapsed_prior < LIMITS['batch_wall_seconds']:
            raise ValueError('prior batch wall budget exhausted')
    ceiling = LIMITS['rss_mib'] << 20
    memory = hardware_bytes()
    # Hosted Ubuntu private runners have less RAM than the 16 GiB Mac.
    # Retain the task cap, use one worker there, and reserve 2 GiB for the host.
    hosted = MODE != 'v11' and sys.platform == 'linux' and os.getenv('GITHUB_ACTIONS') == 'true'
    memory_reserve = (2 if hosted else 4) << 30
    workers = min(1 if hosted else LIMITS['workers_max'], (memory - memory_reserve) // ceiling)
    if memory <= 16 << 30:
        workers = min(workers, 3)
    free = shutil.disk_usage(out.parent).free
    # The smaller qualification reserves 1 GiB for outputs in addition to
    # the unchanged 4 GiB live disk stop.
    output_headroom = (1 if MODE != 'v11' else 4) << 30
    if workers < 1 or free < DISK_RESERVE + output_headroom:
        raise ValueError(f'insufficient resources: physical_memory={memory}, disk_free={free}, workers={workers}')
    identity = source_identity()
    if prior is not None:
        old_sources = identity_prior['source_sha256']
        new_sources = identity['source_sha256']
        changed = {name for name in old_sources.keys() | new_sources.keys()
                   if old_sources.get(name) != new_sources.get(name)}
        # New reporting scripts and this dispatch-only recovery change do
        # not alter the frozen mathematics of the prior segment.
        if any(name in old_sources and name != 'scripts/run_logic_cost_v10.py' for name in changed):
            raise ValueError('prior execution source changed: ' + ', '.join(sorted(changed)))
    out.mkdir(parents=True,exist_ok=False)
    (out/'approval.json').write_bytes(authorization)
    (out/'roster.json').write_bytes(payload)
    batch_start = time.monotonic()
    batch_cpu = time.process_time()
    scope, initialization = None, {}
    if MODE != 'v11':
        from implementations.logic.rmt_scope import RMTScope
        init_start, init_cpu = time.monotonic(), time.process_time()
        scope = RMTScope(ASSETS,[row['task']['task_id'] for row in roster])
        initialization = {'wall_seconds':time.monotonic()-init_start,
                          'cpu_seconds':time.process_time()-init_cpu,
                          'task_count':len(roster), 'inherited_read_only':True}
        write(out/'index_initialization.json',initialization)
    write(out/'identity.json', identity | {'platform':platform.platform(), 'python':sys.version,
                      'maximum_live_workers':workers, 'disk_free_at_start':free,
                      'disk_reserve_bytes':DISK_RESERVE, 'physical_memory_bytes':memory,
                      'host_memory_reserve_bytes':memory_reserve,
                      'memory_control':'macOS sampled RSS watchdog with wait4 peak at exit'
                                       if sys.platform == 'darwin' else 'address-space rlimit and RSS sampling',
                      'rss_poll_sleep_seconds':.10, 'roster_sha256':ROSTER_SHA,
                      'approval_sha256':hashlib.sha256(authorization).hexdigest(),
                      'limits':LIMITS, 'formal_units':0, 'started_epoch':time.time(),
                      'prior_run':str(prior) if prior else None, 'prior_wall_seconds':elapsed_prior})
    # Complete methods for a configuration are adjacent. Round-robin across strata
    # spreads early right-censoring if the batch deadline expires.
    strata = {}
    for row in roster:
        stratum = row.get('selection',row['task']['candidate_id']).split(':',2)[:2]
        strata.setdefault(tuple(stratum),deque()).append(row)
    pending = deque()
    while any(strata.values()):
        pending.extend(rows.popleft() for rows in strata.values() if rows)
    active, receipts = {}, []
    deadline = batch_start + LIMITS['batch_wall_seconds'] - elapsed_prior
    halted = None
    try:
        while active or pending:
            if time.monotonic() >= deadline:
                halted = 'BATCH_DEADLINE'
            if shutil.disk_usage(out).free <= DISK_RESERVE:
                halted = 'DISK_RESERVE'
            if 'batch_cpu_seconds' in LIMITS and not active:
                consumed = time.process_time()-batch_cpu + sum(r.get('cpu_seconds') or 0 for r in receipts)
                if consumed + LIMITS['cpu_seconds'] > LIMITS['batch_cpu_seconds']:
                    halted = 'BATCH_CPU_LIMIT_RESERVATION'
            while pending and len(active) < workers and halted is None:
                row = pending.popleft()
                task = job_id(row)
                unit = out/(digest(task)[:20])
                unit.mkdir()
                write(unit/'binding.json', row)
                start = time.monotonic()
                unit_end = min(deadline, start + LIMITS['wall_seconds'])
                with (unit/'stdout.log').open('wb') as log:
                    try:
                        if scope is not None:
                            child = start_scoped_worker(unit,lock_fd,unit_end,scope)
                        else:
                            child = subprocess.Popen([sys.executable,'-B','-m',__spec__.name,
                                                      '--unit',str(unit),'--lock-fd',str(lock_fd),
                                                      '--deadline',str(unit_end),'--mode',MODE],
                                                     stdout=log,stderr=log,pass_fds=(lock_fd,))
                    except OSError as exc:
                        record = {'task_id':task,'directory':unit.name,'status':'LAUNCH_FAILURE',
                                  'error':str(exc),'cpu_seconds':None,'cpu_bounds_seconds':[0, 0]}
                        write(unit/'process.json', record)
                        receipts.append(record)
                        continue
                active[child] = (task,unit,start,0)
            if not active:
                break
            rss = rss_readings(active)
            for child,(task,unit,start,peak) in list(active.items()):
                now = time.monotonic()
                peak = max(peak,rss.get(child.pid,0))
                stop = halted or ('TASK_WALL_TIMEOUT' if now >= start + LIMITS['wall_seconds']
                                  else 'RSS_LIMIT' if peak > ceiling else None)
                completed = reap(child)
                if completed is None and stop is None:
                    active[child] = (task,unit,start,peak)
                    continue
                # SIGALRM enforces the dispatch deadline inside the child. A
                # complete child that returned before observation is not killed.
                if completed is not None and completed[0] == 0:
                    stop = None
                if completed is not None and completed[0] == -signal.SIGALRM and now >= deadline:
                    stop = 'BATCH_DEADLINE'
                receipts.append(finish(child,task,unit,start,peak,completed,stop))
                del active[child]
            if active:
                time.sleep(.10)
    finally:
        for child,(task,unit,start,peak) in active.items():
            receipts.append(finish(child,task,unit,start,peak,reap(child),'SCHEDULER_INTERRUPTED'))
        unexecuted = [job_id(row) for row in pending]
        write(out/'batch_state.json', {'records':receipts,'unexecuted':unexecuted,
                                       'ended_epoch':time.time(), 'halted':halted,'formal_units':0})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('v11','v13','v14-ladder','v14-supplemental'), default='v11')
    parser.add_argument('--unit', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--lock-fd', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--deadline', type=float, help=argparse.SUPPRESS)
    parser.add_argument('--prior-run',type=Path)
    parser.add_argument('--approval', type=Path)
    parser.add_argument('output', nargs='?', type=Path)
    args = parser.parse_args()
    if args.mode == 'v13':
        configure_v13()
    elif args.mode.startswith('v14-'):
        if os.getenv('GITHUB_ACTIONS')!='true':
            parser.error('v14 is restricted to GitHub Actions')
        configure_v14(args.mode)
    if args.unit:
        if args.lock_fd is None or args.deadline is None:
            parser.error('worker requires the scheduler-held research lock')
        run_one(args.unit,args.lock_fd,args.deadline)
    else:
        if not args.approval or not args.output:
            parser.error('an explicit approval record and a fresh output directory are required')
        for name in THREADS:
            os.environ[name] = '1'
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            main(args.output.resolve(),args.approval.resolve(),lock.fileno(),args.prior_run)
