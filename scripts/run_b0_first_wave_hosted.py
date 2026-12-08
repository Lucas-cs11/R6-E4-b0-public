"""Execute only the frozen first full-domain cohort following external qualification."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from implementations.logic.rmt_scope import RMTScope
from implementations.logic.certificate import check_zero
from scripts import run_logic_cost_v10 as runner
from scripts.plan_b0_stage import B0, REVIEW_KEYS
from scripts.review_probability_matrix_v7 import LOCK, ROOT, THREADS, digest, write

WAVE = ROOT/'runs/full_b0_first_wave_v2'
ROSTER_SHA = '9bbe2f0b825970eaf86f9d3cdb7e8bdf340bcab19b4df3c30900d65329e4847d'


def main(approval, out, lock):
    if (os.getenv('GITHUB_ACTIONS')!='true' or os.getenv('GITHUB_RUN_ATTEMPT')!='1'
            or os.getenv('GITHUB_REPOSITORY')!='Lucas-cs11/R6-E4-b0-public'):
        raise ValueError('first approved GitHub Actions attempt required')
    raw = (WAVE/'first_wave.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=ROSTER_SHA:
        raise ValueError('first cohort roster changed')
    receipt = json.loads(approval.read_bytes())
    if (receipt.get('status')!='EXTERNALLY_REVIEWED' or receipt.get('roster_sha256')!=ROSTER_SHA
            or receipt.get('source_commit')!=os.environ['GITHUB_SHA']
            or receipt.get('search_caps')!=B0 or not receipt.get('reviewer')
            or not receipt.get('evidence_reference') or not all(receipt.get(k) for k in REVIEW_KEYS)):
        raise ValueError('review, source, quota and storage receipt required')
    roster=json.loads(raw)
    ids=[row['task']['task_id'] for row in roster]
    if len(ids)!=80 or len(set(ids))!=80:
        raise ValueError('unexpected first cohort')
    out.mkdir(exist_ok=False)
    (out/'roster.json').write_bytes(raw)
    (out/'review.json').write_bytes(approval.read_bytes())
    start, cpu_start = time.monotonic(), time.process_time()
    runner.configure_v13()
    if runner.hardware_bytes()<6<<30:
        raise ValueError('runner memory does not support approved worker allocation')
    scope=RMTScope(runner.ASSETS,ids)
    write(out/'identity.json',runner.source_identity() | {'formal_units':0,'mode':'full-domain B0 candidate tranche',
              'init_wall_seconds':time.monotonic()-start,'wave_sha256':ROSTER_SHA})
    results=[]
    stop=None
    try:
        for row in roster:
            if runner.shutil.disk_usage(out).free<=runner.DISK_RESERVE:
                stop='DISK_RESERVE'
                break
            elapsed=time.monotonic()-start
            cpu=time.process_time()-cpu_start+sum(r['cpu_seconds'] for r in results)
            if elapsed+60>120*3600 or cpu+60>180*3600:
                stop='CAMPAIGN_LIMIT'
                break
            task=row['task']['task_id']
            unit=out/digest(task)[:20]
            unit.mkdir()
            write(unit/'binding.json',row)
            start_unit=time.monotonic()
            cap=runner.LIMITS['rss_mib']<<20
            worker=runner.start_scoped_worker(unit,lock.fileno(),start_unit+60,scope)
            peak=0
            while True:
                completed=runner.reap(worker)
                peak=max(peak,runner.rss_readings([worker]).get(worker.pid,0))
                reason=('TASK_WALL_TIMEOUT' if time.monotonic()>=start_unit+60 else
                        'RSS_LIMIT' if peak>cap else
                        'DISK_RESERVE' if runner.shutil.disk_usage(out).free<=runner.DISK_RESERVE else None)
                if completed is not None or reason is not None:
                    if completed is not None and completed[0]==0:
                        reason=None
                    record=runner.finish(worker,task,unit,start_unit,peak,completed,reason)
                    break
                time.sleep(.10)
            results.append(record)
            if record['status']=='DISK_RESERVE':
                stop='DISK_RESERVE'
                break
            if record['status']=='RETURNED':
                result=json.loads((unit/'subject.json').read_bytes())['result']
                verdict=result['math_verdict']
                if verdict==0:
                    request=json.loads((unit/'request.json').read_bytes())
                    valid,reason=check_zero(request,result['E_L']['candidate_witness'])
                    write(unit/'independent_status.json',{'verified':valid,'reason':reason})
                    if not valid:
                        stop='INDEPENDENT_WITNESS_FAILED'
                        break
                if verdict==1:
                    verified=(result.get('independent_crosscheck',{}).get('agree') is True
                              and (unit/'pairs/exhaustion-certificate.json').is_file()
                              and (unit/'pairs/independent-review.json').is_file())
                    write(unit/'independent_status.json',{'verified':verified,
                          'reason':'raw exhaustion and independent replay receipt required'})
                    if not verified:
                        stop='INDEPENDENT_EXHAUSTION_EVIDENCE_MISSING'
                        break
                cross=result.get('cross_engine',{})
                if {cross.get('tcscg_verdict'),cross.get('state_class_verdict')}=={0,1}:
                    stop='MATHEMATICAL_CONFLICT'
                    break
    finally:
        write(out/'batch_state.json',{'records':results,'unexecuted':ids[len(results):],
                'halted':stop,'total_wall_seconds':time.monotonic()-start,'formal_units':0})


if __name__=='__main__':
    for name in THREADS:
        os.environ[name]='1'
    with LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main(Path(sys.argv[1]),Path(sys.argv[2]),lock)
