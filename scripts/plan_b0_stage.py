"""Read the fixed B0 job ledger and reserve the next tranche without dispatching it."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

B0 = {'max_states':150,'max_paths':500,'max_pairs':100,'max_depth':30,'max_configurations':180}
CPU_CAP = {'initial':180*3600,'continuation':600*3600}
TASK_CPU = 60
REVIEW_KEYS = ('model_qualification','algorithm_qualification','github_quota',
               'long_term_storage','no_additional_cost')


def load(path):
    return json.loads(path.read_bytes())


def plan(wave_path, manifest_path, ledger_path, review_path):
    wave, manifest, ledger, review = map(load,(wave_path,manifest_path,ledger_path,review_path))
    identities = [item['task']['task_id'] for item in wave]
    scope = sha256(wave_path.read_bytes()).hexdigest()
    if (manifest['roster_sha256']!=scope or manifest['search_caps']!=B0
            or len(set(identities))!=len(identities)):
        raise ValueError('candidate roster or budget mismatch')
    if (review.get('status')!='EXTERNALLY_REVIEWED' or review.get('roster_sha256')!=scope
            or not review.get('reviewer') or not review.get('evidence_reference')
            or not all(review.get(key) for key in REVIEW_KEYS)
            or review.get('search_caps')!=B0):
        raise ValueError('external qualification, quota or durable storage receipt is incomplete')
    spent=ledger['cpu_seconds_before_this_wave']
    used=set()
    active=0
    for record in ledger['records']:
        task=record['task_id']
        if task not in identities or task in used:
            raise ValueError('duplicate or foreign task receipt')
        used.add(task)
        if record['status']=='IN_PROGRESS':
            active+=TASK_CPU
        else:
            if not isinstance(record.get('cpu_seconds'),(int,float)):
                raise ValueError('missing CPU receipt; explicitly reconcile spent resources first')
            spent+=record['cpu_seconds']
    if ledger.get('critical_error'):
        raise ValueError('paused for mathematical or identity investigation')
    if ledger['stage']=='continuation' and not ledger.get('first_wave_review_reference'):
        raise ValueError('first wave resource and evidence review is missing')
    started=datetime.fromisoformat(ledger['campaign_started_at'])
    now=datetime.now(timezone.utc)
    deadline=started+timedelta(hours=120)
    cpu_left=max(0,CPU_CAP[ledger['stage']]-spent-active)
    selected=[]
    # Reserve enough CPU for the entire four-method group before scheduling it.
    for start in range(0,len(identities),4):
        remaining=[tid for tid in identities[start:start+4] if tid not in used]
        if selected or len(remaining)*TASK_CPU>cpu_left:
            break
        if now+timedelta(seconds=60)>=deadline:
            break
        if remaining:
            selected=remaining
    return {'roster_sha256':scope,'search_caps':B0,'spent_cpu_seconds':spent,
            'already_reserved_cpu_seconds':active,'cpu_remaining_before_next_group':cpu_left,
            'campaign_deadline':deadline.isoformat(),'reserved_task_ids':selected,
            'reservation_cpu_seconds':len(selected)*TASK_CPU,
            'execute_authorized_by_this_tool':False}


if __name__=='__main__':
    print(json.dumps(plan(*(Path(v) for v in sys.argv[1:])),indent=2))
