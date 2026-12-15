"""E4 逻辑敏感性 58,320 正式生产执行器（v36）。

只读冻结资产（v23 敏感性 tar 解包目录），按任务绑定逐项执行 tcscg 四消融。
身份：正式生产执行（非资格验证）。任务分母 58,320 = 12,960 paper + 6,480 中心扩展 + 38,880 邻档。

真实入口：scripts.check_generated_logic_v7.make_request + implementations.logic.engine.verify。
预算：v36 256 口径逐模型（max_depth=D_max 上界、max_states=max(150,D_max+1) 等）。
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.check_generated_logic_v7 import make_request  # noqa: E402
from implementations.logic.engine import verify  # noqa: E402

DOMAIN_ID = 'E4_SENS_LH_58320'
SCHEMA = SCHEMA_V2
ASSETS_SHA256 = '6ad42ffada0e79842856022dd451193411aa692ee5c5f563cecdf72bf9c5766f'
BUDGET_BASE = {
    'engine': 'tcscg',
    'max_history_expansions': 2000,
    'max_successor_attempts': 20000,
    'max_paths': 500,
    'max_configurations': 180,
    'max_pairs': 100,
}
CALL_WALL_SECONDS = float(os.environ.get('SENS58320_CALL_WALL', '90.0'))
CALL_CPU_SECONDS = float(os.environ.get('SENS58320_CALL_CPU', '90.0'))
EXPECTED_ROWS = 58320
SCHEMA_V2 = 'E4_SENS58320_PRODUCTION_RECEIPT_V2'


def stable_evidence_key(task_id: str) -> str:
    """跨进程稳定的证据目录键：SHA-256 前 16 hex（替代随机化 hash()）。"""
    return hashlib.sha256(task_id.encode('utf-8')).hexdigest()[:16]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_assets_root(assets: Path) -> dict:
    """免求解器身份核验：tar 摘要（若在）、收据、绑定行数。"""
    receipt_path = assets / 'receipt.json'
    if not receipt_path.is_file():
        raise ValueError(f'assets receipt missing: {receipt_path}')
    receipt = json.loads(receipt_path.read_text())
    if receipt.get('binding_count') != EXPECTED_ROWS:
        raise ValueError('binding_count differs')
    if receipt.get('distinct_model_bytes') != 855:
        raise ValueError('distinct model bytes differ')
    paper = assets / 'task_binding_paper_12960.csv'
    ext = assets / 'task_binding_extension_45360.csv'
    for p, n in ((paper, 12960), (ext, 45360)):
        if not p.is_file():
            raise ValueError(f'missing binding {p.name}')
        with p.open(newline='') as f:
            rows = sum(1 for _ in csv.DictReader(f))
        if rows != n:
            raise ValueError(f'{p.name} rows {rows} != {n}')
    return {
        'receipt_binding_count': receipt['binding_count'],
        'distinct_model_bytes': receipt['distinct_model_bytes'],
        'source_run_id': receipt.get('run_id'),
        'source_commit': receipt.get('source_commit'),
    }


def load_tasks(assets: Path) -> list:
    """合并两个分片名册并标注三分类：paper / center_extension / neighbor_extension。

    v36 十五节：12,960 论文原配置 + 6,480 中心参数扩展 + 38,880 新增邻档。
    中心扩展 = j=2 且 m∈{3,4} 且 L=10（LH_L10 中心档）；其余 extension 为邻档。
    """
    tasks = []
    for split, name in (('paper', 'task_binding_paper_12960.csv'),
                        ('extension', 'task_binding_extension_45360.csv')):
        with (assets / name).open(newline='') as f:
            for row in csv.DictReader(f):
                if split == 'paper':
                    cls = 'paper'
                else:
                    cls = ('center_extension'
                           if row['j'] == '2' and row['m'] in ('3', '4') and row['L_value'] == '10'
                           else 'neighbor_extension')
                row['split_class'] = cls
                tasks.append(row)
    if len(tasks) != EXPECTED_ROWS:
        raise ValueError(f'task rows {len(tasks)} != {EXPECTED_ROWS}')
    counts = Counter(t['split_class'] for t in tasks)
    if counts != Counter({'paper': 12960, 'center_extension': 6480, 'neighbor_extension': 38880}):
        raise ValueError(f'split class counts differ: {dict(counts)}')
    return tasks


def budget_for(row: dict) -> dict:
    d_max = int(row['depth_upper_firings'])
    return dict(BUDGET_BASE,
                ablation=row['method_id'],
                max_depth=d_max,
                max_states=max(150, d_max + 1))


def _run_verify_bounded(request: dict, wall: float, cpu: float) -> dict:
    """在独立子进程内真实求解，并施加 CPU 与墙钟硬上限。

    返回 {'ok': bool, 'result': dict|None, 'error': str|None,
          'termination': 'returned'|'timeout'|'cpu_limit'|'worker_failure',
          'worker_cpu_seconds': float, 'external_wall_seconds': float,
          'worker_max_rss_kib': int}。
    仅在 Linux/macOS 的 POSIX 环境使用 fork；求解绝不与协调进程共享可变状态。
    """
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix='sens58320_task_'))
    result_file = tmp / 'result.json'
    t0 = time.monotonic()
    pid = os.fork()
    if pid == 0:
        try:
            import resource as _res
            _res.setrlimit(_res.RLIMIT_CPU, (int(cpu), int(cpu) + 1))
            signal.setitimer(signal.ITIMER_REAL, wall)
            result = verify(request)
            result_file.write_text(json.dumps(result, default=str))
            os._exit(0)
        except Exception as exc:  # noqa: BLE001
            try:
                (tmp / 'error.txt').write_text(f'{type(exc).__name__}: {exc}')
            except Exception:
                pass
            os._exit(1)
    termination = 'returned'
    while True:
        done, code, usage = os.wait4(pid, os.WNOHANG)
        if done:
            break
        if time.monotonic() - t0 >= wall + 1.0:
            termination = 'timeout'
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            _, code, usage = os.wait4(pid, 0)
            break
        time.sleep(0.02)
    exit_code = os.waitstatus_to_exitcode(code)
    if termination == 'returned' and exit_code != 0:
        termination = 'worker_failure'
    result = None
    error = None
    if result_file.is_file():
        try:
            result = json.loads(result_file.read_text())
        except Exception as exc:  # noqa: BLE001
            error = f'result parse: {exc}'
    elif termination == 'returned':
        err_file = tmp / 'error.txt'
        error = err_file.read_text() if err_file.is_file() else f'no result (exit={exit_code})'
    if termination == 'timeout':
        error = f'hard wall timeout {wall}s exceeded; worker killed'
    shutil.rmtree(tmp, ignore_errors=True)
    return {
        'ok': exit_code == 0 and result is not None,
        'result': result,
        'error': error,
        'termination': termination,
        'worker_cpu_seconds': round((usage.ru_utime + usage.ru_stime) if usage else 0.0, 4),
        'external_wall_seconds': round(time.monotonic() - t0, 4),
        'worker_max_rss_kib': int(usage.ru_maxrss) if usage else 0,
    }


def execute_task(task: dict, assets: Path) -> dict:
    started = time.time()
    try:
        model_path = assets / task['model_path']
        spec_path = assets / task['spec_path']
        if _sha256_file(model_path) != task['model_sha256']:
            raise ValueError('model digest differs')
        if _sha256_file(spec_path) != task['spec_sha256']:
            raise ValueError('spec digest differs')
        model = json.loads(model_path.read_text())
        spec = json.loads(spec_path.read_text())
        request = make_request(model, {'L': str(spec['L']), 'H': spec['H']}, budget_for(task))
    except Exception as exc:  # noqa: BLE001
        request = None
        prep_error = f'{type(exc).__name__}: {exc}'
    else:
        prep_error = None

    if request is not None:
        bounded = _run_verify_bounded(request, CALL_WALL_SECONDS, CALL_CPU_SECONDS)
        result = bounded['result']
        error = bounded['error']
        termination = bounded['termination']
        worker_cpu = bounded['worker_cpu_seconds']
        external_wall = bounded['external_wall_seconds']
        worker_rss = bounded['worker_max_rss_kib']
    else:
        result, error = None, prep_error
        termination = 'prepare_error'
        worker_cpu = 0.0
        external_wall = 0.0
        worker_rss = 0

    wall = external_wall
    cpu = worker_cpu
    result = result or {}
    verdict = result.get('math_verdict')
    # VACUOUS_WINDOW 单独统计（合同：不算诊断成功）
    support = result.get('support_status') or ''
    vacuous = 'VACUOUS' in support.upper()
    return {
        'task_id': task['task_id'],
        'config_id': task['config_id'],
        'model_id': task['model_id'],
        'split_class': task['split_class'],
        'method_id': task['method_id'],
        'legacy_method_id': task['legacy_method_id'],
        'spec_id': task['spec_id'],
        'L': int(task['L_value']),
        'H': task['H_value'],
        'seed': int(task['seed']),
        'wip': int(task['wip']),
        'depth_lower_firings': int(task['depth_lower_firings']),
        'depth_upper_firings': int(task['depth_upper_firings']),
        'model_sha256': task['model_sha256'],
        'spec_sha256': task['spec_sha256'],
        'execution_status': 'RETURNED' if not error else 'ERROR',
        'verdict': verdict,
        'support_status': support,
        'execution_status_engine': result.get('execution_status'),
        'vacuous_window': vacuous,
        'termination': termination,
        'error': error,
        'wall_seconds': round(wall, 4),
        'cpu_seconds': round(cpu, 4),
        'worker_max_rss_kib': worker_rss,
        'wall_hat_exceeded': wall > CALL_WALL_SECONDS,
        'cpu_hat_exceeded': cpu > CALL_CPU_SECONDS,
        'started_at': started,
        'result': result,
    }


def execute_shard(shard_index: int, shard_count: int, assets: Path,
                  resume_dir: Path | None = None) -> list:
    tasks = load_tasks(assets)
    selected = [t for i, t in enumerate(tasks) if i % shard_count == shard_index]
    records = []
    for task in selected:
        if resume_dir is not None:
            prior = resume_dir / stable_evidence_key(task['task_id']) / 'task.json'
            if prior.is_file():
                try:
                    cached = json.loads(prior.read_text())
                    result_file = prior.parent / 'result.json'
                    cached['result'] = (json.loads(result_file.read_text())
                                        if result_file.is_file() else {})
                    cached['resumed'] = True
                    records.append(cached)
                    continue
                except Exception:  # noqa: BLE001
                    pass
        records.append(execute_task(task, assets))
    return records


def write_receipt(records: list, out_dir: Path, *, shard_index: int, shard_count: int,
                  commit: str, assets: Path, extra: dict | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    evidence = out_dir / 'evidence'
    evidence.mkdir(exist_ok=True)
    for rec in records:
        d = evidence / stable_evidence_key(rec['task_id'])
        d.mkdir(exist_ok=True)
        (d / 'task_id.txt').write_text(rec['task_id'])
        (d / 'task.json').write_text(json.dumps(
            {k: v for k, v in rec.items() if k != 'result'}, sort_keys=True, indent=2, default=str))
        tmp = d / 'result.json.tmp'
        tmp.write_text(json.dumps(rec['result'], sort_keys=True, indent=2, default=str))
        tmp.replace(d / 'result.json')
    by_status = Counter(r['execution_status'] for r in records)
    by_verdict = Counter(str(r['verdict']) for r in records)
    by_class = Counter(r['split_class'] for r in records)
    by_termination = Counter(r.get('termination', 'unknown') for r in records)
    vacuous = sum(1 for r in records if r['vacuous_window'])
    receipt = {
        'schema': SCHEMA,
        'domain_id': DOMAIN_ID,
        'shard_index': shard_index,
        'shard_count': shard_count,
        'expected': len(records),
        'returned': by_status.get('RETURNED', 0),
        'errors': by_status.get('ERROR', 0),
        'verdicts': dict(by_verdict),
        'split_classes': dict(by_class),
        'vacuous_window_count': vacuous,
        'vacuous_note': 'VACUOUS_WINDOW counted separately; retained in denominator; not a diagnostic success',
        'terminations': dict(by_termination),
        'evidence_key': 'sha256(task_id)[:16]',
        'wall_seconds_total': round(sum(r['wall_seconds'] for r in records), 3),
        'cpu_seconds_total': round(sum(r['cpu_seconds'] for r in records), 3),
        'wall_hat_seconds': CALL_WALL_SECONDS,
        'cpu_hat_seconds': CALL_CPU_SECONDS,
        'hat_exceeded': sum(1 for r in records if r['wall_hat_exceeded'] or r['cpu_hat_exceeded']),
        'commit': commit,
        'assets_sha256_expected': ASSETS_SHA256,
        'budget_base': BUDGET_BASE,
        'budget_note': 'max_depth=D_max(upper_firings); max_states=max(150,D_max+1)',
        'records': [{k: v for k, v in r.items() if k != 'result'} for r in records],
        **(extra or {}),
    }
    (out_dir / 'receipt.json').write_text(
        json.dumps(receipt, sort_keys=True, indent=2, default=str) + '\n')
    return receipt


def main() -> int:
    assets = Path(os.environ.get('SENS58320_ASSETS_DIR', '/tmp/v23-sensitivity')).resolve()
    shard_index = int(os.environ.get('SENS58320_SHARD_INDEX', '0'))
    shard_count = int(os.environ.get('SENS58320_SHARD_COUNT', '1'))
    if shard_count < 1 or not (0 <= shard_index < shard_count):
        raise SystemExit('invalid SENS58320_SHARD_INDEX/COUNT')
    out = Path(os.environ.get(
        'SENS58320_OUT_DIR', str(REPO / 'runs' / 'sens58320_production' / f'shard_{shard_index}')))
    commit = os.environ.get('GITHUB_SHA') or 'local'
    identity = verify_assets_root(assets)
    print(f'[sens58320] shard {shard_index}/{shard_count} commit={str(commit)[:12]} '
          f"assets_run={identity['source_run_id']}", flush=True)
    records = execute_shard(shard_index, shard_count, assets, resume_dir=out / 'evidence')
    receipt = write_receipt(records, out, shard_index=shard_index, shard_count=shard_count,
                            commit=commit, assets=assets, extra={'identity': identity})
    print(json.dumps({k: receipt[k] for k in
                      ('expected', 'returned', 'errors', 'verdicts', 'split_classes',
                       'vacuous_window_count', 'wall_seconds_total', 'cpu_seconds_total',
                       'hat_exceeded')}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
