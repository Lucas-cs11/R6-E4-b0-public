#!/usr/bin/env python3
"""敏感性 58,320 正式生产托管入口。分片由 SENS58320_SHARD_INDEX/COUNT 环境变量控制。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from implementations.scale.sens58320_production import (  # noqa: E402
    ASSETS_SHA256, execute_shard, verify_assets_root, write_receipt,
)
import hashlib  # noqa: E402


def prepare_assets() -> Path:
    """解包冻结资产 tar 并核对摘要。tar 由工作流从仓库 contracts/ 取得。"""
    tar_path = Path(os.environ.get(
        'SENS58320_ASSETS_TAR',
        str(ROOT / 'contracts/m0_binding/sensitivity/v23-sensitivity-assets.tar.gz')))
    raw = tar_path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != ASSETS_SHA256:
        raise SystemExit(f'assets tar digest differs: {actual} != {ASSETS_SHA256}')
    out = Path(os.environ.get('SENS58320_ASSETS_DIR', '/tmp/v23-sensitivity-extract'))
    if out.exists():
        import shutil
        shutil.rmtree(out)
    out.mkdir(parents=True)
    with tarfile.open(tar_path) as tf:
        for m in tf.getmembers():
            if m.name.startswith('/') or '..' in Path(m.name).parts:
                raise SystemExit(f'unsafe tar member: {m.name}')
        tf.extractall(out)
    root = out / 'v23-sensitivity'
    if not root.is_dir():
        raise SystemExit('assets root missing')
    return root


def main() -> int:
    shard_index = int(os.environ.get('SENS58320_SHARD_INDEX', '0'))
    shard_count = int(os.environ.get('SENS58320_SHARD_COUNT', '1'))
    out = Path(os.environ.get(
        'SENS58320_OUT_DIR', str(ROOT / 'runs' / 'sens58320_production' / f'shard_{shard_index}')))
    commit = os.environ.get('GITHUB_SHA') or subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], text=True, cwd=ROOT).strip()
    assets = prepare_assets()
    identity = verify_assets_root(assets)
    print(f'[sens58320] shard {shard_index}/{shard_count} commit={commit[:12]} '
          f"assets_run={identity['source_run_id']}", flush=True)
    records = execute_shard(shard_index, shard_count, assets, resume_dir=out / 'evidence')
    receipt = write_receipt(
        records, out, shard_index=shard_index, shard_count=shard_count,
        commit=commit, assets=assets,
        extra={
            'identity': identity,
            'runner': {
                'os': os.uname().sysname if hasattr(os, 'uname') else 'unknown',
                'python': sys.version.split()[0],
                'github_run_id': os.environ.get('GITHUB_RUN_ID'),
                'github_run_attempt': os.environ.get('GITHUB_RUN_ATTEMPT'),
            },
        })
    print(json.dumps({k: receipt[k] for k in
                      ('expected', 'returned', 'errors', 'verdicts', 'split_classes',
                       'vacuous_window_count', 'hat_exceeded')}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
