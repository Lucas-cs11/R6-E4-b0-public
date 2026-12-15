"""Hosted entry for one scale-684 production shard.

Reads SCALE684_SHARD_INDEX / SCALE684_SHARD_COUNT from the environment,
executes the deterministic call slice, writes evidence + receipt under
OUT_DIR (default runs/scale684_production/shard_<i>).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from implementations.scale.scale_production import (  # noqa: E402
    execute_shard, write_receipt, verify_archives, sha256_file,
)

R05 = ROOT / 'runs/v36_r01/R05_SCALE684_INDEPENDENT_TECHNICAL_REVIEW_v36.md'
R05_SHA = '588c29e4b0fe424cd681f881f886b8a29bcfa354b4d037e052490f669de5162f'


def main() -> int:
    shard_index = int(os.environ.get('SCALE684_SHARD_INDEX', '0'))
    shard_count = int(os.environ.get('SCALE684_SHARD_COUNT', '1'))
    if shard_count < 1 or not (0 <= shard_index < shard_count):
        raise SystemExit('invalid SCALE684_SHARD_INDEX/COUNT')
    if sha256_file(R05) != R05_SHA:
        raise SystemExit('R-05 independent technical review digest mismatch')
    out = Path(os.environ.get(
        'SCALE684_OUT_DIR',
        str(ROOT / 'runs' / 'scale684_production' / f'shard_{shard_index}')))
    commit = os.environ.get('GITHUB_SHA') or subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], text=True, cwd=ROOT).strip()
    verify_archives()
    print(f'[scale684] shard {shard_index}/{shard_count} commit={commit[:12]}', flush=True)
    records = execute_shard(shard_index, shard_count, out_dir=out)
    receipt = write_receipt(
        records, out, shard_index=shard_index, shard_count=shard_count, commit=commit,
        extra={
            'r05_review_sha256': R05_SHA,
            'r05_mechanism': 'INDEPENDENT_TECHNICAL_REVIEW_PLUS_OWNER_WRITTEN_CONFIRMATION',
            'runner': {
                'os': os.uname().sysname if hasattr(os, 'uname') else 'unknown',
                'python': sys.version.split()[0],
                'github_run_id': os.environ.get('GITHUB_RUN_ID'),
                'github_run_attempt': os.environ.get('GITHUB_RUN_ATTEMPT'),
            },
        })
    print('[scale684] outcomes', json.dumps(receipt['outcomes'], sort_keys=True))
    print('[scale684] verdicts', json.dumps(receipt['verdicts'], sort_keys=True))
    print('[scale684] wall_total', round(receipt['wall_seconds_total'], 2),
          'cpu_total', round(receipt['cpu_seconds_total'], 2))
    print('[scale684] receipt', out / 'receipt.json')
    # Hard failures (exceptions) are real results; only a zero-record shard is fatal.
    if receipt['returned'] == 0 and receipt['expected'] > 0:
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
