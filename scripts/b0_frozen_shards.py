"""Derive B0 tranche order and task bindings from the original 420 shards."""
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from implementations.logic.rmt_scope import INDEX_SHA, METHODS, TASK_SHA
from scripts.plan_v15_full_shards import CAP, rows

PARENT_SHA = '255fa845b78b041ae182419960a8b714bccd1995a1d48259fb731e9a07780989'
FIRST_SHA = '9bbe2f0b825970eaf86f9d3cdb7e8bdf340bcab19b4df3c30900d65329e4847d'
CHUNK_CONFIGS = 16


def frozen(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f'wrong frozen bytes: {path.name}')
    return json.loads(raw)


def priority(row):
    """Prefer multiple types, longer routes, higher WIP, hiding and fault counts."""
    return (-int(row['part_type_counts']), -int(row['operations_per_part']),
            -int(row['wip_bounds']), -Fraction(row['unobservable_ratios']),
            -int(row['fault_locations']), -int(row['machine_counts']), row['candidate_id'])


def load_parents(assets, parent_manifest, accepted_first):
    manifest = frozen(parent_manifest, PARENT_SHA)
    first = frozen(accepted_first, FIRST_SHA)
    accepted = {row['task']['task_id']: row['parent_shard'] for row in first}
    if len(accepted) != 80:
        raise ValueError('invalid accepted first wave')
    groups = defaultdict(list)
    for row in rows(assets / 'config_index.csv', INDEX_SHA):
        if row['model_sha256']:
            groups[int(row['machine_counts'])].append(row)
    by_parent = {}
    for machine, configs in groups.items():
        configs.sort(key=lambda row: row['candidate_id'])
        for offset in range(0, len(configs), CAP):
            by_parent[f'm{machine}-{offset // CAP:03d}'] = configs[offset:offset + CAP]

    if set(by_parent) != {entry['id'] for entry in manifest['shards']} or len(by_parent) != 420:
        raise ValueError('parent shard identity differs')
    ordered = {}
    removed = set()
    for entry in manifest['shards']:
        parent = entry['id']
        configs = by_parent[parent]
        tids = sorted(f'E4-A|{row["candidate_id"]}|{method}' for row in configs for method in METHODS)
        digest = sha256(('\n'.join(tids) + '\n').encode()).hexdigest()
        if digest != entry['list_sha256'] or len(tids) != entry['tasks']:
            raise ValueError(f'parent membership differs: {parent}')
        removed.update(tid for tid in tids if accepted.get(tid) == parent)
        kept = []
        for row in sorted(configs, key=priority):
            config = row['candidate_id']
            count = sum(f'E4-A|{config}|{method}' in accepted for method in METHODS)
            if count not in (0, len(METHODS)):
                raise ValueError('partial historical four-method configuration')
            if not count:
                kept.append(row)
        ordered[parent] = kept
    if removed != accepted.keys() or sum(map(len, ordered.values())) * len(METHODS) != 430000:
        raise ValueError('remaining domain size or exclusion differs')
    return ordered


def schedule(parents):
    """Interleave original parents in deterministic, complexity-first tranche order."""
    entries = []
    for parent, configs in parents.items():
        for offset in range(0, len(configs), CHUNK_CONFIGS):
            chunk = configs[offset:offset + CHUNK_CONFIGS]
            entries.append((priority(chunk[0]), parent, offset // CHUNK_CONFIGS, chunk))
    return [(parent, chunk_id, chunk) for _, parent, chunk_id, chunk in sorted(entries)]


def roster_for(assets, parent, tranche, configs):
    expected = [f'E4-A|{row["candidate_id"]}|{method}' for row in configs for method in METHODS]
    wanted = set(expected)
    tasks = {}
    for row in rows(assets / 'task_binding.csv', TASK_SHA):
        ident = row['task_id']
        if ident in wanted:
            if ident in tasks:
                raise ValueError('duplicate task binding')
            tasks[ident] = row
    if tasks.keys() != wanted:
        raise ValueError('missing task binding')
    return [{'task': tasks[ident], 'parent_shard': parent, 'tranche': tranche} for ident in expected]


def verify_roster(assets, parent_manifest, first, actual):
    if not actual:
        raise ValueError('empty tranche')
    parent, tranche = actual[0]['parent_shard'], actual[0]['tranche']
    if type(tranche) is not int or tranche < 0:
        raise ValueError('invalid tranche')
    parents = load_parents(assets, parent_manifest, first)
    start = tranche * CHUNK_CONFIGS
    configs = parents[parent][start:start + CHUNK_CONFIGS]
    if not configs:
        raise ValueError('tranche outside frozen domain')
    expected = roster_for(assets, parent, tranche, configs)
    # A later lease may cover only the unstarted ordered suffix of a tranche.
    if actual != expected[-len(actual):]:
        raise ValueError('roster is not a frozen tranche or its unstarted suffix')
    return expected


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('assets', type=Path)
    parser.add_argument('parent_manifest', type=Path)
    parser.add_argument('accepted_first', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--position', type=int, default=0)
    args = parser.parse_args()
    parent, tranche, configs = schedule(load_parents(args.assets, args.parent_manifest, args.accepted_first))[args.position]
    with args.output.open('x') as stream:
        json.dump(roster_for(args.assets, parent, tranche, configs), stream, sort_keys=True, separators=(',', ':'))
