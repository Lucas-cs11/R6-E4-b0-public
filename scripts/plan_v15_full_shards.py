"""Deterministically bind full-domain shard membership; no solver and no authorization."""
from collections import defaultdict
import csv
import hashlib
from pathlib import Path
import sys

from implementations.logic.rmt_scope import INDEX_SHA, TASK_SHA, METHODS
from scripts.review_probability_matrix_v7 import ROOT, write

CAP = 256


def rows(path, expected):
    digest = hashlib.sha256()
    with path.open('rb') as src:
        def feed():
            for line in src:
                digest.update(line)
                yield line.decode()
        yield from csv.DictReader(feed())
    if digest.hexdigest()!=expected:
        raise ValueError('cannot plan from a modified source index')


def main(assets, out):
    partition = defaultdict(list)
    invalid = 0
    for row in rows(assets/'config_index.csv',INDEX_SHA):
        if row['model_sha256']:
            partition[int(row['machine_counts'])].append(row['candidate_id'])
        else:
            invalid += 1
    configs = {cid:(machines,index//CAP) for machines,cids in partition.items()
               for index,cid in enumerate(sorted(cids))}
    shards = defaultdict(list)
    methods_by_config = defaultdict(set)
    for row in rows(assets/'task_binding.csv',TASK_SHA):
        cid, method = row['candidate_id'], row['method_id']
        if cid not in configs or method not in METHODS or method in methods_by_config[cid]:
            raise ValueError('invalid four-method binding')
        methods_by_config[cid].add(method)
        shards[configs[cid]].append(row['task_id'])
    if len(configs)!=107520 or invalid!=35840 or len(methods_by_config)!=len(configs) or any(
        len(methods)!=4 for methods in methods_by_config.values()):
        raise ValueError('incomplete frozen domain')
    summary = []
    for (machines,index), ids in sorted(shards.items()):
        payload = ''.join(t+'\n' for t in sorted(ids)).encode()
        summary.append({'id':f'm{machines}-{index:03d}','machine_count':machines,
                        'tasks':len(ids),'list_sha256':hashlib.sha256(payload).hexdigest(),
                        'first':min(ids),'last':max(ids)})
    assert sum(item['tasks'] for item in summary)==430080
    write(out,{'source':{'configs':INDEX_SHA,'tasks':TASK_SHA},'configurations_per_shard':CAP,
               'valid_configurations':len(configs),'invalid_configurations':invalid,
               'formal_units':0,'dispatch_allowed':False,'shards':summary,
               'shard_recipe':'Group by machine count, sort candidate IDs, then take blocks of 256; sort complete IDs inside each shard.'})


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
