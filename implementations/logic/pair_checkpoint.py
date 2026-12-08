"""Atomic TCSCG pair outcomes, bound to a stable complete pairing frontier."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

LOGIC = Path(__file__).resolve().parent
ROOT = LOGIC.parents[1]


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()


def _digest(payload):
    return sha256(payload).hexdigest().encode()


class InvalidPairCheckpoint(ValueError):
    """A persisted artifact is damaged or belongs to a different execution."""


def _read(path):
    try:
        signature, _, payload = path.read_bytes().partition(b'\n')
        if signature != _digest(payload):
            raise ValueError('record digest differs')
        return json.loads(payload)
    except (OSError, ValueError) as exc:
        raise InvalidPairCheckpoint(f'{path.name}: {exc}') from exc


def _save(path, value):
    payload = _encode(value)
    with NamedTemporaryFile(dir=path.parent, prefix='.pending-', delete=False) as tmp:
        tmp.write(_digest(payload) + b'\n' + payload)
        tmp.flush()
        os.fsync(tmp.fileno())
    # A process killed before this rename can only leave an ignored temporary file.
    os.replace(tmp.name, path)


class PairCheckpoint:
    def __init__(self, path, *, document, frontier_digest, count, resume):
        self.path = Path(path)
        sources = [*LOGIC.glob('*.py'), *(ROOT/'oracles'/'independent').glob('*.py')]
        binding = {'schema':'E4_TCSCG_PAIR_V1', 'python':sys.version,
                   'request':document | {'budget':{k:v for k,v in document['budget'].items()
                                                    if k != 'max_pairs'}},
                   'source':{str(source.relative_to(ROOT)):_digest(source.read_bytes()).decode()
                             for source in sources},
                   'frontier_sha256':frontier_digest, 'pairs':count}
        header = self.path/'binding.json'
        if resume:
            if _read(header) != binding:
                raise InvalidPairCheckpoint('pair checkpoint belongs to a different source, request or frontier')
        else:
            self.path.mkdir()
            _save(header, binding)
        self.identity = _digest(_encode(binding)).decode()
        indices = sorted(file.name for file in self.path.glob('*.pair'))
        self.finished = len(indices)
        if self.finished > document['budget']['max_pairs']:
            raise InvalidPairCheckpoint('current pair budget is below the committed prefix')
        if self.finished > count or any(name != f'{i:012}.pair' for i, name in enumerate(indices)):
            raise InvalidPairCheckpoint('pair checkpoint must contain a contiguous outcome prefix')

    def pair(self, index, solve):
        path = self.path/f'{index:012}.pair'
        if index < self.finished:
            record = _read(path)
            if record['index'] != index or record['binding'] != self.identity:
                raise InvalidPairCheckpoint('pair checkpoint record index or binding differs')
            return record['outcome']
        outcome = solve()
        _save(path, {'index':index, 'binding':self.identity, 'outcome':outcome})
        return outcome

    def stage(self, name, compute):
        path = self.path/(name + '.json')
        if path.exists():
            record = _read(path)
            if record['binding'] != self.identity:
                raise InvalidPairCheckpoint('pair checkpoint stage belongs to a different binding')
            return record['outcome']
        outcome = compute()
        _save(path, {'binding':self.identity, 'outcome':outcome})
        return outcome
