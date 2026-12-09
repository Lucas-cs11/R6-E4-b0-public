"""Verify a discrete completion-depth potential over the frozen RMT model bytes."""
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

INDEX_SHA = '03b88b7704a0930aeeec7490f6880c34546d0a3818f3392ca5cdfb7cee426029'
PART = re.compile(r'p(\d+)_(ready|done|op(\d+)_(start|end|(?:at|fault)_m\d+_cfg\d+))')
RESOURCE = re.compile(r'p_wip_capacity|p_machine_\d+_(?:cap|cfg_\d+)')
MARKER = 'task_done_place'
DEPTHS = (30, 60, 120)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def potential(places):
    weights = {}
    operations = defaultdict(set)
    done = {}
    fault_operations = defaultdict(set)
    part_positions = {}
    for place in places:
        if place == MARKER or RESOURCE.fullmatch(place):
            weights[place] = 0
            continue
        match = PART.fullmatch(place)
        require(match, 'unknown place: ' + place)
        part, stage, operation, position = match.groups()
        if operation:
            k = int(operation)
            operations[part].add(k)
            part_positions[place] = (part, k, position)
            if position.startswith('fault_'):
                fault_operations[part].add(k)
            weights[place] = 3 * k - (2 if position == 'start' else 0 if position == 'end' else 1)
        elif stage == 'ready':
            weights[place] = 0
        else:
            done[part] = place
    require(operations.keys() == done.keys() and MARKER in weights, 'incomplete route or marker')
    counts = {}
    for part, route in operations.items():
        count = len(route)
        require(route == set(range(1, count + 1)), 'non-contiguous route')
        weights[done[part]] = 3 * count + 1
        counts[part] = count
    weights[MARKER] = 1 + sum(weights[p] for p in done.values())
    upper = dict(weights)
    for part, place in done.items():
        upper[place] += len(fault_operations[part])
    upper[MARKER] += sum(map(len, fault_operations.values()))
    for place, (part, operation, position) in part_positions.items():
        faults = fault_operations[part]
        upper[place] += sum(k < operation for k in faults)
        if position == 'end' or position.startswith('at_'):
            upper[place] += operation in faults
    return weights, upper, tuple(sorted(counts.values()))


def phi(weights, marking):
    pairs = marking.items() if isinstance(marking, dict) else marking
    return sum(weights[place] * count for place, count in pairs)


def certify(lower, upper, initial, completions, low_delta, high_delta):
    require(phi(lower, initial) == phi(upper, initial) == 0, 'initial potential differs')
    bounds = (lower[MARKER], upper[MARKER])
    observed = False
    for marking in completions:
        observed = True
        require((phi(lower, marking), phi(upper, marking)) == bounds,
                'completion potential differs')
    require(observed, 'no declared completion marking')
    require(max(low_delta) <= 1, 'firing can increase lower potential by more than one')
    require(min(high_delta) >= 1, 'firing can increase upper potential by less than one')
    return bounds


def bound_model(model):
    lower, upper, counts = potential(model['places'])
    low_delta = dict.fromkeys(model['transitions'], 0)
    high_delta = dict.fromkeys(model['transitions'], 0)
    for left, right in model['arcs']:
        if left in lower and right in low_delta:
            low_delta[right] -= lower[left]
            high_delta[right] -= upper[left]
        elif right in lower and left in low_delta:
            low_delta[left] += lower[right]
            high_delta[left] += upper[right]
        else:
            raise ValueError('arc outside the place/transition partition')
    bounds = certify(lower, upper, model['initial_marking'], model['completion_markings'],
                     low_delta.values(), high_delta.values())
    return (*bounds, counts)


def check_requests(path):
    values = Counter()
    with ZipFile(path) as package:
        requests = [name for name in package.namelist() if name.endswith('/request.json')]
        require(len(requests) == 64, 'historical request count differs')
        for name in requests:
            request = json.loads(package.read(name))
            transitions = request['model']['transitions']
            initial = request['model']['initial']
            completions = request['task']['completion_markings']
            places = set(initial)
            for row in transitions:
                places.update(row['pre'])
                places.update(row['post'])
            lower, upper, _ = potential(places)
            low_delta = [phi(lower, row['post']) - phi(lower, row['pre']) for row in transitions]
            high_delta = [phi(upper, row['post']) - phi(upper, row['pre']) for row in transitions]
            values[certify(lower, upper, initial, completions, low_delta, high_delta)] += 1
    require(sum(n for (bound, _), n in values.items() if bound == 151) == 64,
            'historical request lower bounds differ')
    return [{'minimum_firings': lo, 'maximum_completion_firings': hi, 'requests': n}
            for (lo, hi), n in sorted(values.items())]


def analyze(assets, archive, output):
    index = (assets / 'config_index.csv').read_bytes()
    require(sha256(index).hexdigest() == INDEX_SHA, 'configuration index hash differs')
    cached, counts, upper_counts, groups = {}, Counter(), Counter(), Counter()
    seen = set()
    nonvalid = 0
    staging = output / 'depth_by_configuration.csv.gz.part'
    with staging.open('wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0, filename='') as zipped:
        with io.TextIOWrapper(zipped, newline='') as stream:
            table = csv.writer(stream)
            table.writerow(('config_id', 'model_sha256', 'machines', 'parts', 'operations_per_part',
                            'wip', 'minimum_firings', 'maximum_completion_firings', 'B0_insufficient', 'B1_insufficient',
                            'B2_insufficient'))
            source = csv.DictReader(io.TextIOWrapper(io.BytesIO(index), newline=''))
            for row in source:
                cid, digest = row['candidate_id'], row['model_sha256']
                require(cid not in seen, 'duplicate configuration: ' + cid)
                seen.add(cid)
                if not digest:
                    nonvalid += 1
                    continue
                if digest not in cached:
                    model_path = assets / 'models' / (digest + '.json')
                    require(row['model_path'] == 'models/' + model_path.name, 'unexpected model path')
                    payload = model_path.read_bytes()
                    require(sha256(payload).hexdigest() == digest, 'model hash differs: ' + cid)
                    cached[digest] = bound_model(json.loads(payload))
                bound, upper, route = cached[digest]
                jobs, ops = int(row['part_type_counts']), int(row['operations_per_part'])
                require(route == (ops,) * jobs, 'generator route disagrees with index: ' + cid)
                counts[bound] += 1
                upper_counts[upper] += 1
                groups[(int(row['machine_counts']), jobs, ops, int(row['wip_bounds']), bound)] += 1
                table.writerow((cid, digest, row['machine_counts'], jobs, ops, row['wip_bounds'], bound, upper,
                                *(int(depth < bound) for depth in DEPTHS)))
    require(sum(counts.values()) == 107520 and nonvalid == 35840 and len(cached) == 85024,
            'frozen domain cardinality differs')
    table_path = output / 'depth_by_configuration.csv.gz'
    staging.replace(table_path)
    report = {
        'config_index_sha256': INDEX_SHA,
        'distinct_model_bytes_verified': len(cached),
        'valid_configurations': sum(counts.values()),
        'invalid_configurations': nonvalid,
        'historical_request_bounds': check_requests(archive),
        'count_by_bound': dict(sorted(counts.items())),
        'count_by_completion_upper_bound': dict(sorted(upper_counts.items())),
        'insufficient': {f'B{i}': {'depth': depth, 'configurations': sum(
            n for bound, n in counts.items() if bound > depth)} for i, depth in enumerate(DEPTHS)},
        'by_structure': [{'machines': m, 'parts': j, 'operations_per_part': o, 'wip': w,
                          'minimum_firings': bound, 'configurations': n}
                         for (m, j, o, w, bound), n in sorted(groups.items())],
        'per_configuration_sha256': sha256(table_path.read_bytes()).hexdigest(),
    }
    (output / 'depth_summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'by_structure'}, indent=2))


if __name__ == '__main__':
    assets, historical, output = map(Path, sys.argv[1:])
    output.mkdir(exist_ok=True, parents=True)
    analyze(assets, historical, output)
