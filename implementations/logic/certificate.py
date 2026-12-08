"""Independent concrete witness checker for the portable logical TPN dialect.

This checker deliberately imports no subject engine code. It validates only a
pair of concrete first-completion executions; graph exhaustion and positive
certificates remain outside its supported proof language.
"""
from fractions import Fraction


def _fraction(value):
    if type(value) not in (int, str):
        raise ValueError('rational must be an integer or string')
    return Fraction(value)


def check_zero(document, witness):
    """Return (valid, reason); evidence is checked against the supplied input."""
    try:
        model, task, domain = document['model'], document['task'], document['domain']
        if task['external_completion_time'] is not True:
            return False, 'external completion time unavailable'
        horizon, limit = _fraction(domain['H']), domain['L']
        if horizon <= 0 or type(limit) is not int or limit < 0:
            return False, 'invalid domain'
        transitions = model['transitions']
        by_id = {t['id']: t for t in transitions}
        if len(by_id) != len(transitions):
            return False, 'duplicate transition'
        for key in ('fault_transitions', 'completion_transitions'):
            ids = task[key]
            if (not isinstance(ids, list) or any(not isinstance(x, str) for x in ids)
                    or len(set(ids)) != len(ids)):
                return False, 'invalid transition set: ' + key
        faults, completion = set(task['fault_transitions']), set(task['completion_transitions'])
        if not faults <= by_id.keys() or not completion <= by_id.keys():
            return False, 'unknown task transition'
        if any(by_id[t]['label'] is not None for t in faults):
            return False, 'observable fault'
        def marking(m):
            if not isinstance(m, dict) or any(not isinstance(k, str) or not k or type(v) is not int or v < 0 for k, v in m.items()):
                raise ValueError('invalid marking')
            return {k: v for k, v in m.items() if v}
        initial = marking(model['initial'])
        complete = [marking(m) for m in task['completion_markings']]
        if not complete or initial in complete:
            return False, 'invalid initial completion boundary'
        def enabled(mark, tr):
            return all(mark.get(p, 0) >= count for p, count in tr['pre'].items())
        for tr in transitions:
            if not isinstance(tr['id'], str) or not tr['id'] or (tr['label'] is not None and (not isinstance(tr['label'], str) or not tr['label'])):
                raise ValueError('invalid identifier or label')
            for arc in (tr['pre'], tr['post']):
                if not isinstance(arc, dict) or any(not isinstance(k, str) or not k or type(v) is not int or v <= 0 for k, v in arc.items()):
                    raise ValueError('invalid arc')
            lo = _fraction(tr['earliest'])
            hi = None if tr['latest'] is None else _fraction(tr['latest'])
            if lo < 0 or (hi is not None and hi < lo):
                raise ValueError('invalid interval')
        runs = witness['runs']
        if not isinstance(runs, list) or len(runs) != 2:
            return False, 'two runs required'
        common = _fraction(witness['common_time'])
        observations = []
        for run in runs:
            sequence, times = run['sequence'], run['firing_times']
            if not sequence or len(sequence) != len(times):
                return False, 'invalid run length'
            mark = dict(initial)
            clocks = {t['id']: Fraction(0) for t in transitions if enabled(mark, t)}
            previous, word, faulty = Fraction(0), [], False
            for index, (ident, raw) in enumerate(zip(sequence, times)):
                now = _fraction(raw)
                if ident not in clocks or now < previous or now > horizon:
                    return False, 'invalid firing or time'
                for t in transitions:
                    if t['id'] in clocks and t['latest'] is not None and now - clocks[t['id']] > _fraction(t['latest']):
                        return False, 'latest bound violated'
                tr = by_id[ident]
                if now - clocks[ident] < _fraction(tr['earliest']):
                    return False, 'earliest bound violated'
                middle = dict(mark)
                for p, count in tr['pre'].items():
                    middle[p] -= count
                    if middle[p] == 0:
                        del middle[p]
                after = dict(middle)
                for p, count in tr['post'].items():
                    after[p] = after.get(p, 0) + count
                final = index == len(sequence) - 1
                if (after in complete) != final or (ident in completion) != final:
                    return False, 'first-completion boundary violated'
                if tr['label'] is not None:
                    word.append(tr['label'])
                faulty |= ident in faults
                clocks = {t['id']: (clocks[t['id']] if t['id'] != ident and t['id'] in clocks and enabled(middle, t) else now)
                          for t in transitions if enabled(after, t)}
                mark, previous = after, now
            if previous != common or len(word) > limit or word != run['word'] or faulty != run['fault']:
                return False, 'observation or classification mismatch'
            observations.append((word, faulty))
        if observations[0][0] != observations[1][0] or observations[0][1] == observations[1][1]:
            return False, 'pair is not normal/fault same-word'
        # Global task-boundary validity is a separate obligation.
        return True, 'concrete pair valid; global task-boundary proof remains required'
    except (KeyError, TypeError, ValueError, ZeroDivisionError, IndexError) as exc:
        return False, 'malformed evidence: ' + str(exc)
