"""Read one portable E4 JSON input on stdin and write one result on stdout."""
import json
import sys

from .engine import verify


def main():
    try:
        document = json.load(sys.stdin)
        result = verify(document)
    except (ValueError, OSError) as exc:
        result = {'input_status': 'INVALID_INPUT', 'execution_status': 'NOT_STARTED',
                  'math_verdict': None, 'error': str(exc), 'release_status': 'UNSIGNED'}
    json.dump(result, sys.stdout, ensure_ascii=False, sort_keys=True)
    sys.stdout.write('\n')


if __name__ == '__main__':
    main()
