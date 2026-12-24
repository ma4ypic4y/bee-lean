#!/usr/bin/env python3
"""Exercise partial recursors with the Arena rec-k-partial-eta export.

Run python3 tests/partial_rec.py INPUT ./run on the unmodified export.
Every theorem concludes an equality of functions returning Nat.
Replacing the minor premise with Nat.zero is well typed but breaks
the equality for a function returning a nonzero natural number.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    source = Path(sys.argv[1]).read_bytes()
    checker = sys.argv[2:] or ['./run']
    # Keep syntax identical across the positive and negative variants,
    # including the renamed declarations. Use a single input path.
    lines = source.splitlines(keepends=True)
    by_id = {obj['ie']: i for i, line in enumerate(lines) if 'ie' in (obj := json.loads(line))}
    if json.loads(lines[by_id[46]]).get('const') != {'name': 16, 'us': []}:
        raise ValueError('expected Nat.zero at expression 46')
    cases = [(108, 107), (123, 122), (165, 164), (257, 256)]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'declarations.ndjson'

        def check(data, expected):
            path.write_bytes(data)
            p = subprocess.run([*checker, str(path)], capture_output=True, timeout=60)
            if p.returncode != expected or b'AUDIT:' in p.stderr:
                raise RuntimeError(f'expected exit {expected}, got {p.returncode}, {p.stderr[-500:]!r}')

        for named in [True, False]:
            rows = lines.copy()
            if not named:
                for n in range(1, 5):
                    old = b'"str":"t%d"' % n
                    new = b'"str":"q%d"' % n
                    if sum(line.count(old) for line in rows) != 1:
                        raise ValueError(f'expected declaration t{n}')
                    rows = [line.replace(old, new) for line in rows]
            check(b''.join(rows), 0)
            for expr, old in cases:
                copy = rows.copy()
                index = by_id[expr]
                node = json.loads(copy[index])
                if node['app']['arg'] != old:
                    raise ValueError(f'wrong premise at expression {expr}')
                node['app']['arg'] = 46
                copy[index] = (json.dumps(node, separators=(',', ':')) + '\n').encode()
                check(b''.join(copy), 1)
    print('10 partial recursor checks passed')


if __name__ == '__main__':
    main()
