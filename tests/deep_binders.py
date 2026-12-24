"""Generate positive and negative checks around the 16-bit range boundary."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def generate(path, depth, index, expect_type):
    # The outer binder holds Prop, every inner binder holds Type.
    # An off-by-one lookup changes the inferred type of the entire value.
    header = (Path(__file__).parent / 'good/fast-ok-far-var.ndjson').open().readline()
    with path.open('w') as stream:
        stream.write(header)
        def emit(obj):
            print(json.dumps(obj, separators=(',', ':'), sort_keys=True), file=stream)

        emit({'in': 1, 'str': {'pre': 0, 'str': 'deep'}})
        emit({'il': 1, 'succ': 0})
        emit({'il': 2, 'succ': 1})
        for i in range(3):
            emit({'ie': i, 'sort': i})
        emit({'ie': 3, 'bvar': index})
        for i in range(depth):
            v = int(i != depth - 1)
            stream.write('{"ie":%d,"letE":{"body":%d,"name":0,"nondep":false,"type":%d,"value":%d}}\n'
                         % (4 + i, 3 + i, v + 1, v))
        emit({'def': {'all': [1], 'hints': 'abbrev', 'levelParams': [], 'name': 1,
                      'safety': 'safe', 'type': expect_type, 'value': depth + 3}})


def main(command):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'deep.ndjson'
        for depth in (65534, 65535, 65536, 65537, 71500):
            for index, ty, expected in ((depth - 1, 1, 0), (depth - 1, 2, 1),
                                        (depth - 2, 2, 0), (depth, 1, 1)):
                generate(path, depth, index, ty)
                result = subprocess.run([*command, str(path)], capture_output=True, timeout=60)
                if result.returncode != expected:
                    raise SystemExit(f'{depth=} {index=} {ty=} expected {expected}, '
                                     f'got {result.returncode} {result.stderr[:250]}')
        print('20 deep binder checks passed')


if __name__ == '__main__':
    main(sys.argv[1:] or ['./run'])
