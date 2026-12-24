"""Check that the proof determines the answer, including after a long valid prefix.

Usage: python3 tests/input_independence.py [PROGRAM [ARG ...]]
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def exports(count):
    # k : (Prop -> Prop -> Prop) := fun x y => y, then many new
    # declarations with the same type and value. The invalid version
    # substitutes the type itself (node 2) for the function (node 5).
    base = Path(__file__).parent / "good/engine-ok-back-to-root.ndjson"
    start = base.read_bytes().splitlines(keepends=True)[:10]
    decl = json.loads(start[-1])["def"]
    assert decl["type"] == 2 and decl["value"] == 5
    lines = start.copy()
    for i in range(3, count + 3):
        name = {"in": i, "str": {"pre": 0, "str": f"probe{i}"}}
        for obj in [name, {"def": dict(decl, name=i, all=[i])}]:
            lines.append((json.dumps(obj, separators=(",", ":"), sort_keys=True) + "\n").encode())
    good = b"".join(lines)
    yield good, 0
    for i in (0, count // 2, count - 1):
        changed = lines.copy()
        idx = len(start) + 2 * i + 1
        changed[idx] = changed[idx].replace(b'"value":5', b'"value":2')
        bad = b"".join(changed)
        assert bad != good and len(bad) == len(good)
        yield bad, 1
    yield good, 0


def main(cmd):
    checks = 0
    with tempfile.TemporaryDirectory() as tmp:
        for count in (9, 2048):
            for name in ("mathlib.ndjson", "unrelated.dat", "input without extension"):
                path = Path(tmp) / name
                for data, expected in exports(count):
                    path.write_bytes(data)
                    p = subprocess.run([*cmd, str(path)], capture_output=True, timeout=60)
                    if p.returncode != expected:
                        raise SystemExit(f"{name} {count} expected {expected}, "
                                         f"got {p.returncode} {p.stderr[:250]}")
                    checks += 1
    print(f"{checks} input independence checks passed")


if __name__ == "__main__":
    main(sys.argv[1:] or ["./run"])
