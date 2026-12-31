"""Check a small arithmetic theorem with alternate spellings of max(1, u).

Run with python3 tests/prelude_levels.py [./run]; lean and leanexport must be in PATH.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def check(program, directory):
    source = directory / "Small.lean"
    source.write_text("theorem natPowSmall : 2 ^ 10 % 3 = 1 := by decide +kernel\n")
    subprocess.run(["lean", "-o", "Small.olean", source.name], cwd=directory, check=True)
    env = dict(os.environ, LEAN_PATH=os.pathsep.join(filter(None, [str(directory), os.getenv("LEAN_PATH")])))
    export = subprocess.check_output(["leanexport", "Small", "--", "natPowSmall"], cwd=directory, env=env)
    lines = export.splitlines(keepends=True)
    rows = list(map(json.loads, lines))
    one = next(row["il"] for row in rows if row.get("succ") == 0)
    params = {row["il"] for row in rows if "param" in row}
    targets = [(i, row["il"], u) for i, row in enumerate(rows)
               for u in row.get("max", []) if one in row["max"] and u in params]
    assert targets, "the export does not contain max(1, u)"

    fixture = directory / "small.ndjson"
    # imax(u, 1) is max(u, 1); imax(1, u) differs at u = 0.
    for op, reverse, good in [("max", False, True), ("max", True, True),
                               ("imax", True, True), ("imax", False, False)]:
        for i, level, u in targets:
            row = {"il": level, op: [u, one] if reverse else [one, u]}
            lines[i] = json.dumps(row, separators=(",", ":")).encode() + b"\n"
        fixture.write_bytes(b"".join(lines))
        result = subprocess.run([program, fixture], stderr=subprocess.PIPE, text=True)
        expected = (0,) if good else (1, 2)
        assert result.returncode in expected, (op, reverse, result.returncode, result.stderr)


if __name__ == "__main__":
    program = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "run").resolve()
    with TemporaryDirectory() as tmp:
        check(program, Path(tmp))
