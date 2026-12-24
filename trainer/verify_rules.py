"""Cross-check `trainer/maxi_rules.py` against `shared/rules.js` via Node.js."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from maxi_rules import build_maxi_tables


def find_node() -> str:
    found = shutil.which("node")
    if found:
        return found
    default_win = Path(r"C:\Program Files\nodejs\node.exe")
    if default_win.exists():
        return str(default_win)
    raise FileNotFoundError("Could not locate node executable.")


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    node_exe = find_node()
    js = (
        "const { buildRules } = require('./shared/rules.js');"
        "const r = buildRules('maxi');"
        "process.stdout.write(JSON.stringify({ nRolls: r.nRolls, nCells: r.nCells, counts: r.counts, score: r.score }));"
    )
    out = subprocess.check_output([node_exe, "-e", js], cwd=str(repo_root), text=True)
    ref = json.loads(out)

    tables = build_maxi_tables()
    assert tables.n_rolls == ref["nRolls"] == 462, f"nRolls mismatch: {tables.n_rolls} vs {ref['nRolls']}"
    assert tables.score.shape == (462, 20)

    for r in range(462):
        py_c = [int(x) for x in tables.roll_counts[r]]
        js_c = ref["counts"][r]
        assert py_c == js_c, f"Count mismatch at roll {r}: py={py_c} vs js={js_c}"
        for c in range(20):
            py_s = int(tables.score[r, c])
            js_s = ref["score"][r][c]
            assert py_s == js_s, f"Score mismatch at roll {r} ({py_c}) cell {c}: py={py_s} vs js={js_s}"

    print(
        f"VERIFIED 100% parity with shared/rules.js! "
        f"(rolls={tables.n_rolls}, holds={tables.n_holds}, "
        f"unique_outcomes={tables.n_outcomes}, max_holds_per_roll={tables.max_holds_per_roll})"
    )


if __name__ == "__main__":
    main()
