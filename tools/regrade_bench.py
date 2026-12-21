"""Re-grade cad-token-bench runs with shapespec and list where its verdict differs from the
benchmark's own grader. Usage: regrade_bench.py BENCH_DIR RESULTS_DIR [RESULTS_DIR ...]"""
import json
import sys
import tomllib
from pathlib import Path

from shapespec import geometry, meshio, spec

bench = Path(sys.argv[1])
tasks = {}
for f, _ in (("tasks.toml", "basic"), ("tasks-hard.toml", "hard")):
    for t in tomllib.loads((bench / f).read_text())["task"]:
        tasks[t["id"]] = t


def to_spec(t):
    s = {"anchor": "box"}
    for k in ("size", "size_tol", "volume", "volume_tol", "holes", "ring", "line"):
        if k in t:
            s[k] = t[k]
    if "volume_range" in t:
        s["volume"] = t["volume_range"]
    if "shells" in t:
        s["pieces"] = t["shells"]
    if "inside" in t:
        s["solid"] = t["inside"]
    if "outside" in t:
        s["empty"] = t["outside"]
    return s


diff = n = 0
for rd in sys.argv[2:]:
    for f in sorted(Path(rd).glob("runs/*/*/*/run.json")):
        r = json.loads(f.read_text())
        work = f.parent / "work"
        where = r.get("part")
        if where == "/work/part.stl":
            stl = work / "part.stl"
        elif where == "returned in a tool result":
            stl = work / "part-returned-by-tool.stl"
        elif where:
            stl = max(work.rglob("*.stl"), key=lambda q: q.stat().st_mtime)
        else:
            continue
        n += 1
        tris = meshio.load(stl)
        checks = spec.check(to_spec(tasks[r["task"]]), tris)
        ok = all(c.ok for c in checks)
        if ok != r["pass"]:
            diff += 1
            print(f"{Path(rd).name[-11:]} {r['contestant']} {r['task']} r{r['rep']}: bench {'pass' if r['pass'] else 'FAIL'}, "
                  f"shapespec {'pass' if ok else 'FAIL'}; bench failed {[c['check'] for c in r['failed']]}; "
                  f"shapespec failed {[c.line() for c in checks if not c.ok]}")
print(f"{n} parts re-graded, {diff} verdicts differ")
