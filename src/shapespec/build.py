"""Building a mesh from model code: OpenSCAD (.scad) or build123d / CadQuery (.py).

Errors come back short: only OpenSCAD's ERROR and WARNING lines, or the end of a Python
traceback, so they cost few tokens.

Programs come from $SHAPESPEC_OPENSCAD (default `openscad`) and $SHAPESPEC_PYTHON (default
the Python running shapespec).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

# Runs a .py model, then exports what it made. A script may export the part itself to the path
# in $SHAPESPEC_OUT (also its first argument); otherwise the shape in `part`, `result` or `model`, or the last
# build123d or CadQuery shape it created, is exported.
PY_RUNNER = r'''
import os, runpy, sys
src, out = sys.argv[1], sys.argv[2]
os.environ["SHAPESPEC_OUT"] = out
sys.argv = [src, out]
g = runpy.run_path(src, run_name="__main__")
if os.path.exists(out) and os.path.getsize(out) > 84:
    sys.exit(0)

def as_shape(v):
    try:
        import build123d as bd
    except ImportError:
        bd = None
    if bd is not None:
        if isinstance(v, (bd.BuildPart, bd.BuildSketch, bd.BuildLine)):
            v = v.part if isinstance(v, bd.BuildPart) else None
        if isinstance(v, bd.Shape):
            return ("b123d", v)
    try:
        import cadquery as cq
    except ImportError:
        cq = None
    if cq is not None:
        if isinstance(v, cq.Workplane):
            v = v.val() if len(v.vals()) == 1 else cq.Compound.makeCompound(v.vals())
        if isinstance(v, cq.Shape):
            return ("cq", v)
    return None

found = None
for name in ("part", "result", "model"):
    if name in g and as_shape(g[name]):
        found = as_shape(g[name]); break
if found is None:
    for name, v in reversed(list(g.items())):
        if not name.startswith("_") and as_shape(v):
            found = as_shape(v); break
if found is None:
    sys.exit("shapespec: the script made no shape. Name it `part`, or export an STL to $SHAPESPEC_OUT.")
kind, shape = found
tol, ang = float(os.environ.get("SHAPESPEC_TOL", "0.01")), float(os.environ.get("SHAPESPEC_ANGLE", "0.1"))
if kind == "b123d":
    import build123d as bd
    bd.export_stl(shape, out, tolerance=tol, angular_tolerance=ang)
else:
    import cadquery as cq
    cq.exporters.export(shape, out, tolerance=tol, angularTolerance=ang)
'''


class BuildError(RuntimeError):
    pass


@dataclass
class Built:
    path: Path
    seconds: float
    warnings: list[str]


def build(src: str | Path, out: str | Path, timeout: float = 300) -> Built:
    import time

    src, out = Path(src).resolve(), Path(out).resolve()  # the build runs in the model's folder
    if not src.exists():
        raise BuildError(f"{src}: no such file")
    if out.exists():
        out.unlink()
    out.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    suffix = src.suffix.lower()
    if suffix == ".scad":
        exe = os.environ.get("SHAPESPEC_OPENSCAD") or shutil.which("openscad")
        if not exe:
            raise BuildError("OpenSCAD is not installed (set $SHAPESPEC_OPENSCAD to its path)")
        cmd = [exe, "-o", str(out), str(src)]
    elif suffix == ".py":
        exe = os.environ.get("SHAPESPEC_PYTHON") or sys.executable
        cmd = [exe, "-c", PY_RUNNER, str(src), str(out)]
    else:
        raise BuildError(f"{src}: can build .scad (OpenSCAD) or .py (build123d, CadQuery) files")
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=src.parent or None)
    except subprocess.TimeoutExpired:
        raise BuildError(f"stopped after {timeout:g} s") from None
    seconds = time.monotonic() - start
    log = (p.stdout or "") + (p.stderr or "")
    if suffix == ".scad":
        lines = [ln.strip() for ln in log.splitlines() if re.match(r"\s*(ERROR|WARNING|TRACE)", ln)]
        empty = "top level object is empty" in log
        flat = "top level object is not a 3D object" in log
        if empty or flat:
            why = "the model is empty: nothing is drawn at the top level" if empty else "the model is 2D: extrude it"
            raise BuildError("\n".join([why] + lines[:8]))
        if p.returncode or not out.exists():
            raise BuildError("\n".join(lines[:12]) or _tail(log))
        warnings = [ln for ln in lines if ln.startswith("WARNING")]
    else:
        if p.returncode or not out.exists():
            raise BuildError(_python_error(log, src))
        warnings = []
    return Built(out, seconds, warnings[:6])


def _tail(log: str, n: int = 12) -> str:
    return "\n".join(log.strip().splitlines()[-n:])


def _python_error(log: str, src: Path) -> str:
    """The traceback's frames in the user's file and the error itself."""
    lines = log.strip().splitlines()
    if "Traceback" not in log:
        return _tail(log, 8)
    start = max(i for i, ln in enumerate(lines) if ln.startswith("Traceback"))
    tb = lines[start + 1 :]
    keep, i = [], 0
    while i < len(tb):
        ln = tb[i]
        if ln.startswith('  File "'):
            if str(src.name) in ln:
                keep.append(ln.strip())
                if i + 1 < len(tb) and tb[i + 1].startswith("    "):
                    keep.append("  " + tb[i + 1].strip())
            i += 1
            continue
        if not ln.startswith(" "):
            keep.append(ln)
        i += 1
    return "\n".join(keep[-10:]) or _tail(log, 8)
