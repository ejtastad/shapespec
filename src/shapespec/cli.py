"""shapespec: build a 3D part, check it against a spec, and preview it, in few tokens.

usage: shapespec FILE [--spec SPEC] [--look [PNG]] [options]

FILE is model code (.scad for OpenSCAD; .py for build123d or CadQuery), which is built to an
STL first, or a mesh (.stl, .3mf, .obj). shapespec prints one line about the part, then any
spec checks that failed. Exit status: 0 all good, 1 a check failed, 2 the build or input failed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import __version__, build, geometry, meshio, render
from . import spec as specmod

SPEC_HELP = """\
spec: what the request asks for, written before you model. TOML, a file or inline with ';'
between entries. Every key is optional; mm, Z up.
  size = [52, 52, 8]                   X Y Z extent (±1 % or 0.3 mm; size_tol = 0.02)
  volume = "pi*26**2*8"                mm³: number, formula or [low, high] (±3 %; volume_tol)
  holes = 1                            through-holes and handles: a tube 1, a mug 1, a plate with 4 bolt holes 4
  pieces = 1                           separate solids (default 1)
  solid = [[15, 0, 4]]                 points that must be inside the part (on its surface counts)
  empty = [[0, 0, 4]]                  points that must be outside it
  ring = [{r = 24, z = 4, gaps = 24}]  empty stretches around a circle about the Z axis: teeth, slots,
                                       spokes (centre = [x, y] to move it)
  line = [{from = [10, 0, 0], to = [10, 0, 32], runs = 5}]   solid stretches along a line: coils,
                                       ribs, layers (runs = [5, 6] for a range)
  anchor = "box"                       place points and rings from the part's box: X, Y from its
                                       centre, Z from its bottom
  watertight = false                   don't require a closed surface
tips: put test points mid-feature, 1 mm or more from any surface (a failed point says how far
  it is); when the part builds on an input file, run shapespec on that file first, since its
  holes count too; a check that fails on a correct-looking part may be a wrong spec.
example: shapespec gear.scad -s 'size=[52,52,8]; holes=1; ring=[{r=24,z=4,gaps=24}]' --look
"""


def summary(name: str, m: geometry.Measure) -> str:
    f = specmod.fmt
    parts = [
        f"{name}: {f(float(m.size[0]))} × {f(float(m.size[1]))} × {f(float(m.size[2]))} mm"
        f" (X {f(float(m.lo[0]))} to {f(float(m.hi[0]))}, Y {f(float(m.lo[1]))} to {f(float(m.hi[1]))},"
        f" Z {f(float(m.lo[2]))} to {f(float(m.hi[2]))})",
        f"volume {m.volume:,.0f} mm³" if m.volume >= 100 else f"volume {m.volume:.2f} mm³",
    ]
    if m.watertight:
        parts.append("watertight")
    else:
        bits = [f"{m.open_edges} open edges" if m.open_edges else "", f"{m.shared_edges} edges shared by 3+ faces" if m.shared_edges else ""]
        parts.append("NOT watertight (" + ", ".join(b for b in bits if b) + ")")
    if m.inverted:
        parts.append("faces point inward")
    parts.append(f"{m.pieces} piece" + ("s" if m.pieces != 1 else ""))
    if m.holes is not None:
        parts.append(f"{m.holes} hole" + ("s" if m.holes != 1 else ""))
    parts.append(f"{m.triangles:,} triangles")
    return "; ".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="shapespec", description=__doc__.split("\n\n")[0],
                                 epilog=SPEC_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", help="model code (.scad, .py) or mesh (.stl, .3mf, .obj)")
    ap.add_argument("-s", "--spec", help="what the part must be: TOML file or inline (see below)")
    ap.add_argument("-o", "--out", help="where to write the built STL (default: FILE with .stl)")
    ap.add_argument("--look", nargs="?", const="", metavar="PNG",
                    help="also save a preview image (default: FILE with .png); views share one scale")
    ap.add_argument("--views", default=",".join(render.DEFAULT_VIEWS),
                    help=f"views for --look, from {', '.join(render.VIEWS)} (default %(default)s)")
    ap.add_argument("--px", type=int, default=256, help="pixels per view for --look (default %(default)s)")
    ap.add_argument("-v", "--verbose", action="store_true", help="list passing checks too")
    ap.add_argument("--json", action="store_true", help="print JSON instead of text")
    ap.add_argument("--timeout", type=float, default=300, help="build time limit, seconds (default %(default)s)")
    ap.add_argument("--version", action="version", version=f"shapespec {__version__}")
    a = ap.parse_args(argv)
    out: dict = {}
    lines: list[str] = []

    def fail(msg: str, code: int = 2) -> int:
        if a.json:
            out["error"] = msg
            print(json.dumps(out))
        else:
            print("\n".join(lines + [msg]))
        return code

    src = Path(a.file)
    if not a.file or src.is_dir():
        return fail(f"{a.file or 'FILE'}: give a model or mesh file, not a folder")
    try:
        spec = specmod.load(a.spec) if a.spec else None
    except specmod.SpecError as e:
        return fail(f"spec error: {e}")

    if src.suffix.lower() in (".scad", ".py"):
        mesh_path = Path(a.out) if a.out else src.with_suffix(".stl")
        try:
            b = build.build(src, mesh_path, timeout=a.timeout)
        except build.BuildError as e:
            return fail(f"build failed: {src.name}\n{e}")
        out["built"] = {"path": str(mesh_path), "seconds": round(b.seconds, 1), "warnings": b.warnings}
        lines.append(f"built {mesh_path} in {b.seconds:.1f} s")
        lines += [f"  {w}" for w in b.warnings]
    else:
        mesh_path = src

    try:
        tris = meshio.load(mesh_path)
    except (OSError, ValueError) as e:
        return fail(f"cannot read {mesh_path}: {e}")
    if len(tris) == 0:
        return fail(f"{mesh_path}: no triangles")
    m = geometry.measure(tris)
    lines.append(summary(mesh_path.name, m))
    out["part"] = {
        "path": str(mesh_path), "size": [round(float(v), 3) for v in m.size], "min": [round(float(v), 3) for v in m.lo],
        "max": [round(float(v), 3) for v in m.hi], "volume": round(m.volume, 2), "area": round(m.area, 2),
        "watertight": m.watertight, "open_edges": m.open_edges, "shared_edges": m.shared_edges,
        "inverted": m.inverted, "pieces": m.pieces, "holes": m.holes, "triangles": m.triangles,
    }

    code = 0
    if spec is not None:
        try:
            checks = specmod.check(spec, tris, m)
        except (specmod.SpecError, KeyError, TypeError, ValueError) as e:
            return fail(f"spec error: {e}")
        bad = [c for c in checks if not c.ok]
        code = 1 if bad else 0
        lines.append(f"spec: all {len(checks)} checks ok" if not bad else f"spec: {len(bad)} of {len(checks)} checks FAILED")
        lines += [c.line() for c in (checks if a.verbose else bad)]
        out["spec"] = {"ok": not bad, "checks": [
            {"check": c.name, "ok": c.ok, "got": c.got, "want": c.want} for c in checks]}

    if a.look is not None:
        png = Path(a.look) if a.look else src.with_suffix(".png")
        try:
            img = render.preview(tris, [v.strip() for v in a.views.split(",") if v.strip()], size=a.px)
        except ValueError as e:
            return fail(str(e))
        render.save_png(img, png)
        h, w, _ = img.shape
        tok = render.image_tokens(w, h)
        lines.append(f"look: {png} ({w} × {h} px, about {tok:,} tokens to view)")
        out["look"] = {"path": str(png), "width": w, "height": h, "tokens": tok}

    if a.json:
        print(json.dumps(out, default=_jsonable))
    else:
        print("\n".join(lines))
    return code


def _jsonable(x):
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


if __name__ == "__main__":
    sys.exit(main())
