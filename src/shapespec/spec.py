"""A spec: what a part must be, written from the request, and checking a mesh against it.

A spec is TOML, in a file or inline with `;` between entries:

    size = [52, 52, 8]                  # X Y Z in mm (default tolerance: 1 % or 0.3 mm)
    volume = "pi*26**2*8"               # mm³: a number, a formula, or [low, high] (default ±3 %)
    holes = 1                           # through-holes and handles (the surface's genus)
    pieces = 1                          # separate solids (default 1)
    solid = [[15, 0, 4]]                # points that must be inside the part
    empty = [[0, 0, 4]]                 # points that must be outside it
    ring = [{r = 24, z = 4, gaps = 24}] # empty stretches around a circle about the Z axis
    line = [{from = [10, 0, 0], to = [10, 0, 32], runs = 5}]  # solid stretches along a line

Points are in the model's own coordinates. With `anchor = "box"` they are measured from the
part's bounding box instead (X and Y from its centre, Z from its bottom), and rings are centred
on it too. Tolerances: `size_tol` and `volume_tol` (fractions). Watertightness is checked unless
`watertight = false`.
"""
from __future__ import annotations

import ast
import math
import operator
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import geometry

KEYS = {"size", "size_tol", "volume", "volume_tol", "holes", "pieces", "solid", "empty", "ring", "line",
        "anchor", "watertight"}
_MATH = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}


class SpecError(ValueError):
    pass


@dataclass
class Check:
    name: str
    ok: bool
    got: Any
    want: Any

    def line(self) -> str:
        return f"{'ok  ' if self.ok else 'FAIL'} {self.name}: {fmt(self.got)}" + ("" if self.ok else f" (want {fmt(self.want)})")


def fmt(x) -> str:
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return f"{x:,.2f}".rstrip("0").rstrip(".") if abs(x) < 1e5 else f"{x:,.0f}"
    if isinstance(x, (list, tuple)):
        return " × ".join(fmt(v) for v in x) if all(isinstance(v, (int, float)) for v in x) else str(x)
    return str(x)


def load(arg: str | Path) -> dict:
    """A spec from a TOML file, or from inline TOML with `;` between entries."""
    text = str(arg)
    path = Path(text)
    body = path.read_text() if "=" not in text and path.exists() else text.replace(";", "\n")
    try:
        spec = tomllib.loads(body)
    except tomllib.TOMLDecodeError as e:
        where = re.search(r"\(at line (\d+), column \d+\)", str(e))
        msg = f"spec is not valid TOML ({re.sub(r' *\(at .*', '', str(e))})"
        lines = body.splitlines()
        if where and 0 < int(where.group(1)) <= len(lines):
            msg += f" in: {lines[int(where.group(1)) - 1].strip()}"
        msg += '. Numbers are bare; write formulas in quotes, such as "24*cos(radians(7.5))".'
        raise SpecError(msg) from None
    unknown = set(spec) - KEYS
    if unknown:
        raise SpecError(f"unknown spec key(s) {', '.join(sorted(unknown))}; known: {', '.join(sorted(KEYS))}")
    return spec


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval(node):
    """Arithmetic on numbers, math constants and math functions only."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and isinstance(_MATH.get(node.id), (int, float)):
        return _MATH[node.id]
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and callable(_MATH.get(node.func.id))
            and not node.keywords):
        return _MATH[node.func.id](*(_eval(a) for a in node.args))
    raise ValueError(f"not allowed: {ast.unparse(node)}")


def number(x) -> float:
    """A number, or a formula such as "pi*5**2*30" (arithmetic and math functions only)."""
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return float(x)
    try:
        return float(_eval(ast.parse(str(x), mode="eval").body))
    except Exception as e:
        raise SpecError(f"cannot read {x!r} as a number or formula: {e}") from None


def check(spec: dict, tris: np.ndarray, m: geometry.Measure | None = None) -> list[Check]:
    m = m or geometry.measure(tris)
    out: list[Check] = []

    if spec.get("watertight", True):
        out.append(Check("watertight", m.watertight, m.watertight, True))

    if "size" in spec:
        want = [number(v) for v in spec["size"]]
        got = [round(float(v), 3) for v in m.size]
        tol = number(spec.get("size_tol", 0.01))
        out.append(Check("size", all(abs(g - w) <= max(0.3, tol * w) for g, w in zip(got, want)), got, want))

    if "volume" in spec:
        v = spec["volume"]
        got = round(m.volume, 1)
        if isinstance(v, list):
            lo, hi = number(v[0]), number(v[1])
            out.append(Check("volume", lo <= m.volume <= hi, got, f"{fmt(lo)} to {fmt(hi)}"))
        else:
            want, tol = number(v), number(spec.get("volume_tol", 0.03))
            out.append(Check("volume", abs(m.volume - want) <= tol * want, got, f"{fmt(want)} ± {tol:.0%}"))

    want_pieces = int(spec.get("pieces", 1))
    out.append(Check("pieces", m.pieces == want_pieces, m.pieces, want_pieces))

    if "holes" in spec:
        out.append(Check("holes", m.holes == int(spec["holes"]), "unknown (not watertight)" if m.holes is None else m.holes,
                         int(spec["holes"])))

    box = spec.get("anchor", "model") == "box"
    origin = np.array([(m.lo[0] + m.hi[0]) / 2, (m.lo[1] + m.hi[1]) / 2, m.lo[2]]) if box else np.zeros(3)

    for key, want_inside in (("solid", True), ("empty", False)):
        pts = [[number(c) for c in p] for p in spec.get(key, [])]
        if pts:
            got = geometry.inside(tris, np.array(pts) + origin)
            for p, g in zip(pts, got):
                out.append(Check(f"{key} at {fmt_point(p)}", bool(g) == want_inside, "solid" if g else "empty",
                                 "solid" if want_inside else "empty"))

    for r in spec.get("ring", []):
        rad, z = number(r["r"]), number(r["z"])
        centre = (origin[0], origin[1]) if box else tuple(number(c) for c in r.get("centre", [0, 0]))
        gaps = geometry.count_gaps(geometry.ring(tris, centre, rad, z + origin[2]))
        out.append(Check(f"ring r={fmt(rad)} z={fmt(z)} gaps", gaps == int(r["gaps"]),
                         "all empty" if gaps is None else gaps, int(r["gaps"])))

    for ln in spec.get("line", []):
        a = np.array([number(c) for c in ln["from"]]) + origin
        b = np.array([number(c) for c in ln["to"]]) + origin
        runs = geometry.line_runs(tris, a, b)
        want = ln["runs"]
        lo, hi = (want, want) if isinstance(want, int) else (int(want[0]), int(want[1]))
        out.append(Check(f"line {fmt_point(ln['from'])} to {fmt_point(ln['to'])} solid runs", lo <= runs <= hi, runs,
                         lo if lo == hi else f"{lo} to {hi}"))
    return out


def fmt_point(p) -> str:
    return "(" + ", ".join(fmt(float(number(c))) for c in p) + ")"
