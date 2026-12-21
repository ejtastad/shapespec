"""Exact test shapes, built directly as triangles (no CAD program needed)."""
from __future__ import annotations

import numpy as np


def _wall(a: np.ndarray, b: np.ndarray, z0: float, z1: float) -> list:
    """Side wall along a closed loop; outward to the right of the loop's direction."""
    out = []
    n = len(a)
    for i in range(n):
        j = (i + 1) % n
        b0, b1 = np.r_[a[i], z0], np.r_[a[j], z0]
        t0, t1 = np.r_[a[i], z1], np.r_[a[j], z1]
        out += [[b0, b1, t1], [b0, t1, t0]]
    return out


def prism(outline, z0: float = 0.0, z1: float = 1.0, hole=None) -> np.ndarray:
    """A polygon (counter-clockwise, star-shaped about the origin) extruded from z0 to z1;
    with `hole` (same number of points, counter-clockwise) it is a ring."""
    p = np.asarray(outline, float)
    n = len(p)
    tris = _wall(p, None, z0, z1)
    if hole is None:
        for z, up in ((z1, True), (z0, False)):
            c = np.array([0.0, 0.0, z])
            for i in range(n):
                a, b = np.r_[p[i], z], np.r_[p[(i + 1) % n], z]
                tris.append([c, a, b] if up else [c, b, a])
    else:
        h = np.asarray(hole, float)
        tris += [t[::-1] for t in _wall(h, None, z0, z1)]
        for z, up in ((z1, True), (z0, False)):
            for i in range(n):
                j = (i + 1) % n
                o0, o1, i0, i1 = (np.r_[q, z] for q in (p[i], p[j], h[i], h[j]))
                pair = [[o0, o1, i1], [o0, i1, i0]]
                tris += pair if up else [t[::-1] for t in pair]
    return np.array(tris, float)


def circle(r: float, n: int = 64) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([r * np.cos(a), r * np.sin(a)], axis=1)


def rect(w: float, d: float) -> np.ndarray:
    return np.array([[-w / 2, -d / 2], [w / 2, -d / 2], [w / 2, d / 2], [-w / 2, d / 2]])


def box(w: float, d: float, h: float, at=(0.0, 0.0, 0.0)) -> np.ndarray:
    return prism(rect(w, d), 0, h) + np.asarray(at, float)


def tube(r_out: float, r_in: float, h: float, n: int = 64) -> np.ndarray:
    return prism(circle(r_out, n), 0, h, hole=circle(r_in, n))


def star(teeth: int, r_tip: float, r_root: float, h: float) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, 2 * teeth, endpoint=False)
    r = np.where(np.arange(2 * teeth) % 2 == 0, r_tip, r_root)
    return prism(np.stack([r * np.cos(a), r * np.sin(a)], axis=1), 0, h)
