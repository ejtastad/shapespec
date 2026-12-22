"""Measuring a triangle mesh: size, volume, watertightness, pieces, holes, and what is inside.

`holes` is the surface's genus: through-holes and handles (a tube has 1, a plate with four
bolt holes has 4, a mug has 1). It is counted only for a watertight mesh.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WELD = 1e-4  # mm: vertices closer than this are one vertex


@dataclass
class Measure:
    triangles: int
    lo: np.ndarray
    hi: np.ndarray
    volume: float
    area: float
    watertight: bool
    inverted: bool  # the surface faces inward (negative volume)
    open_edges: int  # edges with one triangle: gaps in the surface
    shared_edges: int  # edges with three or more triangles
    pieces: int
    holes: int | None

    @property
    def size(self) -> np.ndarray:
        return self.hi - self.lo


def _unique_rows(keys: np.ndarray) -> np.ndarray:
    """Row ids such that equal integer rows share an id (np.unique's inverse, but faster)."""
    k = keys - keys.min(axis=0)
    span = k.max(axis=0) + 1
    if float(np.prod(span.astype(float))) < 2**62:  # pack each row into one integer
        packed = (k[:, 0] * span[1] + k[:, 1]) * span[2] + k[:, 2]
        return np.unique(packed, return_inverse=True)[1].ravel()
    order = np.lexsort(k.T[::-1])
    srt = k[order]
    new = np.r_[True, np.any(srt[1:] != srt[:-1], axis=1)]
    inv = np.empty(len(k), np.int64)
    inv[order] = np.cumsum(new) - 1
    return inv


def _components(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Component label of each of n nodes joined by edges a-b (hooking and pointer jumping)."""
    label = np.arange(n)
    while True:
        la, lb = label[a], label[b]
        differ = la != lb
        if not differ.any():
            return label
        lo, hi = np.minimum(la, lb)[differ], np.maximum(la, lb)[differ]
        np.minimum.at(label, hi, lo)
        while True:
            nxt = label[label]
            if np.array_equal(nxt, label):
                break
            label = nxt


def measure(tris: np.ndarray) -> Measure:
    verts = tris.reshape(-1, 3)
    idx = _unique_rows(np.round(verts / WELD).astype(np.int64)) if len(verts) else np.zeros(0, np.int64)
    faces = idx.reshape(-1, 3)
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = faces[keep]
    nv = int(idx.max()) + 1 if len(idx) else 0

    pairs = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    keys, counts = np.unique(pairs[:, 0] * nv + pairs[:, 1], return_counts=True)
    edges = np.stack([keys // nv, keys % nv], axis=1) if nv else np.zeros((0, 2), np.int64)
    watertight = bool(len(counts)) and bool(np.all(counts == 2))

    used = np.unique(faces)
    label = _components(nv, edges[:, 0], edges[:, 1])
    pieces = len(np.unique(label[used]))

    holes = None
    if watertight:
        euler = len(used) - len(edges) + len(faces)
        holes = (2 * pieces - euler) // 2

    t = tris[keep]
    cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    signed = float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0)
    return Measure(
        triangles=len(tris), lo=verts.min(axis=0), hi=verts.max(axis=0), volume=abs(signed),
        area=float(np.linalg.norm(cross, axis=1).sum() / 2), watertight=watertight, inverted=signed < 0,
        open_edges=int(np.sum(counts == 1)), shared_edges=int(np.sum(counts > 2)), pieces=pieces, holes=holes,
    )


def inside(tris: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Whether each point is inside, by generalised winding number (robust to small gaps).
    A point on the surface counts as inside."""
    out = np.empty(len(points), dtype=bool)
    for k, p in enumerate(np.asarray(points, dtype=float)):
        a, b, c = tris[:, 0] - p, tris[:, 1] - p, tris[:, 2] - p
        la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
        num = np.einsum("ij,ij->i", a, np.cross(b, c))
        den = (la * lb * lc + np.einsum("ij,ij->i", a, b) * lc + np.einsum("ij,ij->i", b, c) * la
               + np.einsum("ij,ij->i", c, a) * lb)
        angle = np.arctan2(num, den)
        # A triangle the point lies on adds ±π depending on the sign of zero: leave it out, so
        # the rest of the surface gives one half.
        on = (np.abs(num) <= 1e-9 * (la * lb * lc + 1e-30)) & (den < 0)
        angle[on] = 0.0
        out[k] = abs(angle.sum() / (2 * np.pi)) > 0.4
    return out


def surface_distance(tris: np.ndarray, point) -> float:
    """Distance from a point to the nearest point of the surface (exact, per triangle)."""
    p = np.asarray(point, float)
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    ab, ac, ap, bp, cp = b - a, c - a, p - a, p - b, p - c
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        t_ab = d1 / (d1 - d3)
        t_ac = d2 / (d2 - d6)
        t_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        den = va + vb + vc
        v, w = vb / den, vc / den
    regions = [
        (d1 <= 0) & (d2 <= 0),
        (d3 >= 0) & (d4 <= d3),
        (vc <= 0) & (d1 >= 0) & (d3 <= 0),
        (d6 >= 0) & (d5 <= d6),
        (vb <= 0) & (d2 >= 0) & (d6 <= 0),
        (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0),
    ]
    with np.errstate(invalid="ignore"):  # a zero-area triangle gives nan here; nanmin below skips it
        choices = [a, b, a + t_ab[:, None] * ab, c, a + t_ac[:, None] * ac, b + t_bc[:, None] * (c - b)]
        closest = a + v[:, None] * ab + w[:, None] * ac
    for cond, ch in zip(reversed(regions), reversed(choices)):
        closest = np.where(cond[:, None], ch, closest)
    d = np.linalg.norm(closest - p, axis=1)
    return float(np.nanmin(d))


def slice_segments(tris: np.ndarray, z: float) -> np.ndarray:
    """The cross-section at height z, as 2D segments (n, 2, 2)."""
    z = z + 1e-7  # off any vertex height
    d = tris[:, :, 2] - z
    above = d > 0
    cut = above.any(axis=1) & ~above.all(axis=1)
    t, d, above = tris[cut], d[cut], above[cut]
    segs = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        crosses = above[:, i] != above[:, j]
        s = d[:, i] / (d[:, i] - d[:, j] + 1e-300)
        p = t[:, i, :2] + s[:, None] * (t[:, j, :2] - t[:, i, :2])
        segs.append(np.where(crosses[:, None], p, np.nan))
    pts = np.stack(segs, axis=1)  # (n, 3 edges, 2); a cut triangle crosses two of its edges
    ok = ~np.isnan(pts[:, :, 0])
    good = ok.sum(axis=1) >= 2
    first_two = np.argsort(~ok, axis=1, kind="stable")[:, :2]
    pairs = np.take_along_axis(pts, first_two[:, :, None], axis=1)
    return pairs[good]


def inside_2d(segs: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Whether 2D points are inside closed loops made of segments (even-odd)."""
    if len(segs) == 0:
        return np.zeros(len(points), dtype=bool)
    a, b = segs[:, 0], segs[:, 1]
    px, py = points[:, 0:1], points[:, 1:2]
    straddle = (a[:, 1] > py) != (b[:, 1] > py)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = a[:, 0] + (py - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    return (np.sum(straddle & (x > px), axis=1) % 2) == 1


def outline_distance(segs: np.ndarray, pts: np.ndarray, chunk: int = 64) -> np.ndarray:
    """Distance from each 2D point to the nearest cross-section segment."""
    if len(segs) == 0:
        return np.full(len(pts), np.inf)
    a, ab = segs[:, 0], segs[:, 1] - segs[:, 0]
    ll = np.einsum("ij,ij->i", ab, ab)
    out = np.empty(len(pts))
    for k in range(0, len(pts), chunk):
        p = pts[k : k + chunk, None, :]
        t = np.clip(np.einsum("pij,ij->pi", p - a, ab) / np.where(ll > 0, ll, 1), 0, 1)
        out[k : k + chunk] = np.linalg.norm(a + t[..., None] * ab - p, axis=2).min(axis=1)
    return out


def ring_on_outline(tris: np.ndarray, centre, r: float, z: float, n: int = 720, near: float = 0.05) -> float:
    """The share of a ring within `near` mm of the part's outline at that height."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.stack([centre[0] + r * np.cos(a), centre[1] + r * np.sin(a)], axis=1)
    return float(np.mean(outline_distance(slice_segments(tris, z), pts) < near))


def ring(tris: np.ndarray, centre: tuple[float, float], r: float, z: float, n: int = 720) -> np.ndarray:
    """Solid or empty at n points around a horizontal circle."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.stack([centre[0] + r * np.cos(a), centre[1] + r * np.sin(a)], axis=1)
    return inside_2d(slice_segments(tris, z), pts)


def count_gaps(solid: np.ndarray) -> int | None:
    """Empty stretches around a closed ring; None when it is all empty."""
    if not solid.any():
        return None
    return int(np.sum(~solid & np.roll(solid, 1)))


def gap_angles(solid: np.ndarray) -> list[tuple[float, float]]:
    """Each empty stretch around a ring: its middle and its width, in degrees from +X
    (counter-clockwise)."""
    n = len(solid)
    if solid.all() or not solid.any():
        return []
    start = int(np.argmax(solid & ~np.roll(solid, -1))) + 1  # just after a solid stretch ends
    s = np.roll(solid, -start)
    out, i = [], 0
    while i < n:
        if not s[i]:
            j = i
            while j < n and not s[j]:
                j += 1
            out.append((round(((start + (i + j - 1) / 2) % n) * 360 / n, 1), (j - i) * 360 / n))
            i = j
        else:
            i += 1
    return out


def line_runs(tris: np.ndarray, start, end, min_run: float = 0.2) -> int:
    return len(line_stretches(tris, start, end, min_run))


def line_stretches(tris: np.ndarray, start, end, min_run: float = 0.2) -> list[tuple[float, float]]:
    """Solid stretches along a segment.

    The segment is cut where it crosses the surface, each piece is classified at its middle,
    and pieces shorter than min_run mm (where the line grazes a face) are ignored."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    d = end - start
    length = float(np.linalg.norm(d))
    e1, e2 = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    p = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = start - tris[:, 0]
    u = np.einsum("ij,ij->i", s, p) * inv
    q = np.cross(s, e1)
    v = (q @ d) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    eps = 1e-9
    hit = ok & (u >= -eps) & (v >= -eps) & (u + v <= 1 + eps) & (t > 0) & (t < 1)
    cuts = np.unique(np.r_[0.0, np.round(t[hit], 9), 1.0])
    lo, hi = cuts[:-1], cuts[1:]
    long_enough = (hi - lo) * length >= min_run
    lo, hi = lo[long_enough], hi[long_enough]
    if not len(lo):
        return []
    solid = inside(tris, start + ((lo + hi) / 2)[:, None] * d)
    out: list[tuple[float, float]] = []
    for a, b, sl in zip(lo * length, hi * length, solid):
        if not sl:
            continue
        if out and abs(out[-1][1] - a) < 1e-9:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out
