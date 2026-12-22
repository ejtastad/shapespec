"""Small previews: a grid of shaded views drawn in software, with numpy only (no GPU, no
OpenGL, no display), saved as PNG.

Each view is an orthographic projection, rasterized by scanlines. All views in a grid share one
scale, so sizes can be compared between them. Shading and outlines come from the rendered depth,
not from the triangles, so tessellation finer than a pixel does not show, while edges, folds and
depth jumps are outlined and holes stay readable at small sizes. A 2 × 2 grid of 256-pixel views
is about 350 tokens for a model to look at.
"""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

# View name: (direction from the part towards the camera, up).
VIEWS = {
    "iso": ((1, -1, 1), (0, 0, 1)),
    "iso2": ((-1, 1, 1), (0, 0, 1)),
    "top": ((0, 0, 1), (0, 1, 0)),
    "bottom": ((0, 0, -1), (0, -1, 0)),
    "front": ((0, -1, 0), (0, 0, 1)),
    "back": ((0, 1, 0), (0, 0, 1)),
    "right": ((1, 0, 0), (0, 0, 1)),
    "left": ((-1, 0, 0), (0, 0, 1)),
}
DEFAULT_VIEWS = ("iso", "top", "front", "right")

BACKGROUND = np.array([255, 255, 255], np.uint8)
PART = np.array([128, 160, 205], float)
EDGE = np.array([45, 50, 60], np.uint8)
LABEL = np.array([110, 110, 110], np.uint8)
RULE = np.array([215, 215, 215], np.uint8)


def _basis(view: str):
    cam, up = (np.array(v, float) for v in VIEWS[view])
    cam /= np.linalg.norm(cam)
    d = -cam
    right = np.cross(d, up)
    right /= np.linalg.norm(right)
    return right, np.cross(right, d), d


def _rasterize(p2: np.ndarray, z: np.ndarray, size: int, chunk: int = 2_000_000):
    """Nearest triangle and its depth at the centre of every pixel, by scanlines: each triangle
    is cut into pixel rows and each row into the pixels whose centres it covers. A triangle
    thinner than a pixel still marks the pixel nearest its middle, so thin parts stay visible."""
    zbuf = np.full(size * size, np.inf)
    ids = np.full(size * size, -1, np.int64)
    x, y = p2[..., 0], p2[..., 1]

    # Depth as a plane over the screen: z = a·x + b·y + c (a triangle seen edge-on uses its mean).
    e1, e2 = p2[:, 1] - p2[:, 0], p2[:, 2] - p2[:, 0]
    d1, d2 = z[:, 1] - z[:, 0], z[:, 2] - z[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    flat = np.abs(det) > 1e-9
    safe = np.where(flat, det, 1.0)
    pa = np.where(flat, (d1 * e2[:, 1] - d2 * e1[:, 1]) / safe, 0.0)
    pb = np.where(flat, (e1[:, 0] * d2 - e2[:, 0] * d1) / safe, 0.0)
    pc = np.where(flat, z[:, 0] - pa * x[:, 0] - pb * y[:, 0], z.mean(axis=1))

    r0 = np.ceil(y.min(axis=1) - 0.5).astype(np.int64)
    r1 = np.floor(y.max(axis=1) - 0.5).astype(np.int64)
    thin = r1 < r0  # between two row centres: use the row through its middle
    mid = np.floor(y.mean(axis=1)).astype(np.int64)
    r0, r1 = np.where(thin, mid, r0), np.where(thin, mid, r1)
    r0, r1 = np.maximum(r0, 0), np.minimum(r1, size - 1)
    rows = np.maximum(r1 - r0 + 1, 0)
    keep = rows > 0
    tri_all = np.flatnonzero(keep)
    rows = rows[keep]

    for start in range(0, len(tri_all), 50_000):
        tri = tri_all[start : start + 50_000]
        n = rows[start : start + 50_000]
        t = np.repeat(tri, n)
        row = r0[t] + np.arange(len(t)) - np.repeat(np.cumsum(n) - n, n)
        yc = row + 0.5
        lo = np.full(len(t), np.inf)
        hi = np.full(len(t), -np.inf)
        for i, j in ((0, 1), (1, 2), (2, 0)):
            ya, yb, xa, xb = y[t, i], y[t, j], x[t, i], x[t, j]
            cross = (np.minimum(ya, yb) <= yc) & (yc <= np.maximum(ya, yb)) & (ya != yb)
            xi = xa + (yc - ya) * (xb - xa) / np.where(ya != yb, yb - ya, 1.0)
            lo = np.where(cross, np.minimum(lo, xi), lo)
            hi = np.where(cross, np.maximum(hi, xi), hi)
        none = lo > hi  # the row centre misses the triangle (it is thinner than a pixel)
        cx = x[t].mean(axis=1)
        lo, hi = np.where(none, cx, lo), np.where(none, cx, hi)
        c0 = np.ceil(lo - 0.5).astype(np.int64)
        c1 = np.floor(hi - 0.5).astype(np.int64)
        narrow = c1 < c0
        c0 = np.where(narrow, np.floor((lo + hi) / 2).astype(np.int64), c0)
        c1 = np.where(narrow, c0, c1)
        c0, c1 = np.maximum(c0, 0), np.minimum(c1, size - 1)
        m = np.maximum(c1 - c0 + 1, 0)
        step = max(1, chunk // max(1, int(np.ceil(m.mean())))) if len(m) else 1
        for s0 in range(0, len(t), step):
            tt, rr, cc0, mm = t[s0 : s0 + step], row[s0 : s0 + step], c0[s0 : s0 + step], m[s0 : s0 + step]
            tp = np.repeat(tt, mm)
            col = np.repeat(cc0, mm) + np.arange(len(tp)) - np.repeat(np.cumsum(mm) - mm, mm)
            rp = np.repeat(rr, mm)
            depth = pa[tp] * (col + 0.5) + pb[tp] * (rp + 0.5) + pc[tp]
            flat_i = rp * size + col
            order = np.lexsort((depth, flat_i))
            flat_i, depth, tp = flat_i[order], depth[order], tp[order]
            first = np.r_[True, flat_i[1:] != flat_i[:-1]]
            flat_i, depth, tp = flat_i[first], depth[first], tp[first]
            nearer = depth < zbuf[flat_i]
            zbuf[flat_i[nearer]] = depth[nearer]
            ids[flat_i[nearer]] = tp[nearer]
    return zbuf.reshape(size, size), ids.reshape(size, size)


def _slopes(z: np.ndarray, hit: np.ndarray):
    """Depth change per pixel along x and along y, as (from whichever neighbour changes least, so
    never across a jump; from the neighbour before; from the neighbour after)."""
    out = []
    for axis in (1, 0):
        zz = np.where(hit, z, np.nan)
        fwd = np.full_like(zz, np.nan)
        bwd = np.full_like(zz, np.nan)
        if axis == 1:
            fwd[:, :-1] = zz[:, 1:] - zz[:, :-1]
            bwd[:, 1:] = zz[:, 1:] - zz[:, :-1]
        else:
            fwd[:-1] = zz[1:] - zz[:-1]
            bwd[1:] = zz[1:] - zz[:-1]
        pick = np.nan_to_num(np.where(np.isnan(fwd) | (~np.isnan(bwd) & (np.abs(bwd) < np.abs(fwd))), bwd, fwd), nan=0.0)
        out.append((pick, np.where(np.isnan(bwd), pick, bwd), np.where(np.isnan(fwd), pick, fwd)))
    return out


def view_image(tris: np.ndarray, view: str, size: int, scale: float, centre: np.ndarray) -> np.ndarray:
    right, up, d = _basis(view)
    sx, sy, sz = tris @ right, tris @ up, tris @ d
    cx, cy = centre @ right, centre @ up
    p2 = np.stack([(sx - cx) * scale + size / 2, size / 2 - (sy - cy) * scale], axis=-1)
    zbuf, ids = _rasterize(p2, sz, size)

    hit = ids >= 0
    # Normals and outlines come from the picture rather than the mesh, so creases finer than a
    # pixel (the thin triangle pairs of a twisted or lofted surface) neither shade nor outline.
    zc = zbuf * scale  # depth in pixels, at each pixel's centre
    zc = np.where(hit, zc, 0.0)
    (gx, gx_before, gx_after), (gy, gy_before, gy_after) = _slopes(zc, hit)

    def normals(sx, sy):  # screen frame: right, down, away from the viewer
        v = np.stack([-sx, -sy, np.ones_like(sx)], axis=-1)
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    n = normals(gx, gy)
    light = np.array([-0.35, -0.6, -0.55])  # from the upper left, toward the viewer
    light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.abs(n @ light)

    img = np.empty((size, size, 3), np.uint8)
    img[:] = BACKGROUND
    img[hit] = np.clip(PART[None, :] * shade[hit][:, None], 0, 255).astype(np.uint8)

    # Outlines: where the part ends, where its depth jumps, and where it folds by about 35° or more.
    edge = np.zeros((size, size), bool)
    # A fold is judged from each side's own slope across the boundary between two pixels: the
    # pixel before it looks back, the pixel after it looks ahead.
    before_x, after_x = normals(gx_before, gy), normals(gx_after, gy)
    before_y, after_y = normals(gx, gy_before), normals(gx, gy_after)
    for dy, dx, g, nbefore, nafter in ((0, 1, gx, before_x, after_x), (1, 0, gy, before_y, after_y)):
        ha, hb = hit[: size - dy, : size - dx], hit[dy:, dx:]
        za, zb = zc[: size - dy, : size - dx], zc[dy:, dx:]
        both = ha & hb
        jump = np.abs(za - zb) > 2.5 + 2 * np.maximum(np.abs(g[: size - dy, : size - dx]), np.abs(g[dy:, dx:]))
        na, nb = nbefore[: size - dy, : size - dx], nafter[dy:, dx:]
        facing = np.minimum(np.abs(na[..., 2]), np.abs(nb[..., 2])) > 0.3  # not turning edge-on
        fold = (np.einsum("ijk,ijk->ij", na, nb) < 0.82) & facing & ~jump
        e = (ha != hb) | (both & (jump | fold))
        edge[: size - dy, : size - dx] |= e & ha
        edge[dy:, dx:] |= e & hb
    img[edge] = EDGE
    return img


def preview(tris: np.ndarray, views=DEFAULT_VIEWS, size: int = 256, cols: int | None = None) -> np.ndarray:
    """A grid of views as an (H, W, 3) uint8 image."""
    views = list(views)
    for v in views:
        if v not in VIEWS:
            raise ValueError(f"unknown view {v!r}; known: {', '.join(VIEWS)}")
    pts = tris.reshape(-1, 3)
    centre = (pts.min(axis=0) + pts.max(axis=0)) / 2
    extent = 0.0
    for v in views:
        right, up, _ = _basis(v)
        extent = max(extent, float(np.ptp(pts @ right)), float(np.ptp(pts @ up)))
    scale = size * 0.86 / (extent or 1.0)

    cols = cols or (2 if len(views) == 4 else min(3, len(views)))
    rows = -(-len(views) // cols)
    grid = np.empty((rows * size + rows - 1, cols * size + cols - 1, 3), np.uint8)
    grid[:] = RULE
    for k, v in enumerate(views):
        r, c = divmod(k, cols)
        cell = view_image(tris, v, size, scale, centre)
        _text(cell, v.upper(), 5, 5)
        grid[r * (size + 1) : r * (size + 1) + size, c * (size + 1) : c * (size + 1) + size] = cell
    for k in range(len(views), rows * cols):  # empty cells
        r, c = divmod(k, cols)
        grid[r * (size + 1) : r * (size + 1) + size, c * (size + 1) : c * (size + 1) + size] = BACKGROUND
    return grid


def save_png(img: np.ndarray, path: str | Path) -> int:
    """Write an RGB image as PNG; returns the file size in bytes."""
    h, w, _ = img.shape
    raw = np.concatenate([np.zeros((h, 1), np.uint8), img.reshape(h, w * 3)], axis=1).tobytes()

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    Path(path).write_bytes(png)
    return len(png)


def image_tokens(w: int, h: int) -> int:
    """Roughly what an image costs a Claude model to look at."""
    s = min(1.0, 1568 / max(w, h), (1_150_000 / (w * h)) ** 0.5)
    return int(np.ceil(w * s * h * s / 750))


# A 3 × 5 pixel font for view labels, drawn at twice the size.
_FONT = {
    "B": ("##.", "#.#", "##.", "#.#", "##."), "F": ("###", "#..", "##.", "#..", "#.."),
    "G": ("###", "#..", "#.#", "#.#", "###"), "H": ("#.#", "#.#", "###", "#.#", "#.#"),
    "I": ("###", ".#.", ".#.", ".#.", "###"), "K": ("#.#", "#.#", "##.", "#.#", "#.#"),
    "L": ("#..", "#..", "#..", "#..", "###"), "M": ("#.#", "###", "###", "#.#", "#.#"),
    "N": ("##.", "#.#", "#.#", "#.#", "#.#"), "O": ("###", "#.#", "#.#", "#.#", "###"),
    "P": ("###", "#.#", "###", "#..", "#.."), "R": ("##.", "#.#", "##.", "#.#", "#.#"),
    "S": ("###", "#..", "###", "..#", "###"), "T": ("###", ".#.", ".#.", ".#.", ".#."),
    "C": ("###", "#..", "#..", "#..", "###"), "E": ("###", "#..", "##.", "#..", "###"),
    "A": (".#.", "#.#", "###", "#.#", "#.#"), "2": ("###", "..#", "###", "#..", "###"),
}


def _text(img: np.ndarray, text: str, x: int, y: int, scale: int = 2) -> None:
    for ch in text:
        g = _FONT.get(ch)
        if g:
            bits = np.array([[c == "#" for c in row] for row in g])
            big = np.kron(bits, np.ones((scale, scale), bool))
            h, w = big.shape
            if y + h <= img.shape[0] and x + w <= img.shape[1]:
                img[y : y + h, x : x + w][big] = LABEL
        x += 4 * scale
