"""Small previews: a grid of shaded views drawn in software, with numpy only (no GPU, no
OpenGL, no display), saved as PNG.

Each view is an orthographic projection. All views in a grid share one scale, so sizes can be
compared between them. Edges and folds are outlined, so holes and features stay readable at
small sizes; a 2 × 2 grid of 256-pixel views is about 350 tokens for a model to look at.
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


def _rasterize(p2: np.ndarray, z: np.ndarray, size: int, chunk: int = 3_000_000):
    """Nearest triangle and its depth at every pixel, by sampling each triangle densely enough
    that no pixel inside it is missed (spacing under half a pixel)."""
    zbuf = np.full(size * size, np.inf)
    ids = np.full(size * size, -1, np.int64)
    edge = np.linalg.norm(p2[:, [1, 2, 0]] - p2, axis=2).max(axis=1)
    n = np.clip(np.ceil(2 * edge), 1, 4 * size).astype(int)
    bucket = 2 ** np.ceil(np.log2(n)).astype(int)
    for nb in np.unique(bucket):
        sel = np.flatnonzero(bucket == nb)
        i, j = np.meshgrid(np.arange(nb + 1), np.arange(nb + 1), indexing="ij")
        keep = (i + j) <= nb
        u, v = i[keep] / nb, j[keep] / nb
        w = 1 - u - v
        per = max(1, chunk // len(u))
        for s in range(0, len(sel), per):
            t = sel[s : s + per]
            a, b, c = p2[t, 0], p2[t, 1], p2[t, 2]
            px = a[:, None, :] * u[None, :, None] + b[:, None, :] * v[None, :, None] + c[:, None, :] * w[None, :, None]
            pz = z[t, 0][:, None] * u + z[t, 1][:, None] * v + z[t, 2][:, None] * w
            x = np.floor(px[..., 0]).astype(np.int64).ravel()
            y = np.floor(px[..., 1]).astype(np.int64).ravel()
            pz = pz.ravel()
            tid = np.repeat(t, len(u))
            ok = (x >= 0) & (x < size) & (y >= 0) & (y < size)
            flat, pz, tid = (y * size + x)[ok], pz[ok], tid[ok]
            if not len(flat):
                continue
            order = np.lexsort((pz, flat))
            flat, pz, tid = flat[order], pz[order], tid[order]
            first = np.r_[True, flat[1:] != flat[:-1]]
            flat, pz, tid = flat[first], pz[first], tid[first]
            nearer = pz < zbuf[flat]
            zbuf[flat[nearer]] = pz[nearer]
            ids[flat[nearer]] = tid[nearer]
    return zbuf.reshape(size, size), ids.reshape(size, size)


def view_image(tris: np.ndarray, view: str, size: int, scale: float, centre: np.ndarray) -> np.ndarray:
    right, up, d = _basis(view)
    sx, sy, sz = tris @ right, tris @ up, tris @ d
    cx, cy = centre @ right, centre @ up
    p2 = np.stack([(sx - cx) * scale + size / 2, size / 2 - (sy - cy) * scale], axis=-1)
    zbuf, ids = _rasterize(p2, sz, size)

    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, length, out=np.zeros_like(normals), where=length > 0)
    light = -0.55 * d + 0.6 * up - 0.35 * right
    light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.abs(normals @ light)

    hit = ids >= 0
    img = np.empty((size, size, 3), np.uint8)
    img[:] = BACKGROUND
    img[hit] = np.clip(PART[None, :] * shade[ids[hit]][:, None], 0, 255).astype(np.uint8)

    # Outlines: where the nearest triangle changes and the surface folds, jumps in depth, or ends.
    span = float(sz.max() - sz.min()) or 1.0
    edge = np.zeros((size, size), bool)
    for dy, dx in ((0, 1), (1, 0)):
        a = ids[: size - dy, : size - dx]
        b = ids[dy:, dx:]
        za, zb = zbuf[: size - dy, : size - dx], zbuf[dy:, dx:]
        boundary = (a >= 0) != (b >= 0)
        both = (a >= 0) & (b >= 0) & (a != b)
        fold = np.zeros_like(both)
        if both.any():
            cos = np.einsum("ij,ij->i", normals[a[both]], normals[b[both]])
            fold[both] = (np.abs(cos) < 0.85) | (np.abs(za[both] - zb[both]) > 0.02 * span)
        e = boundary | fold
        edge[: size - dy, : size - dx] |= e & (a >= 0)
        edge[dy:, dx:] |= e & (b >= 0)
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
