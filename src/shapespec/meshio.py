"""Reading and writing triangle meshes: STL (binary or ASCII), 3MF and OBJ.

Every reader returns the triangles as an (n, 3, 3) float64 array in millimetres.
"""
from __future__ import annotations

import struct
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

_STL_RECORD = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
_3MF_UNITS = {"micron": 0.001, "millimeter": 1.0, "centimeter": 10.0, "inch": 25.4, "foot": 304.8, "meter": 1000.0}


def load(path: str | Path) -> np.ndarray:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".3mf":
        return load_3mf(path)
    if suffix == ".obj":
        return load_obj(path)
    return load_stl(path)


def load_stl(path: str | Path) -> np.ndarray:
    data = Path(path).read_bytes()
    if len(data) >= 84:
        (n,) = struct.unpack_from("<I", data, 80)
        if 84 + 50 * n == len(data):
            return np.frombuffer(data, dtype=_STL_RECORD, count=n, offset=84)["v"].astype(np.float64)
    text = data.decode("ascii", errors="replace")
    pts = [line.split()[1:4] for line in text.splitlines() if line.lstrip().startswith("vertex")]
    if not pts or len(pts) % 3:
        raise ValueError(f"{path}: not an STL file")
    return np.array(pts, dtype=np.float64).reshape(-1, 3, 3)


def load_obj(path: str | Path) -> np.ndarray:
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    for line in Path(path).read_text(errors="replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            verts.append([float(x) for x in parts[1:4]])
        elif parts[0] == "f":
            idx = []
            for p in parts[1:]:
                i = int(p.split("/")[0])
                idx.append(i - 1 if i > 0 else len(verts) + i)
            faces += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
    if not faces:
        raise ValueError(f"{path}: no faces")
    return np.array(verts, dtype=np.float64)[np.array(faces)]


def load_3mf(path: str | Path) -> np.ndarray:
    with zipfile.ZipFile(path) as z:
        name = next((n for n in z.namelist() if n.lower().endswith(".model") and "3d/" in n.lower()), None)
        if name is None:
            raise ValueError(f"{path}: no 3D model inside")
        root = ET.fromstring(z.read(name))
    ns = root.tag[: root.tag.index("}") + 1] if root.tag.startswith("{") else ""
    scale = _3MF_UNITS.get(root.get("unit", "millimeter"), 1.0)

    objects = {o.get("id"): o for o in root.iter(f"{ns}object")}

    def matrix(text: str | None) -> np.ndarray:
        m = np.eye(4)
        if text:
            v = [float(x) for x in text.split()]
            m[:3, :3] = np.array(v[:9]).reshape(3, 3)
            m[3, :3] = v[9:12]
        return m

    def triangles(oid: str, m: np.ndarray, depth: int = 0) -> list[np.ndarray]:
        obj = objects[oid]
        out = []
        mesh = obj.find(f"{ns}mesh")
        if mesh is not None:
            v = np.array([[float(e.get(a)) for a in "xyz"] for e in mesh.iter(f"{ns}vertex")])
            t = np.array([[int(e.get(a)) for a in ("v1", "v2", "v3")] for e in mesh.iter(f"{ns}triangle")])
            if len(t):
                vh = np.hstack([v, np.ones((len(v), 1))]) @ m
                out.append(vh[:, :3][t])
        comps = obj.find(f"{ns}components")
        if comps is not None and depth < 16:
            for c in comps.iter(f"{ns}component"):
                out += triangles(c.get("objectid"), matrix(c.get("transform")) @ m, depth + 1)
        return out

    items = list(root.iter(f"{ns}item")) or [ET.Element("item", objectid=k) for k in objects]
    tris = [t for it in items for t in triangles(it.get("objectid"), matrix(it.get("transform")))]
    if not tris:
        raise ValueError(f"{path}: no triangles")
    return np.concatenate(tris) * scale


def save_stl(tris: np.ndarray, path: str | Path) -> None:
    """Binary STL."""
    tris = np.asarray(tris, dtype=np.float64)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    length = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, length, out=np.zeros_like(n), where=length > 0)
    rec = np.zeros(len(tris), dtype=_STL_RECORD)
    rec["normal"], rec["v"] = n, tris
    with open(path, "wb") as f:
        f.write(b"shapespec".ljust(80, b" ") + struct.pack("<I", len(tris)) + rec.tobytes())
