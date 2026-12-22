import math
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest

from shapespec import cli, geometry, meshio, render, spec
from shapes import box, circle, prism, star, tube


# ---------------------------------------------------------------- measuring

def test_box_measures():
    m = geometry.measure(box(10, 20, 30))
    assert np.allclose(m.size, [10, 20, 30])
    assert m.volume == pytest.approx(6000)
    assert m.area == pytest.approx(2 * (200 + 300 + 600))
    assert (m.watertight, m.inverted, m.pieces, m.holes) == (True, False, 1, 0)


def test_tube_has_one_hole():
    m = geometry.measure(tube(10, 5, 8))
    assert m.holes == 1 and m.pieces == 1 and m.watertight
    poly = 0.5 * 64 * math.sin(2 * math.pi / 64)  # area of a unit-radius 64-gon
    assert m.volume == pytest.approx(poly * (100 - 25) * 8)


def test_pieces_and_inverted():
    two = np.concatenate([box(5, 5, 5), box(5, 5, 5, at=(20, 0, 0))])
    assert geometry.measure(two).pieces == 2
    assert geometry.measure(box(5, 5, 5)[:, ::-1]).inverted


def test_open_surface_is_not_watertight():
    m = geometry.measure(box(5, 5, 5)[:-2])  # one side missing
    assert not m.watertight and m.open_edges == 4 and m.holes is None


def test_inside():
    t = tube(10, 5, 8)
    got = geometry.inside(t, np.array([[7.5, 0, 4], [0, 0, 4], [12, 0, 4], [7.5, 0, 9]]))
    assert got.tolist() == [True, False, False, False]
    on_faces = np.array([[5, 0, 5], [0, 0, 0], [0, 0, 10], [-5, 1, 2]])  # on the surface: solid
    assert geometry.inside(box(10, 10, 10), on_faces).all()


def test_ring_counts_gaps_between_teeth():
    t = star(12, 10, 7, 5)
    assert geometry.count_gaps(geometry.ring(t, (0, 0), 9, 2.5)) == 12
    assert geometry.count_gaps(geometry.ring(t, (0, 0), 5, 2.5)) == 0
    assert geometry.count_gaps(geometry.ring(t, (0, 0), 11, 2.5)) is None


def test_line_runs_and_grazing():
    stack = np.concatenate([box(4, 4, 2, at=(0, 0, z)) for z in (0, 4, 8)])
    assert geometry.line_runs(stack, [0, 0, -1], [0, 0, 11]) == 3
    assert geometry.line_runs(stack, [0, 0, 0], [0, 0, 10]) == 3  # starting on a face
    assert geometry.line_runs(stack, [2, 0, -1], [2, 0, 11]) == 3  # along the side faces
    assert geometry.line_runs(stack, [5, 0, -1], [5, 0, 11]) == 0


# ---------------------------------------------------------------- specs

def test_spec_inline_and_formulas():
    s = spec.load("size=[20, 20, 8]; volume='pi*10**2*8 - pi*5**2*8'; holes=1")
    checks = spec.check(s, tube(10, 5, 8, n=256))
    assert all(c.ok for c in checks), [c.line() for c in checks]


def test_spec_reports_what_is_wrong():
    s = spec.load("size=[20,20,8]; holes=1; ring=[{r=9, z=2.5, gaps=24}]")
    bad = {c.name: c for c in spec.check(s, star(12, 10, 7, 5)) if not c.ok}
    assert set(bad) == {"size", "holes", "ring r=9 z=2.5 gaps"}
    assert bad["ring r=9 z=2.5 gaps"].line().startswith("FAIL ring r=9 z=2.5 gaps: 12 (want 24); ")
    assert "of the circle solid" in bad["ring r=9 z=2.5 gaps"].line()


def test_failures_say_where():
    t = box(20, 20, 10)
    lines = [c.line() for c in spec.check(spec.load("solid=[[0,0,-1], [0,0,12]]; empty=[[9.8,0,5], [0,0,5]]"), t) if not c.ok]
    assert lines == [
        "FAIL solid at (0, 0, -1): empty (want solid); below the part, whose Z is 0 to 10",
        "FAIL solid at (0, 0, 12): empty (want solid); above the part, whose Z is 0 to 10",
        "FAIL empty at (9.8, 0, 5): solid (want empty); 0.2 mm from the surface (near the surface: check the point)",
        "FAIL empty at (0, 0, 5): solid (want empty); 5 mm from the surface",
    ]
    ring = spec.check(spec.load("ring=[{r=9, z=2, gaps=1}]"), star(3, 10, 5, 4))[-1]
    assert "gaps at 60°, 180°, 300°" in ring.line()
    stack = np.concatenate([box(4, 4, 2, at=(0, 0, z)) for z in (0, 4, 8)])
    line = spec.check(spec.load("line=[{from=[0,0,-1], to=[0,0,11], runs=2}]"), stack)[-1]
    assert line.line().endswith("solid from the start at 1–3, 5–7, 9–11 mm")
    on_edge = spec.check(spec.load("ring=[{r=10, z=2, gaps=12}]"), prism(circle(10, 360), 0, 4))[-1]
    assert "runs along the part's outline" in on_edge.line()


def test_surface_distance():
    t = box(20, 20, 10)
    assert geometry.surface_distance(t, [0, 0, 5]) == pytest.approx(5)
    assert geometry.surface_distance(t, [13, 0, 5]) == pytest.approx(3)
    assert geometry.surface_distance(t, [13, 14, 5]) == pytest.approx(5)  # nearest an edge
    assert geometry.surface_distance(t, [13, 14, 13]) == pytest.approx(math.sqrt(9 + 16 + 9))  # a corner


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("sliver, point, distance", [
    ([[0.8, 0.7, -0.8], [0.9, 0.7, -1.6], [1.1, 0.7, -3.2]], [-0.7, 0.7, 1.9], 1.9),
    ([[-0.2, -0.3, 0.4], [-0.4, -0.3, 0.5], [-0.6, -0.3, 0.6]], [1.6, -0.4, -1.3], 1.3),
])
def test_surface_distance_with_zero_area_triangles(sliver, point, distance):
    t = np.concatenate([box(10, 20, 30), [sliver]])
    assert geometry.surface_distance(t, point) == pytest.approx(distance)


def test_spec_box_anchor():
    t = box(10, 10, 10, at=(100, 50, 20))
    s = spec.load('anchor="box"; solid=[[0,0,5]]; empty=[[0,0,11]]')
    assert all(c.ok for c in spec.check(s, t))
    assert not all(c.ok for c in spec.check(spec.load("solid=[[0,0,5]]"), t))


def test_spec_rejects_unknown_keys_and_code():
    with pytest.raises(spec.SpecError, match="unknown spec key"):
        spec.load("sise=[1,2,3]")
    with pytest.raises(spec.SpecError):
        spec.number("__import__('os').system('true')")
    with pytest.raises(spec.SpecError):
        spec.number("(1).__class__")
    assert spec.number("sqrt(2)*2") == pytest.approx(2 * math.sqrt(2))
    with pytest.raises(spec.SpecError, match=r"in: empty=\[\[24\*cos\(7\).*formulas in quotes"):
        spec.load("holes=1; empty=[[24*cos(7), 0, 4]]")
    s = spec.load('empty=[["24*cos(radians(7.5))", "24*sin(radians(7.5))", 4]]')
    assert spec.check(s, box(4, 4, 4))[-1].ok


def test_volume_range():
    s = spec.load("volume=[5000, 7000]")
    assert all(c.ok for c in spec.check(s, box(10, 20, 30)))


# ---------------------------------------------------------------- files

def test_stl_round_trip(tmp_path):
    t = tube(10, 5, 8)
    meshio.save_stl(t, tmp_path / "t.stl")
    assert np.allclose(meshio.load(tmp_path / "t.stl"), t, atol=1e-5)
    ascii_stl = "solid x\n" + "".join(
        "facet normal 0 0 0\nouter loop\n" + "".join(f"vertex {a} {b} {c}\n" for a, b, c in tri) + "endloop\nendfacet\n"
        for tri in t) + "endsolid x\n"
    (tmp_path / "a.stl").write_text(ascii_stl)
    assert np.allclose(meshio.load(tmp_path / "a.stl"), t)


def test_obj_and_3mf(tmp_path):
    t = box(10, 20, 30)
    v, idx = np.unique(t.reshape(-1, 3), axis=0, return_inverse=True)
    f = idx.reshape(-1, 3)
    (tmp_path / "b.obj").write_text("".join(f"v {x} {y} {z}\n" for x, y, z in v) + "".join(f"f {a+1} {b+1} {c+1}\n" for a, b, c in f))
    assert geometry.measure(meshio.load(tmp_path / "b.obj")).volume == pytest.approx(6000)
    model = ('<?xml version="1.0"?><model unit="centimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
             '<resources><object id="1" type="model"><mesh><vertices>'
             + "".join(f'<vertex x="{x}" y="{y}" z="{z}"/>' for x, y, z in v)
             + "</vertices><triangles>" + "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in f)
             + '</triangles></mesh></object></resources><build><item objectid="1" transform="1 0 0 0 1 0 0 0 1 5 0 0"/></build></model>')
    with zipfile.ZipFile(tmp_path / "b.3mf", "w") as z:
        z.writestr("3D/3dmodel.model", model)
    m = geometry.measure(meshio.load(tmp_path / "b.3mf"))
    assert m.volume == pytest.approx(6000 * 1000)  # centimetres
    assert m.lo[0] == pytest.approx(0)  # moved 5 cm along X


# ---------------------------------------------------------------- pictures

def test_preview_and_png(tmp_path):
    img = render.preview(tube(10, 5, 8), size=64)
    assert img.shape == (129, 129, 3)
    assert (img != render.BACKGROUND).any(axis=2).mean() > 0.1
    n = render.save_png(img, tmp_path / "p.png")
    data = (tmp_path / "p.png").read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) == n
    assert struct.unpack(">II", data[16:24]) == (129, 129)
    assert render.image_tokens(513, 513) == 351


def test_top_view_shows_the_hole():
    img = render.view_image(tube(10, 5, 8), "top", 101, 4.0, np.array([0, 0, 4.0]))
    assert (img[50, 50] == render.BACKGROUND).all()  # centre of the hole
    assert not (img[50, 50 + 30] == render.BACKGROUND).all()  # the wall, 7.5 mm out


# ---------------------------------------------------------------- command line

def test_cli(tmp_path, capsys):
    meshio.save_stl(star(12, 10, 7, 5), tmp_path / "g.stl")
    assert cli.main([str(tmp_path / "g.stl"), "-s", "ring=[{r=9,z=2.5,gaps=12}]; holes=0"]) == 0
    assert "spec: all 4 checks ok" in capsys.readouterr().out
    assert cli.main([str(tmp_path / "g.stl"), "-s", "holes=1", "--look"]) == 1
    out = capsys.readouterr().out
    assert "FAIL holes: 0 (want 1)" in out and (tmp_path / "g.png").exists() and "tokens to view" in out
    assert cli.main([str(tmp_path / "g.stl"), "-s", "bogus=1"]) == 2
    assert cli.main([str(tmp_path / "missing.scad")]) == 2
    assert "no such file" in capsys.readouterr().out


def test_python_model_with_relative_path(tmp_path, monkeypatch, capsys):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "m.py").write_text(
        "import os, sys\nsys.path.insert(0, %r)\n" % str(Path(__file__).parent)
        + "from shapes import box\nfrom shapespec.meshio import save_stl\n"
        + "save_stl(box(10, 10, 10), os.environ['SHAPESPEC_OUT'])\n")
    monkeypatch.chdir(tmp_path)
    assert cli.main(["src/m.py", "-o", "out/p.stl", "-s", "size=[10,10,10]"]) == 0
    assert (tmp_path / "out" / "p.stl").exists()


def test_fine_facets_do_not_outline_but_real_edges_do():
    def inner_outline_pixels(t):  # outline pixels at least 4 pixels inside the part's silhouette
        img = render.view_image(t, "iso", 200, 6.0, np.array([0, 0, 5.0]))
        inside = ~(img == render.BACKGROUND).all(axis=2)
        for _ in range(4):
            inside = inside & np.roll(inside, 1, 0) & np.roll(inside, -1, 0) & np.roll(inside, 1, 1) & np.roll(inside, -1, 1)
        return int(((img == render.EDGE).all(axis=2) & inside).sum())

    smooth = inner_outline_pixels(prism(circle(10, 720), 0, 10))
    hexagon = inner_outline_pixels(prism(circle(10, 6), 0, 10))
    assert hexagon - smooth > 60, (hexagon, smooth)  # the hexagon adds two vertical folds
