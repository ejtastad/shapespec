# shapespec

Build, check and preview 3D parts in few tokens, for AI agents that model with code.

> **No longer developed (December 2026).** It works, and its tests pass, but it did not do what it
> was built for. In a second benchmark, agents modelled the same parts with and without shapespec.
> Claude Sonnet got all 116 parts right either way and cost 7 to 34 % more with it. Claude Haiku got
> 94 of 114 right with it and 95 of 115 without. A plain shell with OpenSCAD or build123d is enough.
>
> One reason: the agent writes the spec, so a feature it overlooks is missing from the spec
> too, and the part passes. On one part rebuilt from a noisy scan, the agents that got it right had
> compared their part with the scan itself; most of those using shapespec stopped once their own
> spec passed. If you build something like this, compare with the source file where there is one.

An agent writes OpenSCAD or build123d code, and shapespec does three things with it:

- **builds** it to an STL and returns errors in a few lines
- **checks** the part against a short spec the agent writes from the request (size, volume,
  holes, pieces, points that must be solid or empty, teeth around a circle, coils along a line)
  and prints only what is wrong
- **previews** it on request, as one small image of several views at the same scale (about
  350 tokens), drawn in software with no GPU or display needed

```
$ shapespec gear.scad -s 'size=[52,52,8]; holes=1; ring=[{r=24,z=4,gaps=24}]'
built gear.stl in 0.1 s
gear.stl: 52 × 52 × 8 mm (X -26 to 26, Y -26 to 26, Z 0 to 8); volume 16,102 mm³; watertight; 1 piece; 1 hole; 3,136 triangles
spec: 1 of 5 checks FAILED
FAIL ring r=24 z=4 gaps: 0 (want 24)
```

That gear has no teeth. Its size is right, so a check of size or validity alone passes it.
A failed check says where: how far a test point is from the surface or that it lies outside
the part, which angles around a ring are empty, and which stretches along a line are solid.

## Why

A first benchmark of 660 agent runs (Claude Sonnet and Haiku through Claude Code, 22 parts, five
tool setups, every part graded automatically) found:

- A plain shell with a CAD program was the cheapest setup, and as accurate as the CAD MCP
  servers, which cost 1.2 to 2.6 times as much per correct part, mostly in tool definitions.
- Agents that did check their work used size and validity checks, which passed parts with
  missing teeth and missing bores.

So shapespec is a command for a shell, not another set of tools, and it checks features
named in the request.

## Install

```
pip install .                 # numpy is the only dependency
pip install '.[build123d]'    # to build .py models with build123d
```

OpenSCAD models need `openscad` on the PATH, or `$SHAPESPEC_OPENSCAD`. Python models run
with `$SHAPESPEC_PYTHON` (default: the Python running shapespec), in the model's folder.

## Use

```
shapespec FILE [-s SPEC] [-o OUT.stl] [--look [PNG]] [--views iso,top] [--px 256] [-v] [--json]
```

- `FILE` is model code (`.scad`, or `.py` for build123d or CadQuery), built to `OUT.stl`
  (default: next to it), or a mesh (`.stl`, `.3mf`, `.obj`) to check or preview.
- A `.py` model can export the part itself to `$SHAPESPEC_OUT` (also passed as its first
  argument). If it does not, shapespec exports the shape named `part`, `result` or `model`, or
  else the last shape the script made.
- `--look` saves a PNG. The default views are iso, top, front and right in a 2 × 2 grid, 256
  pixels each. The output gives the image's size in tokens for a Claude model.
- Exit status: 0 when all is well, 1 when a check failed, 2 when the build or the input
  failed.

### Specs

TOML, from a file or inline with `;` between entries. Every key is optional.

| Key | Meaning |
|---|---|
| `size = [52, 52, 8]` | X, Y, Z extent in mm; within 1 % or 0.3 mm (`size_tol`) |
| `volume = "pi*26**2*8"` | mm³: a number, an arithmetic formula, or `[low, high]`; within 3 % (`volume_tol`) |
| `holes = 1` | through-holes and handles (the surface's genus): a tube 1, a mug 1, a plate with 4 bolt holes 4 |
| `pieces = 1` | separate solids; always checked, default 1 |
| `solid = [[15, 0, 4]]` | points that must be inside the part; a point on its surface counts |
| `empty = [[0, 0, 4]]` | points that must be outside it |
| `ring = [{r = 24, z = 4, gaps = 24}]` | empty stretches around a circle about the Z axis (`centre = [x, y]` to move it): teeth, slots, spokes |
| `line = [{from = [10,0,0], to = [10,0,32], runs = 5}]` | solid stretches along a line: coils, ribs, layers; `runs = [5, 6]` for a range |
| `anchor = "box"` | place points and rings from the part's bounding box: X and Y from its centre, Z from its bottom |
| `watertight = false` | don't require a closed surface (it is checked by default) |

Formulas allow arithmetic and Python's `math` functions and constants, nothing else.

## For agents

Paste this into an agent's instructions (CLAUDE.md, a skill, a system prompt):

> To make a 3D part, write OpenSCAD or build123d code and build it with `shapespec`. Before
> modelling, turn the request into a spec covering every feature it names: overall size,
> holes, pieces, points that must be solid or empty, counts of teeth or slots around a
> circle, coils or ribs along a line. Run `shapespec model.scad -o part.stl -s '<spec>'` and fix
> the model until no check fails. Put test points in the middle of features, 1 mm or more from
> any surface; when the part builds on an input file, run `shapespec` on that file first, since
> its holes count too. Use `--look` and view the PNG only when the shape is unclear from the
> text. `shapespec --help` lists the spec keys.

## How it measures

- Vertices closer than 0.0001 mm are joined.
- **Watertight:** every edge belongs to exactly two triangles.
- **Holes:** counted from the Euler characteristic of each closed piece.
- **Inside or outside:** the generalised winding number, which tolerates small gaps.
- **Rings:** use a cross-section at the given height, sampled at 720 points.
- **Lines:** split where they cross the surface, and each stretch is classed at its middle.
  Stretches under 0.2 mm, where a line grazes a face, are ignored.

Previews are orthographic and drawn by a scanline rasterizer. Shading and outlines (at the
part's edge, where its depth jumps, and where its surface folds by about 35° or more) are worked
out from the rendered depth rather than from the triangles, so a finely tessellated twist or loft
looks smooth. An 835,000-triangle part takes about a second for four views.

## License

MIT: see [LICENSE](LICENSE).

## Tests

```
pip install '.[test]' && pytest
```

`tools/regrade_bench.py` grades the saved parts of that benchmark with shapespec and lists any
verdict that differs from the benchmark's own grader; on its 659 parts, none did. The benchmark
itself is not published.
