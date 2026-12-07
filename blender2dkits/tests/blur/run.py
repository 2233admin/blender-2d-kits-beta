"""python blender2dkits/tools/run.py blender2dkits/tests/blur/run.py  -- measures sigma of blender2dkits.blur helpers with 16-bit step edges."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3])))
from blender2dkits import blur

SIZE = 1024
rows = []


def case(name, build, expect, **kw):
    got = blur.measure_sigma(build, size=SIZE, **kw)
    tol = 0.03 if expect < 1.5 else 0.02 * expect
    rows.append((name, expect, got, got - expect, tol, abs(got - expect) <= tol))


def group_node(t, i, sigma, mix_amount):
    n = t.nodes.new("CompositorNodeGroup")
    n.node_tree = blur.ensure_blur_group()
    t.links.new(i, n.inputs["Image"])
    n.inputs["Sigma"].default_value = sigma
    n.inputs["Mix"].default_value = mix_amount
    return n.outputs["Image"]


for s in (0.55, 1.10, 2, 4, 6.5, 12, 31, 49):
    case(f"gaussian {s}", lambda t, i, s=s: blur.gaussian(t, i, s), s)
for s in (0.55, 2, 12):
    case(f"gaussian group {s}", lambda t, i, s=s: blur.gaussian(t, i, s, use_group=True), s)
case("gaussian y-axis (1, 6.5)", lambda t, i: blur.gaussian(t, i, 1.0, 6.5), 6.5, axis="y")
case("gaussian x (4, y=0)", lambda t, i: blur.gaussian(t, i, 4, 0), 4)
case("gaussian alpha edge 4", lambda t, i: blur.gaussian(t, i, 4), 4, channel=3, premultiplied_alpha=True)
for s, m in ((1.35, .45), (1.35, .51), (1.35, 1.0), (4.0, .5), (12.0, .25)):
    case(f"soft {s} mix {m}", lambda t, i, s=s, m=m: blur.soft(t, i, s, m), s * m ** .5)
case("soft alpha 4 mix .5", lambda t, i: blur.soft(t, i, 4, .5), 4 * .5 ** .5, channel=3, premultiplied_alpha=True)
case("soft group 4 mix .5", lambda t, i: group_node(t, i, 4.0, .5), 4 * .5 ** .5)

fr = blur.face_referenced_sigma
checks = [
    ("face_ref 2*3, asset 0", fr(2, 3), 6.0),
    ("face_ref 2*3, asset 6", fr(2, 3, 6), 0.0),
    ("face_ref 4*2, asset 6", fr(4, 2, 6), (64 - 36) ** .5),
    ("face_ref 4*2, scale 2", fr(4, 2, 0, 2), 4.0),
]
ok_pure = all(abs(a - b) < 1e-9 for _, a, b in checks)
ok_pure &= blur.ensure_blur_group() is blur.ensure_blur_group()

print(f"{'case':28}{'target':>9}{'measured':>10}{'err':>8}{'tol':>7}  ok")
for n, e, g, d, t, ok in rows:
    print(f"{n:28}{e:9.3f}{g:10.3f}{d:+8.3f}{t:7.3f}  {'ok' if ok else 'FAIL'}")
for n, a, b in checks:
    print(f"{n:28}{b:9.3f}{a:10.3f}")
bad = [r for r in rows if not r[5]]
print("RESULT:", "PASS" if not bad and ok_pure else f"FAIL ({len(bad)} measurement failures)")
sys.exit(0 if not bad and ok_pure else 1)
