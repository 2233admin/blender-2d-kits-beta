"""blender2dkits.plugins test: technique packs (plugins) that a scene records and reloads.

Run (from the folder that contains blender2dkits/):  python blender2dkits/tools/run.py blender2dkits/tests/plugins/run.py
Prints PASS / FAIL lines and the measured numbers; exits non-zero on any failure.

Packs: packs/k2d_demo_pack (register(): demo_tint shader + demo_rows bake via plugins.register_effect; demo_badge layer via
plugins.layer), packs/k2d_legacy_pack.py (plain fx.register at import time). Written into out/ by this script: a pack that
needs a future toolkit, a broken one, a bad PLUGIN, an entry-point pack (fake dist-info), a pack imported directly
(k2d_gone_pack, deleted before its scene is reopened), a 2.0.0 copy of demo_pack.
Scene: 64 x 48 black; A (4,4,24,20) #c08040 [demo_tint keyed 0 -> 0.5 at frame 3, demo_rows(0.5)]; B (36,4,24,20) #80c0f0
[legacy_gain(0.5)]; badge (8,30,20,14) white border 2 px, fill #20a060. Expected pixels are exact formulas (tolerance 1).

1. discovery without import      5. entry point                 9. reopen: no plugin path (recorded folder)
2. load by path / id, ownership  6. direct import (adopted)    10. reopen: version mismatch warning
3. legacy pack (plain register)  7. render + record + readback 11. reopen: missing plugin message
4. load errors                   8. reopen: plugin path         12. scene without record; tag / require / building
"""
import json
import os
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
HERE = Path(__file__).resolve().parent
import bpy
import numpy as np
from blender2dkits import bake, core, fx, plugins, readback

try:
    from blender2dkits.tools.run import python_exe
    PY = python_exe()
except Exception:                                           # noqa: BLE001 - older launcher
    PY = shutil.which("python") or shutil.which("python3") or "python"

OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
bake.set_cache_dir(OUT / "cache")
PACKS = HERE / "packs"
FAIL = []
W, H = 64, 48
TOL = 1.0


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def raises(fn, *texts):
    """(raised a PluginError containing every text, the message)."""
    try:
        fn()
    except plugins.PluginError as e:
        return all(t in str(e) for t in texts), str(e)
    except Exception as e:      # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"
    return False, "(nothing raised)"


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def new(name, f0=1, f1=3):
    sc = core.new_scene(name, f0, f1, width=W, height=H)
    core.color_layer("bg", (0, 0, W, H), (0, 0, 0, 1), z=1)
    return sc


def render_px(sc, frames, tag):
    paths = core.render(sc, frames, OUT / tag)
    return {f: core.pixels(p) for f, p in zip(frames, paths)}


def near(px, x, y, want):
    got = px[y, x]
    return float(np.abs(got - np.array(want, float)).max()) <= TOL, [int(v) for v in got]


def reopen(blend, tag, frames, plugin_path=None, py_path=None):
    """Fresh Blender on `blend` (reopen.py); plugin_path None = $BLENDER2DKITS_PLUGIN_PATH unset. Returns (info, {frame: px})."""
    out = OUT / tag
    env = dict(os.environ, BLENDER2DKITS_BAKE_CACHE=str(OUT / "cache"))
    env.pop(plugins.ENV, None)
    if plugin_path is not None:
        env[plugins.ENV] = plugin_path
    if py_path is not None:
        env["K2D_TEST_SYSPATH"] = str(py_path)
    cmd = [PY, str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(blend), str(HERE / "reopen.py"), "--", str(out)]
    r = subprocess.run(cmd + [str(f) for f in frames], capture_output=True, text=True, cwd=str(LAB), env=env)
    ok = r.returncode == 0 and (out / "info.json").is_file()
    check(ok, f"fresh Blender {tag}: exit code {r.returncode}" + ("" if ok else "\n" + (r.stdout or "")[-1500:] + (r.stderr or "")[-600:]))
    if not ok:
        return {}, {}
    info = json.loads((out / "info.json").read_text())
    pxs = {f: core.pixels(out / f"F{f:04d}.png") for f in frames if (out / f"F{f:04d}.png").is_file()}
    return info, pxs


# ---------------------------------------------------------------- 1. discovery
print("== discovery without import")
os.environ[plugins.ENV] = str(PACKS)
check(plugins.search_path() == [PACKS], f"search_path() reads ${plugins.ENV} ({plugins.search_path()})")
found = {c["id"]: c for c in plugins.discover()}
d = found.get("demo_pack", {})
check(d.get("version") == "1.2.0" and d.get("module") == "k2d_demo_pack" and d.get("origin") == "path"
      and d.get("effects") == ["demo_tint", "demo_rows"] and d.get("layers") == ["demo_badge"] and Path(d.get("path", "")) == PACKS,
      f"discover() finds demo_pack from its literal PLUGIN dict ({d})")
check(found.get("legacy_pack", {}).get("module") == "k2d_legacy_pack", "discover() finds a single-module pack (legacy_pack)")
check("k2d_demo_pack" not in sys.modules and "k2d_legacy_pack" not in sys.modules, "discover() imported nothing")

# ---------------------------------------------------------------- 2. load by path / id
print("== load by path, by id; ownership")
p = plugins.load(PACKS / "k2d_demo_pack")
check(p.id == "demo_pack" and p.version == "1.2.0" and p.origin == "path" and p.module == "k2d_demo_pack"
      and Path(p.path) == PACKS, f"load(folder) -> Plugin {p.as_dict()}")
check(p.effects == ["demo_tint", "demo_rows"] and p.layers == ["demo_badge"], f"effects owned {p.effects}, layers {p.layers}")
check(plugins.owner("demo_tint") == "demo_pack" and plugins.owner("demo_rows") == "demo_pack" and plugins.owner("invert") is None,
      "owner(): plugin effects belong to demo_pack, built-in effects to nobody")
check(plugins.load(str(PACKS / "k2d_demo_pack")) is p and plugins.load("demo_pack") is p and plugins.get("demo_pack") is p,
      "loading again (path or id) returns the same Plugin; get() works")
check(hasattr(fx, "demo_tint") and fx.spec("demo_rows").stage == "bake" and "demo_tint" in [r["id"] for r in fx.catalog()],
      "the plugin's effects are ordinary fx effects (fx.demo_tint, spec, catalog)")
import k2d_demo_pack as demo                                  # noqa: E402 - the plugin's own module, for its layer builder
check(demo._k2d_registered is True, "register() ran once (module flag)")

# ---------------------------------------------------------------- 3. legacy pack
print("== legacy pack: plain fx.register at import time")
lp = plugins.load("legacy_pack")
check(lp.origin == "path" and lp.effects == ["legacy_gain"] and plugins.owner("legacy_gain") == "legacy_pack",
      f"load(id) via discovery; the effect registered while it imported is attributed ({lp.effects})")


@fx.register("plain_half", "shader", [fx.Param("k", 0.5, "", (0.0, 1.0))], "test: unattributed")
def _plain_half(m, px, p_):
    r, g, b, a = px
    return tuple(m("MULTIPLY", c, p_["k"], clamp=True) for c in (r, g, b)) + (a,)


check(plugins.owner("plain_half") is None and hasattr(fx, "plain_half"), "direct fx.register keeps working, unattributed")

# ---------------------------------------------------------------- 4. load errors
print("== load errors")
write(OUT / "future" / "k2d_future_pack.py",
      "PLUGIN = {'id': 'future_pack', 'version': '1.0.0', 'min_toolkit': '99.0.0'}\n"
      "from blender2dkits import fx\n"
      "fx.register('future_fx', 'shader', [], 'x')(lambda m, px, p: px)\n")
ok, msg = raises(lambda: plugins.load(OUT / "future" / "k2d_future_pack.py"), "future_pack", "99.0.0", plugins.TOOLKIT_VERSION)
check(ok and "k2d_future_pack" not in sys.modules and "future_fx" not in fx.registry(),
      f"min_toolkit newer than this toolkit: PluginError before any import ({msg[:110]})")
write(OUT / "bad" / "k2d_bad_pack.py", "PLUGIN = {'id': 'bad id', 'version': '1.0'}\n")
ok, msg = raises(lambda: plugins.load(OUT / "bad" / "k2d_bad_pack.py"), "PLUGIN[\"id\"]")
check(ok, f"a bad PLUGIN id is refused ({msg[:100]})")
write(OUT / "broken" / "k2d_broken_pack.py", "PLUGIN = {'id': 'broken_pack', 'version': '1.0.0'}\nraise RuntimeError('boom')\n")
ok, msg = raises(lambda: plugins.load(OUT / "broken" / "k2d_broken_pack.py"), "failed to load", "RuntimeError: boom")
check(ok and "broken_pack" not in plugins.loaded(), f"an import error inside the plugin: PluginError, not loaded ({msg[:100]})")
ok, msg = raises(lambda: plugins.load("no_such_pack_xyz"), "no_such_pack_xyz", plugins.ENV)
check(ok, "load() of an unknown name lists where it looked")
check(issubclass(plugins.PluginError, ValueError), "PluginError is a ValueError")

# ---------------------------------------------------------------- 5. entry point
print("== entry point")
EP = OUT / "ep_site"
write(EP / "k2d_ep_pack.py",
      "PLUGIN = {'id': 'ep_pack', 'version': '0.9.0', 'effects': ['ep_fx']}\n"
      "from blender2dkits import fx, plugins\n"
      "def register():\n"
      "    @plugins.register_effect('ep_fx', 'shader', [], 'identity')\n"
      "    def _ep(m, px, p):\n"
      "        return px\n")
write(EP / "k2d_ep_pack-0.9.0.dist-info" / "METADATA", "Metadata-Version: 2.1\nName: k2d-ep-pack\nVersion: 0.9.0\n")
write(EP / "k2d_ep_pack-0.9.0.dist-info" / "entry_points.txt", "[blender2dkits.plugins]\nep_pack = k2d_ep_pack\n")
sys.path.insert(0, str(EP))
e = {c["id"]: c for c in plugins.discover()}.get("ep_pack", {})
check(e.get("origin") == "entry_point" and e.get("module") == "k2d_ep_pack" and e.get("version") == "0.9.0",
      f"discover() lists the 'blender2dkits.plugins' entry point ({e})")
ep = plugins.load("ep_pack")
check(ep.origin == "entry_point" and ep.effects == ["ep_fx"] and plugins.owner("ep_fx") == "ep_pack",
      f"load('ep_pack') through the entry point ({ep.origin}, {ep.effects})")

# ---------------------------------------------------------------- 6. direct import
print("== direct import: register_effect adopts the module's PLUGIN")
write(OUT / "direct" / "k2d_gone_pack.py",
      "PLUGIN = {'id': 'gone_pack', 'version': '1.0.0', 'effects': ['gone_fx']}\n"
      "from blender2dkits import fx, plugins\n"
      "@plugins.register_effect('gone_fx', 'shader', [], 'rgb -> 1 - rgb')\n"
      "def _gone(m, px, p):\n"
      "    r, g, b, a = px\n"
      "    return tuple(m('SUBTRACT', 1.0, c, clamp=True) for c in (r, g, b)) + (a,)\n")
sys.path.insert(0, str(OUT / "direct"))
import k2d_gone_pack                                          # noqa: E402,F401
gp = plugins.loaded().get("gone_pack")
check(gp is not None and gp.origin == "import" and Path(gp.path) == OUT / "direct" and plugins.owner("gone_fx") == "gone_pack",
      f"a plugin imported by hand is adopted ({gp.as_dict() if gp else None})")

# ---------------------------------------------------------------- 7. render, record, readback
print("== render + record + readback")
sc = new("s1")
A = core.color_layer("A", (4, 4, 24, 20), "#c08040", z=2, effects=[fx.demo_tint(0.0), fx.demo_rows(0.5)])
h = fx.of(A)[0]
h.key("amount", 0.0, 1)
h.key("amount", 0.5, 3)
B = core.color_layer("B", (36, 4, 24, 20), "#80c0f0", z=2, effects=[fx.legacy_gain(0.5)])
badge = demo.demo_badge("badge", (8, 30, 20, 14), "#20a060", z=4)
orig = render_px(sc, [1, 3], "s1")
EXP = {1: {(10, 8): (192, 128, 64), (10, 9): (96, 64, 32)}, 3: {(10, 8): (96, 128, 64), (10, 9): (48, 64, 32)}}
COMMON = {(40, 10): (64, 96, 120), (40, 11): (64, 96, 120), (9, 31): (255, 255, 255), (18, 37): (32, 160, 96),
          (2, 2): (0, 0, 0), (30, 40): (0, 0, 0), (27, 43): (255, 255, 255), (28, 43): (0, 0, 0)}


def pixel_checks(pxs, label):
    worst = 0.0
    bad = []
    for f in (1, 3):
        for (x, y), want in {**EXP[f], **COMMON}.items():
            ok_, got = near(pxs[f], x, y, want)
            worst = max(worst, float(np.abs(np.array(got) - want).max()))
            if not ok_:
                bad.append(f"f{f} ({x},{y}) got {got} want {want}")
    check(not bad, f"{label}: plugin shader + bake effects (keyed), legacy effect, plugin layer match the formulas "
                   f"(max err {worst:.0f})" + ("" if not bad else ": " + "; ".join(bad)))


pixel_checks(orig, "render")
rec = json.loads(sc[plugins.SCENE_PROP])
dp = rec.get("demo_pack", {})
check(dp.get("version") == "1.2.0" and dp.get("module") == "k2d_demo_pack" and Path(dp.get("path", "")) == PACKS
      and dp.get("effects") == ["demo_rows", "demo_tint"] and dp.get("layers") == ["badge", "badge_border", "badge_fill"],
      f"scene k2d_plugins records demo_pack ({dp})")
check(rec.get("legacy_pack", {}).get("effects") == ["legacy_gain"] and sorted(rec) == ["demo_pack", "legacy_pack"],
      f"... and legacy_pack; loaded but unused plugins are not recorded ({sorted(rec)})")
check(badge.obj.get("k2d_plugin") == "demo_pack@1.2.0" and bpy.data.objects["badge_fill"].get("k2d_plugin") == "demo_pack@1.2.0"
      and "k2d_plugin" not in A.obj, "objects made by the plugin's layer builder carry k2d_plugin; the user's layer does not")


def flat(rows):
    for r in rows:
        yield r
        yield from flat(r.get("members", []))


rows = {r["name"]: r for r in flat(readback.describe(sc))}
bs = rows["badge"].get("source", {})
check(rows["badge"]["kind"] == "group" and bs.get("plugin") == "demo_pack@1.2.0" and bs.get("rect") == [8, 30, 20, 14],
      f"readback: the badge (a group, so kind stays 'group') has the builder's source plus the plugin ({rows['badge']['kind']}, {bs})")
check(rows["badge_border"]["kind"] == "color" and rows["badge_border"].get("source") == {"plugin": "demo_pack@1.2.0"},
      f"readback: a member row keeps its kind and shows the plugin ({rows['badge_border'].get('source')})")
check([e_["id"] for e_ in rows["A"]["effects"]] == ["demo_tint", "demo_rows"], "readback: A's stack lists the plugin effects")
blend1 = OUT / "s1.blend"
core.save(blend1)

# ---------------------------------------------------------------- 8. reopen with the plugin path
print("== reopen in a fresh Blender, plugin path set, nothing imported by hand")
info, px = reopen(blend1, "s1_reopen_path", [1, 3], str(PACKS))
if info:
    check(info["pre_imported"] == [] and info["loaded_before"] == [] and set(info["record"]) == {"demo_pack", "legacy_pack"},
          f"the fresh Blender starts with no plugin loaded and reads the record ({sorted(info['record'])})")
    check("error" not in info, f"core.render restored the plugins ({info.get('error', 'no error')[:200]})")
    if px:
        dmax = max(float(np.abs(px[f] - orig[f]).max()) for f in (1, 3))
        check(dmax == 0, f"reopened frames identical to the original render (max diff {dmax:.0f})")
        pixel_checks(px, "reopened render")
    ld = info.get("loaded", {})
    check(ld.get("demo_pack", {}).get("origin") == "path" and ld.get("legacy_pack", {}).get("origin") == "path"
          and ld.get("demo_pack", {}).get("version") == "1.2.0", f"both found on ${plugins.ENV} ({ld})")
    check(info["stats"].get("built") == 0 and info["stats"].get("hits") == 2, f"bake cache hit after reopen ({info['stats']})")
    check(info["warnings"] == [], f"no version warning ({info['warnings']})")
    rr = {r["name"]: r for r in info.get("rows", [])}
    check(rr.get("badge", {}).get("kind") == "group" and rr.get("badge", {}).get("source", {}).get("plugin") == "demo_pack@1.2.0",
          "readback in the fresh Blender reports the plugin layer")

# ---------------------------------------------------------------- 9. reopen without the plugin path
print("== reopen, no plugin path: the folder recorded in the scene")
info, px = reopen(blend1, "s1_reopen_recorded", [1, 3], None)
if info:
    check("error" not in info and info["loaded"].get("demo_pack", {}).get("origin") == "recorded",
          f"found through the recorded folder ({info.get('error', '')[:200]} {info['loaded'].get('demo_pack')})")
    if px:
        dmax = max(float(np.abs(px[f] - orig[f]).max()) for f in (1, 3))
        check(dmax == 0, f"frames identical (max diff {dmax:.0f})")

# ---------------------------------------------------------------- 10. version mismatch
print("== version mismatch")
V2 = OUT / "packs_v2"
shutil.copytree(PACKS / "k2d_demo_pack", V2 / "k2d_demo_pack", ignore=shutil.ignore_patterns("__pycache__"))
init = V2 / "k2d_demo_pack" / "__init__.py"
init.write_text(init.read_text(encoding="utf-8").replace("'version': '1.2.0'", "'version': '2.0.0'"), encoding="utf-8")
info, px = reopen(blend1, "s1_reopen_both", [1], os.pathsep.join([str(V2), str(PACKS)]))
if info:
    d2 = info["loaded"].get("demo_pack", {})
    check("error" not in info and d2.get("version") == "1.2.0" and Path(d2.get("path", "")) == PACKS and info["warnings"] == [],
          f"two versions on the plugin path: the recorded version 1.2.0 is preferred over the first folder's 2.0.0 ({d2})")
info, px = reopen(blend1, "s1_reopen_v2", [1, 3], str(V2))
if info:
    d2 = info["loaded"].get("demo_pack", {})
    check("error" not in info and d2.get("version") == "2.0.0" and Path(d2.get("path", "")) == V2,
          f"only 2.0.0 available: it is loaded ({d2})")
    w = info["warnings"]
    check(len(w) == 1 and "PluginWarning" in w[0] and "demo_pack 1.2.0" in w[0] and "loaded 2.0.0" in w[0] and "major" in w[0]
          and info["last_warnings"] == [w[0].split(": ", 1)[1]], f"one PluginWarning names both versions ({w})")
    if px:
        dmax = max(float(np.abs(px[f] - orig[f]).max()) for f in (1, 3))
        check(dmax == 0, f"the render still works with the newer version (max diff {dmax:.0f})")
sc["k2d_plugins"] = json.dumps(dict(rec, demo_pack=dict(rec["demo_pack"], version="1.1.0")))
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    plugins.ensure(sc)
ws = [str(x.message) for x in caught if issubclass(x.category, plugins.PluginWarning)]
check(len(ws) == 1 and "1.1.0" in ws[0] and "loaded 1.2.0" in ws[0] and "should be the same" in ws[0],
      f"a minor mismatch warns more mildly ({ws})")
check(json.loads(sc["k2d_plugins"])["demo_pack"]["version"] == "1.2.0", "ensure() re-records the loaded version")

# ---------------------------------------------------------------- 11. missing plugin
print("== missing plugin")
sc2 = new("s2")
D = core.color_layer("D", (4, 4, 24, 20), "#c18040", z=2, effects=[fx.gone_fx(), fx.demo_tint(0.5)])
px2 = render_px(sc2, [1], "s2")
ok_, got = near(px2[1], 10, 10, (31, 127, 191))
check(ok_, f"gone_fx + demo_tint render: 1 - c, then red halved (got {got}, want [31, 127, 191])")
check(sorted(json.loads(sc2["k2d_plugins"])) == ["demo_pack", "gone_pack"], "s2 records gone_pack and demo_pack")
blend2 = OUT / "s2.blend"
core.save(blend2)
shutil.rmtree(OUT / "direct")
(OUT / "empty").mkdir()
info, _ = reopen(blend2, "s2_reopen_missing", [1], str(OUT / "empty"))
if info:
    err = info.get("error", "")
    need = ["needs 1 plugin that cannot be found", "gone_pack 1.0.0", "'k2d_gone_pack'", "effects: gone_fx", plugins.ENV,
            str(OUT / "empty"), "entry points", str(OUT / "direct") + " (missing)", "plugins.load(path)"]
    lacking = [t for t in need if t not in err]
    check(info.get("error_type") == "PluginError" and not lacking,
          "reopen without the plugin: one PluginError lists the plugin, its version, module, effects and every place looked in"
          + ("" if not lacking else f" -- missing {lacking}"))
    check("  - demo_pack" not in err, "demo_pack (found through its recorded folder) is not listed as missing")
    print("   message:\n      " + err.replace("\n", "\n      "))
s_fake = new("s_fake")
s_fake["k2d_plugins"] = json.dumps({"nope_pack": {"version": "3.1.0", "module": "k2d_nope", "path": "Z:/nowhere", "effects": ["nope_fx"], "layers": []}})
ok, msg = raises(lambda: plugins.ensure(s_fake), "nope_pack 3.1.0", "k2d_nope", "nope_fx", "Z:")
check(ok, "plugins.ensure in-process: the same message for a recorded plugin that is not there")
ok, msg = raises(lambda: bake.ensure(s_fake), "nope_pack")
check(ok, "bake.ensure calls plugins.ensure (raises the same error)")
del s_fake["k2d_plugins"]

# ---------------------------------------------------------------- 12. no record; tag, require, building
print("== a scene without a record; tag / require / building")
sc3 = new("s3")
core.color_layer("B", (36, 4, 24, 20), "#80c0f0", z=2, effects=[fx.legacy_gain(0.5)])
core.save(OUT / "s3.blend")
del sc3["k2d_plugins"]
bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "s3_norecord.blend"), relative_remap=False)
info, px = reopen(OUT / "s3_norecord.blend", "s3_reopen_path", [1], str(PACKS))
if info:
    ok_, got = (near(px[1], 40, 10, (64, 96, 120)) if px else (False, None))
    check("error" not in info and info["loaded"].get("legacy_pack", {}).get("origin") == "path" and ok_,
          f"no record: the unknown effect id is found in a discovered PLUGIN['effects'] and loaded (pixel {got})")
info, _ = reopen(OUT / "s3_norecord.blend", "s3_reopen_nopath", [1], None)
if info:
    check("unknown effect 'legacy_gain'" in info.get("error", ""),
          f"no record and nothing discovered: fx's usual error is unchanged ({info.get('error', '')[:80]})")

sc4 = new("s4")
P = core.color_layer("P", (0, 0, 8, 8), "#ffffff", z=3, effects=[fx.plain_half(0.5)])
check("k2d_plugins" not in sc4 or "plain_half" not in json.dumps(plugins.record(sc4)),
      "an unattributed effect never lands in the record")
plugins.tag(P, "legacy_pack")
check(P.obj["k2d_plugin"] == "legacy_pack@0.3.0" and json.loads(P.obj["k2d_source"]) == {"plugin": "legacy_pack@0.3.0"},
      "tag() marks an object by hand")
plugins.require(sc4, "ep_pack")
r4 = plugins.record(sc4)
check(r4.get("ep_pack", {}).get("manual") is True and r4["legacy_pack"]["layers"] == ["P"],
      f"require() keeps a plugin in the record with nothing attributed to it ({sorted(r4)})")
ok, msg = raises(lambda: plugins.building().__enter__())
check(ok and "no plugin given" in msg, "building() with no plugin and none loading is refused")
n0 = len(bpy.data.objects)
try:
    with plugins.building("demo_pack"):
        core.color_layer("Q", (0, 0, 4, 4), "#ff0000", z=5)
        raise RuntimeError("stop")
except RuntimeError:
    pass
check(len(bpy.data.objects) == n0 + 1 and "k2d_plugin" not in bpy.data.objects["Q"],
      "an exception inside building(): nothing is tagged")
with plugins.building("demo_pack"):
    with plugins.building("legacy_pack"):
        core.color_layer("R1", (0, 0, 4, 4), "#ff0000", z=6)
    core.color_layer("R2", (0, 0, 4, 4), "#ff0000", z=7)
check(bpy.data.objects["R1"]["k2d_plugin"] == "legacy_pack@0.3.0" and bpy.data.objects["R2"]["k2d_plugin"] == "demo_pack@1.2.0",
      "nested building(): the innermost plugin wins")



@plugins.layer(plugin="demo_pack", kind="demo_dot")
def demo_dot(name, x, y):
    return core.color_layer(name, (x, y, 2, 2), "#ffffff", z=8)


demo_dot("dot", 1, 1)
rd = {r["name"]: r for r in readback.describe(sc4)}.get("dot", {})
check(rd.get("kind") == "demo_dot" and rd.get("source") == {"plugin": "demo_pack@1.2.0"},
      f"layer(kind=...) on a plain layer: readback reports the plugin's kind and source ({rd.get('kind')}, {rd.get('source')})")

# ---------------------------------------------------------------- 13. dotted submodule direct import + reopen
print("== dotted submodule direct import + reopen")
SUB_ROOT = OUT / "subpkg_root"
write(SUB_ROOT / "k2d_subpkg" / "__init__.py", "")
write(SUB_ROOT / "k2d_subpkg" / "sub_kit.py", """
from blender2dkits import core, fx, plugins

PLUGIN = {
    'id': 'sub_kit',
    'version': '0.4.0',
    'effects': ['sub_tint'],
    'layers': ['sub_box'],
}

@plugins.register_effect('sub_tint', 'shader', [fx.Param('k', 0.5, '', (0.0, 1.0))], 'test: scale green')
def _sub_tint(m, px, p):
    r, g, b, a = px
    return (r, m('MULTIPLY', g, p['k'], clamp=True), b, a)

@plugins.layer(kind='sub_box')
def sub_box(name, rect, color, z=2, effects=None):
    return core.color_layer(name, rect, color, z=z, effects=effects)
""")
sys.path.insert(0, str(SUB_ROOT))
import k2d_subpkg.sub_kit as sub_kit                         # noqa: E402 - test direct submodule import

sp = plugins.get("sub_kit")
check(sp.module == "k2d_subpkg.sub_kit" and sp.origin == "import" and Path(sp.path) == SUB_ROOT.resolve(),
      f"dotted submodule adopted with full module name ({sp.as_dict()})")
sc5 = new("s5")
sub_kit.sub_box("S", (4, 4, 20, 20), (0.8, 0.8, 0.4, 1.0), z=2, effects=[fx.sub_tint(0.25)])
px5 = render_px(sc5, [1], "s5")
rec5 = json.loads(sc5["k2d_plugins"])["sub_kit"]
check(rec5["module"] == "k2d_subpkg.sub_kit" and rec5["effects"] == ["sub_tint"] and rec5["layers"] == ["S"],
      f"scene records dotted submodule, effects and layers ({rec5})")
blend5 = OUT / "s5_subpkg.blend"
core.save(blend5)
info, px5_rec = reopen(blend5, "s5_reopen_recorded", [1], None)
if info:
    check("error" not in info and info["loaded"].get("sub_kit", {}).get("module") == "k2d_subpkg.sub_kit"
          and info["loaded"].get("sub_kit", {}).get("origin") == "recorded",
          f"reopen via recorded folder loads dotted submodule ({info.get('error', '')[:160]} {info['loaded'].get('sub_kit')})")
    if px5_rec:
        check(float(np.abs(px5_rec[1] - px5[1]).max()) == 0, "dotted submodule recorded reopen matches original pixels")
sc5["k2d_plugins"] = json.dumps({"sub_kit": dict(rec5, path="")})
blend5b = OUT / "s5_subpkg_syspath.blend"
bpy.ops.wm.save_as_mainfile(filepath=str(blend5b))
info, px5_sys = reopen(blend5b, "s5_reopen_syspath", [1], None, py_path=SUB_ROOT)
if info:
    check("error" not in info and info["loaded"].get("sub_kit", {}).get("origin") == "name"
          and info["loaded"].get("sub_kit", {}).get("module") == "k2d_subpkg.sub_kit",
          f"reopen via sys.path imports dotted submodule cleanly ({info.get('error', '')[:160]} {info['loaded'].get('sub_kit')})")
    if px5_sys:
        check(float(np.abs(px5_sys[1] - px5[1]).max()) == 0, "dotted submodule sys.path reopen matches original pixels")

print()
print(f"{len(FAIL)} FAIL" if FAIL else "ALL PASS")
sys.exit(1 if FAIL else 0)
