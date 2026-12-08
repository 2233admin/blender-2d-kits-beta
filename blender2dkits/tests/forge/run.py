"""blender2dkits.forge test: derive, chain, parts, namespaced ids, project-local packs, scaffolding, save + reopen, readback.

Run (from the folder that contains blender2dkits/):  python blender2dkits/tools/run.py blender2dkits/tests/forge/run.py
Prints PASS / FAIL lines and the measured numbers; exits non-zero on any failure.

Scene: 96 x 64, black ground, block A (12, 8, 72, 48) #c08040 carrying the effect under test. Equality checks compare two renders
pixel by pixel (the new effect against the same effects written out in a stack); the expected maximum difference is 0 unless
a line says otherwise.

 1. namespaced ids                       7. chain: bake steps, mixed chain refused, bad expose
 2. part: comp / shader / bake / socket  8. project pack: write, load, requires, owner, record
 3. derive: comp                         9. the ink_glitch example: shape + keys + save + reopen + moved project
 4. derive: shader, bake, from derived  10. scaffold: new() templates and --from copies (every registered effect)
 5. derive: errors, warnings, conflicts 11. comp_group: version follows the source
 6. chain: comp, shader, mixed stages   12. forge.smoke, the command line without Blender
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
import blender2dkits
from blender2dkits import bake, check, core, fx, forge, plugins, readback, shape
from blender2dkits.tools.run import python_exe

print("blender2dkits from", blender2dkits.__file__, flush=True)
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
bake.set_cache_dir(OUT / "cache")
FAIL = []
W, H = 96, 64
PY = python_exe()


def check_(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def raises(fn, *texts, exc=ValueError):
    try:
        fn()
    except exc as e:
        return all(t in str(e) for t in texts), str(e)[:200]
    except Exception as e:                                          # noqa: BLE001
        return False, f"{type(e).__name__}: {str(e)[:200]}"
    return False, "(nothing raised)"


def quiet():
    """Effects defined in this script are not in a pack: forge warns, which is what section 5 checks; elsewhere keep it quiet."""
    w = warnings.catch_warnings()
    w.__enter__()
    warnings.simplefilter("ignore", plugins.PluginWarning)
    return w


QUIET = quiet()


def new(name, f1=1, color="#c08040"):
    sc = core.new_scene(name, 1, f1, width=W, height=H)
    core.color_layer("bg", (0, 0, W, H), "#000000", z=1)
    L = core.color_layer("A", (12, 8, 72, 48), color, z=2)
    return sc, L


def render(tag, effects, frames=(1,), keys=None, f1=None, color="#c08040", shape_layer=False):
    """Render a scene whose layer A has `effects`; keys = [(index, param, [(frame, value), ...])]. Returns {frame: pixels}."""
    sc, L = new(tag, f1 or max(frames), color)
    fx.set(L, effects)
    for idx, param, ks in keys or []:
        h = fx.of(L)[idx]
        for f, v in ks:
            h.key(param, v, f)
    paths = core.render(sc, list(frames), OUT / tag)
    return {f: core.pixels(p) for f, p in zip(frames, paths)}


def maxdiff(a, b):
    return int(np.abs(a.astype(int) - b.astype(int)).max())


def same(msg, a, b, tol=0):
    d = max(maxdiff(a[f], b[f]) for f in a)
    check_(d <= tol, f"{msg} (max diff {d}, tolerance {tol})")
    return d


def differs(msg, a, b, at_least=4):
    d = max(maxdiff(a[f], b[f]) for f in a)
    check_(d >= at_least, f"{msg} (max diff {d}, at least {at_least})")


# ---------------------------------------------------------------- 1. namespaced ids
print("== namespaced effect ids")


@fx.register("local.t_ns", "shader", [fx.Param("k", 0.5, "", (0.0, 1.0), "red multiplier")], "test: scale red")
def _t_ns(m, px, p):
    r, g, b, a = px
    return (m("MULTIPLY", r, p["k"], clamp=True), g, b, a)


check_(hasattr(fx, "local") and fx.local.t_ns(0.25).id == "local.t_ns" and fx.local.t_ns(k=0.25).params == {"k": 0.25},
       "fx.local.t_ns(...) builds the Effect of 'local.t_ns'")
check_(fx.make("local.t_ns", 0.25).params == {"k": 0.25} and fx.spec("local.t_ns").stage == "shader", "fx.make(id) and fx.spec(id) take namespaced ids")
check_("local.t_ns" in [r["id"] for r in fx.catalog()], "fx.catalog() lists it")
ok, msg = raises(lambda: fx.register("core.bad", "shader")(lambda m, px, p: px), "namespace 'core' is already used")
check_(ok and "core.bad" not in fx.registry(), f"a namespace that hides an fx attribute is refused and leaves nothing registered ({msg})")
ok, msg = raises(lambda: fx.register("a.b.c", "shader")(lambda m, px, p: px), "namespaced id")
check_(ok and "a.b.c" not in fx.registry(), f"a malformed namespaced id is refused ({msg})")
ok, msg = raises(lambda: fx.register("local.t_ns", "shader")(lambda m, px, p: px), "already registered")
check_(ok, f"the same namespaced id twice is refused ({msg})")
ok, msg = raises(lambda: fx.derive("invert", "invert", ns="")(), "already registered")
check_(ok, f"a derived effect without a namespace cannot take a built-in id ({msg})")
d0 = fx.derive("invert", "invert")
check_(d0.id == "local.invert" and fx.local.invert is d0 and fx.invert(1.0).id == "invert",
       "the same short name under local. does not touch the built-in effect")
a = render("t1_a", [fx.local.t_ns(0.5)])
b = render("t1_b", [])
r_a, r_b = a[1][32, 40], b[1][32, 40]
check_(abs(float(r_a[0]) - float(r_b[0]) * 0.5) <= 1.0 and r_a[1] == r_b[1], f"fx.local.t_ns(0.5) halves red ({r_b.tolist()} -> {r_a.tolist()})")

# ---------------------------------------------------------------- 2. part
print("== part: a registered effect as a building block")


@fx.register("local.t_part_ink", "comp", [fx.Param("r", 3.0, "px", (0.0, None), "bleed radius")], "test: ink_bleed through fx.part")
def _t_part_ink(g, img, p, ctx):
    return fx.part("ink_bleed")(g, img, ctx, bleed_radius=p["r"])


@fx.register("local.t_part_shader", "shader", [fx.Param("a", 0.5, "", (0.0, None), "brightness")], "test: brightness through fx.part")
def _t_part_shader(m, px, p):
    return fx.part("brightness")(m, px, amount=p["a"])


base_ink = render("t2_base", [fx.ink_bleed(bleed_radius=3)])
same("a comp part with defaults filled in equals the effect (static radius)", render("t2_a", [fx.local.t_part_ink(3)]), base_ink)
frames = (1, 2, 3)
keyed = render("t2_k", [fx.local.t_part_ink(1)], frames, keys=[(0, "r", [(1, 1.0), (3, 7.0)])])
stack_k = render("t2_ks", [fx.ink_bleed(bleed_radius=1)], frames, keys=[(0, "bleed_radius", [(1, 1.0), (3, 7.0)])])
same("a keyed parameter reaches the part as a socket: equals the keyed stack effect over 3 frames", keyed, stack_k)
differs("the keyed ramp changes the picture between frame 1 and 3", {1: keyed[1]}, {1: keyed[3]}, 1)
same("a shader part equals the effect", render("t2_s", [fx.local.t_part_shader(0.6)]), render("t2_sb", [fx.brightness(0.6)]))
ok, msg = raises(lambda: fx.part("ink_bleed", bleed_radius=-1), "within")
check_(ok, f"part(...) validates what it is given ({msg})")
ok, msg = raises(lambda: fx.part("ink_bleed")(None, None, None, nope=1), "no parameter 'nope'")
check_(ok, f"an override naming no parameter is refused ({msg})")
check_(fx.part("scan_jitter", chromatic=0, channels="br").params["channels"] == 1, "part() goes through the effect's own constructor (channels='br' -> 1)")
check_(fx.part(fx.invert(0.5)).params == {"amount": 0.5}, "part(Effect) wraps an Effect as it is")


@fx.register("local.t_bake_gain", "bake", [fx.Param("gain", 0.5, "", (0.0, 1.0), "colour gain")], "test: colour * gain", frame_dependent=False)
def _t_bake_gain(frame_rgba, p, ctx):
    out = frame_rgba.copy()
    out[..., :3] *= p["gain"]
    return out


frm = np.random.default_rng(3).random((8, 8, 4)).astype(np.float32)
frm[..., 3] = 1.0
got = fx.part("local.t_bake_gain", gain=0.25)(frm)
check_(np.allclose(got[..., :3], frm[..., :3] * 0.25) and np.array_equal(got[..., 3], frm[..., 3]), "a bake part runs on a numpy frame (ctx made up)")
check_(np.allclose(bake.run(fx.local.t_bake_gain(0.25), frm)[..., :3], np.rint(frm[..., :3] * 0.25 * 255) / 255, atol=1 / 255), "bake.run agrees with it")

# ---------------------------------------------------------------- 3. derive: comp
print("== derive: a comp effect")
soft_ink = fx.derive("ink_bleed", "t_soft_ink", defaults={"bleed_radius": 3.0, "bleed_opacity": 0.3}, lock={"wicking": 0.0, "fiber_breakup": 0.0})
sp = fx.spec("local.t_soft_ink")
check_(sp.stage == "comp" and [p.name for p in sp.params if p.name in ("wicking", "fiber_breakup")] == []
       and next(p for p in sp.params if p.name == "bleed_radius").default == 3.0
       and next(p for p in sp.params if p.name == "bleed_radius").range == (0.0, None), "derived: same stage, frozen parameters gone, new defaults, base ranges kept")
check_(len(sp.params) == len(fx.spec("ink_bleed").params) - 2, f"{len(sp.params)} parameters = the base's {len(fx.spec('ink_bleed').params)} - 2 frozen")
check_(sp.doc.startswith(fx.spec("ink_bleed").doc) and "derived from fx.ink_bleed" in sp.doc and "wicking=0.0" in sp.doc, "the doc says what it was derived from and what is frozen")
a = render("t3_a", [fx.local.t_soft_ink()])
b = render("t3_b", [fx.ink_bleed(bleed_radius=3, bleed_opacity=0.3, wicking=0, fiber_breakup=0)])
same("derived with defaults + locks equals the base with the same values", a, b)
differs("the derived defaults really differ from the base's defaults", a, render("t3_c", [fx.ink_bleed()]), 1)
same("a call can still change a free parameter", render("t3_d", [fx.local.t_soft_ink(bleed_radius=6)]),
     render("t3_e", [fx.ink_bleed(bleed_radius=6, bleed_opacity=0.3, wicking=0, fiber_breakup=0)]))
ok, msg = raises(lambda: fx.local.t_soft_ink(wicking=2.0), "wicking is frozen at 0.0")
check_(ok, f"passing a frozen parameter is refused with its frozen value ({msg})")
ok, msg = raises(lambda: fx.local.t_soft_ink(bleed_radis=2.0), "no parameter 'bleed_radis'")
check_(ok, f"a typo is refused, not ignored ({msg})")
# the base constructor still works through the derived one (a name for a menu parameter)
d_mode = fx.derive("ink_bleed", "t_screen_ink", defaults={"bleed_mode": "screen"})
check_(fx.local.t_screen_ink().params["bleed_mode"] == "screen" and fx.local.t_screen_ink(bleed_mode="normal").params["bleed_mode"] == "normal",
       "a data-type default can be changed and overridden")
# scan_jitter: its factory turns channels='br' into an index; the derived default for another parameter must survive that
d_sj = fx.derive("scan_jitter", "t_pure_jitter", defaults={"amount": 9.0}, lock={"chromatic": 0.0})
e = fx.local.t_pure_jitter(channels="br", density=0.5)
check_(e.params["amount"] == 9.0 and e.params["channels"] == 1 and e.params["density"] == 0.5 and "chromatic" not in e.params,
       f"base factory forwarded: names -> indices, the new default kept ({e.params})")
same("derived scan_jitter equals the base with the same values", render("t3_f", [fx.local.t_pure_jitter(channels="br")]),
     render("t3_g", [fx.scan_jitter(amount=9, chromatic=0, channels="br")]))
# vignette's factory fills every key itself and renames centre -> centre_x / centre_y
d_vg = fx.derive("vignette", "t_vig", defaults={"amount": 0.7})
check_(fx.local.t_vig().params["amount"] == 0.7 and fx.local.t_vig(center=(0.2, 0.3)).params["center_x"] == 0.2,
       "a base factory that fills every key: the new default survives, and its renamed arguments work")
# add + wrap
d_add = fx.derive("ink_bleed", "t_ink_r", lock={"bleed_radius": 1.0}, add=[fx.Param("radius", 4.0, "px", (0.0, 50.0), "the knob")],
                  wrap=lambda base, g, img, p, ctx: base(bleed_radius=p["radius"]))
check_(fx.spec("local.t_ink_r").params[-1].name == "radius" and "bleed_radius" not in [p.name for p in fx.spec("local.t_ink_r").params],
       "add= appends a parameter; lock hides the one it feeds")
frames = (1, 2, 3)
a = render("t3_h", [fx.local.t_ink_r(radius=1)], frames, keys=[(0, "radius", [(1, 1.0), (3, 8.0)])])
b = render("t3_i", [fx.ink_bleed(bleed_radius=1)], frames, keys=[(0, "bleed_radius", [(1, 1.0), (3, 8.0)])])
same("an added keyed parameter drives a base parameter through wrap: equals the base keyed directly", a, b)
# wrap runs the base on another input: blur first, then the base
d_in = fx.derive("ink_bleed", "t_blur_ink", wrap=lambda base, g, img, p, ctx: base(fx.part("blur", 2)(g, img, ctx)))
same("base(other_input) in wrap = a stack [blur, base]", render("t3_j", [fx.local.t_blur_ink()]), render("t3_k", [fx.blur(2), fx.ink_bleed()]))

# ---------------------------------------------------------------- 4. derive: shader, bake, from a derived effect
print("== derive: shader, bake, derived from derived")
d_sh = fx.derive("brightness", "t_half", defaults={"amount": 0.5})
same("derived shader effect equals the base", render("t4_a", [fx.local.t_half()]), render("t4_b", [fx.brightness(0.5)]))
d_sh2 = fx.derive("levels", "t_gamma_only", lock={"in_black": 0.0, "in_white": 1.0, "out_black": 0.0, "out_white": 1.0, "r": 1.0, "g": 1.0, "b": 1.0})
same("a shader effect with all but gamma frozen", render("t4_c", [fx.local.t_gamma_only(gamma=1.8)]), render("t4_d", [fx.levels(gamma=1.8)]))
dd = fx.derive("local.t_half", "t_quarter", defaults={"amount": 0.25})
check_(fx.local.t_quarter().params == {"amount": 0.25}, "derive from a derived effect")
same("... and it renders", render("t4_e", [fx.local.t_quarter()]), render("t4_f", [fx.brightness(0.25)]))
# bake
bd1 = fx.derive("local.t_bake_gain", "t_bake_dark", lock={"gain": 0.25})
bd2 = fx.derive("local.t_bake_gain", "t_bake_light", lock={"gain": 0.75})
h1, h2 = bake._code_hash(fx.spec("local.t_bake_dark").builder), bake._code_hash(fx.spec("local.t_bake_light").builder)
check_(h1 != h2, f"bake cache identity: two derives of one base with different frozen values hash differently ({h1} vs {h2})")
check_(fx.spec("local.t_bake_dark").stage == "bake" and fx.spec("local.t_bake_dark").frame_dependent is False, "bake stage and frame_dependent are inherited")
a = render("t4_g", [fx.local.t_bake_dark(), fx.local.t_bake_light()])
b = render("t4_h", [fx.local.t_bake_gain(0.25), fx.local.t_bake_gain(0.75)])
same("two derived bake effects in one stack equal the base with those gains", a, b, 1)
differs("... and differ from each other's single result", a, render("t4_i", [fx.local.t_bake_dark()]), 4)


def _wrap_twice(base, frame_rgba, p, ctx):
    return base(base(frame_rgba))


bd3 = fx.derive("local.t_bake_gain", "t_bake_twice", lock={"gain": 0.5}, wrap=_wrap_twice)
check_(bake._code_hash(fx.spec("local.t_bake_twice").builder) != bake._code_hash(fx.spec("local.t_bake_dark").builder), "a wrapper changes the cache identity")
a = render("t4_j", [fx.local.t_bake_twice()])
b = render("t4_k", [fx.local.t_bake_gain(0.25)])
same("a bake wrapper that runs the base twice = gain squared", a, b, 1)

# ---------------------------------------------------------------- 5. derive errors
print("== derive: errors")
for what, fn, *texts in (
        ("a base that is not registered", lambda: fx.derive("no_such_effect", "x"), "unknown effect"),
        ("a default naming no parameter", lambda: fx.derive("invert", "t_e1", defaults={"nope": 1}), "not a parameter of fx.invert"),
        ("a lock naming no parameter", lambda: fx.derive("invert", "t_e2", lock={"nope": 1}), "not a parameter of fx.invert"),
        ("a parameter both defaulted and locked", lambda: fx.derive("invert", "t_e3", defaults={"amount": 1}, lock={"amount": 1}), "both in defaults and lock"),
        ("a default out of range", lambda: fx.derive("invert", "t_e4", defaults={"amount": -3}), "within"),
        ("an added parameter that already exists", lambda: fx.derive("invert", "t_e5", add=[fx.Param("amount", 1.0)]), "already exists")):
    ok, msg = raises(fn, *texts)
    check_(ok, f"{what}: ValueError ({msg})")
check_(not any(k.startswith("local.t_e") for k in fx.registry()), "a failed derive registers nothing")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    fx.derive("invert", "t_loose")
check_(any(issubclass(w.category, plugins.PluginWarning) and "not defined inside a plugin pack" in str(w.message) for w in caught),
       "an effect derived in a plain script warns that a saved .blend cannot restore it")
check_(plugins.owner("local.t_loose") is None, "... and is owned by nobody")

# ---------------------------------------------------------------- 6. chain
print("== chain: comp, shader, mixed node stages")
ch = fx.chain("t_ink_glitch", [fx.ink_bleed(bleed_radius=3, bleed_opacity=0.5), fx.scan_jitter(amount=5, chromatic=0, density=0.6, seed=2)],
              expose={"radius": "0.bleed_radius", "shake": "scan_jitter.amount"})
sp = fx.spec("local.t_ink_glitch")
check_(sp.stage == "comp" and [p.name for p in sp.params] == ["radius", "shake"], f"chain exposes exactly the named parameters ({[p.name for p in sp.params]})")
check_(sp.params[0].default == 3.0 and sp.params[0].unit == "px" and sp.params[0].keyable and sp.params[0].range == (0.0, None)
       and sp.params[1].default == 5.0, "unit, range and keyable come from the first target; the default from the step")
stack = [fx.ink_bleed(bleed_radius=3, bleed_opacity=0.5), fx.scan_jitter(amount=5, chromatic=0, density=0.6, seed=2)]
same("chain with defaults equals the same two effects in a stack", render("t6_a", [fx.local.t_ink_glitch()]), render("t6_b", stack))
same("chain with changed knobs equals the stack with those values", render("t6_c", [fx.local.t_ink_glitch(radius=6, shake=11)]),
     render("t6_d", [fx.ink_bleed(bleed_radius=6, bleed_opacity=0.5), fx.scan_jitter(amount=11, chromatic=0, density=0.6, seed=2)]))
frames = (1, 2, 3)
a = render("t6_e", [fx.local.t_ink_glitch()], frames, keys=[(0, "radius", [(1, 1.0), (3, 8.0)]), (0, "shake", [(1, 0.0), (3, 12.0)])])
b = render("t6_f", [fx.ink_bleed(bleed_radius=1, bleed_opacity=0.5), fx.scan_jitter(amount=0, chromatic=0, density=0.6, seed=2)], frames,
           keys=[(0, "bleed_radius", [(1, 1.0), (3, 8.0)]), (1, "amount", [(1, 0.0), (3, 12.0)])])
same("both knobs keyed on one row equal the two effects keyed separately, over 3 frames", a, b)
sc, L = new("t6_g", 3)
fx.set(L, [fx.local.t_ink_glitch()])
fx.of(L)[0].key("shake", 0.0, 1, curve="ease-out")
fx.of(L)[0].key("shake", 12.0, 3)
rows = readback.describe(sc)
eff = next(r for r in rows if r["name"] == "A")["effects"]
check_(len(eff) == 1 and eff[0]["id"] == "local.t_ink_glitch" and eff[0]["stage"] == "comp" and isinstance(eff[0]["params"]["shake"], dict)
       and eff[0]["params"]["shake"]["frames"] == [1.0, 3.0] and eff[0]["params"]["radius"] == 3.0,
       f"readback shows one row with its keyed parameter (shake frames {eff[0]['params']['shake']['frames']}, values {eff[0]['params']['shake']['values']})")
ch2 = fx.chain("t_both", [fx.ink_bleed(bleed_opacity=0.2), fx.scan_jitter(mix=0.2, chromatic=0)],
               expose={"amount": ["0.bleed_opacity", "1.mix"], "r": {"to": "0.bleed_radius", "default": 2, "range": (0, 20), "doc": "the radius"}})
sp = fx.spec("local.t_both")
check_(sp.params[0].default == 0.2 and sp.params[1].default == 2.0 and sp.params[1].range == (0, 20) and sp.params[1].doc == "the radius",
       "a knob with two targets (default from the first) and the dict form (default, range, doc)")
same("one knob drives both targets", render("t6_h", [fx.local.t_both(amount=0.6)]),
     render("t6_i", [fx.ink_bleed(bleed_opacity=0.6, bleed_radius=2), fx.scan_jitter(mix=0.6, chromatic=0)]))
# shader chain and shader + comp chain
fx.chain("t_tone", [fx.brightness(0.8), fx.contrast(1.2)], expose={"b": "0.amount"})
check_(fx.spec("local.t_tone").stage == "shader", "all-shader steps make a shader effect")
same("shader chain equals the stack (both in the material)", render("t6_j", [fx.local.t_tone(0.7)]), render("t6_k", [fx.brightness(0.7), fx.contrast(1.2)]))
fx.chain("t_mixed", [fx.brightness(0.8), fx.blur(2), fx.contrast(1.2)], expose={"b": "0.amount", "s": "1.sigma_x"})
check_(fx.spec("local.t_mixed").stage == "comp", "shader and comp steps make a comp effect (shader runs wrapped as in a stack)")
d = same("shader + comp chain equals the stack (shader runs sit in the compositor in the chain, in the material in the stack)",
         render("t6_l", [fx.local.t_mixed(0.7, 3)]), render("t6_m", [fx.brightness(0.7), fx.blur(3, 2), fx.contrast(1.2)]), 1)
# chain of chain
fx.chain("t_nest", [fx.local.t_tone(0.9), fx.local.t_ink_glitch(shake=7)], expose={"s": "local.t_ink_glitch.shake"})
same("a chain of chains", render("t6_n", [fx.local.t_nest(7)]), render("t6_o", [fx.brightness(0.9), fx.contrast(1.2)] + stack[:1]
                                                                       + [fx.scan_jitter(amount=7, chromatic=0, density=0.6, seed=2)]), 1)

# ---------------------------------------------------------------- 7. chain: bake, mixed, bad expose
print("== chain: bake steps, refusals")
fx.chain("t_bake2", [fx.local.t_bake_gain(0.5), fx.local.t_bake_gain(0.5)], expose={"g": "0.gain"})
check_(fx.spec("local.t_bake2").stage == "bake" and fx.spec("local.t_bake2").frame_dependent is False, "all-bake steps make one bake effect")
a = render("t7_a", [fx.local.t_bake2(0.5)])
b = render("t7_b", [fx.local.t_bake_gain(0.5), fx.local.t_bake_gain(0.5)])
same("a bake chain equals the same bake effects in a stack (opaque layer, 8-bit steps)", a, b, 1)
h_a = bake._code_hash(fx.spec("local.t_bake2").builder)
fx.chain("t_bake3", [fx.local.t_bake_gain(0.9), fx.local.t_bake_gain(0.5)], expose={"g": "0.gain"})
check_(h_a != bake._code_hash(fx.spec("local.t_bake3").builder), "bake chains with other step values hash differently")
a = render("t7_c", [fx.local.t_bake2(0.5), fx.local.t_ink_glitch()])
b = render("t7_d", [fx.local.t_bake_gain(0.5), fx.local.t_bake_gain(0.5)] + stack)
same("a bake chain and a node chain side by side in one stack (the stack handles the switch)", a, b, 1)
for what, fn, *texts in (
        ("bake and node steps in one chain", lambda: fx.chain("t_c1", [fx.local.t_bake_gain(0.5), fx.blur(2)]), "mix bake"),
        ("no steps", lambda: fx.chain("t_c2", []), "non-empty list"),
        ("a step that is not an Effect", lambda: fx.chain("t_c3", ["blur"]), "non-empty list"),
        ("an expose target without a step", lambda: fx.chain("t_c4", [fx.blur(2)], expose={"x": "sigma_x"}), "<step>.<param>"),
        ("an expose target past the steps", lambda: fx.chain("t_c5", [fx.blur(2)], expose={"x": "3.sigma_x"}), "no step 3"),
        ("an expose target naming no parameter", lambda: fx.chain("t_c6", [fx.blur(2)], expose={"x": "0.nope"}), "no parameter 'nope'"),
        ("an ambiguous step id", lambda: fx.chain("t_c7", [fx.blur(2), fx.blur(3)], expose={"x": "blur.sigma_x"}), "matches 2 steps"),
        ("knob over different types", lambda: fx.chain("t_c8", [fx.ink_bleed(), fx.scan_jitter()], expose={"x": ["0.bleed_mode", "1.amount"]}), "different types"),
        ("a knob default one target rejects", lambda: fx.chain("t_c9", [fx.blur(2), fx.ink_bleed()], expose={"x": {"to": ["0.sigma_x", "1.bleed_opacity"], "default": 3}}), "within")):
    ok, msg = raises(fn, *texts)
    check_(ok, f"{what}: ValueError ({msg})")
check_(not any(k.startswith("local.t_c") for k in fx.registry()), "a failed chain registers nothing")

# ---------------------------------------------------------------- 8. project pack: write, load, requires, owner, record
print("== project pack in <project>/k2d_local")
warnings.resetwarnings()
QUIET.__exit__(None, None, None)
PROJ = OUT / "proj"
LOCAL = PROJ / "k2d_local"
LOCAL.mkdir(parents=True)
(LOCAL / "ink_glitch.py").write_text('''"""local.ink_glitch: the ink bleed of the tracing-paper look + the band shift of scan_jitter, as one effect."""
PLUGIN = {"id": "local.ink_glitch", "version": "1.0.0", "min_toolkit": "0.1.0", "effects": ["local.ink_glitch"],
          "doc": "ink bleed + scan band shift in one effect"}

from blender2dkits import fx

fx.chain("ink_glitch",
         [fx.ink_bleed(bleed_radius=5, bleed_spread=1.5, bleed_opacity=0.55, wicking=0.0, fiber_breakup=0.0),
          fx.scan_jitter(amount=0, band_height=3, density=0.5, chromatic=0, seed=4)],
         expose={"bleed": "0.bleed_radius", "shake": "1.amount", "evolution": "1.evolution"},
         doc="Ink bleed (bleed, px) with horizontal band jitter (shake, px; evolution moves the band pattern).")
''', encoding="utf-8")
(LOCAL / "ink_glitch_soft.py").write_text('''"""local.ink_glitch_soft: ink_glitch with a gentler default; it needs the first pack loaded."""
PLUGIN = {"id": "local.ink_glitch_soft", "version": "1.0.0", "requires": ["local.ink_glitch"], "effects": ["local.ink_glitch_soft"]}

from blender2dkits import fx

fx.derive("local.ink_glitch", "ink_glitch_soft", defaults={"bleed": 2.0, "shake": 2.0})
''', encoding="utf-8")
(LOCAL / "notes.py").write_text("# a helper module without PLUGIN: not a pack\nX = 1\n", encoding="utf-8")
(LOCAL / "test_ignored.py").write_text('raise RuntimeError("a test_ file must not be loaded as a pack")\n', encoding="utf-8")
check_("ink_glitch" not in sys.modules and not hasattr(fx.local, "ink_glitch"), "nothing of the pack is imported before use()")
root = forge.use(PROJ)
check_(root == LOCAL.resolve() and root in forge.roots(), f"use(project) registers <project>/k2d_local ({root})")
loaded = plugins.loaded()
check_("local.ink_glitch" in loaded and "local.ink_glitch_soft" in loaded,
       f"every pack with a PLUGIN dict is loaded: {sorted(k for k in loaded if k.startswith('local.'))}")
check_(plugins.owner("local.ink_glitch") == "local.ink_glitch" and plugins.owner("local.ink_glitch_soft") == "local.ink_glitch_soft"
       and plugins.get("local.ink_glitch").effects == ["local.ink_glitch"], "the pack owns its effect (plugins.owner)")
check_("notes" not in sys.modules and "test_ignored" not in sys.modules, "a helper module and a test_*.py file are not packs")
check_(fx.spec("local.ink_glitch_soft").params[0].default == 2.0 and [p.name for p in fx.spec("local.ink_glitch_soft").params] == ["bleed", "shake", "evolution"],
       "a pack deriving from another pack's effect works (requires loaded it first)")
found = {c["id"]: c for c in plugins.discover()}
check_("local.ink_glitch" in found and found["local.ink_glitch"]["origin"] == "path", "plugins.discover() sees the local packs (search_path includes the local folders)")
check_(plugins.search_path()[-1] == root, f"plugins.search_path() ends with the local folder")

# ---------------------------------------------------------------- 9. the ink_glitch example: shape, keys, save, reopen, move
print("== example: ink_glitch on a shape, keyed, saved, reopened in a fresh Blender, project moved")
STAR = "M 48 8 L 56 28 L 78 30 L 61 44 L 66 66 L 48 54 L 30 66 L 35 44 L 18 30 L 40 28 Z"


def star_scene(tag):
    sc = core.new_scene(tag, 1, 5, width=W + 24, height=H + 24)
    core.color_layer("bg", (0, 0, W + 24, H + 24), "#f2eee4", z=1)
    S = shape.path_layer("star", STAR, fill="#1c2a44", z=2, effects=[fx.local.ink_glitch()])
    h = fx.of(S)[0]
    h.key("bleed", 1.0, 1, curve="ease-out")
    h.key("bleed", 8.0, 5)
    h.key("shake", 0.0, 1)
    h.key("shake", 10.0, 3)
    h.key("shake", 0.0, 5)
    h.key("evolution", 0.0, 1)
    h.key("evolution", 120.0, 5)
    return sc, S


sc, S = star_scene("t9")
px0 = {f: core.pixels(p) for f, p in zip((1, 3, 5), core.render(sc, [1, 3, 5], OUT / "t9_orig"))}
differs("the keyed effect changes the picture over time (frame 1 vs frame 5)", {1: px0[1]}, {1: px0[5]}, 4)
star = next(r for r in readback.describe(sc) if r["name"] == "star")
e0 = star["effects"][0]
check_(e0["id"] == "local.ink_glitch" and e0["stage"] == "comp" and set(e0["params"]) == {"bleed", "shake", "evolution"}
       and all(isinstance(e0["params"][k], dict) for k in e0["params"]), f"readback: id, stage and three keyed parameters ({e0['id']}, {sorted(e0['params'])})")
rec = json.loads(sc["k2d_plugins"]) if "k2d_plugins" in sc else {}
check_(list(rec) == ["local.ink_glitch"] and rec["local.ink_glitch"]["effects"] == ["local.ink_glitch"] and rec["local.ink_glitch"]["module"] == "ink_glitch",
       f"the scene recorded the pack that owns the effect ({list(rec)})")
blend = PROJ / "scene.blend"
core.save(str(blend))
SCRIPT = HERE / "reopen.py"


def reopen(blend_path, tag, frames=(1, 3, 5), env_extra=None):
    out = OUT / tag
    env = dict(os.environ, BLENDER2DKITS_BAKE_CACHE=str(OUT / "cache"))
    env.pop(plugins.ENV, None)
    env.update(env_extra or {})
    cmd = [PY, str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(blend_path), str(SCRIPT), "--quiet", "--log", str(OUT / f"{tag}.log"), "--",
           str(out), *map(str, frames)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(LAB), env=env)
    ok = r.returncode == 0 and (out / "info.json").is_file()
    check_(ok, f"fresh Blender {tag}: exit code {r.returncode}" + ("" if ok else "\n" + (r.stdout or "")[-1500:]))
    if not ok:
        return {}, {}
    info = json.loads((out / "info.json").read_text())
    return info, ({} if "error" in info else {f: core.pixels(out / f"F{f:04d}.png") for f in frames})


info, px = reopen(blend, "t9_reopen")
check_("error" not in info and "local.ink_glitch" in info["loaded"] and info["loaded"]["local.ink_glitch"]["origin"] in ("path", "recorded"),
       f"reopen without any path variable: the pack is found ({info.get('error', '')[:200] or info['loaded']['local.ink_glitch']['origin']})")
if px:
    same("reopened render equals the original, frames 1, 3, 5", px0, px)
    check_(info["rows"][1]["effects"] == ["local.ink_glitch"] and info["keys"] == ["bleed", "evolution", "shake"],
           f"readback after reopen: the effect and its three keyed parameters ({info['rows'][1]['effects']}, {info['keys']})")
MOVED = OUT / "moved_project"
shutil.copytree(PROJ, MOVED)
shutil.rmtree(PROJ)
info, px = reopen(MOVED / "scene.blend", "t9_moved")
check_("error" not in info and info["loaded"].get("local.ink_glitch", {}).get("path", "").startswith(str((MOVED / "k2d_local").resolve())[:20]),
       f"the project was moved: the pack is found next to the .blend ({info.get('error', '')[:160] or info['loaded']['local.ink_glitch']['path']})")
if px:
    same("moved project: reopened render equals the original", px0, px)
shutil.copytree(MOVED / "k2d_local", OUT / "keep_k2d_local")
shutil.rmtree(MOVED / "k2d_local")
info, _ = reopen(MOVED / "scene.blend", "t9_missing", frames=(1,))
check_("error" in info and "local.ink_glitch" in info["error"] and "k2d_local" in info["error"] and "cannot be found" in info["error"],
       f"a project without its k2d_local: one error naming the pack and the places looked in ({info.get('error', '')[:120]!r})")

# ---------------------------------------------------------------- 10. scaffold
print("== scaffold: new() templates, copies of existing effects")
SCAF = OUT / "scaf"
for st in ("shader", "comp", "bake"):
    res = forge.new(f"blank_{st}", stage=st, project=SCAF)
    check_(res["pack"].is_file() and res["test"].is_file() and res["effect"] == f"local.blank_{st}", f"new(stage={st!r}) wrote {res['pack'].name} and its test")
res = forge.new("my_dv", derive="ink_bleed", project=SCAF)
res = forge.new("my_ch", chain="local.blank_comp,blur", project=SCAF)
check_('"requires": ["local.blank_comp"]' in res["pack"].read_text() and "fx.make('local.blank_comp')" in res["pack"].read_text(), "chain stub written, with requires on the local pack")
ok, msg = raises(lambda: forge.new("json", stage="comp", project=SCAF), "cannot be a pack name")
check_(ok, f"a pack name that would shadow a Python module is refused ({msg})")
ok, msg = raises(lambda: forge.new("blank_comp", stage="comp", project=SCAF), exc=FileExistsError)
check_(ok, "an existing pack is not overwritten without force=True")
ok, msg = raises(lambda: forge.new("x_bad", from_="no_such_effect", project=SCAF), "no effect")
check_(ok, f"--from an unknown effect: ValueError ({msg})")
forge.use(SCAF)
for st in ("shader", "comp", "bake"):
    e = fx.make(f"local.blank_{st}")
    check_(e.id == f"local.blank_{st}" and plugins.owner(e.id) == f"local.blank_{st}", f"template pack local.blank_{st} loads and is owned")
a = render("t10_a", [fx.local.blank_shader()])
differs("the shader template changes the picture", a, render("t10_b", []), 8)
a = render("t10_c", [fx.local.blank_comp()])
differs("the comp template (a blur through fx.part) changes the picture", a, render("t10_d", []), 8)
same("... and equals fx.blur with the same sigma", a, render("t10_e", [fx.blur(4)]))
a = render("t10_f", [fx.local.blank_bake()])
same("the bake template halves the colour", {1: a[1][32:34, 40:42]}, {1: render("t10_g", [])[1][32:34, 40:42] // 2}, 1)

# copies of existing effects: parameter tables and pixels
COPY = OUT / "copies"
PICK = ["photomosh", "ink_bleed", "scan_jitter", "glow", "brightness", "levels", "vignette", "morphology", "displace", "gradient_map", "pixel_sort", "band_tear",
        "trace_paper", "scanlines", "ionization", "color_matrix", "drop_shadow"]
skipped = []
for i, src_id in enumerate(PICK):
    nm = f"cp_{src_id}"
    try:
        r = forge.new(nm, from_=src_id, project=COPY, test=False)
    except ValueError as e:
        skipped.append((src_id, str(e)[:100]))
        continue
    plugins.load(r["pack"])
    base, cp = fx.spec(src_id), fx.spec(f"local.{nm}")
    same_tab = [(p.name, p.default, p.range, p.keyable, p.type) for p in base.params] == [(p.name, p.default, p.range, p.keyable, p.type) for p in cp.params]
    check_(same_tab and base.stage == cp.stage, f"--from {src_id}: copy has the same stage and parameter table ({len(cp.params)} parameters)"
           + (f"; unresolved names: {r['unresolved']}" if r["unresolved"] else ""))
check_(not skipped, f"--from copies were written for all {len(PICK)} picked effects" + (f"; refused: {skipped}" if skipped else ""))
for src_id, kw in (("photomosh", {}), ("ink_bleed", {"bleed_radius": 5}), ("scan_jitter", {"amount": 7}), ("glow", {"blur": 4, "color": "#ffffff", "mode": "add"}),
                   ("brightness", {"amount": 0.7}), ("vignette", {"amount": 0.6})):
    same(f"the --from copy of {src_id} renders like the original", render(f"t10_cp_{src_id}", [fx.make(f"local.cp_{src_id}", **kw)]),
         render(f"t10_orig_{src_id}", [fx.make(src_id, **kw)]))
plugins.load(COPY / "k2d_local" / "cp_ink_bleed.py")           # loading again is harmless
# every registered effect can be scaffolded and its copy has the same parameter table
fx.load_builtin(sorted(fx.BUILTIN_PROVIDERS))
allids = [e["id"] for e in fx.catalog() if "." not in e["id"]]
bad, refused, n_ok = [], [], 0
MASS = OUT / "mass" / "k2d_local"
MASS.mkdir(parents=True)
for eid in allids:
    nm = "m_" + eid
    try:
        r = forge.new(nm, from_=eid, project=OUT / "mass", test=False)
    except ValueError as e:
        (refused if "forge.derive" in str(e) else bad).append((eid, str(e)[:90]))
        continue
    try:
        plugins.load(r["pack"])
        base, cp = fx.spec(eid), fx.spec("local." + nm)
        if [(p.name, p.default, p.range, p.keyable, p.type) for p in base.params] != [(p.name, p.default, p.range, p.keyable, p.type) for p in cp.params] \
                or base.stage != cp.stage:
            bad.append((eid, "parameter table differs"))
        else:
            n_ok += 1
    except Exception as e:                                            # noqa: BLE001
        bad.append((eid, f"{type(e).__name__}: {str(e)[:90]}"))
check_(not bad and n_ok + len(refused) == len(allids) and len(refused) <= 10,
       f"scaffold --from: {n_ok} of {len(allids)} built-in effects copy and load with an identical parameter table; {len(refused)} are refused with a pointer to "
       f"derive/part (registered by a loop or a plain call): {[r[0] for r in refused]}" + (f"; FAILED: {bad[:8]}" if bad else ""))

# ---------------------------------------------------------------- 11. comp_group
print("== comp_group: the version follows the source")


def build_v1(g, img, i):
    return g.join_color(*[g.op("MULTIPLY", c, i["Gain"]) for c in g.split_color(img)[:3]], g.split_color(img)[3])


def build_v2(g, img, i):                                              # a different formula under the same name
    return g.join_color(*[g.op("ADD", c, i["Gain"]) for c in g.split_color(img)[:3]], g.split_color(img)[3])


GROUP = [("Gain", 0.5, 0.0, 4.0)]


BUILD = [build_v1]


@fx.register("local.t_group_fx", "comp", [fx.Param("gain", 0.5, "", (0.0, 4.0), "gain")], "test: a node group of the project")
def _t_group_fx(g, img, p, ctx):                                        # the group is made while the effect is built, in the scene being rendered
    return forge.use_group(g, forge.comp_group("t_gain", GROUP, BUILD[0]), img, Gain=p["gain"])


a = render("t11_a", [fx.local.t_group_fx(0.5)])
base11 = render("t11_b", [])
check_(maxdiff(a[1][32:34, 40:42], (base11[1][32:34, 40:42] * 0.5).astype(np.uint8)) <= 1, "the group's formula (colour * gain) is what renders")
a = render("t11_a2", [fx.local.t_group_fx(0.5)])                       # a scene is alive again, with the group in it
g1 = bpy.data.node_groups["blender2dkits.local.t_gain"]
v1 = g1["k2d_version"]
check_(g1.name == "blender2dkits.local.t_gain" and v1, f"comp_group names the group {g1.name} and stamps a version ({v1})")
check_(forge.comp_group("t_gain", GROUP, build_v1) is g1 and len([g for g in bpy.data.node_groups if g.name.startswith("blender2dkits.local.t_gain")]) == 1,
       "the same source returns the existing group, no copy")
g2 = forge.comp_group("t_gain", GROUP, build_v2)
check_(g2["k2d_version"] != v1 and g2.name == "blender2dkits.local.t_gain" and bpy.data.node_groups.get("blender2dkits.local.t_gain.old") is not None,
       "an edited build function rebuilds the group (the old one is kept as .old)")
BUILD[0] = build_v2
b = render("t11_c", [fx.local.t_group_fx(0.5)])
check_(maxdiff(b[1][32:34, 40:42], np.clip(base11[1][32:34, 40:42].astype(int) + 128, 0, 255)) <= 1, "... and the render follows the new formula (colour + gain)")
ok, msg = raises(lambda: forge.comp_group("bad name", GROUP, build_v1), "letters, digits")
check_(ok, f"a group name that is not an identifier is refused ({msg})")

# ---------------------------------------------------------------- 12. smoke, command line
print("== forge.smoke and the command line")
shutil.copytree(OUT / "keep_k2d_local", PROJ / "k2d_local")           # the pack folder is back where the scene records it
r = forge.smoke("local.ink_glitch", out=OUT / "smoke_ink", params={"shake": 6.0})
check_(r.ok and len(r.results) >= 9, f"forge.smoke('local.ink_glitch') passes with reopen ({r.summary()})")
r = forge.smoke("local.t_tone", out=OUT / "smoke_tone", reopen=False)
check_(not r.ok and any("owned by a pack" in x["name"] for x in r.failed), "smoke flags an effect no pack owns (it would not survive a reopen)")
r = forge.smoke("local.no_such", out=OUT / "smoke_none", reopen=False)
check_(not r.ok and r.failed[0]["name"] == "registered", "smoke on an unknown effect fails at 'registered'")
env = dict(os.environ, PYTHONPATH=str(LAB), PYTHONIOENCODING="utf-8")
CLI = OUT / "cli_proj"
CLI.mkdir()
run = lambda *a: subprocess.run([PY, "-m", "blender2dkits.forge", *a], capture_output=True, text=True, env=env, cwd=str(CLI))
r1 = run("new", "cli_mosh", "--from", "photomosh", "--project", str(CLI))
check_(r1.returncode == 0 and (CLI / "k2d_local" / "cli_mosh.py").is_file() and (CLI / "k2d_local" / "tests" / "test_cli_mosh.py").is_file(),
       f"python -m blender2dkits.forge new ... --from photomosh (system Python, no Blender): {r1.stdout.splitlines()[:1]}{r1.stderr[-200:]}")
r2 = run("list", "--project", str(CLI))
check_(r2.returncode == 0 and "local.cli_mosh" in r2.stdout, f"... list shows the pack ({r2.stdout.strip()[:100]})")
r3 = run("show", "ink_bleed")
check_(r3.returncode == 0 and "tracefx.py" in r3.stdout and "from blender2dkits.tracefx import" in r3.stdout, "... show names the source file and what a copy would import")
r4 = run("new", "math", "--stage", "comp", "--project", str(CLI))
check_(r4.returncode == 2 and "cannot be a pack name" in r4.stderr, f"... a bad pack name exits 2 with a message ({r4.stderr.strip()[:80]})")
r5 = run("new", "cli_x", "--derive", "invert", "--project", str(CLI))
check_(r5.returncode == 0, "... --derive writes a stub")
env2 = dict(env, BL_LAB_ROOT=str(LAB))
r6 = subprocess.run([PY, str(LAB / "blender2dkits" / "tools" / "run.py"), str(CLI / "k2d_local" / "tests" / "test_cli_mosh.py"), "--quiet", "--log",
                     str(OUT / "cli_test.log")], capture_output=True, text=True, env=env2, cwd=str(LAB))
log = (OUT / "cli_test.log").read_text(encoding="utf-8", errors="replace") if (OUT / "cli_test.log").is_file() else ""
check_(r6.returncode == 0 and "PASS" in log and "FAIL" not in log.replace("0 FAIL", ""),
       f"the generated smoke test runs and passes in Blender ({[ln for ln in log.splitlines() if 'PASS,' in ln or 'FAIL' in ln][:2]})")

print()
print(f"RESULT: {'PASS' if not FAIL else 'FAIL'} ({len(FAIL)} failed)")
for f in FAIL:
    print("  FAIL:", f)
sys.exit(1 if FAIL else 0)
