"""Pure-maths half of the easing test: blender2dkits.easing vs the real remotion package (via node, see ref.js).
Imported by run.py (inside Blender); also runnable alone with any Python 3:  python tests/easing/maths.py
(colour names need `core`, i.e. Blender, and are skipped outside it).

Needs node and the `remotion` npm package (read-only). The package's ``dist/cjs`` folder is looked up in this order:
``REMOTION_CJS`` env, ``node_modules/remotion`` in the repo, in its parent folder, in ``BLENDER2DKITS_HOME`` (default
``~/.blender2dkits``), then the global npm folder. Without node or the package this part prints a SKIP line and is left out
(install it with ``npm install --save-exact remotion@<easing.REMOTION_VERSION>`` in one of those folders)."""
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = Path(os.environ.get("BL_LAB_ROOT", HERE.parents[2]))
sys.path.insert(0, str(LAB))
from blender2dkits import easing as E

REPO = HERE.parents[1]


def _npm_root_g():
    npm = shutil.which("npm")
    if not npm:
        return None
    try:
        r = subprocess.run([npm, "root", "-g"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return Path(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else None


def find_remotion():
    """The remotion package's dist/cjs folder, or None (see the module doc for the search order)."""
    env = os.environ.get("REMOTION_CJS")
    if env:
        return Path(env) if (Path(env) / "easing.js").is_file() else None
    home = Path(os.environ.get("BLENDER2DKITS_HOME", Path.home() / ".blender2dkits"))
    roots = [REPO / "node_modules", REPO.parent / "node_modules", home / "node_modules"]
    if os.environ.get("APPDATA"):
        roots.append(Path(os.environ["APPDATA"]) / "npm" / "node_modules")
    for root in roots + [r for r in [_npm_root_g()] if r]:
        cjs = root / "remotion" / "dist" / "cjs"
        if (cjs / "easing.js").is_file():
            return cjs
    return None


def find_node():
    for c in (os.environ.get("BLENDER2DKITS_NODE"), shutil.which("node"), "C:/Program Files/nodejs/node.exe",
              "/opt/homebrew/bin/node", "/usr/local/bin/node"):
        if c and os.path.isfile(c):
            return c
    return None


def missing():
    """Why the remotion cross-check cannot run here ('' = it can)."""
    if not find_node():
        return "node not found (PATH or BLENDER2DKITS_NODE)"
    if not find_remotion():
        return ("the remotion npm package was not found (set REMOTION_CJS to its dist/cjs folder, or npm install remotion "
                "in the repo, its parent folder, ~/.blender2dkits or globally)")
    return ""


def build(s):
    n, *a = s
    if n == "in":
        return E.Easing.in_(build(a[0]))
    if n == "out":
        return E.Easing.out(build(a[0]))
    if n == "in_out":
        return E.Easing.in_out(build(a[0]))
    if n == "spring":
        return E.Easing.spring(**(a[0] if a else {}))
    if n == "spring_tail":
        return E.Easing.spring(allow_tail=True, **a[0])
    f = getattr(E.Easing, n)
    return f(*a) if n in ("poly", "elastic", "back", "bezier") else f


def load_ref(out):
    """Reference values from the real remotion package, or None (with a SKIP line) when node or the package is missing."""
    why = missing()
    if why:
        print(f"SKIP remotion cross-check (Python port vs the real package): {why}")
        return None
    subprocess.run([find_node(), str(HERE / "ref.js"), str(find_remotion()), str(out)], check=True, cwd=HERE)
    return json.loads(Path(out).read_text())


def err(py, js):
    """Absolute error, or 0 when both are non-finite in the same way (JSON turns NaN / Infinity into null)."""
    if js is None:
        return 0.0 if (py is None or not math.isfinite(py)) else math.inf
    if py is None or not math.isfinite(py):
        return math.inf
    return abs(py - js)


def run(check, ref):
    ps = lambda s: json.dumps(s)
    # ---- easings
    worst = 0
    for row in ref["easings"]:
        f = build(row["spec"])
        e = max(err(f(t), y) for t, y in zip(ref["ts"], row["y"]))
        worst = max(worst, e)
        check(e < 1e-9, f"Easing {ps(row['spec'])}: max abs err {e:.2e} over {len(ref['ts'])} t")
    print(f"INFO Easing worst {worst:.2e} over {len(ref['easings'])} easings")

    # ---- interpolate
    def easing_of(e):
        if e is None:
            return None
        if isinstance(e, dict):
            return [build(x) for x in e["list"]]
        return build(e)
    worst, n = 0, 0
    bad = []
    for row in ref["interpolate"]:
        c = row["case"]
        kw = dict(easing=easing_of(row["easing"]), extrapolate_left=row["el"], extrapolate_right=row["er"],
                  posterize=c.get("posterize"), output=c.get("output", "linear"))
        if isinstance(row["y"], dict):
            try:
                [E.interpolate(f, c["in"], c["out"], **kw) for f in ref["frames"]]
                bad.append(f"{c['in']} expected error {row['y']['error']}")
            except (ValueError, TypeError):
                pass
            continue
        e = max(err(E.interpolate(f, c["in"], c["out"], **kw), y) for f, y in zip(ref["frames"], row["y"]))
        n += 1
        worst = max(worst, e)
        if e >= 1e-9:
            bad.append(f"{c['in']}->{c['out']} {row['el']}/{row['er']} {ps(row['easing'])}: {e:.2e}")
    check(not bad, f"interpolate: {n} cases x {len(ref['frames'])} frames, worst {worst:.2e}" + (f"; {bad[:5]}" if bad else ""))

    # ---- spring
    worst, bad, n = 0, [], 0
    for row in ref["springs"]:
        c = row["case"]
        cfg = c.get("config")
        for f, y in zip(row["frames"], row["y"]):
            if isinstance(y, dict):
                continue
            py = E.spring(f, row["fps"], cfg, c.get("from", 0), c.get("to", 1), c.get("duration"), c.get("threshold"),
                          c.get("delay", 0), c.get("reverse", False))
            e = err(py, y)
            n += 1
            worst = max(worst, e)
            if e >= 1e-9:
                bad.append(f"fps{row['fps']} {c} f{f}: {e:.2e}")
    check(not bad, f"spring: {n} values ({len(ref['springs'])} configs x fps), worst {worst:.2e}" + (f"; {bad[:4]}" if bad else ""))

    bad = []
    for row in ref["measure"]:
        c = row["case"]
        py = E.measure_spring(row["fps"], c.get("config"), c.get("threshold", 0.005) if c.get("threshold") is not None else 0.005)
        js = row["m"]
        ok = (js is None and py == math.inf) or py == js
        if not ok:
            bad.append(f"fps{row['fps']} {c}: py {py} js {js}")
    check(not bad, f"measure_spring: {len(ref['measure'])} configs exact" + (f"; {bad[:4]}" if bad else ""))
    ms = {(r["fps"], json.dumps(r["case"], sort_keys=True)): r["m"] for r in ref["measure"]}
    print("INFO measure_spring default config @30fps =", ms[(30, "{}")], "frames")

    # ---- colours
    worst, bad, n, skipped = 0, [], 0, 0
    for row in ref["colors"]:
        c = row["case"]
        try:
            E.parse_color("red")
        except ModuleNotFoundError:
            if any(x.isalpha() and x != "transparent" for x in c["c"]):
                skipped += 1
                continue
        eas = build(c["easing"]) if c.get("easing") else None
        for f, js in zip(row["frames"], row["rgba"]):
            py = E.rgba_string(E.interpolate_colors(f, c["in"], c["c"], eas, c.get("posterize")))
            n += 1
            if py != js:
                bad.append(f"{c['c']} f{f}: py {py} js {js}")
    check(not bad, f"interpolate_colors: {n} strings identical to Remotion's rgba(...), {skipped} case(s) skipped (names need Blender)"
          + (f"; {bad[:3]}" if bad else ""))
    return ref["version"]


if __name__ == "__main__":
    fails = []

    def chk(ok, msg):
        print(("PASS " if ok else "FAIL ") + msg)
        if not ok:
            fails.append(msg)
    (HERE / "out").mkdir(exist_ok=True)
    ref = load_ref(HERE / "out" / "ref.json")
    if ref is None:
        sys.exit(0)
    v = run(chk, ref)
    print("remotion", v)
    sys.exit(1 if fails else 0)
