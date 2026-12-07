"""blender2dkits.translate test (pure Python; also runs under tools/run.py).

Lookup by name, Chinese alias, spelling variants and misspellings; source words in the query; filters; the explain card
(route, call, parameter formulas, fidelity basis, workflow); LookupError with suggestions; the command line.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parent))
from blender2dkits import translate, translate_data

FAIL = []


def ok(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAIL.append(msg)


def top(q, **kw):
    h = translate.find(q, **kw)
    return (h[0][1]["name"], h[0][1]["source"]) if h else None


ok(top("Gaussian Blur") == ("Gaussian Blur", "ae"), f"exact name: {top('Gaussian Blur')}")
ok(top("高斯模糊")[0] == "Gaussian Blur", f"Chinese alias: {top('高斯模糊')}")
ok(top("gaussian")[0] == "Gaussian Blur", "prefix")
ok(top("Hue/Sat")[0] == "Hue/Saturation", f"punctuation-insensitive: {top('Hue/Sat')}")
ok(top("Linear Dodge")[0] == "Add (Linear Dodge) blend", f"alias: {top('Linear Dodge')}")
ok(top("loopout")[0] == "loopOut('cycle')", f"expression name: {top('loopout')}")
ok(top("directional blr")[0] == "Directional Blur", f"misspelling: {top('directional blr')}")
ok(top("fusion glow") == ("Glow", "fusion"), f"source word in the query: {top('fusion glow')}")
ok(top("Glow resolve") == ("Glow", "resolve"), f"trailing source word: {top('Glow resolve')}")
ok(top("glow", source="fusion") == ("Glow", "fusion"), "source= filter")
ok(translate.find("xyzzy") == [], "nonsense -> no match")
try:
    translate.best("xyzzy")
    ok(False, "best() raises on no match")
except LookupError as e:
    ok("translate.entries" in str(e), f"LookupError says how to list: {e}")
try:
    translate.best("wigle")
    ok(True, "best('wigle') finds wiggle")
except LookupError as e:
    ok("wiggle" in str(e), f"near-miss LookupError names the nearest entry: {e}")

card = translate.explain("Gaussian Blur")
for must in ("route: kit", "call: fx.blur", "parameters:", "Blurriness", "fidelity:", "estimate", "workflow:",
             "check.similarity", "compare_sheet", "also in: ", "Gaussian Blur (resolve, kit)"):
    ok(must in card, f"explain card contains {must!r}")
_custom = translate.entries(route="custom")[0]       # any row still on the custom route (Lens Flare became kit in wave 6)
card = translate.explain(_custom["name"], source=_custom["source"])
ok("route: custom" in card and "how to build:" in card, "custom route card carries the build hint")
ok("workflow:" not in translate.explain("Glow", workflow=False), "workflow=False leaves the steps out")

for query, target in {
    'Glitch': 'Band Tear', 'Slice': 'Band Tear', 'Pixel Sort': 'Pixel Sort', 'Stretch': 'Pixel Stretch',
    'Datamosh': 'Datamosh', 'Gradient Map': 'Colorama', 'Tritone': 'CC Toner', 'Bloom': 'Glow',
    'Lightning': 'Advanced Lightning', 'Camera Shake': 'Camera Shake', 'AE Camera Shake': 'Camera Shake', 'Flicker': 'Strobe Light',
    'Iridescent / Holographic': 'Iridescent / Holographic', 'Optical Flare': 'Lens Flare',
}.items():
    ok(translate.best(query)['name'] == target, f'{query} resolves to {target}')
for query in ('Dissolve shader', 'Ink reveal', 'Positive/negative flip', 'Glitch block deletion',
              'Dolly zoom (vertigo)', '3D layer over 2D'):
    steps = translate.best(query)['recipe']
    card = translate.explain(query, workflow=False)
    numbered = '\n'.join(f'  {i}. {step}' for i, step in enumerate(steps, 1))
    ok(len(steps) >= 2 and 'recipe:\n' + numbered in card, f'{query} has ordered steps')

all_e = translate_data.ENTRIES
ok(len(translate.entries()) == len(all_e), "entries() = every row")
ok(all(e["route"] == "custom" for e in translate.entries(route="custom")) and translate.entries(route="custom"), "route filter")
p12 = translate.entries(priority=(None, 2))
ok(p12 and all(e["priority"] <= 2 for e in p12), "priority max filter")
ok(all("blur" in e["category"].lower() for e in translate.entries(category="Blur")), "category substring filter")
ok("entries;" in translate.summary(), f"summary: {translate.summary()}")
ok(translate.normalize("Hue / Saturation & Co.") == "huesaturationandco", "normalize")

env = dict(os.environ, PYTHONIOENCODING="utf-8")
py = sys.executable if "python" in Path(sys.executable).name.lower() else "python"
try:
    from blender2dkits.tools.run import python_exe
    py = python_exe()
except Exception:
    pass
r = subprocess.run([py, "-m", "blender2dkits.translate", "Turbulent", "Displace"], capture_output=True, text=True,
                   cwd=str(ROOT.parent), env=env, encoding="utf-8")
ok(r.returncode == 0 and "## Turbulent Displace" in r.stdout, f"command line card (exit {r.returncode})")
r = subprocess.run([py, "-m", "blender2dkits.translate", "--list", "--source", "resolve"], capture_output=True, text=True,
                   cwd=str(ROOT.parent), env=env, encoding="utf-8")
ok(r.returncode == 0 and len(r.stdout.splitlines()) == len(translate.entries(source="resolve")), "command line --list --source")

print(f"\n{len(FAIL)} failure(s)")
sys.exit(1 if FAIL else 0)
