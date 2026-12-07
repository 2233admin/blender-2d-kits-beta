"""blender2dkits.translate_data test: the effect lookup table is well formed and points only at things that exist.

Run:  python blender2dkits/tests/translate_data/run.py            (plain Python, no Blender needed)
 or:  python blender2dkits/tools/run.py blender2dkits/tests/translate_data/run.py
Checks: required fields and value types; names + aliases unique per source; every toolkit reference in `kit` exists in
docs/API.md unless it is in PENDING_APIS (then the row must say pending=True); every native type in `bl_idnames` is in the
verified Blender 5.3 list; docs/translate.md holds the current generated tables; the module never imports bpy.
"""
import ast
import os
import re
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
from blender2dkits import translate_data as td

ROOT = Path(td.__file__).resolve().parent
FAIL = []
N = [0]


def check(ok, msg):
    N[0] += 1
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


E = td.ENTRIES
check(120 <= len(E) <= 260, f"entry count {len(E)} in 120..260")

# ------------------------------------------------------------------ fields and values
TYPES = {'source': str, 'category': str, 'name': str, 'aliases': list, 'route': str, 'blender': str, 'bl_idnames': list,
         'kit': (str, type(None)), 'params': dict, 'recipe': list, 'fidelity': str, 'fidelity_basis': str, 'priority': int, 'pending': bool,
         'notes': str, 'custom_hint': (str, type(None))}
bad = [(e.get('name'), k) for e in E for k in td.REQUIRED if k not in e or not isinstance(e[k], TYPES[k])]
check(not bad, f"every entry has the {len(td.REQUIRED)} required fields with the right types {bad[:5]}")
check(all(all(isinstance(step, str) and step.strip() for step in e['recipe']) for e in E),
      'recipe steps are non-empty text')
check(all(set(e) == set(td.REQUIRED) for e in E), "no unknown fields")
check(all(e['source'] in td.SOURCES for e in E), "source in ae / fusion / resolve")
check(all(e['route'] in td.ROUTES for e in E), "route in native / kit / custom")
check(all(e['fidelity_basis'] in td.BASES for e in E), "fidelity_basis in estimate / measured")
check(all(e['priority'] in (1, 2, 3) for e in E), "priority in 1, 2, 3")
bad = [e['name'] for e in E if not re.fullmatch(r"~\d{2,3}%", e['fidelity']) or not 50 <= int(e['fidelity'][1:-1]) <= 100]
check(not bad, f"fidelity looks like '~95%' (50..100) {bad}")
check(all(e['name'].strip() and e['category'].strip() and e['blender'].strip() for e in E), "name, category, blender not empty")
bad = [e['name'] for e in E if e['route'] == 'custom' and not (e['custom_hint'] or '').strip()]
check(not bad, f"every custom row has a custom_hint {bad}")
bad = [e['name'] for e in E if e['route'] == 'native' and not e['bl_idnames'] and 'scene.render' not in e['blender']]
check(not bad, f"every native row names its native types (or a scene.render setting) {bad}")
bad = [e['name'] for e in E if e['route'] == 'kit' and not e['kit']]
check(not bad, f"every kit row names the toolkit call {bad}")
bad = [e['name'] for e in E if e['priority'] == 1 and e['route'] != 'custom' and len(e['params']) < 1]
check(not bad, f"priority-1 rows map their parameters {bad}")
n1 = sum(e['priority'] == 1 for e in E)
check(35 <= n1 <= 60, f"about 40 priority-1 rows ({n1})")
check(all(isinstance(k, str) and isinstance(v, str) and v.strip() for e in E for k, v in e['params'].items()),
      "params are {str: non-empty str}")
check(all(isinstance(a, str) and a.strip() for e in E for a in e['aliases']), "aliases are non-empty strings")
check(sum(any(re.search(r"[一-鿿]", a) for a in e['aliases']) for e in E) >= 0.9 * len(E),
      "at least 90 % of the rows carry a Chinese alias")
check(all(e['fidelity_basis'] == 'estimate' for e in E), "no row claims a measured source-vs-Blender fidelity (none was rendered)")

# ------------------------------------------------------------------ unique names per source
for src in td.SOURCES:
    seen, dup = {}, []
    for e in (e for e in E if e['source'] == src):
        for n in [e['name']] + e['aliases']:
            k = n.strip().lower()
            if k in seen and seen[k] is not e:
                dup.append((n, seen[k]['name'], e['name']))
            seen.setdefault(k, e)
        own = [n.lower() for n in [e['name']] + e['aliases']]
        if len(own) != len(set(own)):
            dup.append(('self', e['name']))
    check(not dup, f"{src}: names and aliases unique {dup[:5]}")
check(all(td.find(e['name'], e['source'])[0] is e for e in E), "find(name, source) returns the row")

# ------------------------------------------------------------------ toolkit references exist in docs/API.md
api = (ROOT / "docs" / "API.md").read_text(encoding="utf-8")
known = set()
cur_class = None
for line in api.splitlines():
    m = re.match(r"- `(\w+)\.(\w+)\(", line)
    if m:
        known.add(f"{m.group(1)}.{m.group(2)}")
        cur_class = None
        continue
    m = re.match(r"- class `(\w+)\.(\w+)", line)
    if m:
        cur_class = f"{m.group(1)}.{m.group(2)}"
        known.add(cur_class)
        continue
    m = re.match(r"\s+- `\.(\w+)\(", line)
    if m and cur_class:
        known.add(f"{cur_class}.{m.group(1)}")
        continue
    m = re.match(r"\| (\w+) \| (shader|comp|bake) \|", line)        # fx effects table
    if m:
        known.add(f"fx.{m.group(1)}")
check(len(known) > 250 and "fx.blur" in known and "core.matte" in known and "fx.Handle.key" in known,
      f"parsed {len(known)} names from docs/API.md")
MODS = ("core|text|blur|mask|anim|sequence|fx|readback|grain|shape|check|video|audio|glsl|gltf|bake|easing|halftone|"
        "stretch|comp|particles|plugins|catalog")
REF = re.compile(rf"(?<![\w.])({MODS})\.([A-Za-z_]\w*)(?:\.([A-Za-z_]\w*))?")
# Built-in constructors can land ahead of the generated API catalogue.
for node in ast.walk(ast.parse((ROOT / 'stretch.py').read_text(encoding='utf-8'))):
    if isinstance(node, ast.FunctionDef):
        for dec in node.decorator_list:
            if isinstance(dec, ast.Call) and ast.unparse(dec.func) == 'fx.register':
                known.add('fx.' + ast.literal_eval(dec.args[0]))
missing, pend_bad, refs = [], [], 0
for e in E:
    for m in REF.finditer(e['kit'] or ''):
        mod, a, b = m.groups()
        name = f"{mod}.{a}"
        full = f"{name}.{b}" if b else name
        refs += 1
        if name in td.PENDING_APIS:
            if not e['pending']:
                pend_bad.append((e['name'], name))
            continue
        if full not in known and name not in known:
            missing.append((e['name'], full))
check(refs > 100, f"{refs} toolkit references parsed from kit fields")
check(not missing, f"every non-pending kit reference is catalogued or registered by stretch {missing[:8]}")
check(not pend_bad, f"rows using a pending API are marked pending=True {pend_bad[:8]}")
bad = [e['name'] for e in E if e['pending'] and not any(p in (e['kit'] or '') + e['blender'] or
                                                        p.split('.')[1] in (e['kit'] or '') for p in td.PENDING_APIS)
       and 'dasharray' not in (e['kit'] or '')]
check(not bad, f"pending rows really mention a pending API {bad}")

# ------------------------------------------------------------------ native types verified in Blender 5.3
check(len(td.VERIFIED['compositor']) > 80 and 'CompositorNodeGlare' in td.VERIFIED['compositor'], "verified compositor list present")
check(len(td.VERIFIED['geometry']) > 200 and 'GeometryNodeTrimCurve' in td.VERIFIED['geometry'], "verified geometry list present")
check('FModifier:NOISE' in td.VERIFIED['fmodifier'] and 'Constraint:FOLLOW_PATH' in td.VERIFIED['constraint'],
      "verified F-modifier / constraint enums present")
bad = sorted({(e['name'], n) for e in E for n in e['bl_idnames'] if n not in td.VERIFIED_ALL})
check(not bad, f"every bl_idname is in the verified 5.3 list {bad[:8]}")
used = {n for e in E for n in e['bl_idnames']}
check(len(used) >= 60, f"{len(used)} distinct native types used")
# a node named in the recipe text must also be verified (catches typos in prose)
prose = {m for e in E for m in re.findall(r"\b((?:Compositor|Shader|Geometry|Function)Node\w+)", e['blender'] + ' ' + e['notes'])}
check(not sorted(prose - td.VERIFIED_ALL), f"node names written in recipes exist in 5.3 {sorted(prose - td.VERIFIED_ALL)}")
menus_ok = all(isinstance(v, list) and v for v in td.VERIFIED_MENUS.values())
check(menus_ok and 'Sun Beams' in td.VERIFIED_MENUS['CompositorNodeGlare.Type'], "verified menu values present")

# ------------------------------------------------------------------ markdown + doc in sync, no bpy
md = td.markdown()
check(all(f"| {e['name'].replace('|', chr(92) + '|')} |" in md for e in E), "markdown() lists every row")
check(md.count("\n### ") + md.startswith("### ") >= 15, "markdown() has one table per category")
doc = ROOT / "docs" / "translate.md"
check(doc.is_file(), "docs/translate.md exists")
if doc.is_file():
    text = doc.read_text(encoding="utf-8")
    marker = '<!-- 以下由 translate_data.markdown() 生成，不要手改 -->'
    check(marker in text, "doc has the generated-part marker")
    check(marker in text and text.split(marker, 1)[1].strip() == md.strip(), "doc tables equal markdown() (regenerate with write_doc())")
    check("估计" in text.split(marker)[0], "doc says plainly that fidelity numbers are estimates")
src = Path(td.__file__).read_text(encoding="utf-8")
check(not re.search(r"^\s*(import bpy|from bpy)", src, re.M), "translate_data never imports bpy")
c = td.counts()
check(sum(c['by_route'].values()) == len(E), f"counts {c['by_source']} {c['by_route']}")

print(f"\n{N[0] - len(FAIL)}/{N[0]} passed", flush=True)
sys.exit(1 if FAIL else 0)
