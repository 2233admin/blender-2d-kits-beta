"""blender2dkits.catalog test: every public function is listed, signatures equal inspect.signature, no private names, doc paths exist.

Run from the repo:  python tools/run.py tests/catalog/run.py
"""
import importlib
import inspect
import json
import os
import sys
import tempfile
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import blender2dkits
from blender2dkits import catalog as cat

ROOT = Path(blender2dkits.__file__).resolve().parent
FAIL = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


data = cat.catalog()
check(json.loads(json.dumps(data)) == data, "catalog() is JSON-serialisable")
mods = {m["name"]: m for m in data["modules"]}
check(not data["errors"], f"every module imports {data['errors']}")
want = [n for n in cat.MODULES if (ROOT / f"{n}.py").exists() or (ROOT / n / "__init__.py").exists()]  # package modules (review/)
check(sorted(mods) == sorted(want) and len(want) >= 18, f"modules {sorted(mods)}")
for must in ("core", "text", "blur", "mask", "anim", "sequence", "fx", "readback", "grain", "shape", "check", "video", "audio",
             "glsl", "gltf", "bake", "halftone", "stretch"):
    check(must in mods, f"module {must} present")

n_funcs = n_priv = 0
for name, m in mods.items():
    mod = importlib.import_module(f"blender2dkits.{name}")
    listed = {f["name"]: f for f in m["functions"]}
    expect = {n: f for n, f in inspect.getmembers(mod, inspect.isfunction) if not n.startswith("_") and f.__module__ == mod.__name__}
    missing = sorted(set(expect) - set(listed))
    check(not missing, f"{name}: every public function listed (missing {missing})")
    bad = [n for n in listed if n.startswith("_")]
    check(not bad, f"{name}: no private names {bad}")
    wrong = [n for n, f in expect.items() if n in listed and listed[n]["signature"] != str(inspect.signature(f))]
    check(not wrong, f"{name}: signatures match inspect.signature {wrong}")
    nodoc = [n for n, f in expect.items() if n in listed and listed[n]["doc"] != ((inspect.getdoc(f) or "").strip().splitlines() or [""])[0].strip()]
    check(not nodoc, f"{name}: first doc line {nodoc}")
    check(all(c["name"] == n for n, c in zip([c["name"] for c in m["classes"]], m["classes"])) and
          not [c["name"] for c in m["classes"] if c["name"].startswith("_")], f"{name}: classes public")
    for c in m["classes"]:
        check(not [x for x in c["methods"] if x["name"].startswith("_")], f"{name}.{c['name']}: no private methods")
    if m["doc_file"]:
        check((ROOT / m["doc_file"]).is_file(), f"{name}: doc file {m['doc_file']} exists")
    else:
        check(not (ROOT / "docs" / f"{name}.md").exists(), f"{name}: no doc file and none on disk")
    priv = [n for n, f in inspect.getmembers(mod, inspect.isfunction) if n.startswith("_") and f.__module__ == mod.__name__]
    check(m["private_excluded"] >= len(priv), f"{name}: private names counted, not listed ({len(priv)})")
    n_funcs += len(listed)
    n_priv += len(priv)

fx = importlib.import_module("blender2dkits.fx")
check(data["effects"] == fx.catalog() and len(data["effects"]) >= 10, f"fx effects included ({len(data['effects'])})")

only = cat.catalog(["core", "mask"])
check([m["name"] for m in only["modules"]] == ["core", "mask"] and "effects" not in only, "catalog(modules=[...]) restricts")
bogus = cat.catalog(["no_such_module"])
check("no_such_module" in bogus["errors"] and not bogus["modules"], "an unimportable module is reported under errors")

txt = cat.catalog_text()
miss = [f["qualname"] for m in data["modules"] for f in m["functions"] if f"`{f['qualname']}{f['signature']}`" not in txt]
check(not miss, f"catalog_text lists every function with its signature {miss[:3]}")
check("## fx effects" in txt and "| saturate |" in txt and "(docs/core.md)" in txt, "catalog_text has doc paths and the effects table")
check(not any(line.lstrip("- `").split(".", 1)[-1].startswith("_") for line in txt.splitlines() if line.startswith("- `")), "no private name in the text")
check(json.loads(cat.catalog_json())["package"] == "blender2dkits", "catalog_json")
with tempfile.TemporaryDirectory() as td:
    p = cat.write_api_md(Path(td) / "API.md")
    check(p.read_text(encoding="utf-8") == txt, "write_api_md writes catalog_text")
print(f"{n_funcs} public functions in {len(mods)} modules, {n_priv} private excluded, {len(data['effects'])} effects, {len(txt)} chars of markdown")
print(f"\n{len(FAIL)} failure(s)")
sys.exit(1 if FAIL else 0)
