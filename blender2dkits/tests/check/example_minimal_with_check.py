"""skill/examples/01_minimal.py rewritten with `blender2dkits.check`: same scene, the self-check is five lines of intent.

Run:  python blender2dkits/tools/run.py blender2dkits/tests/check/example_minimal_with_check.py
Run (plain Blender):    blender -b --factory-startup --python-exit-code 1 --python tests/check/example_minimal_with_check.py
Compare with 01_minimal.py: no hand-rolled loop, tolerance and PASS/FAIL printing; plus a position check and a review sheet.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))   # the folder that contains blender2dkits/
from blender2dkits import core, check

OUT = Path(__file__).resolve().parent / "out" / "example_minimal"

sc = core.new_scene("minimal", 1, 30)                              # 1920x1080, 30 fps, frames 1..30
core.color_layer("bg", (0, 0, 1920, 1080), "#101418", z=0)         # rect = (x, y, w, h) px, top-left origin
card = core.color_layer("card", (760, 390, 400, 300), "#36c5f0", z=1)
core.key_opacity(card, 0.0, 1)
core.key_opacity(card, 1.0, 10)                                    # keys are hard cuts unless you ask for easing

paths = core.render(sc, [1, 10], str(OUT))                         # -> [out/F0001.png, out/F0010.png]

r = check.Report("minimal", json=OUT / "report.json")
r.pixel(paths[0], 960, 540, "#101418", name="frame 1 centre = bg")             # tolerance 1 code value by default
r.pixel(paths[1], 960, 540, "#36c5f0", name="frame 10 centre = card")
r.region(paths[0], (700, 350, 520, 380), want="#101418", stat="all", name="frame 1: card area is empty")
r.bbox(paths[1], "#36c5f0", want=(760, 390, 1160, 690), name="frame 10: card at x 760..1160, y 390..690")
r.compare_sheet([(paths[0], paths[1])], OUT / "sheet.png", labels=["F1 vs F10"], tile_w=480)   # for the human
r.exit()                                                           # prints "minimal: 4 PASS, 0 FAIL, 0 SKIP", exit code 1 on failure
