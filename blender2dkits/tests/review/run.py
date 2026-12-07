"""Blender-side checks and external cv2 subprocess."""
from tempfile import TemporaryDirectory
from pathlib import Path
import subprocess
import sys
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from blender2dkits import check, review
from blender2dkits.review._cv import cv, ReviewDependencyError
from blender2dkits.review.cli import interpreters

with TemporaryDirectory(prefix="review-minimal-") as tmp:
    out = Path(tmp)
    check.write_png(out / "F0.png", np.full((40, 48, 3), 100))
    proto = out/"proto"
    check.write_png(proto/"F0.png", np.full((40,48,3),103))
    report = check.Report("review tests")
    with patch.dict(sys.modules, {"cv2": None}):
        try:
            cv()
        except ReviewDependencyError as exc:
            assert "review_env.py" in str(exc)
        else:
            raise AssertionError("Expected ReviewDependencyError")
        r = review.review(out, proto, [0], explore=True, out=out / "result", gif=False)
        assert not r.ok and len(r.skipped) == 8 and not r.flags
        assert {"m1_exposure.csv", "keyframes_sheet.jpg", "contact_sheet.jpg",
                "blind/pair_01.jpg", "diff/F0000.png"} <= set(r.files)
        assert "SKIPPED (cv2 missing)" in (out / "result" / "VERDICT.md").read_text(encoding="utf-8")
    report.close("numpy-only fallback", len(r.skipped), 8)
    if "bpy" not in sys.modules:
        with patch.dict(sys.modules, {"cv2":None,"PIL":None}), patch.object(check,"find_ffmpeg",return_value=None):
            bare = review.review(out,proto,explore=True, out=out/"bare",measures="M1",gif=False)
            assert bare.status["M1"]=="PASS" and bare.resolution==[48,40]
            assert "keyframes_sheet.png" in bare.files and "JPEG" in bare.gate["skipped"]
        print("PASS NumPy without OpenCV, Pillow or an external preview encoder")
env = run_path(str(HERE.parents[1] / "tools" / "review_env.py"))
attempts = []


def fake(cmd, **kwargs):
    attempts.append(cmd)
    return SimpleNamespace(returncode=int(len(attempts) == 1), stderr="connection failure", stdout="")


env["install"]("python", runner=fake)
assert len(attempts) == 2 and attempts[-1][-1] == env["FALLBACK"]
try:
    env["install"]("python", runner=lambda *a, **kw: SimpleNamespace(returncode=1, stderr="offline", stdout=""))
except RuntimeError as exc:
    assert "All pip indices failed" in str(exc) and "pip exit 1" in str(exc)
else:
    raise AssertionError("All indices failed")
exe = next((p for p in interpreters() if p.is_file()), None)
if exe is None and "bpy" not in sys.modules:
    from importlib.util import find_spec
    if find_spec("cv2") is not None:
        exe = Path(sys.executable)
if exe:
    subprocess.run([str(exe), str(HERE / "cv_part.py")], check=True)
else:
    print("SKIP review cv2 part: no review venv (python tools/review_env.py)")
report.exit()
