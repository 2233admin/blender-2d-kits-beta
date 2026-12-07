"""Run with the external review interpreter, never Blender's site-packages."""
import csv
import json
import os
from pathlib import Path
import sys
import subprocess
import shutil
from textwrap import dedent
from collections import Counter
from tempfile import TemporaryDirectory
from unittest.mock import patch
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from blender2dkits import review, check
from blender2dkits.review.color import delta_e, match_palette
from blender2dkits.review.motion import zoom_summary

cv2.setNumThreads(4)


def sequence(folder, images):
    folder.mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(images):
        check.write_png(folder / f"F{i}.png", img)
    return folder


def worker_cases(root):
    from blender2dkits.review import worker_pool
    native = (1716,4096)
    with patch.object(os,"cpu_count",return_value=24):
        with patch.object(worker_pool,"available_memory",return_value=6 << 30):
            assert worker_pool.default_workers(native)==5
            assert worker_pool.default_workers((3432,4096))==2
        with patch.object(worker_pool,"available_memory",return_value=0):
            assert worker_pool.default_workers(native)==1
        with patch.object(worker_pool,"available_memory",return_value=64 << 30):
            assert worker_pool.default_workers(native)==16
            with patch.object(os,"cpu_count",return_value=3):
                assert worker_pool.default_workers(native)==3

    images = [np.full((32,48,3),90+i,"B") for i in range(4)]
    sequence(root/"ref",images)
    sequence(root/"proto",[im+60 for im in images])
    script = root/"caller.py"
    script.write_text(dedent(f"""\
        import multiprocessing as mp
        from pathlib import Path
        import sys
        from unittest.mock import patch
        from concurrent.futures import ProcessPoolExecutor
        sys.path.insert(0,{str(HERE.parents[2])!r})
        from blender2dkits.review import _runner
        mp.set_start_method("spawn",force=True)
        root = Path(__file__).parent
        with (root/"entries").open("a") as marker:
            marker.write("entered\\n")
        original = (__file__,__spec__)
        with patch.object(_runner,"ProcessPoolExecutor",wraps=ProcessPoolExecutor) as pool, \\
             patch.object(_runner,"default_workers",side_effect=AssertionError("explicit override ignored")):
            result = _runner.review(root/"ref",root/"proto",out=root/"packet",measures="M1",
                                    workers=4,explore=True,gif=False)
        assert pool.call_count==1 and pool.call_args.kwargs["max_workers"]==4
        assert result.gate["status"]=="FAIL" and result.frame_count==4 and result.flags
        assert original==(__file__,__spec__)
    """),encoding="utf8")
    for args in ([script.name],["-m","caller"]):
        (root/"entries").unlink(missing_ok=True)
        child = subprocess.run([sys.executable,*args],cwd=root,capture_output=True,text=True,timeout=90)
        assert child.returncode==0,child.stderr
        assert (root/"entries").read_text().splitlines()==["entered"]
    print("PASS memory-aware worker limits and four-worker unguarded script/module",flush=True)


def synthetic(out):
    assert "opposite directions" in zoom_summary({"left": .99, "right": 1.01})
    assert "stationary layer" in zoom_summary({"left": 1., "right": 1.01})
    swatches = [(np.array([v, 0., 0.]), w) for v, w in [(20, .6), (80, .4)]]
    _, scores = match_palette(swatches, swatches[::-1])
    assert scores == [0., 0.]
    assert abs(delta_e([50, 2.6772, -79.7751], [50, 0, -82.7485]) - 2.0425) < .0001
    rng = np.random.default_rng(4)
    img = rng.integers(10, 230, (256, 480, 3), dtype=np.uint8)

    def zoom(s):
        m = cv2.getRotationMatrix2D((240, 128), 0, s)
        return cv2.warpAffine(img, m, (480, 256), borderMode=cv2.BORDER_REFLECT)
    layers = zoom(1.03)
    layers[:, 135:335] = zoom(1.005)[:, 135:335]
    a = sequence(out / "layers", [img, layers])
    b = sequence(out / "flat", [img+2, zoom(1.01)])

    def run(a, b, dim):
        return review.review(a, b, "0-1", explore=True, measures=dim, out=out / "synthetic", gif=False)
    r = run(a, b, "M7")
    assert any(f["metric"] == "whole-plate" for f in r.flags), r
    identical = run(a, a, "all")
    assert identical.copied_reference==[0,1] and not identical.ok and not identical.flags, identical
    hard = np.full_like(img, 220)
    hard[50:200, 100:300] = 30
    smooth = cv2.GaussianBlur(hard, (0, 0), 3)
    a, b = sequence(out / "edges", [hard, hard]), sequence(out / "blur", [smooth, smooth])
    assert any(f["metric"] == "sharpness" for f in run(a, b, "M5").flags)
    assert not run(a, a, "M5").flags
    blank = np.zeros_like(img)
    center = blank + 180
    corner = center.copy()
    center[85:170, 160:320] = 0
    corner[:85, :160] = 0
    a, b = sequence(out / "center", [center, blank]), sequence(out / "corner", [corner, blank])
    assert any(f["metric"] == "cell" for f in run(a, b, "M8").flags)
    a, b = sequence(out / "dim", [blank, blank]), sequence(out / "bright", [blank + 20, blank + 20])
    assert run(a, b, "M1").flags
    # Both sequences are static. Their different backgrounds must not count as overlay shapes.
    light = sequence(out / "static_light", [blank + 220, blank + 220])
    static = run(a, light, "M4")
    assert static.status["M4"]=="INAPPLICABLE" and [f["metric"] for f in static.flags]==["plate"]
    full = review.review(a, light, "0-1", explore=True, measures="M4", config={"shape": {"region": "frame"}},
                         out=out / "synthetic", gif=False)
    shape_flags = [f for f in full.flags if f["dim"]=="M4"]
    assert len(shape_flags) == 2
    assert all("50/iou 0 (<0.5)" in f["msg"] and "50/iou" not in f["ref"] for f in shape_flags)
    # Both public entry points must use the same exit codes and argument parser.
    cli = HERE.parents[1] / "tools" / "review.py"
    opts = ["0-1", "--measures", "M1", "--no-gif", "--out", str(out / "cli")]
    assert subprocess.run([sys.executable, str(cli), str(a), str(a), *opts]).returncode == 1
    result = subprocess.run([sys.executable, "-m", "blender2dkits.review", str(a), str(b), *opts],
                            cwd=HERE.parents[2], capture_output=True, text=True)
    assert result.returncode == 1 and "M1         FAIL" in result.stdout, result
    result = subprocess.run([sys.executable, str(cli), str(a), str(b), "missing"], capture_output=True)
    assert result.returncode == 2
    print("PASS synthetic motion, edges, coverage, exposure, identity and CIEDE2000", flush=True)


def parallel_equivalence(root):
    rng = np.random.default_rng(145)
    base = rng.integers(20,210,(159,293,3),dtype=np.uint8)
    ref,proto = [],[]
    for i in range(9):
        frame = np.roll(base,3*i,axis=1)
        other = frame.copy()
        if i not in (0,4,8):
            other[20:85,30:167] = [190,30*i,37]
        ref.append(frame)
        proto.append(other)
    a = sequence(root/"ref",ref)
    for workers in (1,4):
        folder = root/str(workers)
        b = sequence(folder/"proto",proto)
        review.review(a,b,out=folder/"packet",workers=workers,explore=True,gif=False,
                      segments=[dict(start=0,end=3),dict(start=4,end=8)],
                      motion_pairs=[(5,7),(1,3)],fps=60)
    left,right = [root/str(n)/"packet" for n in (1,4)]
    summaries = [json.loads((out/"summary.json").read_bytes()) for out in (left,right)]
    assert summaries[0]["copied_reference"]==[0,4,8] and summaries[0]["flags"]
    for key in ("flags","active_statistics","keyframes","keyframe_previews","status","skipped",
                "source_alignment","input_checks","coverage","comparable_counts","evidence","checklist"):
        assert summaries[0][key]==summaries[1][key],key
    files = sorted(path.name for path in left.glob("*.csv"))
    assert len(files)==9 and files==sorted(path.name for path in right.glob("*.csv"))
    assert summaries[0]["files"]==summaries[1]["files"]
    for name in summaries[0]["files"]:
        assert (left/name).read_bytes()==(right/name).read_bytes(),name
    print("PASS serial and four-worker flags, statistics, checklist and nine byte-identical CSVs",flush=True)


def backtest():
    manifest = Path(os.getenv("BLENDER2DKITS_REVIEW_BACKTEST", ""))
    if not manifest.is_file():
        print("SKIP review backtest: no private data")
        return
    data = json.loads(manifest.read_text(encoding="utf-8"))
    with TemporaryDirectory(prefix="review-backtest-") as tmp:
        private_cases(data, Path(tmp), manifest.parent)


def case_options(case, manifest_dir):
    metadata = {"ref", "proto", "name", "expect_flags", "expect_values", "out",
                "preset", "config", "allowed_skipped"}
    opts = {key: value for key, value in case.items() if key not in metadata}
    config = case.get("config", {})
    if isinstance(config, str):
        config = json.loads((manifest_dir / config).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Backtest config must be an object or a JSON file path")
    if "preset" in case:
        if "preset" in config and config["preset"] != case["preset"]:
            raise ValueError("Conflicting presets in backtest case and config")
        config = dict(config, preset=case["preset"])
    opts["config"] = config
    return opts


def check_skipped(case, skipped):
    allowed = case.get("allowed_skipped", [])
    if not isinstance(allowed, list) or not all(isinstance(dim, str) for dim in allowed):
        raise ValueError("allowed_skipped must be a list of dimension names")
    unexpected = {dim: reason for dim, reason in skipped.items() if dim not in allowed}
    assert not unexpected, f"Unexpected skipped dimensions: {unexpected}"


def manifest_contracts(tmp):
    config = {"motion": {"stride": 2}}
    (tmp / "options.json").write_text(json.dumps(config), encoding="utf-8")
    for value in (config, "options.json"):
        case = {"preset": "occluded_overlay", "config": value, "allowed_skipped": ["M7"]}
        options = case_options(case, tmp)
        assert options == {"config": dict(config, preset="occluded_overlay")}
        check_skipped(case, {})
        check_skipped(case, {"M7": "Missing layer evidence"})
    for case in ({}, {"allowed_skipped": []}, {"allowed_skipped": ["M6"]}):
        try:
            check_skipped(case, {"M7": "Missing layer evidence"})
        except AssertionError as exc:
            assert "M7" in str(exc)
        else:
            raise AssertionError("Unexpected skipped dimension was accepted")


def private_cases(data, root, manifest_dir):
    cases = data.get("cases", []) if isinstance(data, dict) else data
    for index, case in enumerate(cases):
        opts = case_options(case, manifest_dir)
        folder = root / str(index)
        opts["attempt_dir"] = folder
        # Keep the pair binding and ledger out of the private source tree.
        from blender2dkits.review.sequence import discover
        proto = folder/"prototype"
        pattern = opts.get("proto_pattern","F{frame}.png")
        for frame in discover(case["proto"],pattern):
            name = pattern.format(frame=frame)
            target = proto/name
            target.parent.mkdir(parents=True,exist_ok=True)
            source = Path(case["proto"])/name
            try:
                target.hardlink_to(source)
            except OSError:
                shutil.copyfile(source,target)
        r = review.review(case["ref"], proto, explore=True, out=folder, **opts)
        print(case["name"], "flags", len(r.flags), dict(Counter(f["dim"] for f in r.flags)), "skipped", r.skipped)
        for pattern in case["expect_flags"]:
            matches = [f for f in r.flags if all(f[k] == v for k, v in pattern.items() if k != "min_pairs")]
            count = len({f["frame"] for f in matches})
            assert count >= pattern.get("min_pairs", 1), (pattern, count)
            f = matches[0]
            print(f"FLAG {f['dim']} {f['frame']} {f['metric']}: ref={f['ref']} proto={f['proto']} ({count} matching frames/pairs)")
        check_skipped(case, r.skipped)
        for expected in case.get("expect_values", []):
            with next(folder.glob(expected["dim"].lower() + "_*.csv")).open() as file:
                row = next(row for row in csv.DictReader(file) if int(row["frame"]) == expected["frame"])
            for side in ("ref", "proto"):
                value = float(row[side + "_" + expected["metric"]])
                assert abs(value - expected[side]) < expected["tolerance"], (row, expected)
        charts = list((folder / "charts").glob("*.png"))
        assert len(charts) <= 40
        assert not any("downsample" in p.name or "inlier" in p.name for p in charts)
        images = [p for p in folder.rglob("*") if p.suffix in (".jpg", ".png", ".gif")]
        assert all(p.stat().st_size <= 2_000_000 for p in images
                   if not (p.parent.name=="escalation" and p.suffix==".jpg"))
        prompt = (folder / "blind" / "PROMPT.md").read_text(encoding="utf-8")
        pairs = sorted((folder / "blind" / "pairs").glob("pair_*.jpg"))
        assert len(pairs) == len(r.checklist["frames"]) and all(p.name in prompt for p in pairs)
        assert not any((folder / name).exists() for name in
                       ("keyframes_sheet.png", "contact_sheet.png", "blind/frames.png"))
        print("PASS private backtest", case["name"])


if __name__ == "__main__":
    from keyframe_cases import public_cases, private_case
    public_cases()
    private_case()
    with TemporaryDirectory(prefix="review-synthetic-") as tmp:
        worker_cases(Path(tmp)/"workers")
        from hardening_cases import run as hardened
        hardened(Path(tmp)/"hardening")
        from packet_cases import run as packet_tests
        packet_tests(Path(tmp))
        from subject_cases import run as subject_tests
        subject_tests(Path(tmp)/"subjects")
        parallel_equivalence(Path(tmp)/"equivalence")
        manifest_contracts(Path(tmp))
        synthetic(Path(tmp))
    from inspection_cases import run
    run()
    from audit_cases import run as audit
    audit()
    backtest()
