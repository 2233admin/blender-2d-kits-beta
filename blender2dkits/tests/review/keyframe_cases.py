"""Automatic keyframe selection on synthetic effects and optional private footage."""
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np

from blender2dkits import review
from blender2dkits.review.frames import CachedFrames


def public_cases():
    base = np.full((36, 36, 3), 90, np.uint8)
    frames = dict.fromkeys(range(31), base)
    for value, expected in [(0, "pure black"), (255, "pure white")]:
        frames[15] = np.full_like(base, value)
        picks = review.keyframes(frames)
        assert {expected, "cut", "single-frame insertion"} <= set(picks[15])
        assert 14 not in picks and 16 not in picks
    frames[15] = base + 1
    assert all("flash" not in why for why in review.keyframes(frames).values())
    frames[15] = base + 20
    assert "flash" in review.keyframes(frames)[15]
    assert "flash" not in review.keyframes(frames, config={"keyframes": {"flash_margin": 21}})[15]
    tile = base.copy()
    tile[:12, :12] += 45
    frames[15] = tile
    assert "tile flicker" in review.keyframes(frames)[15]
    frames[15] = np.full_like(base, (160, 70, 10))
    assert "chroma jump" in review.keyframes(frames)[15]

    texture = np.random.default_rng(11).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    shifted = np.roll(texture, 10, axis=1)
    pan = {f: texture if f < 15 else shifted for f in range(31)}
    assert "composition jump" in review.keyframes(pan)[15]

    # Compete across three temporal regions with endpoints already reserved.
    frames = dict.fromkeys(range(90), base)
    for f in [5, 10, 15, 20, 45, 80]:
        frames[f] = base + (120 if f < 30 else 60 if f == 45 else 160)
    cfg = {"keyframes": {"max": 4, "stages": 3, "picks_per_second": 1}}
    picks = review.keyframes(frames, config=cfg, fps=30)
    assert list(picks) == [0, 45, 80, 89], picks
    slower = review.keyframes(frames, config=cfg, fps=10)
    assert 4 < len(slower) <= 9 and min(np.diff(list(slower))) > 2
    assert review.keyframes({8: base}) == {8: ["start", "end", "stage midpoint"]}
    assert list(review.keyframes({8: base, 9: base})) == [8, 9]
    print("PASS keyframe effects, attribution, endpoint priority, time spread and fps budget")


def private_case():
    truth_file = os.getenv("BLENDER2DKITS_KEYFRAME_TRUTH")
    frames_dir = os.getenv("BLENDER2DKITS_KEYFRAME_FRAMES")
    if not truth_file or not Path(truth_file).is_file() or not frames_dir or not Path(frames_dir).is_dir():
        print("SKIP private keyframe regression: labels or frames directory unavailable")
        return

    truth = json.loads(Path(truth_file).read_text(encoding="utf-8"))
    primary = sorted(map(int, truth["primary"]))
    labels = set(primary)
    for interval in truth.get("secondary", ()):
        a, b = map(int, interval.split("-"))
        labels.update(range(a, b+1))

    paths = {int(p.stem[1:]): p for p in Path(frames_dir).glob("F[0-9][0-9][0-9][0-9].png")
             if p.is_file()}
    if not paths:
        print("SKIP private keyframe regression: no reference PNGs")
        return
    if "frame_range" in truth:
        start, end = truth["frame_range"]
    elif match := re.search(r"\bF(\d+)-F(\d+)\b", truth.get("shot", "")):
        start, end = map(int, match.groups())
    else:
        bounds = paths.keys() | labels
        start, end = min(bounds), max(bounds)
    ids = range(start, end + 1)
    if any(f not in paths for f in ids):
        print("SKIP private keyframe regression: reference PNGs missing within frame range")
        return

    def read(f):
        return cv2.cvtColor(cv2.imread(str(paths[f])), cv2.COLOR_BGR2RGB)

    picks = review.keyframes(CachedFrames(ids, read, capacity=1), fps=30)
    matches = {f: min((p for p in picks if abs(p-f) <= 1),
                      key=lambda p: (abs(p-f), p), default=None) for f in primary}
    false_positives = [p for p in picks if all(abs(p-f) > 1 for f in labels)]
    hits = sum(p is not None for p in matches.values())
    print("Private keyframe regression primary -> pick:", matches)
    print(f"Private keyframe regression: {hits}/{len(primary)} primary, {len(picks)} picks, unlabelled: {false_positives}")
    assert hits >= truth.get("min_hits", 17)
    assert len(picks) <= 16 and all(np.diff(list(picks)) > 2)
