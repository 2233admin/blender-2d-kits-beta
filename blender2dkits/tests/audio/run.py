"""blender2dkits audio test. Run from the repo root:  python tools/run.py tests/audio/run.py

Synthetic WAVs are written with numpy + wave (clicks at known times, no downloads).
 1. onsets (energy) on clean, noisy and stereo clicks: every onset within +-1 frame at 30 fps (time error printed);
    onsets (flux) on clicks over a sustained tone.
 2. beats_to_frames, key_on_beats (cut, pulse, truncated pulse, CSS easing, array property, latency): keyed values on every frame.
 3. attach (sound strip), mixdown (strip at a later frame -> shifted clicks), mux (mp4 with audio + video streams, audio onsets
    read back from the mp4, audio_offset) when ffmpeg is on PATH.
"""
import json
import os
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "video"))
import bpy
import numpy as np
from common import read_png, write_png
from blender2dkits import anim, audio, core, readback

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
FAIL = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        FAIL.append(msg)


SR, FPS = 44100, 30
CLICKS = [0.5, 1.2345, 2.0, 2.4, 3.1, 4.0001, 5.55]          # 2.0 sits exactly on a frame boundary (frame 61 starts at 2.0)
DUR = 6.0


def click_signal(times, dur, amp=0.8, noise=0.0, tone=0.0, seed=1):
    n = int(dur * SR)
    x = np.zeros(n)
    t = np.arange(int(0.012 * SR)) / SR
    burst = amp * np.exp(-t / 0.003) * np.sin(2 * np.pi * 1800 * t)
    for c in times:
        i = int(round(c * SR))
        m = max(0, min(len(burst), n - i))
        x[i:i + m] += burst[:m]
    if tone:
        tt = np.arange(n) / SR
        x += tone * (np.sin(2 * np.pi * 220 * tt) + 0.7 * np.sin(2 * np.pi * 330 * tt + 1.0))
    if noise:
        x += np.random.default_rng(seed).normal(0, noise, n)
    return x


def write_wav(path, x, sr=SR, ch=1):
    data = (np.clip(x, -1, 1) * 32767).astype('<i2')
    if ch == 2:
        data = np.repeat(data[:, None], 2, 1)
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(ch)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data.tobytes())
    return str(path)


def frames_of(times):
    return [1 + int(np.floor(t * FPS + 1e-6)) for t in times]


def close(found, want, tol_frames=1):
    if len(found) != len(want):
        return False, f"count {len(found)} != {len(want)}"
    fr_f, fr_w = frames_of(found), frames_of(want)
    bad = [(a, b) for a, b in zip(fr_f, fr_w) if abs(a - b) > tol_frames]
    return not bad, f"frames {fr_f} vs {fr_w}"


W_CLEAN = write_wav(OUT / "clicks.wav", click_signal(CLICKS, DUR))
W_NOISY = write_wav(OUT / "clicks_noise.wav", click_signal(CLICKS, DUR, noise=0.01))
W_STEREO = write_wav(OUT / "clicks_stereo.wav", click_signal(CLICKS, DUR), ch=2)
W_TONE = write_wav(OUT / "clicks_tone.wav", click_signal(CLICKS, DUR, tone=0.12, noise=0.003))

# ---------------------------------------------------------------- onsets
for tag, w in (("clean", W_CLEAN), ("noise sigma 0.01", W_NOISY), ("stereo", W_STEREO)):
    found = audio.onsets(w)
    ok, info = close(found, CLICKS)
    err = [(a - b) * 1000 for a, b in zip(found, CLICKS)] if len(found) == len(CLICKS) else []
    check(ok, f"energy onsets, {tag}: {len(found)} found, within +-1 frame; time error ms {[round(e, 2) for e in err]}; {info}")
    if tag == "clean":
        exact, _ = close(found, CLICKS, 0)
        check(exact, f"energy onsets, clean: every click on its exact frame (0 frame error): {info}")
        check(err and all(0 <= e < 3.0 for e in err), f"energy onset time error in 0..3 ms (causal, never early): max {max(err):.2f}")
found = audio.onsets(W_TONE, method="flux")
ok, info = close(found, CLICKS)
err = [(a - b) * 1000 for a, b in zip(found, CLICKS)] if len(found) == len(CLICKS) else []
check(ok, f"flux onsets, clicks over a 0.12-amplitude tone: {len(found)} found; time error ms {[round(e, 1) for e in err]}; {info}")
f_energy = audio.onsets(W_TONE, method="energy")
print(f"   (info) energy method on the same tone file finds {len(f_energy)} of {len(CLICKS)}")
t, s = audio.onsets(W_CLEAN, return_strength=True)
check(len(t) == len(s) == len(CLICKS) and all(v > 0.05 for v in s), "return_strength gives one level per onset")
seg = audio.onsets(W_CLEAN, start=1.0, end=3.5)
check(len(seg) == 4 and abs(seg[0] - 1.2345) < 0.003, f"start/end window keeps file-relative times: {[round(v, 4) for v in seg]}")
check(len(audio.onsets(W_CLEAN, min_gap_ms=500)) == 6, "min_gap_ms=500 drops the 0.4 s neighbour (2.4 s); 6 left")
big = np.tile(click_signal(CLICKS, DUR), 30)                       # 3 minutes
t0 = time.time()
nb = audio.onsets((big, SR))
dt = time.time() - t0
check(len(nb) == 30 * len(CLICKS), f"3 minute file: {len(nb)} onsets (expected {30 * len(CLICKS)}) in {dt:.2f} s")

# ---------------------------------------------------------------- beats_to_frames
check(audio.beats_to_frames([0.0, 1 / 30, 0.07, 2.0, 2.0001], 30) == [1, 2, 3, 61],
      "beats_to_frames: exact multiples of 1/fps land on their own frame, same-frame beats merged")
check(audio.beats_to_frames([0.5, 1.0], 30, frame_start=11) == [26, 41], "beats_to_frames with frame_start=11")
check(audio.beats_to_frames([0.5, 1.0, 9.0], 24, latency=-0.1, frame_end=40) == [1 + int(np.floor(0.4 * 24 + 1e-6)),
                                                                                  1 + int(np.floor(0.9 * 24 + 1e-6))],
      "beats_to_frames latency and frame_end")

# ---------------------------------------------------------------- key_on_beats
F0, F1 = 1, 180


def fcurve_values(layer, frames, name="Opacity", index=None):
    nt = layer.obj.data.materials[0].node_tree
    fcs = []
    for lay in nt.animation_data.action.layers:
        for st in lay.strips:
            for bag in st.channelbags:
                fcs += [fc for fc in bag.fcurves if name in fc.data_path]
    assert fcs, "no fcurve found"
    return [fcs[0].evaluate(f) for f in frames]


sc = core.new_scene("beats", F0, F1, 320, 180, fps=FPS)
core.color_layer("bg", (0, 0, 320, 180), "#000000", z=0)
beats = audio.onsets(W_CLEAN)
BF = audio.beats_to_frames(beats, FPS)
L1 = core.color_layer("cut", (0, 0, 100, 100), "#ffffff", z=1)
got = audio.key_on_beats(L1.opacity_socket, "default_value", beats, [1.0, 0.3], initial=0.0)
check(got == BF, f"key_on_beats returns the beat frames {got}")
vals = fcurve_values(L1, range(F0, F1 + 1))
exp, cur = [], 0.0
for f in range(F0, F1 + 1):
    if f in BF:
        cur = [1.0, 0.3][BF.index(f) % 2]
    exp.append(cur)
bad = [(f, v, e) for f, v, e in zip(range(F0, F1 + 1), vals, exp) if abs(v - e) > 1e-6]
check(not bad, f"key_on_beats cut: value on all {F1} frames = initial 0, then alternating 1.0 / 0.3 from each beat frame; bad {bad[:3]}")
rows = {r["name"]: r for r in readback.describe(sc)}
ks = rows["cut"]["opacity"] if isinstance(rows["cut"].get("opacity"), dict) else None
check(ks is not None and ks["curves"] and set(ks["curves"]) == {"step"} and ks["frames"][1:] == BF,
      f"readback shows the cut keys as step curves on frames {ks['frames'] if ks else None}")

L2 = core.color_layer("pulse", (100, 0, 100, 100), "#ffffff", z=1)
fr2 = audio.key_on_beats(L2.opacity_socket, "default_value", [10 / FPS, 40 / FPS, 43 / FPS, 100 / FPS], 1.0, mode="pulse",
                         rest=0.1, length=8, curve="linear")
# beats at frames 11, 41, 44, 101; length 8; the 41->44 gap is 3 frames: that pulse is shortened to 2 frames
check(fr2 == [11, 41, 44, 101], f"pulse beat frames {fr2}")
vals = fcurve_values(L2, range(F0, F1 + 1))
exp = []
for f in range(F0, F1 + 1):
    v = 0.1
    prev = [b for b in fr2 if b <= f]
    if prev:
        b = prev[-1]
        nxt = [x for x in fr2 if x > b]
        ln = min(8, (nxt[0] - b - 1) if nxt else 10 ** 9)
        v = 1.0 if (ln < 1 and f == b) else (0.1 + 0.9 * (1 - (f - b) / ln) if 0 <= f - b < ln else 0.1)
    exp.append(v)
bad = [(f, round(v, 3), round(e, 3)) for f, v, e in zip(range(F0, F1 + 1), vals, exp) if abs(v - e) > 1e-5]
check(not bad, f"key_on_beats pulse linear: peak 1.0 -> rest 0.1 over 8 frames, shortened before a close beat; bad {bad[:4]}")
check(abs(vals[10] - 1.0) < 1e-6 and abs(vals[14] - 0.55) < 1e-6 and abs(vals[18] - 0.1) < 1e-6 and abs(vals[41] - 0.55) < 1e-6,
      "pulse spot values: frame 11 = 1.0, frame 15 = 0.55, frame 19 = 0.1; the shortened pulse at 41 is halfway after 1 frame")

L3 = core.color_layer("pulse_ease", (200, 0, 100, 100), "#ffffff", z=1)
audio.key_on_beats(L3.opacity_socket, "default_value", [10 / FPS], 1.0, mode="pulse", rest=0.0, length=10, curve="ease-out")
vals = fcurve_values(L3, [11, 13, 16, 21])
want = [1 - anim.cubic_bezier_value("ease-out", k / 10) for k in (0, 2, 5, 10)]
check(max(abs(a - b) for a, b in zip(vals, want)) < 0.01,
      f"pulse with CSS ease-out matches the cubic-bezier reference: {[round(v, 3) for v in vals]} vs {[round(v, 3) for v in want]}")

L4 = core.color_layer("move", (0, 100, 50, 50), "#ffffff", z=1)
audio.key_on_beats(L4.obj, "location", [0.5, 1.0], [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], latency=-1 / FPS)
fc = [f for f in L4.obj.animation_data.action.layers[0].strips[0].channelbags[0].fcurves if f.array_index == 0][0]
check([round(fc.evaluate(f), 3) for f in (14, 15, 29, 30)] == [0.0, 0.0, 0.0, 1.0]
      and sorted({int(k.co[0]) for k in fc.keyframe_points}) == [15, 30],
      "key_on_beats on an array property (location) with latency -1 frame: keys at frames 15 and 30")
bad = False
try:
    audio.key_on_beats(L1.opacity_socket, "default_value", [1.0], 1.0, mode="nope")
except ValueError:
    bad = True
check(bad, "unknown mode raises ValueError")

# render: the opacity-keyed layer in pixels (white square over black, normal blend)
fr = [BF[0] - 1, BF[0], BF[1]]
paths = core.render(sc, fr, OUT / "render")
a = [float(read_png(p)[50, 50, 0]) for p in paths]
check(abs(a[0] - 0) < 1.5 and abs(a[1] - 255) < 1.5 and abs(a[2] - 76.5) < 1.5,
      f"render: layer pixel 0 before the first beat, 255 on it, 76.5 (0.3) on the second beat: {a}")

# ---------------------------------------------------------------- attach / mixdown
sc2 = core.new_scene("snd", 1, 180, 64, 36, fps=FPS)
core.color_layer("bg", (0, 0, 64, 36), "#000000", z=0)
strip = audio.attach(sc2, W_CLEAN, frame_start=31, name="bgm")
check(strip.type == "SOUND" and strip.frame_final_start == 31 and abs(strip.frame_final_duration - 180) <= 1
      and sc2.sequence_editor.strips_all["bgm"].name == strip.name,
      f"attach: sound strip 'bgm' at frame {strip.frame_final_start}, {strip.frame_final_duration} frames long")
try:
    mixed = audio.mixdown(sc2, OUT / "mix.wav")
    x, sr = audio.read_wav(mixed)
    got = audio.onsets((x, sr))
    want = [c + 1.0 for c in CLICKS if c + 1.0 < 6.0]       # scene range = 6 s; the strip starts at 1 s, the last click falls past the end
    ok = len(got) == len(want) and all(abs(a - b) < 0.012 for a, b in zip(got, want))
    dev = max(abs(a - b) for a, b in zip(got, want)) * 1000 if len(got) == len(want) else -1
    check(ok, f"mixdown of a strip placed at frame 31: clicks shifted by 1.0 s (got {[round(v, 3) for v in got]}, "
              f"max dev {dev:.2f} ms, length {len(x) / sr:.2f} s)")
except Exception as ex:                                   # noqa: BLE001
    check(False, f"mixdown failed: {type(ex).__name__}: {ex}")
audio.save(OUT / "snd.blend")
check(bool(bpy.data.sounds) and all(s.filepath.startswith("//") for s in bpy.data.sounds),
      f"audio.save wrote relative sound paths {[s.filepath for s in bpy.data.sounds]}")

# ---------------------------------------------------------------- mux
FF = audio.ffmpeg_path()
if not FF:
    print("SKIP mux tests: ffmpeg not on PATH")
else:
    FD = OUT / "frames"
    FD.mkdir()
    for i in range(90):
        write_png(FD / f"F{i + 1:04d}.png", np.full((36, 64, 3), (i * 2) % 256, np.uint8))
    short = write_wav(OUT / "short.wav", click_signal([0.5, 1.5, 2.2], 2.5))
    mp4 = audio.mux(FD, short, OUT / "m.mp4", fps=FPS)
    probe = shutil.which("ffprobe") or FF.replace("ffmpeg", "ffprobe")
    pr = subprocess.run([probe, "-v", "error", "-show_entries", "stream=codec_type,codec_name,duration", "-of", "json", mp4],
                        capture_output=True, text=True)
    info = json.loads(pr.stdout)["streams"]
    kinds = {s["codec_type"]: s for s in info}
    check("video" in kinds and "audio" in kinds, f"mux: mp4 has video and audio streams {[(s['codec_type'], s['codec_name']) for s in info]}")
    vdur, adur = float(kinds["video"]["duration"]), float(kinds["audio"]["duration"])
    check(abs(vdur - 3.0) < 0.05 and abs(adur - 3.0) < 0.1,
          f"mux: video 3.00 s (90 frames), audio (2.5 s file) padded to the picture length (v {vdur:.3f} s, a {adur:.3f} s)")

    def back(mp4_path, name):
        w = OUT / name
        subprocess.run([FF, "-y", "-loglevel", "error", "-i", mp4_path, "-vn", "-ac", "1", "-ar", str(SR), str(w)], check=True)
        return audio.onsets(str(w))
    want = [0.5, 1.5, 2.2]
    got = back(mp4, "back.wav")
    dev = [(a - b) * 1000 for a, b in zip(got, want)] if len(got) == 3 else None
    check(dev is not None and all(abs(d) < 33.3 for d in dev),
          f"mux: audio read back from the mp4 has its clicks on the right frames; deviation ms {[round(d, 1) for d in dev] if dev else got}")
    got = back(audio.mux(FD, short, OUT / "m2.mp4", fps=FPS, audio_offset=0.5), "back2.wav")
    dev = [(a - b - 0.5) * 1000 for a, b in zip(got, want)] if len(got) == 3 else None
    check(dev is not None and all(abs(d) < 33.3 for d in dev),
          f"mux audio_offset=+0.5 s delays the sound by 0.5 s; deviation ms {[round(d, 1) for d in dev] if dev else got}")
    got = back(audio.mux(FD, short, OUT / "m3.mp4", fps=FPS, audio_offset=-0.4), "back3.wav")
    dev = [(a - (b - 0.4)) * 1000 for a, b in zip(got, want)] if len(got) == 3 else None
    check(dev is not None and all(abs(d) < 33.3 for d in dev),
          f"mux audio_offset=-0.4 s starts the sound 0.4 s into the file (clicks at 0.1, 1.1 and 1.8 s); deviation ms {[round(d, 1) for d in dev] if dev else got}")
    mp4d = audio.mux(OUT / "m.mp4", short, OUT / "m4.mp4")
    check(mp4d is not None and os.path.getsize(mp4d) > 0, "mux accepts an existing video as the picture")

print("\naudio test:", "ALL PASS" if not FAIL else f"{len(FAIL)} FAILED")
sys.exit(1 if FAIL else 0)
