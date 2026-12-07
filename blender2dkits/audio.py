"""blender2dkits.audio - cut to the beat: onset detection, keys on beats, sound strip, mixdown and mux.

Time convention (the same everywhere): audio time 0 is the START of scene frame `frame_start` (default 1), so a sound at
time t belongs to frame ``frame_start + floor(t * fps)``. `attach` puts the sound strip at that frame, `mux` starts
the audio with the first PNG.

Onset detection is plain numpy on the standard-library ``wave`` reader (no scipy, no librosa). Two methods:

* ``'energy'`` (default; exact for percussive hits on a quiet background): a *causal* 2 ms RMS envelope (every point uses
  only the samples before it, so a click exactly on a frame boundary is not pulled into the previous frame); an onset is
  the first sample where the envelope exceeds ``threshold`` AND ``ratio`` times its minimum over the previous
  ``lookback_ms``; successive onsets are at least ``min_gap_ms`` apart.
* ``'flux'`` (music with sustained sound under the hits): log-compressed STFT, half-wave rectified spectral flux,
  adaptive threshold (running median + ``delta``), local-maximum picking, then the time is refined to the first sample of the
  hit inside the picked window.
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import warnings
import wave
from pathlib import Path

import numpy as np

__all__ = ['read_wav', 'onsets', 'beats_to_frames', 'key_on_beats', 'attach', 'mixdown', 'mux', 'ffmpeg_path',
           'relativize', 'save']


# ---------------------------------------------------------------- wav

def ffmpeg_path():
    """Path of the ffmpeg executable on PATH, or None."""
    return shutil.which('ffmpeg')


def read_wav(path):
    """WAV file -> ``(mono float32 array in -1..1, sample_rate)``. Integer PCM 8 / 16 / 24 / 32 bit is read with the
    standard library (channels averaged); a float WAV or another format is converted through ffmpeg when available."""
    try:
        with wave.open(str(path), 'rb') as w:
            ch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            raw = w.readframes(n)
    except wave.Error:
        return _read_via_ffmpeg(path)
    if sw == 1:
        a = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 2:
        a = np.frombuffer(raw, '<i2').astype(np.float32) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        a = v.astype(np.float32) / float(1 << 23)
    elif sw == 4:
        a = np.frombuffer(raw, '<i4').astype(np.float32) / float(1 << 31)
    else:
        raise ValueError(f'unsupported sample width {sw}')
    return a.reshape(-1, ch).mean(1), sr


def _read_via_ffmpeg(path):
    ff = ffmpeg_path()
    if not ff:
        raise ValueError(f'{path}: not an integer-PCM WAV and ffmpeg is not available to convert it')
    r = subprocess.run([ff, '-v', 'error', '-i', str(path), '-f', 's16le', '-ac', '1', '-'], capture_output=True)
    if r.returncode != 0:
        raise ValueError(f'ffmpeg could not read {path}: {r.stderr.decode(errors="replace")[-300:]}')
    sr = _ffmpeg_rate(ff, path)
    return np.frombuffer(r.stdout, '<i2').astype(np.float32) / 32768.0, sr


def _ffmpeg_rate(ff, path):
    r = subprocess.run([ff, '-i', str(path)], capture_output=True)
    import re
    m = re.search(r'(\d+) Hz', r.stderr.decode(errors='replace'))
    return int(m.group(1)) if m else 44100


# ---------------------------------------------------------------- onsets

def _sliding_min(x, n):
    """min of x over the n samples BEFORE each index (not including it); +inf for the first sample."""
    out = np.full(len(x), np.inf, np.float32)
    if n < 1 or len(x) < 2:
        return out
    pad = np.concatenate([np.full(n, np.inf, np.float32), x[:-1]])
    step = 1 << 16
    for s in range(0, len(x), step):
        seg = pad[s:s + step + n - 1]
        w = np.lib.stride_tricks.sliding_window_view(seg, n)
        out[s:s + len(w)] = w.min(1)[:len(x) - s]
    return out


def _min_gap(idx, gap):
    keep, last = [], -10 ** 18
    for i in idx:
        if i - last >= gap:
            keep.append(i)
            last = i
    return np.asarray(keep, np.int64)


def _onsets_energy(x, sr, window_ms, threshold, ratio, lookback_ms, min_gap_ms):
    w = max(1, int(round(sr * window_ms / 1000.0)))
    c = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    idx = np.arange(len(x))
    lo = np.maximum(idx - w + 1, 0)
    env = np.sqrt((c[idx + 1] - c[lo]) / (idx + 1 - lo)).astype(np.float32)        # causal: samples <= n only
    step = max(1, int(round(sr / 4000)))                                        # 0.25 ms grid for the look-back minimum
    env_d = env[::step]
    pmin = _sliding_min(env_d, max(1, int(round(lookback_ms / 1000.0 * sr / step))))
    pmin_full = np.repeat(pmin, step)[:len(env)]
    cand = np.flatnonzero((env > threshold) & (env > ratio * pmin_full))
    # the look-back minimum of the 0.25 ms grid is known from the previous grid point on; fine for hits (>= 1 ms rise)
    sel = _min_gap(cand, int(round(sr * min_gap_ms / 1000.0)))
    return sel / float(sr), env[sel] if len(sel) else np.zeros(0, np.float32)


def _onsets_flux(x, sr, n_fft, hop, delta, median_ms, min_gap_ms, gamma, refine):
    if len(x) < n_fft:
        return np.zeros(0), np.zeros(0)
    win = np.hanning(n_fft).astype(np.float32)
    starts = np.arange(0, len(x) - n_fft + 1, hop)
    fr = np.stack([x[s:s + n_fft] * win for s in starts])
    mag = np.log1p(gamma * np.abs(np.fft.rfft(fr, axis=1)))
    flux = np.maximum(mag[1:] - mag[:-1], 0).sum(1)
    flux = np.concatenate([[0.0], flux])
    flux = flux / (flux.max() + 1e-12)
    k = max(3, int(round(median_ms / 1000.0 * sr / hop)) | 1)
    padf = np.pad(flux, (k // 2, k // 2), mode='edge')
    med = np.median(np.lib.stride_tricks.sliding_window_view(padf, k), axis=1)
    thr = med + delta
    pk = [i for i in range(len(flux)) if flux[i] > thr[i] and flux[i] >= flux[max(0, i - 2):i + 3].max()]
    out_t, out_s = [], []
    for i in pk:
        centre = starts[i] + n_fft // 2
        if refine:
            a, b = max(0, centre - n_fft), min(len(x), centre + n_fft // 2)
            seg = np.abs(np.diff(x[a:b], prepend=x[a]))        # first difference: a sustained low tone drops out
            hit = np.flatnonzero(seg >= 0.2 * seg.max())
            t = (a + (hit[0] if len(hit) else 0)) / sr
        else:
            t = centre / sr
        out_t.append(t)
        out_s.append(flux[i])
    out_t, out_s = np.asarray(out_t), np.asarray(out_s)
    if len(out_t):
        keep = _min_gap(np.round(out_t * sr).astype(np.int64), int(round(sr * min_gap_ms / 1000.0)))
        sel = np.isin(np.round(out_t * sr).astype(np.int64), keep)
        out_t, out_s = out_t[sel], out_s[sel]
    return out_t, out_s


def onsets(wav, method='energy', *, window_ms=2.0, threshold=0.05, ratio=6.0, lookback_ms=60.0, min_gap_ms=80.0,
           n_fft=1024, hop=256, delta=0.08, median_ms=300.0, gamma=100.0, refine=True, start=0.0, end=None,
           return_strength=False):
    """Onset times in seconds (sorted list of floats) of a WAV file (path) or of ``(samples, sample_rate)``.

    method='energy': see the module doc. `window_ms` RMS window, `threshold` absolute envelope level (full scale = 1),
    `ratio` rise over the minimum of the previous `lookback_ms`, `min_gap_ms` dead time after an onset.
    method='flux': `n_fft` / `hop` STFT samples, `delta` margin over the running median (`median_ms` long) of the
    normalised flux, `gamma` log compression, `refine` snaps the time to the first sample of the hit; `min_gap_ms` as above.
    `start` / `end` (seconds) restrict the search; the returned times stay relative to the file start.
    return_strength=True returns ``(times, strengths)`` (envelope level for 'energy', normalised flux for 'flux')."""
    if isinstance(wav, (str, Path)):
        x, sr = read_wav(wav)
    else:
        x, sr = np.asarray(wav[0], np.float32), int(wav[1])
    a = int(round(start * sr))
    b = len(x) if end is None else int(round(end * sr))
    seg = x[a:b]
    if method == 'energy':
        t, s = _onsets_energy(seg, sr, window_ms, threshold, ratio, lookback_ms, min_gap_ms)
    elif method == 'flux':
        t, s = _onsets_flux(seg, sr, n_fft, hop, delta, median_ms, min_gap_ms, gamma, refine)
    else:
        raise ValueError("method must be 'energy' or 'flux'")
    t = [float(v) + a / sr for v in t]
    return (t, [float(v) for v in s]) if return_strength else t


def beats_to_frames(times, fps, frame_start=1, latency=0.0, frame_end=None, unique=True):
    """Seconds -> scene frames: ``frame_start + floor((t + latency) * fps)`` (a tiny epsilon keeps times that are an exact
    multiple of 1/fps on that frame). `latency` (seconds, may be negative) shifts the beats, e.g. to hit slightly ahead of the
    sound. Beats before `frame_start` or after `frame_end` are dropped; `unique` merges beats that land on the same frame."""
    out = []
    for t in times:
        f = int(frame_start + math.floor((float(t) + latency) * fps + 1e-6))
        if f < frame_start or (frame_end is not None and f > frame_end):
            continue
        if unique and out and out[-1] == f:
            continue
        out.append(f)
    return out


# ---------------------------------------------------------------- keys

def key_on_beats(target, prop, beats, values, *, fps=None, frame_start=1, frame_end=None, mode='cut', rest=0.0, length=6,
                 curve='ease-out', initial=None, latency=0.0, in_frames=False):
    """Key `prop` of `target` on every beat. `target`: a core Layer / object / ID / node socket (``prop='default_value'``;
    a layer's opacity is ``layer.opacity_socket``), as `anim.ease`. `beats`: onset times in seconds (`audio.onsets`), or scene
    frames with ``in_frames=True``. `fps` defaults to the current scene's.

    values : one value (number, or tuple for array properties such as ``location``) used on every beat, or a LIST of values
             used in turn (cycled): ``[0.0, 1.0]`` alternates. (A single array value is a tuple, not a list.)
    mode='cut'   : hard cut (constant interpolation): the value changes on the beat frame and holds until the next beat.
                   `initial` (optional) is keyed at `frame_start` when the first beat comes later, otherwise the property
                   shows the first beat's value from the start.
    mode='pulse' : each beat jumps to its value (the peak) and falls back to `rest` over `length` frames with the CSS easing
                   `curve` (`anim.PRESETS`, a cubic-bezier tuple, ``'linear'``); a pulse is shortened when the next beat is
                   closer than `length` frames, so it always ends one frame before the next beat. `rest` is also the
                   value before the first beat.
    Returns the list of scene frames that were keyed as beats."""
    from . import anim, core
    import bpy
    sc = bpy.context.scene
    if fps is None:
        fps = sc.render.fps / sc.render.fps_base
    if frame_end is None:
        frame_end = sc.frame_end
    if in_frames:
        fr = sorted({int(round(b + latency * fps)) for b in beats if frame_start <= b <= frame_end})
    else:
        fr = beats_to_frames(beats, fps, frame_start, latency, frame_end)
    if not fr:
        return []
    vals = list(values) if isinstance(values, list) else [values]
    if mode == 'cut':
        keys = []
        if initial is not None and fr[0] > frame_start:
            keys.append((frame_start, initial))
        keys += [(f, vals[i % len(vals)]) for i, f in enumerate(fr)]
        if len(keys) == 1:
            core.key(target, prop, keys[0][1], keys[0][0])
        else:
            anim.ease(target, prop, keys, 'step')
    elif mode == 'pulse':
        keys, curves = [], []
        if fr[0] > frame_start:
            keys.append((frame_start, rest))
            curves.append('step')
        for i, f in enumerate(fr):
            gap = (fr[i + 1] - f) if i + 1 < len(fr) else 10 ** 9
            ln = min(int(length), gap - 1)
            keys.append((f, vals[i % len(vals)]))
            if ln >= 1:
                curves.append(curve)
                keys.append((f + ln, rest))
                curves.append('step')
            else:
                curves.append('step')
        if len(keys) == 1:
            core.key(target, prop, keys[0][1], keys[0][0])
        else:
            anim.ease(target, prop, keys, curves[:-1])
    else:
        raise ValueError("mode must be 'cut' or 'pulse'")
    return fr


# ---------------------------------------------------------------- sound strip, mixdown, mux

def attach(scene, wav, frame_start=1, *, name='audio', channel=1, volume=1.0, mute=False):
    """Add `wav` to the scene's sequencer as a sound strip starting at scene frame `frame_start`, so the .blend plays it and
    ``mixdown`` / a render to a video format includes it. Returns the strip (``strip.frame_final_duration`` is its length in
    scene frames). Several calls on different `channel`s mix."""
    import bpy
    sc = scene or bpy.context.scene
    path = str(Path(wav).resolve())
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    se = sc.sequence_editor_create()
    strip = se.strips.new_sound(name, filepath=path, channel=channel, frame_start=int(frame_start))
    strip.volume = float(volume)
    strip.mute = bool(mute)
    return strip


def mixdown(scene, out_wav, *, accuracy=1024):
    """Export the scene's sound strips (scene frame_start..frame_end) as a 16-bit PCM WAV, headless (no UI context needed).
    Returns the path."""
    import bpy
    sc = scene or bpy.context.scene
    Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
    if bpy.context.window is not None and bpy.context.window.scene is not sc:
        bpy.context.window.scene = sc
    r = bpy.ops.sound.mixdown(filepath=str(Path(out_wav).resolve()), check_existing=False, container='WAV', codec='PCM',
                              accuracy=accuracy, format='S16')
    if 'FINISHED' not in r:
        raise RuntimeError(f'sound.mixdown returned {r}')
    return str(out_wav)


def _frame_pattern(frames):
    """Directory / pattern / first file of a PNG sequence -> (ffmpeg input pattern, start_number)."""
    import re
    p = Path(frames)
    if '%' in p.name:
        files = sorted(p.parent.glob(re.sub(r'%0?\d*d', '*', p.name)))
        if not files:
            raise FileNotFoundError(f'no files match {frames}')
        m = re.match(r'^(.*?)(\d+)(\.\w+)$', files[0].name)
        return str(p), int(m.group(2))
    d = p if p.is_dir() else p.parent
    files = sorted(f for f in d.iterdir() if f.suffix.lower() in ('.png', '.jpg', '.jpeg', '.exr', '.tif', '.tiff'))
    if p.is_file():
        files = [f for f in files if f.suffix == p.suffix]
    if not files:
        raise FileNotFoundError(f'no image files in {d}')
    m = re.match(r'^(.*?)(\d+)(\.\w+)$', files[0].name)
    if not m:
        raise ValueError(f'{files[0].name}: image files need a running number')
    nums = [int(re.match(r'^(.*?)(\d+)(\.\w+)$', f.name).group(2)) for f in files]
    if nums != list(range(nums[0], nums[0] + len(nums))):
        raise ValueError('image numbers are not consecutive; ffmpeg needs an unbroken run')
    return str(d / f'{m.group(1)}%0{len(m.group(2))}d{m.group(3)}'), nums[0]


def mux(frames, wav, out_mp4, fps=30, *, audio_offset=0.0, crf=16, preset='medium', pix_fmt='yuv420p',
        audio_bitrate='192k', overwrite=True):
    """Make an MP4 from a PNG sequence (or an existing video) plus a WAV, with ffmpeg.

    frames : a folder of numbered images (``F0001.png`` ...; the numbers must be an unbroken run), a pattern ``'out/F%04d.png'``,
             or a video file (its picture is copied, `fps` ignored). Audio time 0 meets the first image.
    audio_offset : seconds the sound is delayed (+) or started later in the file (-).
    The audio is padded or cut to the picture's length. H.264 (`crf`, `preset`, `pix_fmt`) + AAC (`audio_bitrate`).
    Returns the output path, or ``None`` (with a warning, nothing written) when ffmpeg is not on PATH."""
    ff = ffmpeg_path()
    if not ff:
        warnings.warn('audio.mux skipped: ffmpeg not found on PATH', RuntimeWarning)
        return None
    Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
    cmd = [ff, '-y' if overwrite else '-n', '-loglevel', 'error']
    fp = Path(frames)
    if fp.is_file() and fp.suffix.lower() in ('.mp4', '.mov', '.mkv', '.webm', '.avi'):
        cmd += ['-i', str(fp)]
        vcodec = ['-c:v', 'copy']
    else:
        pat, start = _frame_pattern(frames)
        cmd += ['-framerate', f'{fps:g}', '-start_number', str(start), '-i', pat]
        vcodec = ['-c:v', 'libx264', '-crf', str(crf), '-preset', preset, '-pix_fmt', pix_fmt, '-r', f'{fps:g}']
    cmd += ['-i', str(wav)]
    af = []
    if audio_offset > 0:
        af.append(f'adelay={int(round(audio_offset * 1000))}:all=1')
    elif audio_offset < 0:
        af.append(f'atrim=start={-audio_offset:.6f},asetpts=PTS-STARTPTS')
    af.append('apad')
    cmd += ['-map', '0:v:0', '-map', '1:a:0'] + vcodec + ['-c:a', 'aac', '-b:a', audio_bitrate, '-af', ','.join(af),
                                                           '-shortest', '-movflags', '+faststart', str(out_mp4)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError('ffmpeg failed:\n' + r.stderr[-800:])
    return str(out_mp4)


# ---------------------------------------------------------------- saving

def relativize(blend_path):
    """Make the sound files' paths relative to the .blend written at `blend_path` (`core.save` leaves them absolute)."""
    import bpy
    base = Path(blend_path).resolve().parent
    for s in bpy.data.sounds:
        if s.filepath and not s.filepath.startswith('//'):
            try:
                s.filepath = bpy.path.relpath(str(Path(bpy.path.abspath(s.filepath)).resolve()), start=str(base))
            except ValueError:
                pass


def save(path):
    """Relativize sound and movie paths, then `core.save(path)`; returns the saved path."""
    from . import core, video
    relativize(path)
    video.relativize(path)
    return core.save(path)
