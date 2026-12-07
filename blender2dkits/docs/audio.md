# blender2dkits.audio

Cut to the beat: onset detection (numpy), keys on the beats, sound strip, mixdown, mux to MP4.

```python
from blender2dkits import core, audio
sc = core.new_scene('demo', 1, 300, 1920, 1080, fps=30)
beats = audio.onsets('bgm.wav')                                    # seconds
L = core.color_layer('flash', (0, 0, 1920, 1080), '#fff', z=5)
audio.key_on_beats(L.opacity_socket, 'default_value', beats, 1.0, mode='pulse', rest=0.0, length=5, curve='ease-out')
audio.attach(sc, 'bgm.wav', frame_start=1)                         # the .blend plays it
paths = core.render(sc, range(1, 301), 'out')
audio.mux('out', 'bgm.wav', 'final.mp4', fps=30)                   # PNG sequence + sound -> H.264 + AAC
```

**Time convention:** audio time 0 is the start of scene frame `frame_start` (default 1); a sound at time t belongs to frame
`frame_start + floor(t * fps)` (+ 1e-6 so exact multiples of 1/fps stay on their frame).

## Onsets
`onsets(wav, method='energy', *, window_ms=2.0, threshold=0.05, ratio=6.0, lookback_ms=60.0, min_gap_ms=80.0, n_fft=1024, hop=256,
delta=0.08, median_ms=300.0, gamma=100.0, refine=True, start=0.0, end=None, return_strength=False)` -> sorted list of seconds.
`wav` is a path or `(samples, rate)`. WAV integer PCM 8/16/24/32 bit via `wave` (channels averaged); other formats via ffmpeg if present.
- `'energy'`: causal 2 ms RMS envelope; an onset = first sample with envelope > `threshold` (full scale 1) and > `ratio` x its minimum over
  the previous `lookback_ms`; at least `min_gap_ms` apart. Best for percussive hits on a quiet background. It fails over loud sustained
  sound (the look-back minimum rises): use flux.
- `'flux'`: log-compressed STFT, half-wave spectral flux, running-median + `delta` threshold, local-maximum picking, then (`refine`) the first
  sample of the hit in the picked window (judged on the first difference, so a sustained tone does not count).
Other: `read_wav(path)` -> `(mono float32, rate)`, `beats_to_frames(times, fps, frame_start=1, latency=0.0, frame_end=None, unique=True)`.

## Keys
`key_on_beats(target, prop, beats, values, *, fps=None, frame_start=1, frame_end=None, mode='cut', rest=0.0, length=6, curve='ease-out',
initial=None, latency=0.0, in_frames=False)` -> beat frames keyed. `target`/`prop` as `anim.ease` (layer opacity: `L.opacity_socket,
'default_value'`; array property e.g. `L.obj, 'location'` with tuple values). `values`: one value, or a LIST cycled per beat (a single
array value is a tuple). `latency` seconds shifts the beats (negative = ahead of the sound).
- `'cut'`: hard cut, value holds until the next beat; `initial` keyed at `frame_start` if the first beat is later.
- `'pulse'`: jump to the value on the beat, fall to `rest` over `length` frames with a CSS curve (`anim.PRESETS`, cubic-bezier tuple, 'linear');
  shortened to end one frame before the next beat when beats are closer than `length`.
Keys go through `anim`, so `readback` shows them with their curves (cut = `step`).

## Sound strip, mixdown, mux
- `attach(scene, wav, frame_start=1, *, name='audio', channel=1, volume=1.0, mute=False)` -> sound strip (`strips.new_sound`).
- `mixdown(scene, out_wav)` -> 16-bit WAV of the scene's sound strips over `frame_start..frame_end`, headless (`bpy.ops.sound.mixdown`).
- `mux(frames, wav, out_mp4, fps=30, *, audio_offset=0.0, crf=16, preset='medium', pix_fmt='yuv420p', audio_bitrate='192k')`: ffmpeg;
  `frames` = folder of numbered images (unbroken run), a `'out/F%04d.png'` pattern, or a video (picture copied). `audio_offset` s: + delays
  the sound, - starts it later in the file. Audio is padded/cut to the picture length. Returns the path; with no ffmpeg on PATH it
  returns None with a warning and writes nothing (`ffmpeg_path()` tells).
- `relativize(blend)` / `save(path)`: relative sound (and movie) paths, then `core.save`.

## Measured (tests/audio, Blender 5.3.0, 44.1 kHz, 30 fps)
- Energy onsets of 7 synthetic clicks (one exactly on a frame boundary, one at 4.0001 s): all on the exact frame, time error +0.06..0.07 ms;
  with white noise sigma 0.01 and as stereo: same. 3 minutes of audio (210 onsets): 0.23 s.
- Flux over a 0.12-amplitude two-tone pad plus noise: 7/7, error < 0.1 ms (the energy method also got 7/7 here, the pad was too quiet to
  break it). Not tested on real music.
- key_on_beats: cut, linear pulse, shortened pulse, CSS ease-out (vs `anim.cubic_bezier_value`, < 0.01), array property with latency: values equal
  the expected on all 180 frames; render pixels 0 / 255 / 76 as keyed.
- attach: strip at frame 31, 180 frames long; mixdown: clicks 1.0 s later, deviation 0.08 ms. mux: mp4 with h264 + aac streams, 3.000 s
  video, 2.995 s audio; clicks read back from the mp4 within 0.1 ms; `audio_offset` +0.5 / -0.4 verified.

## Untested
Real music (flux thresholds), 24-bit / float WAV (code path written, not run), sound-strip offsets / trims inside Blender, several overlapping
strips, rendering straight to MP4 with the strip (Blender FFMPEG output; `notes/audio_video.md` measured it earlier), Mac.
