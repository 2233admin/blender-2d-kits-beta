# blender2dkits.glsl

Custom GLSL shaders as layers: three.js `ShaderMaterial` fragment shaders, ShaderToy image shaders, or Blender-ready GLSL.
The shader runs once per frame offscreen with Blender's `gpu` module (headless: `tools/run.py` / `blender -b`), the float result is
written to an 8-bit PNG, and the PNGs are shown by `sequence.sequence_layer`. The result is a normal core layer (z, opacity, 16
blend modes, `effects`, blur, masks, mattes, groups, rigs, `show`, save + reopen), so a shader composes with everything else.

```python
from blender2dkits import core, glsl
sc = core.new_scene('demo', 1, 30)
FRAG = """
uniform float time; uniform vec2 resolution; uniform vec3 tint;
varying vec2 vUv;
void main() {
    vec2 c = vec2(200.0 + 600.0 * time, 540.0);
    float a = smoothstep(150.0, 148.0, length(vUv * resolution - c));
    gl_FragColor = vec4(tint, a);
}"""
glsl.glsl_layer('ball', FRAG, (0, 0, 1920, 1080), frames=(1, 30), uniforms={'tint': {1: (1, .5, .2), 15: (.2, .8, 1)}}, z=2)
core.render(sc, range(1, 31), 'out')
```

## `convert(source, kind='threejs', keep_alpha=False)` -> `Converted` (a `str`)
Pure Python, no Blender needed. `kind`: `'threejs'`, `'shadertoy'`, `'raw'`, `'auto'` (ShaderToy if the source defines `mainImage`).
The result is the fragment GLSL for `gpu.shader.create_from_info`, with `.uniforms` `[(type, name)]`, `.samplers`, `.out`, `.hash`,
`.original`, `.builtin`, `.prelude_lines`.

The nine replacements for `threejs` (from `docs/notes/threejs.md`):

| # | three.js | converted |
|---|---|---|
| 1 | `uniform float/int/bool/vecN/ivecN x;` | removed; becomes a push constant (declared through the create-info) |
| 2 | `uniform sampler2D s;` | removed; becomes a sampler slot (order of declaration) |
| 3 | `varying vec2 vUv;` (any vec2 varying name: `uv`, `vUv`, `v_uv`) | removed; the name is a `#define` of the interface `k2d_uv` = `pos * 0.5 + 0.5` |
| 4 | `gl_FragColor` (or a GLSL3 `out vec4 name;`) | the output `k2d_out` |
| 5, 6 | `texture2D(s, uv)` | `k2d_tex(s, uv)`: `texture()` with uv clamped half a texel inside 0..1 = three.js CLAMP_TO_EDGE (Blender binds LINEAR + REPEAT) |
| 7 | `precision highp float;` | removed |
| 8 | `#version ...` | removed (so is `#extension`) |
| 9 | input images | loaded as raw code values (see `textures`) |

Also `texture2DLod` -> `textureLod`. Removed lines are blanked, not deleted, so the line numbers of your code are unchanged inside the converted
text (plus `.prelude_lines` at the top). Declarations may sit on one line with code (`uniform float a; varying vec2 vUv; void main(){...}`).

`shadertoy`: `mainImage(out vec4 fragColor, in vec2 fragCoord)` is called from a generated `main()` with `gl_FragCoord.xy` (origin bottom left,
pixel centres at +0.5). Provided when the source mentions them: `iTime`, `iResolution` (vec3, z = 1), `iFrame`, `iTimeDelta`, `iFrameRate`,
`iMouse` and `iDate` (zeros, deterministic), `iSampleRate`, `iChannel0..3`, `iChannelResolution[i]` (from the bound image). Not provided:
`iChannelTime`, cube maps, buffers (multipass), audio. The output alpha is forced to 1 (ShaderToy ignores it) unless `keep_alpha=True`.
Samplers keep Blender's REPEAT wrap (ShaderToy's default) and a bound image reads upright; an unbound `iChannelN` reads black.

`raw`: your GLSL as the `gpu` module wants it (`fragColor` output, `vUv` input, `texture`); only `uniform` declarations are lifted out.

Errors are `glsl.GlslError` (a `ValueError`) with `.line` (1-based line of YOUR source) and the line text: array uniforms (untested), `matN` /
`uint` / cube-map uniforms, uniform initialisers, varyings that are not `vec2` (a layer is a flat picture), `#include <chunks>`, no `main` /
`mainImage`, no write to `gl_FragColor`. A shader the GPU compiler rejects raises the same error with the compiler's message, mapped back to your
line (`GlslError.log` has the raw log; tested with and without prelude lines).

## `glsl_layer(name, source, rect, frames=None, uniforms=None, textures=None, kind='auto', z=1, opacity=1.0, blend='normal', effects=None, collection=None, blur=None, soft=None, pixelate=None, size=None, output='srgb', keep_alpha=False, start_frame=None, interpolation='CONSTANT')`
| Parameter | Meaning |
|---|---|
| `rect` | `(x, y, w, h)` px of the layer, top-left origin. The shader's `resolution` is the render size = rect size (1:1 pixels) unless `size=(w, h)` |
| `frames` | None = the scene's range; int; `(first, last)` inclusive; list / range of scene frames. Other frames are hidden |
| `uniforms` | `{name: value}` for every declared uniform the layer does not fill in. A value: number, tuple (a scalar fills a vector), table `{frame: value}`, or `f(frame) -> value`. A table holds its first value before the first key; between keys it is a hard cut (`interpolation='CONSTANT'`, the toolkit default) or `'LINEAR'`. An unknown or a missing name raises |
| builtins | filled in unless you pass the name: `time` / `uTime` / `iTime` = seconds since `start_frame`, `resolution` / `uResolution` / `iResolution` = render size, `frame` / `uFrame` / `iFrame` = frames since `start_frame` |
| `textures` | `{sampler: png path or (H, W, 3|4) array of 0..255 code values, row 0 top}`. Raw code values, straight alpha, upright (uv (0, 0) = bottom left, three.js `flipY`). To use another layer, render it to PNG first |
| `output` | `'srgb'` (default): shader output = CSS code values 0..1, written as `round(255 * clamp(v))`, no colour management. `'linear'`: the shader works in linear light and the exact sRGB encode is applied first |
| `start_frame` | scene frame where `time` = 0 (default: first of `frames`) |

Returns a `core.Layer` (`.bake = {'folder', 'rendered', 'cached', 'frames'}`). `readback.describe` reports `kind='glsl'` and `source`: the shader text and its
sha1, kind, uniforms as given (tables as `{frame: value}`, a function as `{'callable': name}`), `textures`, `size`, `output`, `frames`, `start_frame`, `fps`, cache folder.
The row also has `sequence` (the layer is a sequence layer inside); `keys` lists the sequence's timing nodes (`...image_user.frame_offset`, `... Show.Value`).

**Colour.** Same unit as every layer: the shader's output IS the code value. A shader that outputs `vec4(vUv, 0.25, 1.0)` gives the PNG pixel
`round(255 * vUv.x)`... (measured within 0.49 code of the formula; the float -> 8-bit rounding is ours, not Blender's). Alpha is straight in the PNG and read
straight by the layer, so a soft edge `vec4(color, a)` composes like any image with alpha. No premultiplied output needed.

**Cache.** Per frame, by sha1 of (converted source, every uniform value at that frame, size, output mode, texture bytes): a frame that was rendered before is
linked (hard link, else copy) into the layer's folder `seq_<hash>/F####.png`. A static shader over 100 frames renders once; changing a uniform from frame 40 re-renders frames
40 on only. `cache_dir()`: `set_cache_dir(path)`, else `$BLENDER2DKITS_GLSL_CACHE`, else `<temp>/blender2dkits_glsl`. The saved .blend references the PNGs by relative
path: put the cache next to the .blend (`set_cache_dir`) when the .blend moves; the temp folder may be cleaned.

Call `glsl.shutdown()` last in a script (also registered with `atexit`): without freeing the GPU objects Blender crashed on exit after a headless run.

## Limits
Linear / REPEAT sampling only (Blender gives no sampler setter): use `texelFetch` for nearest, clamp uv yourself (`texture2D` is clamped for you in three.js kind). No array / matrix uniforms,
no multipass or feedback (a pass can only read the images you give it), no `dFdx` guarantees on Metal (untested). The picture is a still per frame: the shader cannot see the layers below.

## Test
`python tools/run.py tests/glsl/run.py` (reference: numpy formulas, 320 x 180):
- three.js gradient: max error 0.49 code (the rounding of 8-bit); declarations on one line lifted
- moving circle with `time` + vec3 uniform: centroid error 0.000 px at 3 frames (formula `40 + 300 t`), colour exact
- texture lookup with `texture2D(uv * 1.5 - 0.25)` vs numpy bilinear + ClampToEdge: max 1.44 code, mean 0.22 (hardware fixed-point weights), clamped region 19080 px max 1.44
- ShaderToy `fragCoord` / `iTime` (start_frame 2): max 0.49 code, alpha forced to 255; `iChannel0` lookup max 0.75; `iChannelResolution[0]` = (64, 48)
- uniforms keyed at 2 frames (hard cut), LINEAR tables and a function: exact; cache: rebuild renders 0, a tint change from frame 3 re-renders 2 of 4, a source change 4 of 4
- 9 converter / compile errors with the right line (compile error mapped to line 4 and to line 5 behind a prelude)
- multiply + rect mask vs numpy: inside 0.91, outside 0.00; `output='linear'` ramp 0.00; raw kind
- save + reopen in a fresh Blender: frames identical (diff 0), readback rows identical
Timing (RTX 5060 Ti, Vulkan, 1920 x 1080, RGBA32F offscreen): 20 frames of a small shader 1.46 s warm (73 ms per frame, about 90 % PNG encode), 1.86 s with GPU init + compile.
**Untested on Mac / Metal**: all of it (the Metal probe in `docs/notes/threejs.md` covers only a shader without textures), `iChannelResolution`, texture sampling numbers, timing. Not tested against a browser's real three.js / ShaderToy output (references are numpy rewrites).
