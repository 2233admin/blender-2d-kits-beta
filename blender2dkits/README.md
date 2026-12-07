<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.svg">
  <img alt="Blender 2D Kits for Agent" src="assets/banner-light.svg" width="100%">
</picture>

<br/>

<p>
  <a href="./README.zh-CN.md"><strong>简体中文</strong></a> ·
  <a href="./skill/SKILL.md"><strong>Agent Quickstart (SKILL.md)</strong></a> ·
  <a href="#three-pillars">Three Pillars</a> ·
  <a href="./docs/API.md">API Reference</a> ·
  <a href="./docs/techniques.md">Technique packs and shot breakdown</a> ·
  <a href="./docs/remotion.md">Remotion Mapping</a> ·
  <a href="./docs/translate.md">242 FX Table</a> ·
  <a href="./docs/install.md">Install</a>
</p>

<p>
  <img src="https://img.shields.io/badge/Blender-5.3-111113?style=flat-square&logo=blender&logoColor=FF4D1A" alt="Blender 5.3">
  <img src="https://img.shields.io/badge/Python-3.13%20Headless-334155?style=flat-square&logo=python&logoColor=white" alt="Python 3.13 Headless">
  <img src="https://img.shields.io/badge/Remotion%20Port-0.24%20MAE%20%2F%20255-FF4D1A?style=flat-square" alt="Remotion Port 0.24 MAE">
  <img src="https://img.shields.io/badge/Tests-62%20Suites-111113?style=flat-square" alt="62 Test Suites">
  <img src="https://img.shields.io/badge/FX%20table-242%20rows%20%7C%20179%20kit%20%7C%2043%20native%20%7C%2020%20custom-334155?style=flat-square" alt="242 rows: 179 kit, 43 native, 20 custom">
  <img src="https://img.shields.io/badge/License-GPL--3.0--or--later-64748B?style=flat-square" alt="GPL-3.0-or-later">
</p>

</div>

---

## Why `blender2dkits`?

Build motion graphics in Python, render selected frames in headless Blender, and hand the editable `.blend` to a designer. Layer positions use pixels and animation uses frame numbers.

| Starting point | What you can bring into Blender |
|---|---|
| Remotion / Web | Map easing, layer timing, gradients and supported CSS or SVG effects to kit calls. |
| After Effects / Resolve / Fusion | Look up a technique by name to find a kit call, a Blender mechanism or a custom implementation recipe. |
| Blender Python | Combine a native scene or a custom node effect with the kit’s 2D layer stack. |

```mermaid
flowchart LR
    A["Prompt / Remotion / Three.js / DaVinci OFX"] --> B["Coding Agent\nDeclarative Python"]
    B --> C["Blender Headless\n-b --factory-startup"]
    C --> D["PNG/MP4 Output + check / similarity + readback"]
    D -->|Revise and render again| B
    C --> E["Native .blend Project\nwith reusable node groups"]
    E --> F["Human GUI Polish / True 3D Expansion"]
```

## Three Pillars

### 1. Agent-first 2D motion design

Stack text, artwork, gradients and SVG paths in a pixel-coordinate scene with 17 blend modes. Key layer transforms, masks and effect parameters. Use `readback.describe` to inspect the stack and `check` to measure rendered pixels.

For glitch work, use `fx.band_tear` with a frame table of bands or rectangles, `fx.pixel_sort` to sort by row luminance, and `fx.pixel_stretch` for moving smear trails. [Stretch effects](docs/stretch.md)

### 2. Translate effects by name

The table covers **242** After Effects, Resolve and Fusion entries. Of these, **179** use kit calls, **43** describe native Blender mechanisms and **20** need custom code. Try `translate.explain("Ink reveal")` for an ordered recipe. Use the bake stage to register a NumPy implementation of a per-frame effect. [Translation table](docs/translate.md) · [Effect porting guide](docs/porting.md)

### 3. Bring Remotion and Three.js work into Blender

Use the Remotion mappings for easing, springs, sequencing and colour interpolation. Import a glTF scene with `gltf.gltf_layer` or adapt a supported shader with `glsl.convert`. [Remotion mappings](docs/remotion.md) · [glTF layers](docs/gltf.md)

Use `layer3d.scene_layer` when a shot depends on perspective. It renders a private 3D scene as an RGBA sequence layer. Builders cover volume clouds, glass, Ocean water and lit artwork. The camera supports depth of field and `camera_dolly_zoom`. [3D layer guide](docs/layer3d.md)

## Quick Start

Name the checkout `blender2dkits` and run these commands from its root. Install Blender 5.3. The text example also needs Node, sharp and a locally installed font. [Installation](docs/install.md) · [Agent quickstart](skill/SKILL.md)

```sh
python tools/run.py skill/examples/01_minimal.py
python tools/run_all.py --quick
python tools/run_all.py --list
python tools/run_all.py
```

Save the sample as `demo.py` and run `python tools/run.py demo.py`. Replace the font with one installed on your machine.

```python
import os
import sys

sys.path.insert(0, os.environ["BL_LAB_ROOT"])
from blender2dkits import core, text, anim, fx

sc = core.new_scene("demo", frame_start=1, frame_end=30, width=1920, height=1080, fps=30)

core.gradient_layer(
    "bg", (0, 0, 1920, 1080),
    stops=[(0, "#1E1B4B", 1.0), (1, "#0F172A", 1.0)],
    endpoints=(0, 0, 1920, 1080), z=1,
)
title = text.text_layer(
    "title", "BLENDER 2D KITS",
    font="Segoe UI Bold", size_px=96, x=960, y=540,
    color="#F8FAFC", anchor="ink-center", z=10,
    effects=[fx.drop_shadow(dx=0, dy=8, blur=12, color="#00000088")],
)

anim.key_scale(title, 0.92, 0.92, frame=1, anchor=(960, 540), curve="ease-out")
anim.key_scale(title, 1.00, 1.00, frame=18, anchor=(960, 540))
core.key_opacity(title, 0.0, 1, curve="linear")
core.key_opacity(title, 1.0, 12)

core.render(sc, [1, 12, 18], out_dir="out")
core.save("demo.blend")
```

## Recreating a reference shot

1. Before building, run `review.breakdown` for codec-style key-frame detection, 4K tile sheets, computer-vision diagnostics and `hints.txt`. Inspect every mandatory frame and tile at 1:1, record them with `review.mark_viewed`, and pass `breakdown PACKET --check`.
2. Before compositing, run `review.asset_check` on each generated or matted asset.
3. Compare every frame at native resolution with `review.review` and a clean plate per segment. Fix flags or submit documented waivers. Deliver after the gate passes and the visual verdict is complete. Cite measured resolution, frame coverage, gate result and waivers.
4. The gate blocks delivery. `review.review` raises `review.ReviewFailed` on FAIL, INCOMPLETE or ESCALATE (diagnostic callers pass `explore=True`). Deliver only with a `PASS.json` certificate. After 20 minutes of fixes, or two non-improving reviews of the same spot, the gate returns ESCALATE: send `ESCALATION.md` and its key frames to the user and stop.
5. Look before you judge. Answer the gate-chosen subject quiz (count, spikes, regular/symmetric, colours, strokes) for each side. Then run the two-pass blind review: an independent reviewer annotates the images, the main agent challenges the claims with `python -m blender2dkits.review subjects A.png B.png --out DIR`, and the same reviewer re-measures every geometric claim. Only a pass 2 that matches the measurements counts.

[Recreation workflow](docs/recreation-workflow.md) · [Review commands and outputs](docs/review.md)

## Verification

The quick run selects 19 suites. The full runner discovers 62. These figures are recorded measurements for individual fixtures. In Blender 5.3 all 62 suites pass on Windows. On macOS the 6 suites that need fonts or private data skip, and the rest pass. [Detailed status and acceptance tables](docs/STATUS.md)

| Fixture | Recorded result |
|---|---|
| Two sequences compared with lossless Remotion renders | Mean pixel errors of 0.66 and 0.24 on a 0–255 scale |
| Gaussian blur calibration | Target σ = 49 px, measured σ = 49.006 px |
| SVG turbulence compared with librsvg | Mean sRGB difference of 0.26–0.34 code levels |
| Six wipes | Pixel difference ≤ 0.62 code levels |

<details>
<summary>Full 62-suite inventory</summary>

`anim`, `anim_more`, `audio`, `bake`, `bars_color`, `blend_modes`, `blur`, `catalog`, `check`, `clear_keys`, `comp`, `core`, `core_helpers`, `curves`, `dash_morph`, `dissolvefx`, `distortfx`, `easing`, `fx`, `fx_light`, `fx_more`, `genfx`, `glsl`, `gltf`, `gradefx`, `grain`, `groups`, `halftone`, `interop`, `keys_api`, `layer3d`, `lookfx`, `marks`, `mask`, `mask_ops`, `motionfx`, `parallax`, `particles`, `pathops`, `pingpong`, `pixelate`, `platform`, `platform_api`, `plugins`, `readback`, `readback_diff`, `readback_more`, `review`, `sequence`, `shape`, `similarity`, `stretch`, `stretchfx`, `stylefx`, `svg`, `text`, `text2`, `text_glyphs`, `translate`, `translate_data`, `video`, `wipes`

Some checks need optional fonts, reference data or external tools. [Suite requirements](docs/install.md#哪些测试在没有作者私有数据的机器上能跑)

</details>

## Architecture & Docs

`catalog.TIERS` groups modules under `core`, `effects`, `text`, `media` and `review`. Use the API reference to find call signatures. The status page records calibration limits, text rendering dependencies and optional test inputs. [API reference](docs/API.md) · [Architecture](ARCHITECTURE.md) · [Conventions](CONTRACT.md) · [Detailed status](docs/STATUS.md)

Licensed under [GPL-3.0-or-later](LICENSE).
