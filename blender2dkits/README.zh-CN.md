<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.svg">
  <img alt="Blender 2D Kits for Agent" src="assets/banner-light.svg" width="100%">
</picture>

<br/>

<p>
  <a href="./README.md"><strong>English</strong></a> ·
  <a href="./skill/SKILL.md"><strong>Agent 上手指南 (SKILL.md)</strong></a> ·
  <a href="#三大核心能力">三大核心能力</a> ·
  <a href="./docs/API.md">API 文档</a> ·
  <a href="./docs/techniques.md">可解析的手法与逐镜拆解</a> ·
  <a href="./docs/remotion.md">Remotion 对照表</a> ·
  <a href="./docs/translate.md">242 条转写表</a> ·
  <a href="./docs/install.md">安装指南</a>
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

## 为什么做这个项目？

用 Python 编排动效，在后台让 Blender 渲染指定帧，再把可编辑的 `.blend` 交给设计师。图层位置用像素表示，动画时间用帧号表示。

| 从哪里开始 | 可以怎样在 Blender 中实现 |
|---|---|
| Remotion / Web | 把缓动、图层时序、渐变以及已支持的 CSS、SVG 效果换成工具包调用。 |
| After Effects / Resolve / Fusion | 按手法或效果名查表，找到对应的工具包函数、Blender 原生做法或自定义实现步骤。 |
| Blender Python | 把原生场景或自定义节点效果接入 2D 图层栈。 |

```mermaid
flowchart LR
    A["Prompt / Remotion / Three.js / DaVinci OFX"] --> B["Coding Agent\n编写声明式 Python"]
    B --> C["Blender Headless\n-b --factory-startup"]
    C --> D["PNG/MP4 输出 + check / similarity + readback"]
    D -->|按检查结果修改后重渲| B
    C --> E["标准 .blend 工程\n含可手调节点组"]
    E --> F["设计师 GUI 精修 / 调整 3D 场景"]
```

## 三大核心能力

### 1. 在 Blender 里用代码做 2D 动效

在像素坐标系里叠放文字、图片、渐变与 SVG 路径，使用 17 种混合模式。给图层变换、蒙版和效果参数打关键帧，用 `readback.describe` 读回效果栈，再用 `check` 测量渲染像素。

做故障效果时，用 `fx.band_tear` 按帧表移动条带或矩形，用 `fx.pixel_sort` 按每行亮度排序，用 `fx.pixel_stretch` 扫出拖影。[像素拉伸与条带效果](docs/stretch.md)

### 2. 按名称转写效果

转写表收录 **242** 条 After Effects、Resolve 和 Fusion 效果与手法，其中 **179** 条有工具包调用，**43** 条用 Blender 原生机制，**20** 条需要自写代码。可用 `translate.explain("Ink reveal")` 查看带时序的组合做法，也可以把逐帧 NumPy 算法注册到烘焙阶段。[转写表](docs/translate.md) · [移植指南](docs/porting.md)

### 3. 把 Remotion 和 Three.js 的动效搬进 Blender

按 Remotion 对照表移植缓动、弹簧、序列和颜色插值。用 `gltf.gltf_layer` 导入 glTF 场景，用 `glsl.convert` 转换支持的着色器。[Remotion 对照表](docs/remotion.md) · [glTF 图层](docs/gltf.md)

镜头需要透视时，用 `layer3d.scene_layer` 将独立 3D 场景渲成 RGBA 序列层。内置体积云、玻璃、Ocean 水面和受光图片，支持景深和 `camera_dolly_zoom` 推拉变焦。[3D 图层指南](docs/layer3d.md)

## 快速开始

将仓库目录命名为 `blender2dkits`，在仓库根目录运行以下命令。安装 Blender 5.3；贴图文字示例还需要 Node、sharp 和本机字体。[安装指南](docs/install.md) · [Agent 上手指南](skill/SKILL.md)

```sh
python tools/run.py skill/examples/01_minimal.py
python tools/run_all.py --quick
python tools/run_all.py --list
python tools/run_all.py
```

将示例保存为 `demo.py`，运行 `python tools/run.py demo.py`。把字体换成本机已安装的字体。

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

## 复刻参考镜头

1. 搭建前运行 `review.breakdown`，查看基于运动补偿等编码线索选出的关键帧、4K 分块图、计算机视觉诊断和 `hints.txt`。按 1:1 查看每个必看帧和图块，用 `review.mark_viewed` 记录，并通过 `breakdown PACKET --check`。
2. 合成前对每份生成或抠像素材运行 `review.asset_check`。
3. 用 `review.review` 对原分辨率全帧做 A/B 对照，每段指定干净底图。修复问题或提交有依据的豁免。门槛通过并完成人工看帧后再交付，列明实测分辨率、帧覆盖、门槛结果和豁免项。
4. 门禁拦截交付：`review.review` 在 FAIL、INCOMPLETE 或 ESCALATE 时抛出 `review.ReviewFailed`（只做诊断时传 `explore=True`）。只有拿到 `PASS.json` 凭证才能交付。返修满 20 分钟，或同一处连续两次审查没有改进，门禁返回 ESCALATE：把 `ESCALATION.md` 和其中的关键帧交给用户，然后停下。
5. 先看图再下结论：按门禁指定的帧，对原片和复刻分别回答主体个数、刺尖数、是否规整或对称、内部颜色、笔触数。然后走两轮盲审：独立审阅者先只看图出标注报告；主 agent 用 `python -m blender2dkits.review subjects A.png B.png --out DIR` 实测，挑出矛盾；同一审阅者再基于掩膜重测每条几何结论。只有与实测一致的第二轮才算数。

[镜头复刻流程](docs/recreation-workflow.md) · [自审命令与输出](docs/review.md)

## 验收与实测精度

快速测试选取 19 个套件，完整测试共 62 个。下表列出特定测试样例的既有测量结果。Blender 5.3 下，Windows 上 62 个套件全部通过；Mac 上没有字体和私有数据的 6 个套件跳过，其余全部通过。[详细状态与完整验收表](docs/STATUS.md)

| 测试样例 | 实测结果 |
|---|---|
| 两段序列与无损 Remotion 渲染对比 | 在 0–255 范围内，平均像素差分别为 0.66 和 0.24 |
| 高斯模糊标定 | 目标 σ = 49 px，实测 σ = 49.006 px |
| SVG 湍流与 librsvg 对比 | sRGB 平均差 0.26–0.34 色阶 |
| 六种转场 | 像素差 ≤ 0.62 色阶 |

<details>
<summary>全部 62 个测试套件</summary>

`anim`, `anim_more`, `audio`, `bake`, `bars_color`, `blend_modes`, `blur`, `catalog`, `check`, `clear_keys`, `comp`, `core`, `core_helpers`, `curves`, `dash_morph`, `dissolvefx`, `distortfx`, `easing`, `fx`, `fx_light`, `fx_more`, `genfx`, `glsl`, `gltf`, `gradefx`, `grain`, `groups`, `halftone`, `interop`, `keys_api`, `layer3d`, `lookfx`, `marks`, `mask`, `mask_ops`, `motionfx`, `parallax`, `particles`, `pathops`, `pingpong`, `pixelate`, `platform`, `platform_api`, `plugins`, `readback`, `readback_diff`, `readback_more`, `review`, `sequence`, `shape`, `similarity`, `stretch`, `stretchfx`, `stylefx`, `svg`, `text`, `text2`, `text_glyphs`, `translate`, `translate_data`, `video`, `wipes`

部分检查需要额外的字体、参考数据或工具。 [测试依赖](docs/install.md#哪些测试在没有作者私有数据的机器上能跑)

</details>

## 架构与文档

`catalog.TIERS` 将模块分为 `core`、`effects`、`text`、`media` 和 `review`。函数签名见 API 文档；标定范围、文字渲染依赖和可选测试素材见详细状态页。[API 文档](docs/API.md) · [架构](ARCHITECTURE.md) · [共同约定](CONTRACT.md) · [详细状态](docs/STATUS.md)

许可证为 [GPL-3.0-or-later](LICENSE)。
