---
name: blender2dkits
description: 用 Blender 2D Kits for Agent（Python 包 blender2dkits）在原生 Blender 里写 2D 动效：图层、文字（含逐字动画）、混合、模糊、蒙版、分组、调整图层和预合成、缓动和弹簧、程序化动画（错开、抖动、循环、沿路径）、序列、视频和音频、视差、调色和 SVG 滤镜、AE 式发光、扭曲、运动模糊、转场划像、粒子、颗粒、矢量路径和虚线、GLSL 着色器、glTF 模型、自定义逐帧滤镜和插件，后台渲染并自检像素。用户要在 Blender 里做平面设计效果、搬 Remotion 或 three.js 的动效、把 After Effects / 达芬奇 / Fusion 的效果转写到 Blender、复刻现有视频里的镜头，或者提到 blender2dkits、2D Kits 时使用。
---

# Blender 2D Kits for Agent：给 agent 的上手指南

这份指南不是完整手册，是一条从小到大的路：先跑通一个最小场景，再一层层加东西，每一步都渲染出来、量一下对不对。走完三个例子，你就知道这个工具包是怎么想的，剩下的看 `docs/` 自己能推出来。

## 0. 开始之前

- Blender 5.3，后台运行。用 `python tools/run.py 你的脚本.py`，它会找到 Blender，执行 `blender -b --factory-startup --python-exit-code 1 -P 你的脚本.py`。全部测试用 `python tools/run_all.py`（`--only a,b` 只跑几组，`--list` 列出所有组）。
- 渲染前的钩子：`run_all.py` 每组开跑前会调用环境变量 `BLENDER2DKITS_PRE_RENDER_HOOK` 里的命令：退出码 0 才开渲，非 0 就隔一会儿再问，可以用来等显卡空出来。`--no-hook` 关掉。
- `--factory-startup` 不会读用户的插件目录，所以脚本第一行要把**包含 `blender2dkits/` 的那个文件夹**加进 `sys.path`（例子里都写好了）。
- 贴图文字依赖 Node 的 sharp（找不到时设 `BLENDER2DKITS_SHARP`），字体用机器上装好的（额外目录设 `BLENDER2DKITS_FONT_DIRS`）。工具包不带字体。`text.missing_requirements()` 告诉你缺什么。细节见 `docs/text.md`。
- 渲染出来的是 PNG 序列。要看结果，就打开 PNG；要检查结果，就读像素（见第 3 节）。

## 1. 心智模型：五条规则

1. **坐标就是画面像素。** 原点在左上角，x 向右，y 向下。所有矩形都是 `(x, y, w, h)`。相机锁死，你不用管 Blender 的 3D。
2. **前后靠 `z`。** 数大的在前面，像 AE 的图层栈。`z` 要小于 899。
3. **颜色就是 CSS 颜色。** 写 `"#36c5f0"`，渲出来的 PNG 里就是这个码值，不用管色彩管理。
4. **关键帧默认是硬切。** 想要缓动就明说：`curve="ease-out"`，或者 `(x1, y1, x2, y2)`，和 CSS 的 cubic-bezier 一样。`curve` 管的是从这个关键帧开始的那一段。所有 `key_*` 都是 `key_某物(目标, 值, 帧, curve=None)` 这一个写法。
5. **参数是普通数据。** 函数参数都是数字、字符串、元组，单位固定：像素、帧、度，模糊用 σ（像素）。参数记在物体上，改了重跑就行。

## 2. 三个例子，按顺序跑

| 例子 | 学什么 | 跑法 |
|---|---|---|
| [examples/01_minimal.py](examples/01_minimal.py) | 建场景、纯色层、一个硬切、渲染、读像素自检 | `python tools/run.py skill/examples/01_minimal.py` |
| [examples/02_motion.py](examples/02_motion.py) | 渐变、绕锚点缩放加缓动、两个蒙版做镂空、打字机文字、分组透明度和模糊、存 .blend | 同上，换文件名 |
| [examples/03_parallax.py](examples/03_parallax.py) | 虚拟相机：多层视差、平移加推近、和图层自己的动画叠加 | 同上 |
| [examples/04_effects.py](examples/04_effects.py) | 常用效果：径向渐变背景、CSS 投影、路径描边画出来、色差、胶片颗粒；按公式自检 | 同上 |

每个例子最后都会打印 PASS 或 FAIL，失败时退出码不是 0。你自己写场景时也这样做。

## 3. 每次改完都要自检

这个工具包的核心承诺是**结果能自己验证**。不要只渲完就说"做好了"：

- **改之前先读场景**：`readback.describe(sc)` 把现有图层、效果栈、蒙版、关键帧和缓动列成数据，`print(readback.describe_text(sc))` 出一张表。接手别人的场景或人手调过的 .blend 时，先看它再动手。见 `docs/readback.md`。

- **复刻先看图，再看数**：用 `review` 出关键帧并排图和盲审包，再查 M1–M9 的不通过项。见 [docs/review.md](../docs/review.md)。

- **用 `check.Report` 记账**：每一项检查打印一行 PASS/FAIL，最后 `r.exit()` 汇总并按结果设退出码，还能写 JSON。
  ```python
  from blender2dkits import check
  r = check.Report('我的镜头', json='out/report.json')
  r.pixel(png, 960, 400, '#36c5f0')                 # 某点的颜色，容差 1 个码值
  r.region(png, (0, 0, 200, 100), '#101418')        # 一块区域的平均色
  r.bbox(png, '#ffffff', want=(860, 300, 1060, 500))  # 某种颜色占的外框，和你算的位置比（边缘容差 0.5 像素）
  r.diff(png, ref_png, max_mae=3)                   # 和参考帧比平均差
  r.exit()
  ```
  还有 `centroid`、`edge`、`track`/`curve_error`（跟踪一个东西逐帧的位置，和缓动公式比）。见 `docs/check.md`。
- **读像素**：`core.pixels(png)` 返回 H×W×3 的 0..255 码值，第 0 行是画面顶部（`alpha=True` 带透明通道）。
- **看位置**：动起来的东西，用文档里的公式算它在某一帧应该在哪，再去读那个位置的像素。例子 03 就是这么做的。
- **出对比图给人看**：`check.compare_sheet([(原片帧, 你的帧), ...], 'out/sheet.png')`，左边原片、右边你的结果，每格标出平均差。`check.video(pngs, 'out/review.mp4')` 出一段压到 2 MB 以内的小视频。
- **"像不像"用感知分**：复刻别人的效果时逐像素平均差不是好尺子，用 `r.similarity(参考帧, 你的帧, align=2, min_score=95)`：结构、边缘、颜色三项合成一个百分比，一半看整帧、一半看最差的那一块，所以缺了一个元素分数会掉得很明显。它只是筛子，最后还是要看对比图：分数过了但画面看着不对，就是不对。

## 4. 能力地图：要什么，去哪找

| 想做 | 用 | 文档 |
|---|---|---|
| 对照原片逐帧自审复刻效果 | `review.review(ref_dir, proto_dir, frames)` | `docs/review.md` |
| 图片、纯色、渐变、多边形、圆环、直线、虚线 | `core.image_layer` / `color_layer` / `gradient_layer` / `poly_layer` / `ring_layer` / `line_layer` | `docs/core.md` |
| 图片怎么塞进框：CSS 的 object-fit / object-position | `core.image_layer(name, path, rect, fit="cover", position=(0.5, 0.5))`；也能直接给 numpy 数组 `array=` | `docs/core.md` |
| 颜色写法 | CSS 的写法都认：`"#36c5f0"`、`"#0008"`、`"rebeccapurple"`、`"rgb(54 197 240 / 50%)"`、`"hsl(...)"`；效果栈里的颜色参数也一样 | `docs/core.md` |
| 文字：贴图或原生、沿曲线、按墨迹对齐、按帧换字、打字机 | `text.text_layer(..., body=, reveal=, anchor=)` | `docs/text.md` |
| 效果栈：调色（亮度、对比度、饱和度、色相旋转、灰度、褐色、反相、不透明度）、投影、外发光（可只让亮部发光）、色差、模糊、柔化、像素化，按顺序执行，参数能打关键帧 | `effects=[fx.saturate(1.2), fx.drop_shadow(0, 8, 12, '#0008'), fx.blur(6)]`、`fx.add`、`fx.set`、`fx.of(layer)[0].key(...)`、`fx.catalog()` | `docs/fx.md` |
| 调色进阶和 SVG 滤镜：色阶、渐变映射、双色调、阈值、色调分离、暗角、置换（feDisplacementMap）、颜色矩阵（feColorMatrix）、分通道传递（feComponentTransfer） | `fx.levels`、`fx.gradient_map`、`fx.duotone`、`fx.threshold`、`fx.posterize`、`fx.vignette`、`fx.displace`、`fx.color_matrix`、`fx.component_transfer`。注意：这些在 sRGB 码值上算，SVG 默认是 linearRGB | `docs/fx.md` |
| 自己写逐帧滤镜（numpy 处理整帧像素，比如移植 DaVinci 或开源滤镜） | `fx.register(id, 'bake', params, doc)` 加一个 `build(frame_rgba, p, ctx)`，渲染前 `bake.ensure(scene)` 烘好缓存 | `docs/porting.md` |
| 颗粒（胶片噪点）：SVG feTurbulence，可每 N 帧换种子 | `grain.grain_layer(name, rect, 0.8, monochrome=True, alpha=1, blend='overlay', opacity=0.12, animate=2)` | `docs/grain.md` |
| 径向渐变；SVG 路径的填充、描边、画线动画；读 SVG 文件（线性和径向渐变、`<use>`、`<symbol>`、裁剪路径、组透明度） | `shape.radial_gradient_layer`、`shape.path_layer(name, d, fill=shape.linear(...), stroke=, trim=, clip_path=)`、`shape.key_trim`、`shape.svg_layer` | `docs/shape.md` |
| 自己写像素公式的图层 | `core.shader_layer(name, rect, build)`，`build(g, px)` 返回颜色和透明度；像素坐标 `core.pixel_xy`；数据表 `core.data_image` | `docs/core.md` |
| 清掉某个关键帧 | `anim.clear_keys(layer, "Opacity")`，路径名照抄 `readback.describe` 的 `keys[*].path` | `docs/anim.md` |
| 混合模式：CSS 的 16 种 | `blend="multiply"`、`"overlay"`、`"color-dodge"`、`"luminosity"`……名字照抄 CSS | `docs/core.md` |
| 像素化（马赛克） | `pixelate=格子像素` 或 `(cx, cy)`，也可 `core.set_pixelate` | `docs/core.md` |
| 模糊 | `blur=σ`、`soft=(σ, mix)`、`core.key_blur` | `docs/blur.md` |
| 蒙版：矩形、椭圆、渐变、多边形、图片、点阵、刻度；加减交差 | `mask.add_mask(layer, kind, mode=...)` | `docs/mask.md` |
| 轨道蒙版 | `core.matte(target, source, mode="alpha"/"luma"...)` | `docs/core.md` |
| 分组（预合成）：整组透明度、混合、模糊、移动 | `core.group(name, layers, ...)` | `docs/core.md` |
| 缓动、绕锚点缩放旋转位移 | `anim.ease`、`anim.key_scale/key_rotation/key_position`；所有关键帧函数一览在 `docs/anim.md` 的表里 | `docs/anim.md` |
| Remotion 的 `interpolate`、`spring`、`Easing`、`interpolateColors`（逐位一致的移植） | `easing.interpolate`、`easing.spring`、`easing.Easing.bezier(...)`；写成关键帧：`easing.key_spring(layer, prop, ...)`、`easing.key_interpolate(...)` | `docs/easing.md` |
| 视频片段：起点、偏移、停住、变速、按时间或按帧对齐 | `video.video_layer(name, path, rect, start=, offset=, speed=, fps_mode="time")`；存档用 `video.save` | `docs/video.md` |
| 音频：踩点、按节拍打关键帧、混音、合成带声音的 mp4 | `audio.onsets`、`audio.key_on_beats`、`audio.attach`、`audio.mux` | `docs/audio.md` |
| three.js 的 ShaderMaterial、Shadertoy 着色器 | `glsl.glsl_layer(name, source, rect, uniforms=)`；只转换代码看结果：`glsl.convert` | `docs/glsl.md` |
| 3D 模型（glTF / glb）放进 2D 画面 | `gltf.gltf_layer(name, path, rect)`，先 `gltf.inspect(path)` 看里面有什么 | `docs/gltf.md` |
| 水面、玻璃、体积云、图片受光或透视推拉变焦 | `layer3d.scene_layer(name, rect, build, frames=...)`；`layer3d.camera_dolly_zoom` 生成相机关键帧 | `docs/layer3d.md` |
| 虚拟相机视差 | `anim.parallax(layers, camera_keys)` | `docs/anim.md` |
| 在两个构图之间移焦并留出阅读停顿 | `framing.focus_keys(canvas, cues)` 生成可交给 `anim.parallax` 的相机关键帧 | `docs/framing.md` |
| 将镜头拆为可复用手法、角色和逐帧子操作 | `techniques.plan(library, study, frame=...)`，外部手法包由 `plugins.discover()` 发现 | `docs/techniques.md`、`docs/editorial-motion-study.md` |
| 图片序列：偏移、停住、循环、来回播、当蒙版 | `sequence.sequence_layer(..., hold="last"/"loop"/"hide"/"pingpong")` | `docs/sequence.md` |
| 网点、像素拉伸 | `halftone`、`stretch` | `docs/halftone.md`、`docs/stretch.md` |
| 相加混合（AE 的 Add / Linear Dodge、CSS plus-lighter） | `blend="add"`（别名 `"linear-dodge"`、`"plus-lighter"`） | `docs/core.md` |
| 逐字、逐词、逐行动画；文字描边 | `g = text.glyph_layers(name, text, ..., split="char")` 加 `text.key_glyphs(g, fn, start, every=2, order="center")`；`text_layer(..., stroke=(4, "#f00"), paint_order="stroke")` | `docs/text.md` |
| 程序化动画：错开、抖动（AE wiggle）、循环（loopOut）、沿路径走、错切 | `anim.stagger`、`anim.wiggle`（F 曲线噪波修改器）、`anim.loop`（Cycles 修改器）、`anim.follow_path`（跟随路径约束）、`anim.key_skew` | `docs/anim.md` |
| 调整图层、剪贴蒙版、带自己时间轴的预合成、首尾相接 | `comp.adjustment_layer`、`comp.clip_to_below`、`comp.precomp(..., start=, offset=, speed=, loop=)`（原生组加 NLA 条带）、`comp.series` | `docs/comp.md` |
| 粒子：火花、灰尘、碎片、彩纸 | `particles.emitter_layer(name, rect, frames, rate=, emitter=, speed=, gravity=, shape=...)`（几何节点模拟区，参数全是修改器输入） | `docs/particles.md` |
| SVG 虚线、跑马灯、画线动画；形态学（腐蚀、膨胀） | `shape.path_layer(..., dasharray=, dashoffset=, path_length=)`、`shape.key_dash_offset`；`fx.morphology(r, "erode"/"dilate")` | `docs/shape.md`、`docs/fx.md` |
| 方向模糊、径向（旋转、缩放）模糊、图层运动模糊、抽帧（Posterize Time） | `fx.directional_blur`、`fx.radial_blur`、`motionfx.motion_blur(layer)`、`motionfx.posterize_time(layer, 12)` | `docs/motionfx.md` |
| 扭曲：湍流置换、四角定位、光学补偿、镜头畸变、波形、凸出 | `fx.turbulent_displace`、`fx.corner_pin`、`fx.optics_compensation`、`fx.lens_distortion`、`fx.wave_warp`、`fx.bulge` | `docs/distortfx.md` |
| AE 式发光（按亮度阈值）、色相/饱和度、曲线、分形噪波、胶片颗粒 | `fx.ae_glow`、`fx.hue_saturation`、`fx.curves`、`lookfx.fractal_noise_layer`、`fx.film_grain` | `docs/lookfx.md` |
| 调色：色彩平衡、Lumetri 基础调色、Fusion 调色器、色相曲线、USM 锐化、Halation | `fx.color_balance`、`fx.lumetri`、`fx.color_corrector`、`fx.hue_curves`、`fx.unsharp_mask`、`fx.halation` | `docs/gradefx.md` |
| 生成和光效：四色渐变、细胞图案（图层）；杂色、光线、镜头光晕（效果） | `genfx.four_color_gradient_layer`、`genfx.cell_pattern_layer`、`fx.noise`、`fx.light_rays`、`fx.lens_flare` | `docs/genfx.md` |
| 风格化和遮罩：查找边缘、毛边、收缩扩展、Alpha 斜面、内阴影、旋转扭曲、偏移、镜头模糊、移轴 | `fx.find_edges`、`fx.roughen_edges`、`fx.simple_choker`、`fx.bevel_alpha`、`fx.inner_shadow`、`fx.twirl`、`fx.offset`、`fx.lens_blur`、`fx.tilt_shift` | `docs/stylefx.md` |
| AE 形状层路径操作：偏移路径、圆角、锯齿、摆动路径（结果喂给 `shape.path_layer`） | `pathops.offset_path`、`pathops.round_corners`、`pathops.zig_zag`、`pathops.wiggle_path`、`pathops.wiggle_path_frames` | `docs/pathops.md` |
| 曲线预设库：`curve=` 收 `pop`、`settle`、`snappy` 等动效预设、Penner 全套、AE Easy Ease、Blender 原生回弹/弹跳/弹性；看曲线、换算 AE 速度和影响度 | `curve='pop'`、`curve='bounce-out'`、`curves.preview_png`、`curves.describe`、`curves.ae_ease` | `docs/curves.md` |
| `loopIn`、抖动镜头（Fusion Shake）、父子绑定（AE 拾取父级） | `anim.loop(..., before=)`、`anim.shake`、`anim.parent` | `docs/anim.md` |
| 转场划像：线性、径向（时钟）、百叶窗、光圈、块溶解、渐变擦除 | `fx.linear_wipe(completion, angle, feather)` 等，`completion` 0..100 打关键帧，组和调整图层上也能用 | `docs/wipes.md` |
| 纹理溶解、烧纸、水墨消散 | `dissolvefx.dissolve_layer(layer, dissolve_tex=tex)`，给返回的 handle 打 threshold 关键帧 | [docs/dissolvefx.md](../docs/dissolvefx.md) |
| 自己的效果包，存档后重开自动加载 | 插件：模块里写 `PLUGIN = {...}`，`plugins.load(id)`；放进 `BLENDER2DKITS_PLUGIN_PATH` | `docs/plugins.md` |
| AE / 达芬奇 / Fusion 的某个效果该怎么做 | `translate.explain("Turbulent Displace")`；命令行 `python -m blender2dkits.translate 名字` | `docs/translate.md`，见第 5 节 |

**完整函数清单**在 `docs/API.md`（由 `catalog.write_api_md` 生成）；在 Blender 里可以 `print(catalog.catalog_text())` 现查。

**没有的东西**（SVG 里的文字、图案、蒙版、滤镜、CSS 类……读到时会警告；`translate.entries(route="custom")` 列出还要自己写的效果）看 `ARCHITECTURE.md` 的路线和 `docs/notes/`。那里记着 Blender 里实测过的做法和坑。

## 5. 转写 AE、达芬奇、Fusion 的效果

用户说"做一个 AE 的湍流置换""达芬奇那种发光"时，不要凭印象搭节点，按这个顺序来：

1. **先量参考**：有参考画面就先量（颜色、尺寸、时间、边缘的模糊轮廓），不要从一个词开始做。
2. **查表**：`print(translate.explain("名字"))`（中文名、别名、拼错都能查到）。它给出路线和参数换算：
   - `kit`：工具包已经有一行的调用，照参数公式填；
   - `native`：用它点名的 Blender 原生节点、F 曲线修改器、约束自己接（合成器的活包在 `fx.register(id, 'comp', ...)` 里），这样人还能在 Blender 里调；
   - `custom`：原生和工具包都差得远，才自己写：`fx.register(id, 'bake', ...)`、`glsl.glsl_layer`、几何节点，或者做成插件（`docs/plugins.md`）留着复用。
3. **写着 "k is NOT known" 的系数**，用参考量一次（比如对边缘轮廓用 `blur.step_sigma`），不要猜。
4. **自检**：关键帧上 `check.similarity(参考, 渲染, align=2, min_score=95)`，再出 `check.compare_sheet` 看一眼（左原片、右结果）。分数是筛子，看图才是结论。
5. 表里的 fidelity 除非写着 `measured`，都是估计；你自己量出来的结果才算数。效果差不多就行（95–99%），只有公开规范的地方才要求逐位一致。

## 6. 常见的坑

- **原生文字有锯齿。** 渲染设置是 1 次采样、过滤 0。成品文字用贴图引擎（默认的 `engine="raster"`）。
- **键位置要用 `anim.key_position`。** 图层一旦缩放或旋转过，`core.key_position` 的偏移就在旋转后的坐标系里算了（这种情况它会警告一次）。只想在原位上平移几个像素，用 `core.key_offset(layer, dx, dy, frame)`。
- **组的缩放要等比。** 组里有旋转过的图层时，不等比缩放会把它们拉斜。
- **特殊混合模式只和组内内容混合。** 组里用了 multiply 等模式的层，看不到组下面的画面。
- **每个非正常混合、带模糊或用了轨道蒙版的图层，都会单独占一个渲染层。** 这类图层多了，渲染会变慢。
- **改了 Blender 版本**，先重跑 `tests/blur`，模糊系数是在 5.3.0 上标定的。
- **自定义滤镜要先注册再渲染。** 工具包自带模块（comp、wipes、motionfx、distortfx、lookfx、gradefx、genfx、stylefx）的效果和插件里的效果，重开 .blend 后 `core.render` 会自己加载。只有在插件之外用 `fx.register` 注册的效果，重新打开渲染前要先 import 注册它的模块；要复用就做成插件（`docs/plugins.md`）。
- **粒子层改了参数要重新烘焙。** `core.render` / `core.save` 会自己烘过期的粒子层；在 Blender 界面里改，要先删烘焙、拖时间线看，再烘一次。
- **清关键帧用 `anim.clear_keys`**，不要自己删 fcurve：它会把值停在你要的那一帧（`hold="last"`）。
- **Blender 5.x 改了很多接口**（合成器、动作、几何节点修改器、序列编辑器）。自己写 bpy 代码之前，先读 `docs/notes/blender53_api.md`。

## 7. 工具包做不到的时候

1. 先查 `translate.explain(...)`、`docs/notes/` 和 `ARCHITECTURE.md`，看这件事有没有实测过的做法。
2. 能用现有积木拼出来的，先拼：分组加蒙版加缓动能组合出很多效果。
3. 真的需要新功能时，按 `ARCHITECTURE.md` 第 6 节的五条来加：一个函数、一个节点组、参数记在物体上、一个像素测试、一段文档。不要在场景脚本里塞一次性的 bpy 黑魔法：下一个人看不懂，也测不了。
4. 做不到，或者没把握，就直接告诉用户差在哪里，不要用"差不多"的效果糊过去。

## 8. 和人协作

- 人可能会在 Blender 里打开你存的 `.blend` 手调参数。参数都记在物体的 `k2d_*` 自定义属性和节点组的输入上，读回来再写进脚本，下次重跑才不会把人调过的值覆盖掉。
- 找出人改了什么：改之前存一份 `before = readback.describe(sc)`，人调完再读一份，`print(readback.diff_text(before, readback.describe(sc)))` 列出每处变化。`readback.to_script(sc)` 把当前场景写回成一段能重跑的脚本。
- 给人看结果时，说清楚：渲了哪几帧、自检过了哪几项、哪些没验证。

## Recreate a reference shot

Follow the [recreation workflow](../docs/recreation-workflow.md) in order.

1. Before building, run `review.breakdown` on the requested reference range. Inspect every mandatory frame and tile at 1:1, then record the items actually viewed with `review.mark_viewed`. Require `python tools/review.py breakdown PACKET --check` to pass.
2. Measure the layers and map the techniques with `translate.explain`. Run `review.asset_check` on every generated or matted asset before compositing it.
3. Before delivery, run `review.review` on every requested frame at native resolution with segmented plates, all measures, `stride=1` and `downscale=1`. Pass the reference breakdown directory and both frame rates. Pass your own agent ID as main_agent. Inspect every gate-chosen frame in checklist.json and answer V1–V8 and the per-side subject quiz from the images. For pointed subjects, inspect the tip count, angular spacing and left/right silhouette symmetry independently. Attribute each shape observation to its pair, panel and subject. Spawn a fresh subagent with only the blind packet images in blind/pairs and the questions from blind/PROMPT.md. Never write the blind field yourself. Follow the two-pass visual analysis workflow below. Rerun the gate with the reviewer’s verified pass-2 record. Keep the same attempt ledger across revisions. Only the user may authorize a reset through the reset-attempts CLI with --user-approved and a reason. Preserve the ledger and its pair binding.
4. Never deliver on non-PASS. On ESCALATE, send the escalation packet (ESCALATION.md and its images) to the user and stop. Never reduce resolution or frame range to make it pass. Cite the PASS certificate (PASS.json and its summary SHA-256) in the delivery note with the measured width and height, frame range and count, gate result and accepted waivers (or none).


### Visual analysis workflow

1. For pass 1, spawn a fresh subagent with the images in `blind/pairs/` and the prompt only. Have them return an annotated `blind/pass1/REPORT.md` and `elements.json` in that folder.
2. As the main agent, run the measurement challenge by rerunning review. Compare pass 1 against each pair’s `subjects.json`. Send the list of contradictory claims, the native image pair and the `subjects` tool back to the **same subagent**.
3. In pass 2 the reviewer runs `python -m blender2dkits.review subjects A.png B.png --out DIR`, inspects the masks and numbered overlay, and derives every geometric claim from a named mask. They return `blind/pass2/elements.json` and the challenge-bound checklist record with their ID and verbatim report. Never write the blind field yourself. See [the schemas and workflow](../docs/review.md#visual-analysis-workflow).
4. On a reference frame (F0042), pass 1 called the reference star “asymmetric.” Its measured eight tips have regular 45° spacing (SD 3.4°) and a left/right mirror IoU of 0.678. The vertical pair is longer. In the prototype, anchor the shell to the white core and inspect both outlined layers: eight outer tips and eight inner tips rotated 18–23°, sixteen in total. Check tip spacing, tip lengths and silhouette symmetry separately.
