# 架构：怎么把 Blender 原生能力收进 2D

2026-12-02 定的方案。改动以本文件为准，写完一块就把"现状"列和第 7 节路线更新一次。

方案里原来标"待实测"的 8 项，当天都在 Blender 5.3.0 后台模式里实际跑过了，结论已经写进下面各节。细节、数字和坑在 [docs/notes/](docs/notes/README.md)。

## 1. 一句话

Blender 里几乎什么都有：曲线、几何节点、合成器、粒子、视频、音频。我们做的是从里面拉出一个**受约束的 2D 子集**。不管原生功能是什么，进来以后都只能变成 2D 图层模型里的几种固定形态。用户和 agent 只看到图层、像素、帧，Blender 的 3D 概念全部藏起来。

### 核心和扩展包

`catalog.TIERS` 列出各层的模块。核心提供场景、图层、动画、效果栈、烘焙、插件加载和读回。效果包在这些接口上建效果和形状，文字包负责排字，媒体包接入外部素材，审阅包负责测量、对比和查阅。现在只标归属，文件位置和导入路径照旧。以后用现有插件机制实现轻量核心和按需加载的扩展包。

收录规则：只服务一个镜头的手法留在项目自己的库或插件里，等第二次、而且是通用的用法出现，再收进工具包。

## 2. 2D 子集的规则

| Blender 原本 | 在这里 |
|---|---|
| 3D 场景、任意相机 | 锁死的正交相机，1 像素 = 0.01 BU，坐标就是画面像素（左上角原点） |
| 物体前后靠深度 | 图层顺序 `z`，像 AE 的图层栈 |
| 节点连成一大片 | 每层（或每组）一个**有顺序的效果栈** |
| 颜色管理 | 固定按 CSS sRGB 色值进出，最后统一解码一次（见 CONTRACT.md） |
| 关键帧默认平滑 | 默认硬切；要缓动就明确写 CSS cubic-bezier |
| 米、弧度 | 像素、帧、度；模糊用 σ（像素） |
| 场景数据散在各处 | 参数记在物体自定义属性上（`k2d_*`），场景能自我描述、能读回 |
| Blender 各处方向不一（合成器 +Y 向上、glTF Y 向上、SVG 导入左下原点） | 一律在封装里换成画面像素方向（+y 向下），调用方不碰 |

保留旧名的地方：物体属性前缀 `k2d_`、节点组名前缀 `blender2dkits.`。已存的 `.blend` 里用的是这些名字，改了的话，旧工程就没法刷新了。

## 3. 四个槽

Blender 的任何一项能力，进来时都放进下面四个槽中的一个。

### 3.1 图层来源：这一层画什么

| 来源 | Blender 原生 | 现状 |
|---|---|---|
| 图片、纯色、渐变、多边形 | 平面加材质 | 已有 |
| 圆环、直线、虚线、点阵、刻度 | 着色器算距离 | 已有 |
| 文字（贴图、原生） | sharp 栅格 / 文本物体 | 已有 |
| 图片序列 | 图像序列贴图 | 已有 |
| SVG | 两个自带导入器都不够用（曲线导入器丢描边，Grease Pencil 导入器要关灯；渐变、裁剪、`<use>`、文字两者都不支持，见 [svg_import.md](docs/notes/svg_import.md)） | 已有 `shape.svg_layer`：自己解析 SVG，路径和基本形状走 `path_layer`。渐变、`<use>`、裁剪等读到什么程度见 [shape.md](docs/shape.md)；文字没做 |
| 形状（路径、修剪路径、描边粗细） | 自己展平路径，烘距离场，着色器算覆盖率 | 已有 `shape.path_layer`：填充、描边、画线进度，描边粗细和颜色能打关键帧（2026-12-03） |
| 自己的像素公式、numpy 算出的图 | 材质节点；numpy 写 PNG | 已有：`core.shader_layer`（节点公式）、`core.image_layer(array=)`、`bake.bake_layer`（按帧号出图的 numpy 函数） |
| 粒子（火花、灰尘、碎片） | 几何节点实例 | 已有 `particles.emitter_layer`（2026-12-03）：几何节点模拟，按种子可复现，存档重开和改参数后渲染前自动重烘。见 [particles.md](docs/particles.md) |
| 视频素材 | 影片贴图（`source='MOVIE'`） | 已有 `video.video_layer`（2026-12-03）：逐帧算好取哪一帧写成常量关键帧，按帧或按真实时间，颜色和原片差 ≤ 2 码值。见 [video.md](docs/video.md) |
| 3D 当一层用 | 私有场景按指定帧渲成 RGBA 图像序列，主场景保持正交 | `gltf.gltf_layer` 导入模型；`layer3d.scene_layer` 用构建函数搭建透视场景，支持相机关键帧、景深、体积、折射和水面，结果按输入缓存。见 [gltf.md](docs/gltf.md)、[layer3d.md](docs/layer3d.md) |
| GLSL 着色器画面 | `gpu` 模块后台跑自定义 GLSL | 已有 `glsl.glsl_layer`（2026-12-03）：three.js 和 ShaderToy 着色器先 `glsl.convert`，逐帧离屏算、缓存成图。见 [glsl.md](docs/glsl.md)；Mac Metal 上只测过无贴图的着色器 |
| PSD 分层 | 无（用 psd-tools，MIT） | 要加，见 5 |

### 3.2 图层效果：这一层怎么加工

统一成一个**有顺序的效果列表**，挂在图层或组上：

```python
core.image_layer("hero", path, rect, effects=[
    fx.hue_rotate(20), fx.saturate(1.2),        # 着色器阶段：逐像素
    fx.blur(6),                                 # 合成阶段：要看邻近像素
    fx.drop_shadow(dx=0, dy=8, blur=12, color="#000a"),
    fx.glow(blur=10, color="#fff", threshold=0.8),
])
```

每个效果自己声明在哪个阶段跑，工具包按列表顺序自动安排：

| 阶段 | 能做什么 | 底层 | 例子 |
|---|---|---|---|
| 着色器阶段 | 只看自己这个像素 | 材质节点（现在的 `effects=[(fn, params)]` 就是这一阶段） | 调色、色相、饱和度、渐变映射、反相、阈值、网点图案 |
| 合成阶段 | 要看周围像素 | 这层单独一个渲染层，在合成器里加工后再叠回去（现在的 `blur=`、`soft=` 就是这一阶段） | 模糊、像素化（已有，`pixelate=`）、辉光、阴影、描边外框、色差、置换、拖尾 |
| 烘焙阶段 | 节点做不了的算法 | 逐帧先算好成图，按输入缓存；用 numpy 写（已有：`fx.register(id, 'bake', ...)`，见 [bake.md](docs/bake.md)） | 移植过来的插件（[porting.md](docs/porting.md) 的 Kuwahara 例子）、按行排序。像素拉伸 `stretch` 和 GLSL 图层是更早的各自做法，没有走这个阶段 |

规则：
- 列表顺序就是执行顺序。阶段之间来回切换由工具包处理，调用方不用管。
- 旧写法照样能用：`blur=6` 等于在列表末尾加一个 `fx.blur(6)`，`soft=` 同理。
- 效果参数都能打关键帧，默认硬切。
- 混合模式：CSS 的 16 种已做完（2026-12-02，`tests/blend_modes`）。10 种直接用 Mix 节点（hard-light 是 A、B 对调的 overlay），color-burn、soft-light、hue、saturation、color、luminosity 这 6 种 Blender 算法不同，要用数学节点搭。见 [blend_modes.md](docs/notes/blend_modes.md)。
- 一层可以挂多个蒙版，按加、减、交、差合成（已有，`mask` 的 `mode=`）。

合成阶段效果的**格式**：一个 `blender2dkits.<名字>` 合成节点组，接口守 Blender 5.x 的约定：第 1 个输入是图像，第 2 个输入是蒙版或第二张图，其余是参数，第 1 个输出是结果；组上打 `is_strip_modifier` 和 `allow_usage_in_scene_compositor_effect` 标记。这样同一个组还能用在序列条带修改器和 5.3 的场景效果列表里。见 [compositor_nodes.md](docs/notes/compositor_nodes.md#节点组的接口约定)。

已实测的合成器坑，封装时要处理掉：
- 合成器的平移和置换 +Y 向上，CSS 偏移要取反。
- 色差用逐通道平移；Lens Distortion 的 Dispersion 会把三个通道都放大，不能用。
- CSS 的 `saturate()`、`hue-rotate()` 是颜色矩阵，不能拿 HSV 的色相饱和度节点代替。
- Bloom 在 CPU 和 GPU 合成器上差约 14%，测试要固定设备。

### 3.3 动画驱动：怎么动

| 驱动 | 现状 |
|---|---|
| 关键帧、CSS 缓动、按帧表、显隐 | 已有 |
| 绕锚点缩放旋转位移、父子绑定 | 已有 |
| 打字机、按帧换字 | 已有 |
| 缓动读回：从关键帧手柄算回 cubic-bezier | 已有，`readback.describe` 读出 |
| 程序化：抖动、循环、批量错开 `stagger` | 已有（2026-12-03）：`anim.wiggle`、`anim.loop` 用原生 F 曲线修改器（噪声、循环），`anim.stagger` 生成普通关键帧；readback 能读出修改器。见 [anim.md](docs/anim.md) |
| 沿路径运动 | 已有 `anim.follow_path`（2026-12-03）：原生"跟随路径"约束，路径是 SVG `d` |
| 弹簧、回弹缓动 | 已有：`easing` 逐行移植 Remotion 的 `spring`、`Easing.elastic / bounce / back` 等，逐帧烘成常量关键帧（`easing.key_spring`、`key_interpolate`） |
| 音频节拍卡点 | 已有：`audio.onsets`（numpy 起音检测）加 `audio.key_on_beats`；出片用 `audio.mux`。见 [audio.md](docs/audio.md) |
| 序列 ping-pong、播完停在末帧 | 已有，`sequence` 的 `hold='pingpong'` / `'last'` |
| 逐字动画 | 等镜头需要再做；做法见下面附注 |

附注，逐字动画两种做法：A. 用 sharp 字形图拆成单字再去动，画质和现有贴图文字一样，但不能变形轮廓；B. 几何节点矢量轮廓，已实测逐字错位、逐字透明度、中文都能做，但边缘在我们的渲染设置下全是硬边，要单独渲染层 4 倍超采样再缩小（误差 66.9 降到 11.1）。常见的逐字出现、弹跳走 A，要轮廓变形再走 B。见 [gn_text.md](docs/notes/gn_text.md)。

### 3.4 合成结构：怎么组织

| 结构 | 现状 |
|---|---|
| 分组（整组透明度、混合、模糊）、嵌套 | 已有 |
| 轨道蒙版、层蒙版 | 已有 |
| 剪贴到下层（一键把下一层当轨道蒙版） | 已有 `comp.clip_to_below`（2026-12-03），现有轨道蒙版的快捷写法 |
| 预合成：有自己的时间轴（偏移、变速、循环） | 已有 `comp.precomp`、`comp.series`（2026-12-03）：默认把子场景的层链接进来、用 NLA 改时间（原生，能嵌套），效果需要整块时退回渲成序列。见 [comp.md](docs/comp.md) |
| 调整图层：对下面所有层加效果 | 已有 `comp.adjustment_layer`（2026-12-03）：效果栈在合成器里作用于它下面的整帧，透明度能打关键帧。见 [comp.md](docs/comp.md) |
| 多平面视差 | 已有 `anim.parallax`：不用真透视，给"相机"平移缩放，按每层深度系数算出各层位移关键帧 |

## 4. 读回场景

给 agent 的 `describe(scene)`：把当前所有图层列成一张表，包括名字、类型、z、矩形、混合、效果栈、带关键帧的参数和帧范围，缓动按 cubic-bezier 写出来。

为什么要有：agent 改之前先看清现状，不盲改。人在 Blender 里手调过的值也从这里读回，再写进脚本或数据，下次重跑不会被覆盖。

已有（`readback`）：`describe` / `describe_text`；`diff(a, b)` 对比脚本建的场景和人调过的 .blend，列出改过的每个值；`to_script` 把场景写回成工具包调用的 Python。渲染结果的自检另有 `check` 模块（取色、定位、和参考图比、对比图）。

效果用一个注册表声明（id、阶段、参数和单位、默认值），这一份元数据同时用于参数校验、`describe` 输出，以后也用来画界面。

## 5. 搬运层：把别人的东西搬进来

三条主旨里的"转译"和"搬运"都落在上面四个槽里，不另起一套。

| 从哪来 | 怎么进来 | 落在哪个槽 |
|---|---|---|
| Remotion（CSS、SVG） | 一张对照表：`filter: blur() saturate() hue-rotate()`、`mix-blend-mode`、`drop-shadow`、`feTurbulence`、`feColorMatrix`、`clip-path`、`mask` 等，一一对应到我们的函数，参数照抄 CSS 写法。CSS 和 SVG 滤镜的算法有 W3C 规范，能做到逐像素对上 | 效果、来源、蒙版 |
| three.js 场景 | three.js 导出 glTF，Blender 自带导入。已实测：先设 fps 再导入，套父空物体（绕 X 转 -90°，平移 (9.6, -5.4, 0)）就和我们的相机逐像素对齐；正交相机参数要强制改；不受光的 `MeshBasicMaterial` 颜色逐值正确 | 来源（3D 当一层用） |
| three.js 着色器 | 转换器做 9 处固定替换（uniform、sampler、varying、`gl_FragColor`、`texture2D`、补 ClampToEdge 等），然后用 `gpu` 模块原样跑。已实测：一个 Remotion 项目里的 6 个真实着色器全部跑通，色差着色器和参考差 0.17/255。后期（辉光、色差、景深、暗角、颗粒）对应合成器节点 | 来源（GLSL 画面）、烘焙阶段、效果 |
| AE 项目 | 用户在 AE 里跑一次我们的导出脚本得到 JSON，之后全自动：图层、父子、入出点、变换、不透明度、混合、蒙版、文字、基础形状、预合成、关键帧和 AE 缓动。AE 的像素坐标和帧率和我们一致 | 全部四个槽 |
| PSD | psd-tools 读每层的位置、混合、不透明度、显隐、组、蒙版 | 来源、合成结构 |
| Lottie JSON | 自己解析一个子集（形状、蒙版、文字、贝塞尔缓动），作为 AE 导入的低门槛替代 | 来源、动画驱动 |
| 达芬奇等的开源插件 | 移植接口（已有）：`fx.register(id, 'bake', ...)`，一个 numpy 函数，输入一帧、参数、帧号，输出一帧，挂到烘焙阶段。移植指南 [porting.md](docs/porting.md)：去哪找源码（OFX、DCTL、Fuse、GLSL）、怎么找核心公式、怎么自检、先看许可证。用户或他们的 agent 自己移植 | 烘焙阶段 |

## 6. 每加一项功能都要做到的事

1. 一个函数，参数是普通数据，单位固定，名字尽量照 CSS 或 AE。
2. 底下是节点组 `blender2dkits.<名字>`，暴露的参数在 Blender 界面里能直接拖；合成阶段的组守 3.2 的接口约定。
3. 参数记在物体上，`describe` 能读出来，刷新不丢。
4. 一个测试：渲染加误差，或者和规范、参考实现逐像素对比。测试固定合成设备。
5. 文档 `docs/` 加一段；对照表（Remotion、AE、three.js）里加一行；新发现的 Blender 行为写进 `docs/notes/`；用 `catalog.write_api_md()` 重新生成 `docs/API.md`。

项目里的临时工具集（拿现有效果改、拼、换公式，只在这个项目里用）走 `blender2dkits.forge`：效果放 `<项目>/k2d_local/<名字>.py`，id 是 `local.<名字>`，不进主包，仍然守本节的 1 到 5（函数、节点组、参数在物体上、测试、文档），`python -m blender2dkits.forge new` 生成骨架和测试。见 [docs/forge.md](docs/forge.md)。

## 7. 路线

| 阶段 | 内容 | 依据 |
|---|---|---|
| 0. 结构 | 全部做完（2026-12-02）：效果栈和效果登记表（`fx`）、`readback.describe`、混合模式 16 种（2026-12-03 加 `add`，共 17 种）、合成树入口 `_compat.comp_tree`、给 agent 的使用指南 `skill/SKILL.md`；2026-12-03 补了烘焙阶段（`bake`）、自检 `check`、公开接口目录 `catalog`（生成 `docs/API.md`）、`readback.diff` / `to_script`、统一的关键帧写法（`curve=`）、启动器 `tools/run.py` 和 `tools/run_all.py` | 后面所有功能都挂在这上面 |
| 1. 常用效果 | ~~调色滤镜链~~（`fx` 已有 8 种）、~~阴影外发光~~、~~色差~~（`fx`）、~~程序化颗粒~~（`grain`）、~~径向渐变~~（`shape`）、~~色阶、渐变映射、阈值、色调分离、颜色矩阵、分量传递、暗角、置换~~（`fx`，2026-12-03）、两轴印刷网点、玻璃块逐格揭开、切条错位预设；~~像素化~~、~~多蒙版运算~~已做完。2026-12-03 第二批：~~AE 式转场~~（`wipes`）、~~方向、径向、运动模糊~~（`motionfx`）、~~扭曲~~（`distortfx`）、~~发光、色相饱和度、曲线、胶片颗粒~~（`lookfx`）、~~虚线和膨胀腐蚀~~（`shape`、`fx.morphology`）、~~感知相似度~~（`check.similarity`）、~~AE、达芬奇、Fusion 转写表~~（`translate`，230 条）、~~插件平台~~（`plugins`，存档重开自动重载）。第三批（wave 6）：~~色彩平衡、Lumetri、调色器、色相曲线、USM、Halation~~（`gradefx`）、~~四色渐变、细胞图案、杂色、光线、镜头光晕~~（`genfx`）、~~查找边缘、毛边、收缩、斜面、内阴影、旋转扭曲、偏移、镜头模糊、移轴~~（`stylefx`）、~~形状层路径操作~~（`pathops`）、~~loopIn、抖动、父子绑定~~（`anim`）；转写表里高、中优先级的效果全部有现成接口。后三个是具体作品的手法，不进本仓库，放在作品自己的本地手法库里 | 一个私有项目的效果清单里用得最多、而我们还没有的 |
| 2. 搬运 | ~~Remotion 对照表~~（`docs/remotion.md`）、~~Remotion 缓动和弹簧~~（`easing`）、~~three.js 着色器接入~~（`glsl`）和 ~~glTF~~（`gltf`）、~~移植接口加移植指南~~（`bake`、`docs/porting.md`），2026-12-03 都做完。剩下 AE 和 Lottie 导入、PSD，放在第 3 阶段 | README 主旨 2、3 |
| 3. 来源和驱动 | SVG（~~路径、基本形状、填充描边~~已有，`shape.svg_layer`；渐变、`<use>`、裁剪见 `docs/shape.md`，文字没做）、~~视频~~（`video`）、PSD、~~形状~~、~~粒子~~（`particles`）、~~预合成~~、~~调整图层~~、~~剪贴到下层~~（`comp`）、~~`stagger`、抖动、循环、沿路径运动、斜切~~（`anim`）、~~逐字动画和文字描边~~（`text`）、~~音频卡点~~（`audio`）、AE 和 Lottie 导入；~~视差~~、~~ping-pong~~已做完 | 通用平面动效的常见需求；优先级再用另外几个参考视频拆一遍来定 |
| 4. 界面 | 实时拖拽预览面板，人改的值写回脚本。参考 Frame By Plane 的图层列表、拖拽排序、效果栈界面的做法（只借设计） | 以后再说 |

## 8. 借别人的什么

调研了 Frame By Plane、MP_Comp、Blender 5.x 序列合成器、COA Tools 2、Commotion、AE 导出脚本、psd-tools 等，结论在 [prior_art.md](docs/notes/prior_art.md)。要点：
- 原则上只借设计和数据格式，自己重写。我们已定用 GPL-3.0-or-later（2026-12-02），所以拷 GPL 代码在许可上是允许的（要保留署名）；但这些项目的单位和约定和我们不同，小功能重写更省事。
- 能直接依赖的只有 MIT 的 psd-tools。
- 这些项目都是给人点界面用的：没有脚本接口文档、没有场景读回、不用像素单位、不做像素误差测试。这正是我们要补的。

许可证：GPL-3.0-or-later，和 Blender 生态一致（Blender 官方的立场是 `import bpy` 的脚本按 GPL 处理）。能引入的代码：GPL、MIT、BSD、Apache-2.0、CC0；不能引入：AGPL、CPAL、没写许可证或专有的代码。

## 9. 不做的事

- 不带字体：用机器上装好的，缺的由用户自己补，或用 `BLENDER2DKITS_FONT_DIRS` 借别的软件的字体。
- 不在运行时依赖达芬奇或 AE（AE 导入只需要用户在 AE 里跑一次导出脚本）。
- 不换 Rust：实测一个 HUD 整镜 5.5 秒里 Python 只占约 1 秒，不是瓶颈。
- 我们自己不再做插件源码移植，只提供接口和指南。
- 不换成序列编辑器当底座：它多一层色彩空间和预乘行为要重新对齐，换来的只是少建平面。
- 不做骨骼绑定、真透视、Grease Pencil 绘制工具。
