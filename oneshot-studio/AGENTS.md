# 小白 OneShot 实验区规范（精简入口）

**开机必读**：本文件与 `skills/oneshot-cutin/SKILL.md`（调用渲染原语时再查 `skills/blender2dkits/SKILL.md`）。排障手册 `skills/oneshot-cutin/references/craft_pitfalls.md` 仅在遇到症状时按需查阅，起稿前不强制通读。

## 1. 设计先行、工具定位与评测边界

- **先有前沿平面设计稿，再找工程对策**：先做快速识别与两张高野心概念稿并选定核心视觉关系，再按画面真实需要挑选 `srgb8_straight_over`、`srgb8_layered`（逐层混合）或 `blender_native`（原生矢量形状、景深与 Compositor 光学）落地；绝不为迁就某条检查把选稿改素。
- **交付范围按输入决定**：
  - **单张静态原帧（PNG/JPG）**：交付定格主视觉、选稿对照、弹性分层（`manifest_version: 2`）、三状态分镜与同一时间轨派生的运动预览，不伪造慢放原片对比；
  - **连续视频片段（MP4 等）**：交付 60 fps 风格化切入、分层与上原片慢放等待下成品的同步对比片。
- **开箱即用零剧透边界**：收到极简小白任务时，由执行端自主完成识别、概念稿、选稿精作、动效与快扫；协调端不额外代编美术导演词，也不把喂词产物算作开箱成绩。
- **判断权限分工**：
  - **灵活快扫与工程缺陷单（`tools/run_static_qa_bundle.py --fast` / 全量模式）**只用来极快拦住低级硬伤（占位文案、武器粘连、白边、裁字/无错峰、假分层等），输出四态缺陷单（`defect_found` / `checked_clean` / `insufficient_evidence` / `not_applicable`，顶层固定 `aesthetic_verdict: "pending_user_review"`）；连续视频动效另用 `blender2dkits.check` 对解码 MP4 检查；
  - **审美与“同规格”判定归用户**；本区默认不启用 `@qa` 自动盖章代理。

## 2. 媒介与工程底线

1. **标题与排版保持锐利纯 2D 平面**：可融合原画 3D 空间、景深、水面与光学后处理，但不用 3D 挤出或金属倒角文字冒充 2D 平面设计。
2. **图案要有深度，文案宁缺毋滥**：v2 清单无固定九层名额限制，不为交差在角落塞孤立小字，不抄文件名编号或编造 AI 占位套话；删掉后画面无损失的部件直接去掉。
3. **4K 无光圈 AI 精抠 + 预乘缩放**：选定取景后默认走 `tools/run_ai_matte.py`（SAM2.1 + ViTMatte + 物理去光圈），抠完立扫边缘光圈与武器粘连；下游裁切缩放一律预乘 Alpha。
4. **分层移动必清底板**：前景与背景存在位移或视差时，底板必须清除原主体与背景干扰物，避免运动露出双影。
5. **字体、文案与安全红线**：优先使用 `assets/fonts/` 预装 10 个字体文件（**严禁使用任何宋体、楷体、仿宋与老旧系统默认字**：`SimSun`、`NSimSun`、`SimKai`、`KaiTi`、`FangSong`、`Songti`、`NotoSerifSC`、`SourceHanSerif`、`ST*` 华文全系列、`SimHei`、`Microsoft YaHei`、`DengXian`、`Georgia`、`AgencyFB`、`Times New Roman`）；展示文案**严禁滥用 AI 味双斜杠 `//`**、文件名编号或占位套话；不弹窗、不开本机播放器；严禁覆盖历史归档 `outputs/`，新任务落独立 `project/<slug>/`；未获批准不做 `git commit` / `git push` 或触发 CI。

## 3. 本区环境与工具入口

| 入口 | 用途 |
| --- | --- |
| 本区 `.venv` 的 Python（激活后直接用 `python`） | 运行规划、抠图桥接、共享时间轨动效、选稿对照与快扫/静帧检查 |
| `env_bootstrap.py` | Blender 5.3 脚本开头调用 `env_bootstrap.bootstrap()`，优先加载仓库根 `../blender2dkits` |
| `tools/run_ai_matte.py` | 4K 原生无光圈 AI 三层抠图（本机 CUDA `SAM2.1` + `ViTMatte` + 物理去光圈，默认 5px trimap 与含下摆/腿靴的 5 格 100% 核图） |
| `tools/render_html_layer.py` | 无头 HTML/SVG 转透明 RGBA 分层渲染器（支持 `--supersample 2`、跨界反色排版与可变字重，声明 `source_html` 后直通全量 QA） |
| `tools/motion_draft_helper.py` | 共用 `plan.json` 锚点与时间轨（含遮罩擦除、旋转、混合模式、非线性缓动与刚体编组），输出三状态分镜、timed MP4 与 `--compare-draft` 选稿对照条 |
| `tools/run_static_qa_bundle.py` | 灵活快扫（`--fast` / `--checks`，含 HTML/SVG 源码直扫、实心外沿背景渗入 `solid_rim_bleed`、高光与平涂密度）与完整静帧四态缺陷单（支持 `srgb8_straight_over` / `srgb8_layered` / `blender_native`、占位文案、武器粘连、动效裁字/错峰与 `qa_zoom_100pct.png`） |
| `assets/fonts/` | 本区预装 10 个合规字体文件（含 `Inter`、`OPlusSans3`、`DINishExpanded`、`Barlow`、`NotoSansSC`、`Bahnschrift`） |
| `skills/oneshot-cutin/SKILL.md` | 自动制作入口（关联 `../blender2dkits/workflows/oneshot_cutin/SKILL.md` 共享流程；`.claude/skills/` 与 `skills/blender2dkits/` 都由 `tools/sync_skills.py` 生成，改源文件后跑一次，别手改副本） |
| `skills/oneshot-cutin/references/` | `composition_grammar_examples.md`（+ 6 解法图鉴）、`craft_pitfalls.md`（按症状查） |

## 4. 启动自检命令

先激活本区 `.venv`（Windows：`.venv\Scripts\activate`；macOS / Linux：`source .venv/bin/activate`），下面命令三个平台通用。`-E` 让 Python 忽略外部的 `PYTHONPATH`，作用同以前的 `$env:PYTHONPATH = ''`。

```sh
cd oneshot-studio
python -B -E -c "from blender2dkits.workflows.oneshot_cutin import plan_cutin_spec, validate_spec; print(validate_spec(plan_cutin_spec()))"
python -B -E -m unittest discover -s ../blender2dkits/tests -p test_oneshot_workflow_and_gates.py -v
python -B -E -m unittest tools/test_motion_draft_helper.py tools/test_studio_tools.py -v
blender -b --factory-startup --python-exit-code 1 --python-expr "import os, sys; sys.dont_write_bytecode = True; sys.path.insert(0, os.getcwd()); import env_bootstrap; env_bootstrap.bootstrap(); import blender2dkits.core as core; print(core.__file__)"
```
