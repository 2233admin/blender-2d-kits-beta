---
name: oneshot-cutin
description: 小白 OneShot 自动切入入口（设计先行、弹性合成、共享时间轨与灵活快扫 QA）。
---

# OneShot 自动制作入口

> **先有真正能打的前沿平面设计稿，再找工程对策落地；工具是创作抓手，不是枷锁；QA 只用来极快拦住烂东西。**
>
> 从原片里找一个值得被放大的动作、形状或空间关系。用最快能出图的方式做两张**真正不同**的概念设计稿——试想拿走说明文字，画面里还剩下什么**只能属于这个镜头**的平面图形语言？缩小看能否一眼抓住视线；放大到 100% 看边缘、体量与细节是否站得住（别拿一块平涂半透明多边形加细线交差）。材质肌理、前后景深、跨层光学、留白剪影或大尺度字标怎么帮助这一帧，由画面本身决定，不套固定配方；但凡用到的维度，就把它做扎实。两稿都只剩「原图加排版」，就推翻重起。
>
> 自己选出更有说服力的一稿，用一句话写清**最值得保住的图形关系与关键局部**。随后按选稿需要选择分层、混合模式或 Blender 原生图形与光学去忠实落地；第一版全尺寸成稿出来后立刻与选稿等尺寸并排核对——选稿里的关系、体量、材质、景深或光感缩水了，先救回它。制作中随时用快扫 QA 秒级拦掉低级硬伤，交付画面与运动预览给用户拍板。

## 共享主流程与契约

完整输入分流（单图 vs 连续视频）、四步流程（设计先行 → 工程落地 → 错峰动效 → 灵活快扫）与 `plan.json` / `layer_manifest.json` (`manifest_version: 2`，支持 `srgb8_straight_over` / `srgb8_layered` / `blender_native`) 契约以公共正文为准（单一维护源）：
- 公共流程：仓库根目录下的 `blender2dkits/workflows/oneshot_cutin/SKILL.md`（从 `oneshot-studio/` 出发是 `../blender2dkits/workflows/oneshot_cutin/SKILL.md`）

## 本工作区命令衔接与最小示例

以下命令都在 `oneshot-studio/` 根目录、已激活本区 `.venv` 后运行（Windows：`.venv\Scripts\activate`；macOS / Linux：`source .venv/bin/activate`），Windows、macOS、Linux 写法相同。示例里的 `my-shot`、`inputs/source_4k.png`、`draft_b.jpg` 换成当前任务的项目名、原帧和选定稿。

### 1. 选稿后按已选取景跑 4K AI 抠图 + 秒级快扫白边/实心背景边/武器粘连
先完成轻量识别图与两张高野心概念小稿并选定取景，再把 `plan.json` 的归一化锚点 `[u, v]` 换算回原始 4K 像素坐标写入 `prompts.json`（`x = round(left + u * (right - left))`，`y = round(top + v * (bottom - top))`；显式写 `active_rect` 与 `out_size`；**注意在武器外沿、人物腋下、衣摆与腿靴外侧都打紧负点**，`weapon` 与 `hand_front` 仅在镜头存在对应部位时标注）。以下坐标仅为虚构示例，实际必须从当前输入原帧识别：

```json
{
  "active_rect": [0, 120, 3840, 2040],
  "out_size": [1920, 960],
  "layers": {
    "operator": { "box": [1180, 360, 1980, 1740], "pos_points": [[1560, 960]], "neg_points": [[980, 880]] },
    "weapon": { "box": [1460, 420, 2760, 1260], "pos_points": [[2120, 820]], "neg_points": [[2240, 1080]] },
    "hand_front": { "box": [1320, 1140, 1480, 1290], "pos_points": [[1390, 1220]], "neg_points": [[1280, 1060]] }
  }
}
```

```sh
python -B tools/run_ai_matte.py --image inputs/source_4k.png --prompts "project/my-shot/prompts.json" --out-dir "project/my-shot/matte"
# 抠完立扫半透明白边、实心外沿背景渗入与武器粘连（秒级），并目检 cutout_100pct_qa.jpg 全部 5 格（含下摆/腿靴）
python -B tools/run_static_qa_bundle.py --fast --checks edge_halo,weapon_bloat --matte-dir "project/my-shot/matte" --plan "project/my-shot/plan.json" --out "project/my-shot/matte/qa_fast_matte.json"
```

### 2. 纯 2D 前沿排版/矢量层一等渲染器（`tools/render_html_layer.py`）
凡选稿需要跨界 `<clipPath>` 反色巨字、可变字重、精密几何框/星盘或强杂志排版，直接写 HTML/SVG 并调用无头渲染器导出透明 RGBA PNG，再在 `layer_manifest.json` 对应层声明 `"source_html": "layers/graphic_back.html"`（QA 自动直扫源码字体、文案与复渲像素，无需退回扁平 Blender `FONT` 对象即可全量过检）：

```sh
python -B tools/render_html_layer.py "project/my-shot/layers/graphic_back.html" "project/my-shot/layers/graphic_back.png" --width 1920 --height 960 --supersample 2
```

### 3. 选稿 vs 首版精作等尺寸并排核对（防放大变素）
第一版全尺寸 `hero.png` 出图后立刻与选定概念稿生成等尺寸 + 1:1 原生像素并排图亲自目检（独立文件名 `draft_vs_hero_preview.jpg`，不被后续 QA 覆盖）：

```sh
python -B tools/motion_draft_helper.py --compare-draft project/my-shot/draft_b.jpg "project/my-shot/hero.png" "project/my-shot/draft_vs_hero_preview.jpg" --compare-plan "project/my-shot/plan.json"
```

### 4. 共享时间轨：三状态分镜 + 高张力错峰预览 MP4（`motion_draft_helper.py`）
在 `plan.json` 的 `motion_draft` 中用 60fps 时间轨 `tracks`（`groups` 刚体编组自动继承、快切入与错峰定向 `wipe`、武器星芒/高光脉冲、`hold_range` 持续视差滑行、`rotation_deg`、`opacity`、`blend_mode` 与 `asymmetric_s` / `ease_out_c2` / `snap_out` 曲线）一次生成三状态分镜、timed MP4 与快扫评估缓存：

```sh
python -B tools/motion_draft_helper.py "project/my-shot/plan.json" "project/my-shot/motion_draft_3state.png" --width 480 --video "project/my-shot/motion_preview.mp4" --video-width 960 --eval-dump "project/my-shot/motion_eval.json"
```

### 5. 灵活快扫 QA（FAIL 必返修到 exit 0）与最终静帧缺陷单（`run_static_qa_bundle.py`）
制作中随时秒级快扫（默认扫 `copy_placeholder / font_fast / edge_halo / highlight_fast / weapon_bloat / motion_guard / draft_vs_hero`，自动解析 HTML/SVG 源码与 `.blend`，凡报缺陷立刻返修重扫至 `exit_code: 0`），交付前再做一次完整静帧工程检查：

```sh
# 灵活快扫（纯 HTML/SVG + srgb8_layered 管线可省略 --blend；用 Blender 时传入 --blend）
python -B tools/run_static_qa_bundle.py --fast --hero "project/my-shot/hero.png" --manifest "project/my-shot/layer_manifest.json" --plan "project/my-shot/plan.json" --matte-dir "project/my-shot/matte" --draft project/my-shot/draft_b.jpg --motion-eval "project/my-shot/motion_eval.json" --motion-video "project/my-shot/motion_preview.mp4" --out "project/my-shot/qa_fast.json"

# 最终交付完整静帧工程缺陷单（退出码 0 齐备无缺陷 / 1 有确认缺陷须先修 / 2 有必检缺证须如实列出）
python -B tools/run_static_qa_bundle.py --hero "project/my-shot/hero.png" --manifest "project/my-shot/layer_manifest.json" --plan "project/my-shot/plan.json" --blueprint "project/my-shot/bbox_and_layout_plan.jpg" --matte-dir "project/my-shot/matte" --draft project/my-shot/draft_b.jpg --motion-eval "project/my-shot/motion_eval.json" --motion-video "project/my-shot/motion_preview.mp4" --out "project/my-shot/qa_report.json"
```

## 本工作区参考与资产

| 需求 | 路径 |
| --- | --- |
| 6 种不同构图关系对照（只看关系不抄零件） | `references/composition_grammar_examples.md` 与 `references/composition_grammar_sheet.jpg` |
| 本地自定义肌理/光效贴图目录（可选） | 放入 `assets/textures/` 或通过环境变量指定 |
| 自备合规字体目录（勿提交版权字体） | `assets/fonts/` |
| Blender 原生图形/混合/遮罩/模糊原语（按需调用） | `skills/blender2dkits/SKILL.md`（由 `tools/sync_skills.py` 从 `blender2dkits/skill/` 生成，别手改） |
| 按症状查阅的排障手册（出问题再看） | `references/craft_pitfalls.md` |

## 交付与隔离提醒

- 新任务一律写进独立 `project/<slug>/`，严禁修改历史归档 `outputs/`。
- 审美结论固定 `pending_user_review`，不启动 `@qa`；交付先放等尺寸整图、选稿对照、关键 100% 局部与运动预览，再附简明说明与机器读数。
