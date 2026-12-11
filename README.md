# Blender 2D Kits (Internal Beta) + OneShot Cut-In Studio

本仓库为整合全部已合并特性（原开发仓 PR #1–#25）与 **小白 OneShot Cut-In 工作区** 的独立内测快照。

## 目录结构

- `blender2dkits/` — Blender 5.3 原生 2D 动效与平面工具包（40 个模块、79 个效果、5 套视觉套件 `kits/`、`packs/editorial-motion/`、`workflows/oneshot_cutin/` 与全套单测）。
- `oneshot-studio/` — 开箱即用的小白 OneShot 风格化切入工作区（`AGENTS.md`、`skills/oneshot-cutin/`、无头 HTML/SVG 分层渲染器 `tools/render_html_layer.py`、共享时间轨动效 `tools/motion_draft_helper.py`、4K AI 精抠桥接 `tools/run_ai_matte.py` 与灵活快扫/全量 QA `tools/run_static_qa_bundle.py`）。

## 快速开始

1. 准备 **Blender 5.3+**（将 `blender` 加入 `PATH`，或设置环境变量 `BLENDER_EXE`）与 **Python 3.13+**，建议用最新版（本区工具与审阅脚本在 Blender 外运行，安装 `numpy`、`pillow`、`opencv-python`、`scipy`；Blender 内的脚本用 Blender 5.3 自带的 Python 3.13），如需 HTML/SVG 分层渲染本机需安装 Edge 或 Chrome。
2. 如需 4K AI 精抠，设置环境变量 `SAM2_PYTHON`、`SAM2_CKPT`、`VITMATTE_PYTHON`、`VITMATTE_DIR` 指向你的本地权重环境。
3. 在 `oneshot-studio/assets/fonts/` 放入自备合规无衬线/展示字体，在 `oneshot-studio/inputs/` 放入素材原帧或片段。
4. 第一次渲染前，在 `blender2dkits/` 里跑一次渲染自测（约 4 分钟，显卡要空闲）：`python tools/farm.py selftest`。结果写在 `blender2dkits/RENDER_SELFTEST.md`，只属于这台机器、不进 git。以后出片统一用 `python tools/farm.py run 你的脚本.py`，它按自测结果决定开几个进程、用哪种显卡接口。详见 `blender2dkits/AGENTS.md` 和 `blender2dkits/docs/render.md`。
5. 运行自检：

```sh
python -B -m unittest discover -s blender2dkits/tests -p "test_oneshot_workflow*.py" -v
cd oneshot-studio
python -B -m unittest tools/test_motion_draft_helper.py tools/test_studio_tools.py -v
```
