# 安装

这份文档讲怎么在 Windows 和 macOS 上把 Blender 2D Kits for Agent 跑起来。许可证是 GPL-3.0-or-later，全文见仓库根目录的 `LICENSE`。

## 需要什么

| 东西 | 用在哪 | 必须吗 |
|---|---|---|
| Blender 5.3 | 所有功能 | 必须。模糊校正表只在 5.3.0 上测过 |
| numpy | 蒙版、网点等 | Blender 自带的 Python 里就有，不用装 |
| Node.js 加 sharp | 贴图文字（`engine="raster"`，默认）、墨迹对齐、按帧换字、打字机 | 要用贴图文字就必须。只用原生文字（`engine="native"`）可以不装 |
| 字体 | 文字层 | 工具包不带字体，用机器上装好的 |

不需要 After Effects，也不需要达芬奇。

## 1. 放好代码

Python 包名是 `blender2dkits`，所以**包含代码的文件夹必须叫 `blender2dkits`**。GitHub 默认克隆出来的文件夹名不是这个，要改名：

```
git clone https://github.com/Pandluto/blender-2d-kits-for-agent.git blender2dkits
```

下面把 `blender2dkits` 的上一级文件夹叫"父目录"。例如克隆到 `D:\work\blender2dkits`，父目录就是 `D:\work`。

## 2. 让 Blender 找到它

有两种办法，推荐第一种。

### 推荐：脚本里加 `sys.path`

用 `--factory-startup` 后台跑 Blender：

```
blender -b --factory-startup --python-exit-code 1 --python 你的脚本.py
```

`--factory-startup` 不读用户目录，所以 Blender 看不到用户的 `scripts/modules`。脚本第一行把父目录加进 `sys.path`：

```python
import sys
sys.path.insert(0, r"D:\work")        # 包含 blender2dkits/ 的那个文件夹
from blender2dkits import core
```

为什么推荐它：结果可复现（不受用户插件和偏好影响），不动 Blender 的安装和用户目录，换机器只改一行路径。仓库里的 `skill/examples/` 和大部分测试就是这么写的：它们按文件位置往上找父目录，不用你改。

### 备选：放进 Blender 的 `scripts/modules`

把 `blender2dkits` 文件夹复制或做符号链接到下面的位置，之后脚本里直接 `import blender2dkits`：

- Windows：`%APPDATA%\Blender Foundation\Blender\5.3\scripts\modules\`
- macOS：`~/Library/Application Support/Blender/5.3/scripts/modules/`

这时不能带 `--factory-startup`，否则又读不到了。代价是用户的插件和偏好也会被加载，结果可能受它们影响。

## 3. 贴图文字：Node 和 sharp

先装 Node.js。sharp 0.34 要求 Node 18.17 或更新。Windows 到 nodejs.org 下载，macOS 可以用 `brew install node`。

再把 sharp 装到 `~/.blender2dkits`（Windows 是 `C:\Users\你\.blender2dkits`）：

```
mkdir ~/.blender2dkits
cd ~/.blender2dkits
npm install --save-exact sharp@0.34.5
```

工具包测过的是 0.34.5。别的版本代码里没有写死限制，但没测过。

工具包怎么找它们：

- **Node**：先看环境变量 `BLENDER2DKITS_NODE`（node 可执行文件的完整路径），再看 PATH 里的 `node`，再试 `C:/Program Files/nodejs/node.exe`、`/opt/homebrew/bin/node`、`/usr/local/bin/node`。都没有就报错，提示设置 `BLENDER2DKITS_NODE`。
- **sharp**：按下面的顺序找，用第一个存在的（文件夹会原样传给 `require()`）：
  1. 环境变量 `SHARP_MODULE`（显式覆盖，设了就只看它）；
  2. 环境变量 `BLENDER2DKITS_SHARP`（同样是已装好的 `node_modules/sharp` 文件夹，设了就只看它）；
  3. `<BLENDER2DKITS_HOME>/node_modules/sharp`（`BLENDER2DKITS_HOME` 默认 `~/.blender2dkits`，也可用同名环境变量改）；
  4. 仓库的父目录里的 `node_modules/sharp`（就是包含 `blender2dkits/` 的那个文件夹）；
  5. 全局 npm 目录（`npm install -g sharp` 装的，或 `npm root -g` 指出的位置）。

  都找不到会报错，列出找过的位置，提示怎么装或设置 `BLENDER2DKITS_SHARP`。工具包不再带任何机器上的默认路径。

已经渲过的文字 PNG 带缓存（按全部输入的哈希），缓存还在时重渲不需要 Node 和 sharp。

### macOS 的字体后端

macOS 上 pango 默认用 CoreText，它会忽略我们给的字体配置，选系统字体。所以工具包在 macOS 上自动设置 `PANGOCAIRO_BACKEND=fc`（只在你没设过的时候），让两个系统都从同样的字体文件里取字。你不用自己设。

## 4. 字体

工具包**不带字体**。它按下面的顺序找字体文件：

1. 环境变量 `BLENDER2DKITS_FONT_DIRS` 里的文件夹，用分号 `;` 分隔（macOS 上也是分号）；
2. 系统字体文件夹（没有别的默认目录，也没有随仓库发的字体）：Windows 是 `C:\Windows\Fonts` 和 `%LOCALAPPDATA%\Microsoft\Windows\Fonts`；macOS 是 `~/Library/Fonts`、`/Library/Fonts`、`/System/Library/Fonts`、`/System/Library/Fonts/Supplemental`，也包括 `~/.fonts` 和 `/usr/share/fonts`。

`font=` 可以写文件名（`"segoeui.ttf"`、`"Helvetica.ttc"`）、绝对路径，或者内置的几个别名。别名对应的是具体的文件名，只有文件真的在上面的文件夹里才找得到：`Segoe UI`、`Times New Roman`、`Microsoft YaHei` 这几个在 Windows 上自带；`Barlow`、`DINish`、`IBM Plex Mono` 不是系统字体，需要你自己准备字体文件，放进某个文件夹，再用 `BLENDER2DKITS_FONT_DIRS` 指过去。macOS 上请直接写文件名或绝对路径。

找不到字体会报 `font ... not found`，并列出找过的文件夹。

想借别的软件里的字体，把它的字体文件夹加进去即可：

```
# Windows（PowerShell）
$env:BLENDER2DKITS_FONT_DIRS = "D:\SomeApp\fonts;D:\more\fonts"
# macOS
export BLENDER2DKITS_FONT_DIRS="/Applications/SomeApp/fonts;/Users/你/more-fonts"   # 分隔符是分号，不是冒号
```

字体的授权由你自己负责，工具包不分发任何字体。

## 5. 跑示例

在仓库根目录（`blender2dkits/` 里面）执行：

```
blender -b --factory-startup --python-exit-code 1 --python skill/examples/01_minimal.py
blender -b --factory-startup --python-exit-code 1 --python skill/examples/02_motion.py
blender -b --factory-startup --python-exit-code 1 --python skill/examples/03_parallax.py
```

`blender` 要换成 Blender 可执行文件的完整路径，除非它已经在 PATH 里（Windows 通常是 `blender.exe` 所在的安装目录，macOS 是 `/Applications/Blender.app/Contents/MacOS/Blender`）。

每个例子最后打印 PASS 或 FAIL，失败时退出码不是 0。渲出的 PNG 在 `skill/examples/out/` 下。例 01 和 03 不用文字，不需要 Node。例 02 有文字，需要第 3 节的 sharp，字体用的是 Windows 的 `Segoe UI Bold` 或 macOS 的 `Helvetica.ttc`。示例怎么一步步读，见 `skill/SKILL.md`。

## 6. 跑测试

测试放在 `tests/<模块>/run.py`。一条命令跑全部（在仓库里或任意目录，用系统 Python）：

```
python tools/run_all.py                      # 全部，打印汇总表，有失败就退出码非 0
python tools/run_all.py --only core,mask     # 只跑几个
python tools/run_all.py --skip text,text2    # 跳过几个
python tools/run_all.py --list               # 列出所有套件
```

跑单个测试用 `tools/run.py`（找 Blender 的顺序：环境变量 `BLENDER`，PATH 里的 `blender`，常见安装目录；跑法等同于 `blender -b --factory-startup --python-exit-code 1 --python ...`，并把仓库的父目录放进 `sys.path`）：

```
python tools/run.py tests/anim/run.py
```

也可以直接用 Blender：`blender -b --factory-startup --python-exit-code 1 --python tests/anim/run.py`。测试按文件位置找父目录；环境变量 `BL_LAB_ROOT`（可选）可以改写这个位置。

缺数据或缺字体的测试不会崩，而是跳过并说明原因：整个套件跳过时汇总表里是 `SKIP`，只跳过一部分时是 `PASS*`。退出码只看有没有 `FAIL`。

### macOS 上跑测试

macOS 一般只有 `python3`，没有 `python`。上面的命令把 `python` 换成 `python3` 就行，系统自带的 3.9 够用：

```
python3 tools/run_all.py
python3 tools/run.py tests/anim/run.py
```

| 要点 | 说明 |
|---|---|
| 测试里再开一个 Blender | 存盘再打开的检查会再调一次 `tools/run.py`。用的解释器是 `tools/run.py` 里的 `python_exe()` 找的：先用 Blender 自带的 Python（`sys.executable`），没有再找 PATH 里的 `python3` / `python`。不用另外设置 |
| ffmpeg | `video` 和 `audio` 测试要用 ffmpeg 命令行做测试素材。用 `brew install ffmpeg` 装，在 `/opt/homebrew/bin`。要在终端里跑测试：从访达（Finder）打开的程序看不到 Homebrew 的 PATH |
| GPU | Blender 在 Mac 上用 Metal。GLSL 层的着色器会被 Blender 转成 Metal 的 MSL，所以只写两边都认的 GLSL（比如 `vec3(vec2(ivec2), 1.0)`，不要 `vec3(ivec2, 1.0)`） |
| 字体 | 不随仓库同步字体。`text`、`text2`、`platform` 要的 `Barlow`、`IBM Plex Mono`、`Microsoft YaHei` 不在 Mac 上就跳过 |
| 渲染钩子 | Mac 上用不着 GPU 路由钩子，可以加 `--no-hook` 或设 `BLENDER2DKITS_PRE_RENDER_HOOK=none` |

在 Apple M5、Blender 5.3.0 上，跑出来的像素和 Windows 一样过同样的容差。

### 可选：渲染前检查钩子

如果你的机器和别的东西共用显卡，可以让 `run_all.py` 在每个套件前先跑一条命令，设环境变量 `BLENDER2DKITS_PRE_RENDER_HOOK`（命令会交给 shell）：退出码 0 就开跑，不是 0 就等 `BLENDER2DKITS_HOOK_WAIT` 秒（默认 30）再查，累计超过 `BLENDER2DKITS_HOOK_TIMEOUT` 秒（默认 1800）就停下并报告。设成空字符串或 `none`（或加 `--no-hook`）关闭。没设这个变量，一般不会有任何钩子（只有机器上装了一个可选的 GPU 路由命令时才默认用它，见 `tools/run_all.py`）。

### 哪些测试在没有作者私有数据的机器上能跑

| 类别 | 套件 |
|---|---|
| 完全公开：只要 Blender 5.3 | `anim`、`audio`、`bars_color`、`blend_modes`、`blur`、`check`、`clear_keys`、`core_helpers`、`fx_light`、`groups`、`marks`、`mask`、`mask_ops`、`parallax`、`pingpong`、`pixelate`、`platform_api`、`video`（`glsl`、`gltf` 是新加的，以各自文档为准） |
| 部分公开：数据或字体缺了就跳过那一段 | `core`（和移植帧的对比段需要私有数据，混合模式检查照跑）、`sequence`（真实遮罩段需要私有数据）、`fx`、`interop`（文字段要一个字体加 Node 和 sharp）、`grain`（和 librsvg 的对比段要 Node 和 sharp） |
| 需要 Node 和 sharp（缺了整体跳过） | `shape`、`readback`（还要任意一个字体） |
| 需要指定字体加 Node 和 sharp（缺了整体跳过） | `text`、`text2`、`platform`（要 `Barlow`、`IBM Plex Mono`、`Times New Roman`、`Microsoft YaHei` 等；字体用 `BLENDER2DKITS_FONT_DIRS` 指过去） |
| 只有作者私有数据 | `halftone`、`stretch`（缺私有参考数据就整体跳过） |

模糊的校正表在 Blender 5.3.0 上标定，换 Blender 版本后先重跑 `tests/blur`。
