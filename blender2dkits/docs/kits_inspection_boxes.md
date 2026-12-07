# blender2dkits.kits.inspection_boxes（多通道局部窥视窗体系）

源于 `specimen.bizar.ro`（Luis Bizarro，WebGPU/WGSL）的**屏幕空间局部多通道覆写体系**。主模块 `kits/inspection_boxes.py` 仅依赖 NumPy（无 Pillow / OpenCV / 系统字体依赖），可在任意干净的 Blender 后台或普通 Python 环境中运行；配套的 Blender 3D 辅助 Pass 材质在 `kits/inspection_boxes.py（内置延迟 bpy Pass 助手）`。

- **测试命令**：`python tools/run.py tests/kits_inspection_boxes/run.py`（亦支持纯 Python `python -B tests/kits_inspection_boxes/run.py`）

---

## 1. 适用场景与设计原则

- **什么时候用**：3D 写实/哑光主体或高对比人物实拍切入时，用多个浮动矩形框在同一画面上「一景多看」——把局部切片重渲染为线框、X 光、热成像、印刷网点、点阵、ASCII 等科学取样窗口。
- **什么时候别用**：全屏套单一滤镜；或者需要花哨霓虹发光 HUD（本体系边框严格克制为 1px 深灰黑线 + 2px 四角准星）。
- **核心约束**：必须配合真实辅助缓冲（Coverage / Depth / Facing / Wireframe）才能让内部交界线锐利；框体必须按 **严格 Z-order** 逐个贴图并立刻画边，防止底层框线穿透上层框。

---

## 2. 子手法清单（全部可单独调用）

### A. 几何边缘与外晕子手法
| 子手法 | 输入 | 输出 | 说明 |
|---|---|---|---|
| `compute_tri_edge(coverage, depth, facing)` | 3 张同尺寸 `[0,1]` 浮点图 | `[0,1]` float32 边缘图 | 三合一结构边：`coverage` 轮廓 + 相对深度突变 + 视角法线点积突变，保证重叠物体的内部交界线清晰 |
| `compute_dual_halo(coverage, r_inner=6, r_outer=18)` | 2D coverage 图 | `(halo_in, halo_out)` | 两遍可分离盒式模糊近似双尺度高斯外晕，供 `xray` 和 `silhouette` 复用 |

### B. 13 种独立 Look 算子（每个可脱离框体单独用于整帧或遮罩区）
| 子手法 | 核心公式 / 实测色值 | 适用拍点 |
|---|---|---|
| `look_xray_fresnel(cov, facing, edge, halo_in, halo_out, stripes=None)` | 菲涅尔壳 `(1-facing)^1.4` + 外晕，`#0B5D63 → #63E3E6 → #EEFFFE` | 透视扫描、机械/人体剖面切窗 |
| `look_thermal_6stop(cov, lit, facing)` | 6 段热成像色带 `#1C0D9E → #3A1CF2 → #9A22D6 → #FF2A74 → #FF5A0A → #FFD000` | 高饱和冷暖视觉刺点 |
| `look_wire_bipolar(cov, wire_grid, edge, dark=True)` | `wire_grid*cov*0.82 + edge*1.15`；深底 `0.035`/白线 `0.92`，或浅底 `0.955`/灰线 `0.32` | CAD 结构对比切片 |
| `look_halftone_45deg(beauty_full, origin_xy, size_hw, cell=7.0)` | 45° 旋转网格（`0.7071`）采样亮度转圆点半径，纸底 `#EFEDE6` + 墨黑 `#1D1D1F` | 印刷质感对冲 3D 光滑体 |
| `look_bayer_dot_dither(beauty_crop, lit_crop=None, size=5, lo=0.05, hi=0.58)` | 4×4 Bayer 矩阵 + 单元格圆点整形；`lo/hi` 针对高明度浅色主体校偏，防止整块发黑 | 复古点阵打印窗 |
| `look_ascii_density(beauty_crop, lit_crop=None, scale=1, lo=0.04, hi=0.55)` | 内置 16 级纯 NumPy 等宽字模表（零字体依赖），底 `0.05` + 青白字 `(0.86, 0.95, 0.94)` | 字符终端密度图 |
| `look_silhouette_halo(cov, facing, edge, halo_in)` | 纯白主体带内边缘黑切 + `1 - exp(-halo*2.2)` 外辉光 | 高明度留白平衡窗 |
| `look_duotone_block(cov, edge, palette_idx=0)` | 4 套经典双色块（`#F6C400/#1D2A78`、`#C8102E/#F3A6E4` 等）+ 轮廓反切 | 强平面色块冲击 |
| `look_scan_glitch(beauty_full, origin_xy, size_hw, frame_idx, seed, band_h=14, split_px=6)` | 水平分带撕裂 + ±6px RGB 错位 + 3px 扫描线 | 故障扰动切窗 |
| `look_pixels_mosaic(beauty_crop, cov_crop, size=11, negative=False)` | 大像素块 / 反相大像素 + 闪烁黄 `#D8E04A` / 青 `#6FD3E0` 噪点 | 低分信号降采样窗 |
| `look_scan_bright` / `look_smoke_tint` | 亮化 3px 扫描线 / 压暗半透烟雾窗（`0.46*b + 0.03`） | 缓冲过渡与层次压暗 |

### C. 窗口编排与 Blender Pass 子手法
| 子手法 | 所在模块 | 说明 |
|---|---|---|
| `compose_inspection_boxes(beauty, boxes, ...)` | `inspection_boxes` | 按 `BoxSpec` 列表严格 Z-order 贴窗 + `flash` 白闪（`mix(boxed, 0.95, flash*0.85)`）+ 1px 描边 + 2px 四角 L 准星 + 左下角等宽遥测字 |
| `ensure_info_pass_material(depth_min, depth_max)` | `inspection_boxes` | Blender 1-sample 纯 Emission 材质，输出 `R=depth, G=kind, B=facing`，配合 `film_transparent=True` 得 `A=coverage` |
| `ensure_detail_pass_material(u_freq, v_freq, ...)` | `inspection_boxes` | Blender 1-sample 纯 Emission 材质，输出 `R=stripes, G=wireframe, B=lit` |

---

## 3. 最小调用示例

```python
import numpy as np
from blender2dkits.kits import inspection_boxes as ib

# 1) 单独调用某一个原子 Look（不需要整套框体）
edge = ib.compute_tri_edge(cov, depth, facing)
halo_in, halo_out = ib.compute_dual_halo(cov)
xray_frame = ib.look_xray_fresnel(cov, facing, edge, halo_in, halo_out)

# 2) 多框 Z-order 合成（含硬切白闪）
boxes = [
    ib.BoxSpec(1, 'wire',     200, 120, 280, 300, seed=0.8),
    ib.BoxSpec(2, 'halftone', 420, 240, 240, 220, seed=0.3, flash=0.75),
    ib.BoxSpec(3, 'thermal',  560, 310, 260, 240, seed=0.2),
]
out_u8 = ib.compose_inspection_boxes(beauty_u8, boxes, cov=cov, depth=depth, facing=facing, wire_grid=wire, lit=lit)
```

---

## 4. 常见踩坑与开工前核对

1. **高明度浅色主体用 `dither`/`ascii` 容易整块发黑**：原版 `Specimen` 阈值 `0.26–0.84` 会压死浅色柔光球体，必须用本模块校准后的 `lo=0.05, hi=0.58` 并传入 `lit` 通道。
2. **禁止先合成全部框体再统一画边框**：必须使用 `compose_inspection_boxes` 的逐框 Z-order 绘制，否则底层框线会穿透上层框。
3. **白闪时序**：硬切切换瞬间 `flash` 应在 `0.09–0.11s` 内线性衰减到 0，切勿拖长成慢淡出。
