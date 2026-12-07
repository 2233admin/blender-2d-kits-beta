# blender2dkits.kits.analytical_grid（分析数据工业感平面构成体系）

源于制图/数据分析工业平面（FUI / Cartographic Grid）构成法。主模块 `kits/analytical_grid.py` **仅依赖 NumPy**，把一整套复杂工业平面拆解为 6 类独立可混搭的原子子手法；推荐在 **2× 超采样画布**上绘制后下采样到目标分辨率，以获得 0.75–1.0px 级无锯齿工程细线。

- **测试命令**：`python tools/run.py tests/kits_analytical_grid/run.py`（亦支持纯 Python `python -B tests/kits_analytical_grid/run.py`）

---

## 1. 适用场景与核心色彩纪律

- **什么时候用**：数据测绘风开场、武器/技能参数分析过场、纯黑白灰高秩序 FUI 卡片切入。
- **核心色彩纪律（防糊成线团的关键）**：
  1. 底板必须是 **印刷炭灰黑 `CHARCOAL_BG` (`#18191B`)**，绝不用死纯黑 `#000000`；
  2. 压阵实心圆用 **极纯黑 `PURE_BLACK_ANCHOR` (`#030304`)**，在炭灰底上形成强负空间重心；
  3. 四档明度严格拉阶：背景炭灰 → 正交辅网（25–35%）→ 主等高线/3D 线框（60–80%）→ 亮白核心与方点（95–100% + 柔晕）。

---

## 2. 子手法清单（全部可单独调用）

| 子手法 | 作用 | 关键参数 |
|---|---|---|
| `render_ortho_local_grid(canvas, rect, *, cell=26, major_every=5, reveal=1.0)` | 局部呼吸留白正交工程网格（不铺满全屏），每 5 格一根主线，`reveal` 控制横向扫入 | `rect=(x0,y0,x1,y1)`, `reveal∈[0,1]` |
| `build_topo_contour_field(w, h, *, phase=0.0, n_levels=24, thresh=0.055)` | 多频有机高度场等高线抽取，返回 `[0,1]` float32 线强图，可按 Screen/Add 叠任意位置 | `phase` 驱动呼吸微动，`n_levels` 控密疏 |
| `draw_tilted_orbit_ring(canvas, center, rx, ry, rot_deg, *, ticks=0)` | 倾斜椭圆轨道环，可选内侧径向刻度线 | `rot_deg=-28`, `ticks=60` |
| `draw_negative_disc_anchor(canvas, glow, center, radius, *, core_ratio=0.13)` | 纯黑压阵实心圆 + 3 道暗灰同心仪表环 + 中心亮白核心（同步写 `glow` 缓冲） | `glow` 可为 `None` 或同尺寸累加缓冲 |
| `project_3d_points` / `draw_wireframe_ridge` / `draw_wireframe_cube` | 真 3D 透视投影算子，渲染旋转双峰地形网格与透视线框立方体测量框 | `rot_y`, `rot_x`, `height_scale` |
| `draw_signal_waveform(canvas, p0, p1, *, phase=0.0, reveal=1.0)` | 穿越压阵黑圆的有机示波器/书法感细白曲线，制造有机 vs 精密冲突 | `amplitude`, `reveal` |
| `draw_fui_node_callouts(canvas, glow, nodes, edges, *, codes=(), dot_matrix_origin=None)` | 细引线 + 微光白色实心方点 + `F03/F12/F43` 短编号 + 2×4 空心小圆点矩阵 | 内置 5×7 等宽像素字模，零字体依赖 |
| `apply_additive_glow(canvas, glow, *, radius=12, strength=0.65)` | 两遍可分离高斯柔光叠加，点亮白核与方点节点 | `strength` 保持 `0.5–0.7` 避免过曝 |

---

## 3. 最小调用示例

```python
import numpy as np
from blender2dkits.kits import analytical_grid as ag

H, W = 1080, 1920
canvas = np.broadcast_to(np.array(ag.CHARCOAL_BG, np.float32), (H, W, 3)).copy()
glow = np.zeros_like(canvas)

ag.render_ortho_local_grid(canvas, (180, 200, 1160, 840), reveal=1.0)
topo = ag.build_topo_contour_field(900, 840, phase=0.4)
canvas[100:940, 120:1020] = np.clip(canvas[100:940, 120:1020] + topo[..., None] * 0.85, 0.0, 1.0)
ag.draw_negative_disc_anchor(canvas, glow, (470, 485), 240)
ag.draw_wireframe_ridge(canvas, (1520, 540), rot_y=0.55)
ag.draw_fui_node_callouts(canvas, glow, [(470, 485), (1080, 485)], [(0, 1)],
                          codes=[('F03', (1170, 275), 3)], dot_matrix_origin=(1180, 325))
out = ag.apply_additive_glow(canvas, glow)
```

---

## 4. 常见踩坑与开工前核对

1. **禁止铺满全屏网格**：网格必须留出四周炭灰呼吸边，靠局部矩形框体建立秩序。
2. **必须先压黑圆再画示波线**：保证纯黑大圆吃掉背后的等高线杂讯，同时让极细白色波形从黑圆上方锐利切过。
3. **2D 平面切入严禁整帧推镜**：分别对 `reveal`、`n_levels`、`radius`、`height_scale` 做错峰入场动画。
