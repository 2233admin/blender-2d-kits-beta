# blender2dkits.kits.industrial_slice（冷金属棚打光 × 单色电光数据切片 × 反向代码边栏）

源于 Ticcle《Into Clarity》的 **Graphic Realism（平面化工业动态视觉）** 体系。主模块 `kits/industrial_slice.py` 拆为「Blender 冷金属棚/倒角/3D 空间线框子手法」与「纯 NumPy 单色电光切片/反向代码跑马灯边栏子手法」，所有子手法均可独立跨项目调用。

- **测试命令**：`python tools/run.py tests/kits_industrial_slice/run.py`（亦支持纯 Python `python -B tests/kits_industrial_slice/run.py`）

---

## 1. 适用场景与核心对比法则

- **什么时候用**：3D 武器/机械体拆解展示、高冷单色 PV 过场，需要「95% 素冷无彩色精工质感 + 5% 单一高饱和电光色切片」的强反差视觉。
- **可换色设计**：虽然参考片用电光钴蓝 `(0.14, 0.17, 0.94)`，但 `apply_cobalt_data_slice` / `compose_data_slices` 的 `accent_rgb` 支持传入任意角色主色（如高饱和荧光黄、绯红、电光青），保持「素冷底 + 单一刺点色」法则即可。

---

## 2. 子手法清单（全部可单独调用）

### A. Blender 3D 精工棚与结构子手法
| 子手法 | 作用 | 核心原理 |
|---|---|---|
| `setup_cam_ray_metal_world(scene, cam_grey, strip_strength, strip_pos)` | 解决金属发灰塑料感的核心打光招式 | 用 `Light Path -> Is Camera Ray` 拆分两路 World：相机看到平顺中灰底，金属物体反射高亮白色灯带 |
| `apply_precision_bevel(obj, width=0.015, segments=2)` | 精工机械倒角 + 平滑着色 | 挂 `Bevel` 修改器让拉丝金属和黑塑料边沿自然捕捉锐利切光 |
| `create_3d_wire_frame(center, size_xy, thickness, parent)` | 3D 空间工程参考框 | 放在真实三维透视中与主体共轴，衔接写实 3D 与 2D HUD |

### B. 纯 NumPy 2D 切片与代码边栏子手法（零外依赖）
| 子手法 | 作用 | 模式 / 参数 |
|---|---|---|
| `apply_cobalt_data_slice(crop_rgb, mode, accent_rgb, flash)` | 单框高反差电光切片算子 | `ascii_blue`（轮廓白边 + 高光区密集 ASCII 字符矩阵）、`scan_blue`（反相蓝调 + 3px 扫描线 + 高光穿透）、`solid_cobalt`（紧凑数据条）；`flash∈[0,1]` 控 0.09s 切入白闪 |
| `compose_data_slices(frame_rgb, slices, accent_rgb)` | 批量按 `SliceSpec` 合成切片窗 | 自动绘制 1px 冰白细框与上方微型编号标签 |
| `draw_code_marquee_bars(frame_rgb, text, bar_h=34, scroll_px=0, scale=2)` | 上下极窄深灰代码执行流跑马灯边栏 | 顶栏向左、底栏向右匀速反向滚动，内置纯 NumPy 5×7 等宽像素字模 |

---

## 3. 最小调用示例

```python
from blender2dkits.kits import industrial_slice as isl

# Blender 端：冷金属灯带反射分离 + 精工倒角
isl.setup_cam_ray_metal_world(scene)
isl.apply_precision_bevel(weapon_mesh, width=0.015)

# 纯 NumPy 2D 端：单色电光数据切片 + 上下反向代码边栏
slices = [
    isl.SliceSpec('CHK_01', 'ascii_blue', 1075, 415, 255, 210, flash=0.0),
    isl.SliceSpec('CHK_02', 'scan_blue',  645,  450, 145, 92,  flash=0.6),
]
out = isl.compose_data_slices(beauty_u8, slices, accent_rgb=(36, 43, 240))
out = isl.draw_code_marquee_bars(out, ' DROP ("TAPE_LINES") WRAP  / CLARITY / >>> ', scroll_px=frame * 4)
```

---

## 4. 常见踩坑与开工前核对

1. **禁止只用单色灰环境光打金属**：金属会整体灰暗发闷，必须启用 `setup_cam_ray_metal_world`。
2. **镜头留足冷灰留白**：拆解主体占画幅宽 50–60% 最显精工微缩感，切忌塞满画框。
3. **切片总面积克制**：电光切片窗总面积建议控制在画幅 8–15%，过多会破坏「95% 素冷撞 5% 刺点」的平衡。
