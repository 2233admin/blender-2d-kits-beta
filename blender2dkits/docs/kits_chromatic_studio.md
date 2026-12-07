# blender2dkits.kits.chromatic_studio（高明度浅灰棚 × 单轴光谱色散 × 硬几何叠片）

源于 Spot Studio × Felipe Pantone《Prisma Scissura / Art & Eyewear Collide》的**高明度浅灰白棚光学美学**。主模块 `kits/chromatic_studio.py` 按「Blender 3D 搭棚/材质子手法 + 纯 NumPy 2D 光学点缀子手法」拆解，任意一项都可单独引入不同角色 PV（不局限于彩虹色，色带 `stops` 支持按角色配色自定义）。

- **测试命令**：`python tools/run.py tests/kits_chromatic_studio/run.py`（亦支持纯 Python `python -B tests/kits_chromatic_studio/run.py`）

---

## 1. 适用场景与构图铁律

- **什么时候用**：想跳出「黑底赛博」套路，做美术馆级干净高明度、高饱和单轴光学冲击、角色主题色色散切入。
- **构图铁律**：
  1. **留白必须占 70%+**：相机切忌拉太近（推荐 45mm 退远），水平光谱轴只占画面高度约 20–24%，两端留足空间；
  2. **极黑压阵不反灰**：黑卡材质必须将 `Specular IOR Level` 压到 `0.02`、粗糙度 `0.92`，防止在柔光棚下发灰；
  3. **地面彩光必须克制**：焦散反射只叠在亮地面像素上，峰值占比控制在 10–14%。

---

## 2. 子手法清单（全部可单独调用）

### A. Blender 3D 场景与材质子手法
| 子手法 | 作用 | 可定制点 |
|---|---|---|
| `setup_highkey_caustic_studio(scene, bg_color, floor_z, bounce_lights)` | 一键建立浅灰白高明度世界 + 微反射地面 + 顶/前柔光箱 + 4 盏低能量彩色底反光灯 | 可换任意角色主题底反光色组 |
| `create_single_axis_spectrum(name, location, width, height, stops, strength)` | 单轴高饱和自发光色散带，返回 `(obj, shift_socket)` 方便直接给水平漂移打关键帧 | `stops` 传入任意角色色带梯度 |
| `create_moire_diamond_bar(name, location, width, height, freq_x, freq_y)` | UV 程序化 45°/-45° 黑底白菱形斜格条（Op-Art 摩尔纹锚点，替代易糊的 Brick 节点） | `freq_x/freq_y` 控网眼疏密 |
| `build_acetate_clash_materials()` | 返回 8 套校准过的对冲材质（实色红/青/钴蓝、黄醋酸片、磨砂白/青半透、`spec=0.02` 纯黑卡、深钢） | 直接按字典取用 |
| `create_acetate_slice_array(count, origin, step, scale, rot_deg, material)` | 等距倾斜薄片阵列（7–11 片），制造分层切面节奏 | `count`、`step` 与材质自由换 |

### B. 纯 NumPy 2D 后期点缀子手法（无 bpy 也能跑）
| 子手法 | 作用 |
|---|---|
| `apply_floor_caustic_wash(frame_rgb, shift_px=0.0, strength=1.0)` | 仅在亮地面像素上叠加 4 瓣柔和彩色焦散漫反射（支持随镜头横移 `shift_px`） |
| `draw_precision_1px_punct(frame_rgb, crosshair_xy, tri_points, arrow_xy, white_bar_rect)` | 极简 1px 建筑十字准星 `+`、三色三角折线节点、细黑箭头、底部细白框条 |

---

## 3. 最小调用示例

```python
from blender2dkits.kits import chromatic_studio as cs

# Blender 端：搭高明度棚 + 自定义角色单轴色带 + 斜菱形格
cs.setup_highkey_caustic_studio(scene)
band, shift_sock = cs.create_single_axis_spectrum(width=11.2, height=0.46)
cs.create_moire_diamond_bar()
mats = cs.build_acetate_clash_materials()
cs.create_acetate_slice_array(count=7, material=mats['yellow_acetate'])

# 后期 2D 端（纯 NumPy）：地面焦散润色 + 1px 标点
out = cs.apply_floor_caustic_wash(raw_u8, shift_px=12.0)
out = cs.draw_precision_1px_punct(out)
```

---

## 4. 常见踩坑与开工前核对

1. **右端色带不留白边**：`create_single_axis_spectrum` 两端应以纯黑或真实几何终点收束，不要在自发光 `ColorRamp` 里用灰白冒充背景（会被 `strength > 1` 推爆成白条）。
2. **菱形格条必须用 UV 双斜波**：用 `Object` 坐标 `Brick` 贴扁薄方块会被拉伸发灰。
