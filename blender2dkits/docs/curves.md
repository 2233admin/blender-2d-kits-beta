# Choosing a motion curve

Put the curve on the **starting key**. Duration is the difference between key frames.
For a badge that pops into place in 10 frames:

```python
from blender2dkits import anim, curves
anim.key_scale(badge, .75, .75, 1, curve='pop')
anim.key_scale(badge, 1, 1, 11)
curves.preview_png(['pop', 'settle', 'snappy'], 'badge-curves.png')
```

| Direction or feel | What you see | Starting duration at 30 fps |
|---|---|---|
| Entrance, `ease-out-cubic` | Starts fast and lands softly. Good for a panel sliding in. | 7–12 frames |
| Exit, `ease-in-quad` | Starts at rest and picks up speed as it leaves. | 5–9 |
| On-screen move, `ease-in-out-sine` | Leaves and arrives smoothly. The middle covers most distance. | 12–24 |
| `pop` | Scales past full size once. Use for a badge or notification. | 8–13 |
| `settle` | A smaller overshoot. Use when a dragged card lands. | 9–15 |
| `snappy` | Immediate response with a short tail. Use for toggles. | 4–7 |
| `gentle` | Gradual acceleration and a soft finish. Use for fades. | 12–20 |
| `anticipate` | Pulls backward before moving forward. Give a character room to launch. | 10–16 |
| `whip` | Delays, then accelerates sharply. Use for a fast exit. | 5–9 |
| `drift` | Almost steady travel. Use for background movement. | 30–90 |
| `glide` | Covers ground early and coasts to a stop. Use for a title. | 14–24 |
| `lift` | Accelerates into a quick rise, then settles. Use for a sheet opening. | 9–15 |
| `brake` | Moves immediately and slows sharply. Use to catch a sliding item. | 7–12 |
| `bounce-out` | Hits the target repeatedly with smaller rebounds. Use for a dropped object. | 16–28 |
| Loop | Use linear for continuous rotation. For breathing, ping-pong a move with ease-in-out-sine. | 24–60 per leg |

Overshoot works best on scale or position. Opacity clamps at its limits.

## Preset names and native keys

The 24 Penner-style Bezier presets use the CSS control points from easings.net.
Choose `ease-in-`, `ease-out-` or `ease-in-out-` followed by
`sine`, `quad`, `cubic`, `quart`, `quint`, `expo`, `circ` or `back`.
Camel case works too. Readback reports `easeOutCubic` as `ease-out-cubic`.

For Blender's own equations, put the family first. All eight families plus
`bounce` and `elastic` support `-in`, `-out` and `-in-out`.
For example, `back-out` selects **Back / Ease Out** on the outgoing key.
Each segment needs just two keys. Native parameters are editable in the Graph Editor.

| Input for `curve=` | Control |
|---|---|
| `'elastic-out'` | Damped oscillation |
| `('elastic-out', {'amplitude': 1.2, 'period': 6})` | Amplitude in property units, period in frames |
| `{'name': 'back-out', 'back': 2.2}` | Dimensionless overshoot factor. Larger values pull farther past the target. The input alias `amplitude` also sets `back`. |

## AE speed and influence

| AE command | Segment to specify |
|---|---|
| Easy Ease (F9) | `easy-ease` between two eased keys |
| Easy Ease In (Shift+F9) | `easy-ease-in` on the segment arriving at the selected key |
| Easy Ease Out (Ctrl+Shift+F9) | `easy-ease-out` on the segment leaving the selected key |

“Ease in 70%” in AE means the incoming handle reaches across 70% of the segment.
Use `curves.ae_ease(out_influence=0, in_influence=70)` on the previous key.
For CSS-style acceleration from rest at the start, pick the ease-in family.

For signed scalar change D and duration T = duration_frames / fps seconds,
set a = out_influence / 100 and b = in_influence / 100. The handles are
`(a, a * out_speed * T / D)` and `(1-b, 1 - b * in_speed * T / D)`.
Speeds are signed value units per second. A falling value has negative velocity.
Pass D, duration_frames and fps for nonzero speeds. Zero endpoint speeds need only the influences.

## Read and edit the result

The value graph shows the fraction of the change completed. Above 1 is overshoot.
The speed graph shows signed velocity divided by average velocity. At 2 the value
changes twice as fast as average. Below zero it reverses. Both plots run from start to finish.
`speed_profile(curve, n)` gives n evenly spaced finite-difference slopes including both ends.
Sharp corners and jumps depend on sample spacing. For a step the final spike represents the jump.
`describe(curve)` locates the sampled speed peak and reports equivalent AE handles for a Bezier.
All three helpers run in plain Python with NumPy.
Native elastic previews assume a unit change over 30 frames. Actual amplitude and period depend on the keyed values and frames.

In Blender, select the animated object (the pivot empty for anchored transforms).
Open the Graph Editor, select the channel and the starting key. Press **T** to choose
interpolation. For a Bezier, drag the starting key's right handle or the ending key's left handle.
For a native curve, open the sidebar (**N**) and edit the active key's easing and parameters.
Later scripted key insertion on that channel rebuilds the stored curve, so update the script to keep your edits.

## 实战避坑标记

- 高速滑入接非零巡航（`v_cruise != 0`）须用单条 C² 连续减速曲线。用接缝两侧的逐帧位置检查速度与加速度；先 ease-out 刹停归零再接二次加速会出现顿挫。
- 静帧角色卡保持姿态稳定，去掉没有叙事依据的程序化呼吸缩放和上下晃动。
