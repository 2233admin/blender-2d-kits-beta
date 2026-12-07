"""Preview entry / hold / exit and timed motion clips in shared Blender scene coordinates.

UV (0,0) and (1,1) are the top-left and bottom-right *edges* of source.active_rect_px.
Framing crops (absolute source xyxy) map to the entire canvas, followed by scale
about its top-left and offset in delivery pixels. Each layer then scales and rotates
about its named anchor (default: active-rect center) and translates in delivery pixels.

Supports two plan.json["motion_draft"] forms (100% backward compatible):
1. Legacy 3-state dictionary: states {entry, hold, exit}.
2. Expressive timed tracks: fps, duration_frames, hold_range [f0, f1], groups,
   sample_frames {entry, hold, exit}, and per-layer tracks with keyframes carrying
   offset, scale, rotation_deg, opacity, directional/angled wipe, blend_mode, and ease.

Also provides equal-scale Chosen Draft vs Hero comparison strips (`--compare-draft`)
with true 1:1 native hero pixel crops so visual dilution during production is caught immediately.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np


BLEND_MODES = ("normal", "multiply", "screen", "overlay", "soft-light", "add")
_BLEND_ALIASES = {
    "over": "normal",
    "source-over": "normal",
    "linear-dodge": "add",
    "plus-lighter": "add",
    "plus": "add",
}

EASING_NAMES = (
    "linear",
    "ease_out_cubic",
    "ease_out_quint",
    "ease_in_cubic",
    "ease_in_out_cubic",
    "asymmetric_s",
    "ease_out_c2",
    "c2_cruise",
    "snap_out",
    "step",
)


def normalize_blend_mode(mode: str | None) -> str:
    if mode is None:
        return "normal"
    key = str(mode).strip().lower().replace("_", "-")
    key = _BLEND_ALIASES.get(key, key)
    if key not in BLEND_MODES:
        raise ValueError(f"Unsupported blend_mode {mode!r}; expected one of {BLEND_MODES}")
    return key


def eval_ease(name: str | None, t: float) -> float:
    """Evaluate a normalized [0, 1] easing curve."""
    t = max(0.0, min(1.0, float(t)))
    key = "ease_out_cubic" if name is None else str(name).strip().lower().replace("-", "_")
    if key == "linear":
        return t
    if key == "ease_out_cubic":
        return 1.0 - (1.0 - t) ** 3
    if key == "ease_out_quint":
        return 1.0 - (1.0 - t) ** 5
    if key == "ease_in_cubic":
        return t ** 3
    if key == "ease_in_out_cubic":
        return 4.0 * t ** 3 if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0
    if key == "asymmetric_s":
        # C2 smootherstep warped so peak velocity sits around t ≈ 0.36 (snappy launch, velvety settle).
        u = 1.0 - (1.0 - t) ** 1.55
        return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
    if key in ("ease_out_c2", "c2_cruise"):
        # Smooth zero-jerk deceleration to segment end (for non-zero cruise join use spec.c2_entry_to_cruise).
        return 1.0 - (1.0 - t) ** 3.2
    if key == "snap_out":
        return 1.0 - (1.0 - t) ** 4
    if key == "step":
        return 0.0 if t < 1.0 else 1.0
    raise ValueError(f"Unsupported ease {name!r}; expected one of {EASING_NAMES}")


def _pair(value):
    if isinstance(value, (int, float)):
        value = (value, value)
    x, y = map(float, value)
    if not all(map(math.isfinite, (x, y))):
        raise ValueError("coordinates must be finite")
    return x, y


def _positive(value):
    x, y = _pair(value)
    if min(x, y) <= 0:
        raise ValueError("scale and dimensions must be positive")
    return x, y


def _canvas_size(canvas):
    if isinstance(canvas, dict):
        canvas = (canvas["width"], canvas["height"])
    return _positive(canvas)


def _rect(box):
    x0, y0, x1, y1 = map(float, box)
    _pair((x0, y0))
    _positive((x1 - x0, y1 - y0))
    return x0, y0, x1, y1


def _blend_func(mode: str, b: np.ndarray, s: np.ndarray) -> np.ndarray:
    if mode == "normal":
        return s
    if mode == "multiply":
        return b * s
    if mode == "screen":
        return b + s - b * s
    if mode == "add":
        return np.minimum(1.0, b + s)
    if mode == "overlay":
        return np.where(b < 0.5, 2.0 * b * s, 1.0 - 2.0 * (1.0 - b) * (1.0 - s))
    if mode == "soft-light":
        d = np.where(b < 0.25, ((16.0 * b - 12.0) * b + 4.0) * b, np.sqrt(np.maximum(b, 0.0)))
        return np.where(
            s < 0.5,
            b - (1.0 - 2.0 * s) * b * (1.0 - b),
            b + (2.0 * s - 1.0) * (d - b),
        )
    raise ValueError(f"Unsupported blend mode: {mode}")


def _blend_premul(base: np.ndarray | None, pixels: np.ndarray, blend_mode: str = "normal",
                  opacity: float = 1.0) -> np.ndarray:
    """Premultiplied float sRGB8 compositor pass matching blender2dkits.core & QA _blend_pass.

    Non-normal CSS modes blend straight source RGB against premultiplied backdrop RGB,
    interpolate by source alpha, and preserve backdrop alpha (matching core._blend_over).
    """
    src = pixels[..., :3].astype(np.float32) / 255.0
    a = pixels[..., 3:].astype(np.float32) * (max(0.0, min(1.0, float(opacity))) / 255.0)
    mode = normalize_blend_mode(blend_mode)
    if base is None:
        return np.concatenate((src * a, a), axis=2)
    b, ba = base[..., :3], base[..., 3:]
    if mode == "normal":
        return np.concatenate((b * (1.0 - a) + src * a, ba * (1.0 - a) + a), axis=2)
    color = _blend_func(mode, b, src)
    return np.concatenate((b * (1.0 - a) + color * a, ba), axis=2)


def _pack_straight(buf: np.ndarray) -> np.ndarray:
    out = buf.copy()
    a = out[..., 3:]
    out[..., :3] = np.divide(out[..., :3], a, out=np.zeros_like(out[..., :3]), where=a > 0.0)
    return np.uint8(np.rint(np.clip(out, 0.0, 1.0) * 255.0))


def composite_rgba(dst_im, src_im, blend_mode: str = "normal", opacity: float = 1.0):
    """Composite straight-alpha sRGB8 RGBA src over dst matching blender2dkits.core._blend_over."""
    from PIL import Image

    mode = normalize_blend_mode(blend_mode)
    op = max(0.0, min(1.0, float(opacity)))
    if op <= 0.0:
        return dst_im.convert("RGBA").copy()
    if mode == "normal" and op >= 1.0:
        out = dst_im.convert("RGBA").copy()
        out.alpha_composite(src_im.convert("RGBA"))
        return out

    dst = np.asarray(dst_im.convert("RGBA"), dtype=np.uint8)
    src = np.asarray(src_im.convert("RGBA"), dtype=np.uint8)
    base = _blend_premul(None, dst, "normal", 1.0)
    merged = _blend_premul(base, src, mode, op)
    return Image.fromarray(_pack_straight(merged), mode="RGBA")


def apply_wipe(image, wipe: dict | None):
    """Apply a directional or angled alpha reveal wipe to an RGBA image."""
    from PIL import Image

    if not wipe:
        return image
    progress = max(0.0, min(1.0, float(wipe.get("progress", 1.0))))
    if progress >= 1.0:
        return image
    arr = np.asarray(image.convert("RGBA"), dtype=np.float32)
    if progress <= 0.0:
        arr[:, :, 3] = 0.0
        return Image.fromarray(arr.astype(np.uint8), mode="RGBA")

    h, w = arr.shape[:2]
    direction = str(wipe.get("dir", "left")).strip().lower()
    feather = max(0.0, float(wipe.get("feather_px", 4.0)))
    space = str(wipe.get("space", "layer")).strip().lower()
    if space not in ("layer", "canvas"):
        raise ValueError(f"Unsupported wipe space {space!r}; expected 'layer' or 'canvas'")
    dir_angles = {"left": 0.0, "right": 180.0, "up": 90.0, "down": 270.0}
    if direction == "angle":
        angle_deg = float(wipe.get("angle_deg", 0.0))
    elif direction in dir_angles:
        angle_deg = dir_angles[direction]
    else:
        raise ValueError(f"Unsupported wipe dir {direction!r}")

    rad = math.radians(angle_deg)
    vx, vy = math.cos(rad), math.sin(rad)
    xs = np.arange(w, dtype=np.float32)[None, :]
    ys = np.arange(h, dtype=np.float32)[:, None]
    proj = xs * vx + ys * vy
    active = arr[:, :, 3] > 8.0
    if space == "layer" and np.any(active):
        p_min = float(proj[active].min())
        p_max = float(proj[active].max())
    else:
        p_min = float(proj.min())
        p_max = float(proj.max())
    span = max(1.0, p_max - p_min)
    cutoff = p_min + progress * span
    if feather <= 1e-4:
        mask = (proj <= cutoff).astype(np.float32)
    else:
        mask = np.clip((cutoff + feather * 0.5 - proj) / feather, 0.0, 1.0)
    arr[:, :, 3] = np.clip(arr[:, :, 3] * mask, 0.0, 255.0)
    return Image.fromarray(np.rint(arr).astype(np.uint8), mode="RGBA")


@dataclass(frozen=True)
class CanvasMapping:
    """Forward map from normalized active-rect coordinates to canvas edge coordinates."""

    sx: float
    sy: float
    tx: float
    ty: float

    def point(self, uv):
        u, v = _pair(uv)
        return self.tx + self.sx * u, self.ty + self.sy * v

    def resized(self, ratio):
        x, y = _positive(ratio)
        return CanvasMapping(self.sx * x, self.sy * y, self.tx * x, self.ty * y)

    def draw_layer(self, image, size, rotation_deg: float = 0.0, pivot_xy: tuple[float, float] | None = None):
        from PIL import Image

        premultiplied = image.convert("RGBA").convert("RGBa")
        dx, dy = image.width / self.sx, image.height / self.sy
        if abs(float(rotation_deg)) <= 1e-6:
            coeffs = (dx, 0.0, -self.tx * dx, 0.0, dy, -self.ty * dy)
        else:
            px, py = pivot_xy if pivot_xy is not None else (size[0] * 0.5, size[1] * 0.5)
            rad = math.radians(float(rotation_deg))
            c, s = math.cos(rad), math.sin(rad)
            a = c * dx
            b = s * dx
            c_t = (px - c * px - s * py - self.tx) * dx
            d = -s * dy
            e = c * dy
            f_t = (py + s * px - c * py - self.ty) * dy
            coeffs = (a, b, c_t, d, e, f_t)

        return premultiplied.transform(
            size,
            Image.Transform.AFFINE,
            coeffs,
            resample=Image.Resampling.BILINEAR,
        ).convert("RGBA")


def _resolve_pivot(plan: dict, pivot_spec) -> tuple[float, float]:
    if pivot_spec is None:
        return (0.5, 0.5)
    if isinstance(pivot_spec, str):
        return _pair(plan["anchors"][pivot_spec])
    return _pair(pivot_spec)


def canvas_mapping(plan, canvas, framing=None, layer=None):
    """Compose the active rect, shot framing, and the current layer's absolute pose."""
    if framing is None:
        framing = plan.get("motion_draft", {}).get("framing", plan.get("framing", {}))
    if not isinstance(framing, dict) or framing.keys() - {"crop", "scale", "offset"}:
        raise ValueError("Framing supports only crop, scale and offset")
    layer = layer or {}
    x0, y0, x1, y1 = _rect(plan["source"]["active_rect_px"])
    left, top, right, bottom = _rect(framing.get("crop", (x0, y0, x1, y1)))
    width, height = _canvas_size(canvas)
    sx, sy = _positive(framing.get("scale", 1))
    sx *= width / (right - left)
    sy *= height / (bottom - top)
    dx, dy = _pair(framing.get("offset", (0, 0)))
    frame = CanvasMapping((x1 - x0) * sx, (y1 - y0) * sy, dx + (x0 - left) * sx, dy + (y0 - top) * sy)
    pivot = _resolve_pivot(plan, layer.get("pivot"))
    px, py = frame.point(pivot)
    lx, ly = _positive(layer.get("scale", 1))
    ox, oy = _pair(layer.get("offset", (0, 0)))
    return CanvasMapping(frame.sx * lx, frame.sy * ly, px + (frame.tx - px) * lx + ox, py + (frame.ty - py) * ly + oy)


def _layer_canvas_mapping(plan, canvas, layer=None):
    """Map a layer raster onto the delivery canvas.

    When motion_draft.layer_space == 'canvas', layer PNGs are already rendered in
    delivery coordinates (no second framing crop), while named pivots still map
    through plan.framing to the reframed anchor positions.
    """
    layer = layer or {}
    if str(plan.get("motion_draft", {}).get("layer_space", "source")).strip().lower() != "canvas":
        return canvas_mapping(plan, canvas, layer=layer)
    width, height = _canvas_size(canvas)
    frame = canvas_mapping(plan, (width, height), layer={})
    pivot = _resolve_pivot(plan, layer.get("pivot"))
    px, py = frame.point(pivot)
    lx, ly = _positive(layer.get("scale", 1))
    ox, oy = _pair(layer.get("offset", (0, 0)))
    return CanvasMapping(width * lx, height * ly, px * (1.0 - lx) + ox, py * (1.0 - ly) + oy)


def framed_mapping(plan, output_size, layer=None):
    """Use the design canvas for pixel offsets, then scale to the requested raster."""
    canvas = plan.get("motion_draft", {}).get("canvas", plan.get("canvas", plan.get("target_size")))
    w, h = _canvas_size(canvas or output_size)
    mapping = canvas_mapping(plan, (w, h), layer=layer)
    ow, oh = _canvas_size(output_size)
    return mapping.resized((ow / w, oh / h))


def _pivot_canvas_xy(plan: dict, canvas: tuple[float, float], pose: dict) -> tuple[float, float]:
    framing = plan.get("motion_draft", {}).get("framing", plan.get("framing", {}))
    base_map = canvas_mapping(plan, canvas, framing=framing, layer={})
    pivot_uv = _resolve_pivot(plan, pose.get("pivot"))
    px, py = base_map.point(pivot_uv)
    ox, oy = _pair(pose.get("offset", (0.0, 0.0)))
    return px + ox, py + oy


def camera_world_point(scene, xy, canvas, depth=1.0):
    """Unproject a canvas edge coordinate onto a plane at positive camera-local depth."""
    from mathutils import Vector

    cam = scene.camera
    if cam is None or cam.data.type not in ("ORTHO", "PERSP"):
        raise ValueError("an orthographic or perspective camera is required")
    if not math.isfinite(depth) or depth <= 0:
        raise ValueError("depth must be positive and finite")
    x, y = _pair(xy)
    w, h = _canvas_size(canvas)
    corners = cam.data.view_frame(scene=scene)
    if cam.data.type == "PERSP":
        corners = [p * (-depth / p.z) for p in corners]
    left, right = min(p.x for p in corners), max(p.x for p in corners)
    bottom, top = min(p.y for p in corners), max(p.y for p in corners)
    return cam.matrix_world.normalized() @ Vector((
        left + (right - left) * x / w, top - (top - bottom) * y / h, -depth,
    ))


def _interp_wipe(w0: dict | None, w1: dict | None, u: float) -> dict | None:
    if w0 is None and w1 is None:
        return None
    base = dict(w1 or w0)
    p0 = float(w0.get("progress", 1.0)) if w0 is not None else 1.0
    p1 = float(w1.get("progress", 1.0)) if w1 is not None else 1.0
    f0 = float(w0.get("feather_px", base.get("feather_px", 4.0))) if w0 is not None else float(base.get("feather_px", 4.0))
    f1 = float(w1.get("feather_px", base.get("feather_px", 4.0))) if w1 is not None else float(base.get("feather_px", 4.0))
    base["progress"] = p0 + (p1 - p0) * u
    base["feather_px"] = f0 + (f1 - f0) * u
    return base


def _eval_track_pose(track: dict, frame: int, default_opacity: float = 1.0) -> dict:
    keyframes = sorted(track.get("keyframes", []), key=lambda k: int(k["frame"]))
    pivot = track.get("pivot")
    blend_mode = normalize_blend_mode(track.get("blend_mode", "normal"))
    base_op = max(0.0, min(1.0, float(track.get("opacity", default_opacity))))
    if not keyframes:
        return {
            "offset": [0.0, 0.0],
            "scale": [1.0, 1.0],
            "rotation_deg": 0.0,
            "opacity": base_op,
            "wipe": None,
            "blend_mode": blend_mode,
            "ease": "linear",
            **({"pivot": pivot} if pivot is not None else {}),
        }

    def _norm_kf(kf: dict) -> dict:
        ox, oy = _pair(kf.get("offset", (0.0, 0.0)))
        sx, sy = _positive(kf.get("scale", 1.0))
        return {
            "frame": int(kf["frame"]),
            "offset": [ox, oy],
            "scale": [sx, sy],
            "rotation_deg": float(kf.get("rotation_deg", 0.0)),
            "opacity": max(0.0, min(1.0, float(kf.get("opacity", base_op)))),
            "wipe": dict(kf["wipe"]) if kf.get("wipe") is not None else None,
            "ease": kf.get("ease", "asymmetric_s"),
            "blend_mode": normalize_blend_mode(kf.get("blend_mode", blend_mode)),
            "pivot": kf.get("pivot", pivot),
        }

    kfs = [_norm_kf(k) for k in keyframes]
    if frame <= kfs[0]["frame"]:
        out = dict(kfs[0])
        out.pop("frame", None)
        if out.get("pivot") is None:
            out.pop("pivot", None)
        return out
    if frame >= kfs[-1]["frame"]:
        out = dict(kfs[-1])
        out.pop("frame", None)
        if out.get("pivot") is None:
            out.pop("pivot", None)
        return out

    for a, b in zip(kfs[:-1], kfs[1:]):
        if a["frame"] <= frame <= b["frame"]:
            span = max(1, b["frame"] - a["frame"])
            raw_t = (frame - a["frame"]) / span
            ease_name = b.get("ease") or a.get("ease") or "asymmetric_s"
            u = eval_ease(ease_name, raw_t)
            out = {
                "offset": [
                    a["offset"][0] + (b["offset"][0] - a["offset"][0]) * u,
                    a["offset"][1] + (b["offset"][1] - a["offset"][1]) * u,
                ],
                "scale": [
                    a["scale"][0] + (b["scale"][0] - a["scale"][0]) * u,
                    a["scale"][1] + (b["scale"][1] - a["scale"][1]) * u,
                ],
                "rotation_deg": a["rotation_deg"] + (b["rotation_deg"] - a["rotation_deg"]) * u,
                "opacity": a["opacity"] + (b["opacity"] - a["opacity"]) * u,
                "wipe": _interp_wipe(a["wipe"], b["wipe"], u),
                "blend_mode": b["blend_mode"],
                "ease": ease_name,
            }
            piv = b["pivot"] if b["pivot"] is not None else a["pivot"]
            if piv is not None:
                out["pivot"] = piv
            return out
    return kfs[-1]


def _transform_bbox(bbox_uv: tuple[float, float, float, float], mapping: CanvasMapping,
                    rotation_deg: float, pivot_xy: tuple[float, float]) -> list[float]:
    u0, v0, u1, v1 = bbox_uv
    corners = [mapping.point((u0, v0)), mapping.point((u1, v0)),
               mapping.point((u1, v1)), mapping.point((u0, v1))]
    if abs(rotation_deg) > 1e-6:
        px, py = pivot_xy
        rad = math.radians(rotation_deg)
        c, s = math.cos(rad), math.sin(rad)
        rotated = []
        for x, y in corners:
            dx, dy = x - px, y - py
            rotated.append((px + c * dx - s * dy, py + s * dx + c * dy))
        corners = rotated
    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]
    return [round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2)]


def _sort_entries(raw: list[dict]) -> list[dict]:
    if not any("z_order" in row for row in raw):
        return list(raw)
    indexed = list(enumerate(raw))
    indexed.sort(key=lambda pair: (float(pair[1].get("z_order", pair[0])), pair[0]))
    return [row for _, row in indexed]


def _load_draft_layers(plan: dict, base_dir: Path) -> tuple[dict, dict]:
    from PIL import Image

    draft = plan.get("motion_draft", {})
    rect = _rect(plan["source"]["active_rect_px"])
    layers = {}
    meta = {}
    if "layers" in draft:
        for entry in _sort_entries(draft["layers"]):
            lid = entry["id"]
            if lid in layers:
                raise ValueError("duplicate draft layer id")
            with Image.open(base_dir / entry["path"]) as im:
                rgba = im.convert("RGBA")
                layers[lid] = rgba
                bbox = rgba.getchannel("A").getbbox()
                op = max(0.0, min(1.0, float(entry.get("opacity", 1.0))))
                meta[lid] = {
                    "uv_bbox": (bbox[0] / rgba.width, bbox[1] / rgba.height,
                                bbox[2] / rgba.width, bbox[3] / rgba.height) if bbox else None,
                    "blend_mode": normalize_blend_mode(entry.get("blend_mode", "normal")),
                    "opacity": op,
                }
    else:
        with Image.open(base_dir / plan["source"]["path"]) as im:
            cropped = im.crop(rect).convert("RGBA")
            layers["source"] = cropped
            meta["source"] = {"uv_bbox": (0.0, 0.0, 1.0, 1.0), "blend_mode": "normal", "opacity": 1.0}
    if not layers:
        raise ValueError("draft needs at least one layer")
    return layers, meta


def _resolve_group_tracks(tracks: dict, groups: dict, layer_ids: list[str]) -> dict:
    """Resolve rigid group coupling: members without individual tracks inherit their group's track."""
    resolved = {}
    layer_set = set(layer_ids)
    # Allow group names as track keys when declared in groups.
    unknown = set(tracks.keys()) - layer_set - set(groups.keys())
    if unknown:
        raise ValueError(f"unknown layer in tracks: {sorted(unknown)}")

    member_to_group = {}
    for gname, members in groups.items():
        if not isinstance(members, (list, tuple)) or not members:
            raise ValueError(f"group {gname!r} must list member layer ids")
        for mid in members:
            if mid not in layer_set:
                raise ValueError(f"unknown layer {mid!r} in group {gname!r}")
            if mid in member_to_group:
                raise ValueError(f"layer {mid!r} appears in multiple groups")
            member_to_group[mid] = gname

    for gname, members in groups.items():
        g_track = tracks.get(gname)
        explicit = [m for m in members if m in tracks]
        if g_track is not None:
            leader = g_track
        elif len(explicit) == 1:
            leader = tracks[explicit[0]]
        elif len(explicit) > 1:
            # Verify rigid coupling when multiple members declare tracks explicitly.
            ref = tracks[explicit[0]]
            for other in explicit[1:]:
                if tracks[other].get("pivot") != ref.get("pivot") or tracks[other].get("keyframes") != ref.get("keyframes"):
                    raise ValueError(f"rigid group {gname!r} members {explicit[0]!r} and {other!r} have mismatched transforms")
            leader = ref
        else:
            leader = {}
        for mid in members:
            merged = dict(leader)
            if mid in tracks:
                for k in ("blend_mode", "opacity"):
                    if k in tracks[mid]:
                        merged[k] = tracks[mid][k]
            resolved[mid] = merged

    for lid in layer_ids:
        if lid not in resolved:
            resolved[lid] = dict(tracks.get(lid, {}))
    return resolved


def evaluate_motion_draft(plan: dict, base_dir: Path | None = None) -> dict:
    """Evaluate a plan.json['motion_draft'] across all frames (tracks or legacy 3-state)."""
    draft = plan.get("motion_draft", {})
    rect = _rect(plan["source"]["active_rect_px"])
    canvas = draft.get("canvas", plan.get("canvas", plan.get("target_size")))
    if canvas is None:
        canvas = (rect[2] - rect[0], rect[3] - rect[1])
    w, h = _canvas_size(canvas)

    layer_meta = {}
    if base_dir is not None:
        _, layer_meta = _load_draft_layers(plan, base_dir)
    elif "layers" in draft:
        for entry in _sort_entries(draft["layers"]):
            layer_meta[entry["id"]] = {
                "uv_bbox": None,
                "blend_mode": normalize_blend_mode(entry.get("blend_mode", "normal")),
                "opacity": max(0.0, min(1.0, float(entry.get("opacity", 1.0)))),
            }
    else:
        layer_meta["source"] = {"uv_bbox": (0.0, 0.0, 1.0, 1.0), "blend_mode": "normal", "opacity": 1.0}

    layer_ids = list(layer_meta.keys())
    groups = dict(draft.get("groups", {}))

    if "tracks" in draft and draft["tracks"]:
        resolved_tracks = _resolve_group_tracks(draft["tracks"], groups, layer_ids)
        fps = int(draft.get("fps", 30))
        if fps <= 0:
            raise ValueError("fps must be positive")
        max_kf = max(
            (int(kf["frame"]) for t in resolved_tracks.values() for kf in t.get("keyframes", [])),
            default=41,
        )
        duration = int(draft.get("duration_frames", max_kf + 1))
        if duration < 3:
            raise ValueError("duration_frames must be >= 3")
        default_hold = [max(1, duration // 3), max(2, (2 * duration) // 3)]
        hold_range = list(draft.get("hold_range", default_hold))
        if len(hold_range) != 2 or not (0 <= int(hold_range[0]) <= int(hold_range[1]) < duration):
            raise ValueError(f"hold_range {hold_range!r} out of [0, {duration - 1}]")
        samples = dict(draft.get("sample_frames", {
            "entry": min(max(0, int(hold_range[0]) // 2), duration - 1),
            "hold": min(max(0, (int(hold_range[0]) + int(hold_range[1])) // 2), duration - 1),
            "exit": min(max(0, (int(hold_range[1]) + duration - 1) // 2), duration - 1),
        }))
        for state in ("entry", "hold", "exit"):
            if state not in samples:
                raise ValueError(f"sample_frames missing {state!r}")
            idx = int(samples[state])
            if not (0 <= idx < duration):
                raise ValueError(f"sample_frames.{state}={idx} out of [0, {duration - 1}]")
            samples[state] = idx
        frames_out = []
        for f in range(duration):
            poses = {}
            for lid in layer_ids:
                track = dict(resolved_tracks.get(lid, {}))
                if "blend_mode" not in track:
                    track["blend_mode"] = layer_meta[lid]["blend_mode"]
                pose = _eval_track_pose(track, f, default_opacity=layer_meta[lid]["opacity"])
                uv_bbox = layer_meta[lid].get("uv_bbox")
                if uv_bbox is not None:
                    mapping = _layer_canvas_mapping(plan, (w, h), layer=pose)
                    piv_xy = _pivot_canvas_xy(plan, (w, h), pose)
                    pose["canvas_bbox"] = _transform_bbox(uv_bbox, mapping, pose["rotation_deg"], piv_xy)
                poses[lid] = pose
            frames_out.append({"frame": f, "layers": poses})
        return {
            "source_mode": "tracks",
            "fps": fps,
            "duration_frames": duration,
            "canvas": [int(round(w)), int(round(h))],
            "hold_range": [int(hold_range[0]), int(hold_range[1])],
            "sample_frames": samples,
            "groups": groups,
            "frames": frames_out,
        }

    # Legacy 3-state mode
    states = draft.get("states", {})
    state_names = ("entry", "hold", "exit")
    frames_out = []
    for idx, state in enumerate(state_names):
        raw_poses = states.get(state)
        if raw_poses is not None and raw_poses.keys() - set(layer_ids):
            raise ValueError(f"unknown layer in {state}")
        poses = {}
        for lid in layer_ids:
            raw = raw_poses.get(lid, {}) if raw_poses is not None else {"offset": ((idx - 1) * 0.22 * w, 0.0)}
            ox, oy = _pair(raw.get("offset", (0.0, 0.0)))
            sx, sy = _positive(raw.get("scale", 1.0))
            pose = {
                "offset": [ox, oy],
                "scale": [sx, sy],
                "rotation_deg": float(raw.get("rotation_deg", 0.0)),
                "opacity": max(0.0, min(1.0, float(raw.get("opacity", layer_meta[lid]["opacity"])))),
                "wipe": dict(raw["wipe"]) if raw.get("wipe") is not None else None,
                "blend_mode": normalize_blend_mode(raw.get("blend_mode", layer_meta[lid]["blend_mode"])),
                "ease": raw.get("ease", "linear"),
            }
            if "pivot" in raw:
                pose["pivot"] = raw["pivot"]
            uv_bbox = layer_meta[lid].get("uv_bbox")
            if uv_bbox is not None:
                mapping = canvas_mapping(plan, (w, h), layer=pose)
                piv_xy = _pivot_canvas_xy(plan, (w, h), pose)
                pose["canvas_bbox"] = _transform_bbox(uv_bbox, mapping, pose["rotation_deg"], piv_xy)
            poses[lid] = pose
        frames_out.append({"frame": idx, "state": state, "layers": poses})
    return {
        "source_mode": "states",
        "fps": int(draft.get("fps", 30)),
        "duration_frames": 3,
        "canvas": [int(round(w)), int(round(h))],
        "hold_range": [1, 1],
        "sample_frames": {"entry": 0, "hold": 1, "exit": 2},
        "groups": groups,
        "frames": frames_out,
    }


def _render_frame(plan: dict, layers: dict, poses: dict, canvas_wh: tuple[float, float],
                  out_size: tuple[int, int], bg_color: str = "#242830"):
    from PIL import Image

    w, h = canvas_wh
    rx, ry = out_size[0] / w, out_size[1] / h
    bg = np.asarray(Image.new("RGBA", out_size, bg_color), dtype=np.uint8)
    buf = _blend_premul(None, bg, "normal", 1.0)
    for name, im in layers.items():
        pose = poses.get(name, {})
        opacity = float(pose.get("opacity", 1.0))
        if opacity <= 0.0:
            continue
        mapping = _layer_canvas_mapping(plan, (w, h), pose).resized((rx, ry))
        rot = float(pose.get("rotation_deg", 0.0))
        piv_xy = None
        if abs(rot) > 1e-6:
            cx, cy = _pivot_canvas_xy(plan, (w, h), pose)
            piv_xy = (cx * rx, cy * ry)
        warped = mapping.draw_layer(im, out_size, rotation_deg=rot, pivot_xy=piv_xy)
        wipe = pose.get("wipe")
        if wipe:
            scaled_wipe = dict(wipe)
            if "feather_px" in scaled_wipe:
                scaled_wipe["feather_px"] = float(scaled_wipe["feather_px"]) * min(rx, ry)
            warped = apply_wipe(warped, scaled_wipe)
        blend = pose.get("blend_mode", "normal")
        buf = _blend_premul(buf, np.asarray(warped, dtype=np.uint8), blend, opacity)
    return Image.fromarray(_pack_straight(buf), mode="RGBA")


def write_draft(plan_path, output, width=480):
    """Write the 3-panel (entry / hold / exit) storyboard PNG."""
    from PIL import Image, ImageDraw

    plan_path = Path(plan_path)
    plan = json.loads(plan_path.read_text(encoding="utf-8-sig"))
    evaluated = evaluate_motion_draft(plan, base_dir=plan_path.parent)
    w, h = evaluated["canvas"]
    if width < 1:
        raise ValueError("preview width must be positive")
    size = (width, max(1, round(width * h / w)))
    layers, _ = _load_draft_layers(plan, plan_path.parent)

    sheet = Image.new("RGB", (3 * size[0], size[1] + 22), "#242830")
    draw = ImageDraw.Draw(sheet)
    samples = evaluated["sample_frames"]
    frames_by_idx = {row["frame"]: row["layers"] for row in evaluated["frames"]}

    for i, state in enumerate(("entry", "hold", "exit")):
        fidx = int(samples[state])
        poses = frames_by_idx[fidx]
        panel = _render_frame(plan, layers, poses, (w, h), size)
        sheet.paste(panel.convert("RGB"), (i * width, 0))
        label = f"{state} (f{fidx})" if evaluated["source_mode"] == "tracks" else state
        draw.text((i * width + 4, size[1] + 3), label, fill="white")
    out_p = Path(output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_p, format="PNG")
    return evaluated


def _encode_h264(frames_rgb: list[np.ndarray], video_out: Path, fps: float) -> bool:
    import shutil
    import subprocess
    import sys

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        studio_root = Path(__file__).resolve().parent.parent
        for cand in (studio_root / "vendor", studio_root.parent):
            if (cand / "blender2dkits").is_dir() and str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
        try:
            import blender2dkits.check as bcheck
            ffmpeg = bcheck.find_ffmpeg()
        except Exception:
            ffmpeg = None
    if not ffmpeg:
        return False
    h, w = frames_rgb[0].shape[:2]
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-movflags", "+faststart",
        str(video_out),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            for frame_rgb in frames_rgb:
                proc.stdin.write(np.ascontiguousarray(frame_rgb, dtype=np.uint8).tobytes())
            proc.stdin.close()
            stderr = proc.stderr.read()
            proc.stderr.close()
            return proc.wait() == 0 and video_out.is_file() and video_out.stat().st_size > 0 and not stderr
        except OSError:
            proc.kill()
            return False


def write_motion_preview(plan_path, video_out, width=960, eval_dump=None):
    """Render a timed MP4 preview directly from the shared motion_draft evaluator."""
    import cv2

    plan_path = Path(plan_path)
    plan = json.loads(plan_path.read_text(encoding="utf-8-sig"))
    evaluated = evaluate_motion_draft(plan, base_dir=plan_path.parent)
    w, h = evaluated["canvas"]
    out_w = int(width)
    out_h = max(2, round(out_w * h / w))
    out_w += out_w % 2
    out_h += out_h % 2
    layers, _ = _load_draft_layers(plan, plan_path.parent)

    video_out = Path(video_out)
    video_out.parent.mkdir(parents=True, exist_ok=True)
    fps = float(evaluated["fps"])

    rendered_rgb = []
    for row in evaluated["frames"]:
        panel = _render_frame(plan, layers, row["layers"], (w, h), (out_w, out_h))
        rendered_rgb.append(np.asarray(panel.convert("RGB")))

    if not _encode_h264(rendered_rgb, video_out, fps):
        writer = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
        if not writer.isOpened():
            raise RuntimeError(f"Could not open VideoWriter for {video_out}")
        try:
            for frame_rgb in rendered_rgb:
                writer.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()

    if eval_dump is not None:
        dump_p = Path(eval_dump)
        dump_p.parent.mkdir(parents=True, exist_ok=True)
        dump_p.write_text(json.dumps(evaluated, indent=2, ensure_ascii=False), encoding="utf-8")
    return evaluated


def _fit_panel(im, target_size: tuple[int, int]):
    from PIL import Image

    tw, th = target_size
    src_ar = im.width / max(1, im.height)
    dst_ar = tw / max(1, th)
    if abs(src_ar - dst_ar) <= 0.03 * dst_ar:
        return im.resize((tw, th), Image.Resampling.LANCZOS)
    scale = min(tw / im.width, th / im.height)
    nw, nh = max(1, round(im.width * scale)), max(1, round(im.height * scale))
    resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (tw, th), (18, 21, 30))
    canvas.paste(resized, ((tw - nw) // 2, (th - nh) // 2))
    return canvas


def write_draft_vs_hero(draft_path, hero_path, out_path, plan_path=None, panel_width=720):
    """Build an equal-scale Chosen Draft vs Hero strip with true 1:1 native hero focal crop."""
    from PIL import Image, ImageDraw

    with Image.open(draft_path) as d_im:
        draft_rgb = d_im.convert("RGB")
    with Image.open(hero_path) as h_im:
        hero_rgb = h_im.convert("RGB")

    hw, hh = hero_rgb.size
    pw = max(240, int(panel_width))
    ph = max(120, round(pw * hh / hw))
    pad, label_h = 12, 26

    draft_eq = _fit_panel(draft_rgb, (pw, ph))
    hero_eq = hero_rgb.resize((pw, ph), Image.Resampling.LANCZOS)

    cx, cy = hw // 2, hh // 2
    if plan_path is not None and Path(plan_path).is_file():
        plan = json.loads(Path(plan_path).read_text(encoding="utf-8-sig"))
        anchors = plan.get("anchors") or {}
        for key in ("blade_root", "grip", "head_center"):
            if key in anchors:
                try:
                    m = framed_mapping(plan, (hw, hh))
                    px, py = m.point(anchors[key])
                    if 0 <= px < hw and 0 <= py < hh:
                        cx, cy = int(round(px)), int(round(py))
                        break
                except (KeyError, TypeError, ValueError):
                    pass

    # True 1:1 native hero pixel crop (never upscaled).
    crop_w = min(pw, hw)
    crop_h = min(ph, hh, 360)
    x0 = max(0, min(hw - crop_w, cx - crop_w // 2))
    y0 = max(0, min(hh - crop_h, cy - crop_h // 2))
    box = (x0, y0, x0 + crop_w, y0 + crop_h)

    hero_native_crop = hero_rgb.crop(box)
    draft_full = _fit_panel(draft_rgb, (hw, hh))
    draft_matched_crop = draft_full.crop(box)

    total_w = pw * 2 + pad * 3
    total_h = label_h + ph + pad + label_h + crop_h + pad * 2
    sheet = Image.new("RGB", (total_w, total_h), (18, 21, 30))
    draw = ImageDraw.Draw(sheet)

    draw.text((pad, pad // 2), "CHOSEN DRAFT (equal scale)", fill=(235, 240, 250))
    draw.text((pw + pad * 2, pad // 2), "HERO (equal scale)", fill=(235, 240, 250))
    sheet.paste(draft_eq, (pad, label_h))
    sheet.paste(hero_eq, (pw + pad * 2, label_h))

    row2_y = label_h + ph + pad
    draw.text((pad, row2_y), f"DRAFT MATCHED CROP {box[0]},{box[1]} ({crop_w}x{crop_h})", fill=(235, 240, 250))
    draw.text((pw + pad * 2, row2_y), f"HERO 1:1 NATIVE CROP {box[0]},{box[1]} ({crop_w}x{crop_h})", fill=(235, 240, 250))
    sheet.paste(draft_matched_crop, (pad + (pw - crop_w) // 2, row2_y + label_h))
    sheet.paste(hero_native_crop, (pw + pad * 2 + (pw - crop_w) // 2, row2_y + label_h))

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_p, quality=92)
    return out_p


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, nargs="?", help="Path to plan.json")
    parser.add_argument("output", type=Path, nargs="?", help="Output 3-state storyboard PNG")
    parser.add_argument("--width", type=int, default=480, help="pixel width of one storyboard panel")
    parser.add_argument("--video", type=Path, default=None, help="Optional timed MP4 preview output")
    parser.add_argument("--video-width", type=int, default=960, help="pixel width of timed MP4 preview")
    parser.add_argument("--eval-dump", type=Path, default=None, help="Optional JSON dump of per-frame evaluated poses")
    parser.add_argument(
        "--compare-draft",
        nargs=3,
        metavar=("DRAFT", "HERO", "OUT"),
        default=None,
        help="Generate an equal-scale Chosen Draft vs Hero comparison strip (true 1:1 native hero crop)",
    )
    parser.add_argument("--compare-plan", type=Path, default=None, help="Optional plan.json for focal crop anchor")
    args = parser.parse_args()

    if args.compare_draft:
        write_draft_vs_hero(args.compare_draft[0], args.compare_draft[1], args.compare_draft[2],
                            plan_path=args.compare_plan or args.plan)
    elif args.plan and args.output:
        evaluated = write_draft(args.plan, args.output, args.width)
        if args.video:
            write_motion_preview(args.plan, args.video, width=args.video_width, eval_dump=args.eval_dump)
        elif args.eval_dump:
            args.eval_dump.parent.mkdir(parents=True, exist_ok=True)
            args.eval_dump.write_text(json.dumps(evaluated, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        parser.error("Provide <plan> <output> or --compare-draft DRAFT HERO OUT")
