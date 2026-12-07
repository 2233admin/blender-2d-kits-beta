"""Measure static engineering defects and write pixel evidence for human review."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from functools import cached_property
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.request import url2pathname

# Blender executes the font worker in its own Python, without studio image dependencies.
_WORKER = (sys.argv[-3] if __name__ == "__main__" and sys.argv[-4:-3] == ["--"]
           and sys.argv[-3] in ("--inspect-fonts", "--inspect-copy", "--inspect-native") else None)
if not _WORKER:
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    if __package__:
        from .motion_draft_helper import framed_mapping
    else:
        from motion_draft_helper import framed_mapping
    import blender2dkits.check as check
    from blender2dkits.workflows.oneshot_cutin.spec import (
        layered_blend_mode, validate_layer_manifest, validate_plan_facts,
    )

STUDIO_ROOT = Path(__file__).resolve().parent.parent
LEGACY_ORDER = (
    "bg_base",
    "bg_depth_or_graphic",
    "bg_giant_type",
    "offset_silhouette",
    "operator",
    "weapon",
    "hand_front",
    "fg_particles",
    "fg_title_microhud",  # Flat title and shot metadata anchored to the layout's geometric guides.
)
SUBJECT_LAYERS = ("operator", "weapon", "hand_front")
TEXT_ROLES = {"text", "title", "typography", "bg_giant_type", "fg_title_microhud", "baked_text"}


CLEAN = "checked_clean"
DEFECT = "defect_found"
UNKNOWN = "insufficient_evidence"
NA = "not_applicable"


def finding(name, status, evidence, readings=None, required=None):
    if required is None:
        required = status != NA
    return dict(id=name, status=status, required=required, evidence=evidence,
                readings={} if readings is None else readings)


def _read_json(path):
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return value


def _resolve_path(raw, search_dirs):
    path = Path(raw)
    if path.is_absolute():
        return path
    return next((base / path for base in search_dirs if (base / path).is_file()),
                search_dirs[0] / path)


def _layer_entries(manifest):
    if manifest.get("manifest_version", 1) == 2:
        return sorted(manifest["layers"], key=lambda row: row["z_order"])
    layers = manifest.get("layers", manifest)
    entries = []
    for i, name in enumerate(LEGACY_ORDER):
        item = layers.get(name, {})
        meta = item if isinstance(item, dict) else {"path": item}
        entries.append(dict(meta, id=name, path=meta.get("path") or meta.get("file"),
                            role=name, z_order=meta.get("z", i)))
    return sorted(entries, key=lambda row: row["z_order"])


def _load_rgba(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image.convert("RGBA"))


def _check_edge_halo(rgba: np.ndarray, max_p90: float, max_gt25_pct: float) -> dict:
    """Compare transition RGB with the nearest eroded opaque pixel in straight RGBA."""
    alpha_f = rgba[:, :, 3].astype(np.float32) / 255.0
    semi = (alpha_f > 0.03) & (alpha_f < 0.88)
    core = cv2.erode((alpha_f >= 0.98).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    delta = np.empty(0, dtype=np.float32)
    if semi.any() and core.any():
        _, labels = cv2.distanceTransformWithLabels(
            (~core).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE,
            labelType=cv2.DIST_LABEL_PIXEL,
        )
        weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        rgb = rgba[:, :, :3]
        core_luma = np.empty(int(labels.max()) + 1, dtype=np.float32)
        core_luma[labels[core]] = rgb[core] @ weights
        nearest = core_luma[labels[semi]]
        dark = nearest < 85.0
        delta = (rgb[semi] @ weights - nearest)[dark]

    stats = {"n_dark_edge": int(delta.size), "transition_px": int(semi.sum()),
             "opaque_core_px": int(core.sum())}
    if not np.any((rgba[:, :, 3] > 0) & (rgba[:, :, 3] < 255)) and alpha_f.any():
        return dict(stats, status=NA, reason="binary alpha")
    if delta.size < 16:
        return dict(stats, status=UNKNOWN, reason="fewer than 16 measurable dark-edge pixels")
    p90 = float(np.percentile(delta, 90))
    pct = 100.0 * float((delta > 25.0).mean())
    return dict(stats, status=DEFECT if p90 > max_p90 or pct > max_gt25_pct else CLEAN,
                p90_delta=p90, gt25_pct=pct, mean_delta=float(delta.mean()))


def _solid_rim_bleed(rgba, source, coverage=None):
    """Use local, registered colour witnesses on either side of the opaque perimeter."""
    x, y, w, h = cv2.boundingRect(rgba[:, :, 3])
    if not w or source is None or source.shape[:2] != rgba.shape[:2]:
        return dict(status=UNKNOWN, reason="No registered background or empty matte")
    # Only local witnesses (within 18px) are eligible. Keep the transforms off the empty canvas.
    box = np.s_[max(0, y-20):y+h+20, max(0, x-20):x+w+20]
    rgb, alpha = rgba[box][:, :, :3], rgba[box][:, :, 3]
    opaque = alpha >= 240
    core = cv2.erode(opaque.astype(np.uint8), np.ones((13, 13), np.uint8)) != 0
    exterior = cv2.dilate((alpha > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0
    if coverage is not None:
        exterior &= coverage[box]
    ring = opaque & ~core
    if not (ring.any() and core.any() and exterior.any()):
        return dict(status=NA, reason="No opaque ring with interior and exterior witnesses")

    def nearest(mask, pixels):
        distance, label = cv2.distanceTransformWithLabels(
            (~mask).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        return pixels[mask][label[ring]-1].astype(np.float32), distance[ring]

    fg, to_core = nearest(core, rgb)
    bg, to_exterior = nearest(exterior, source[box])
    pixels = rgb[ring].astype(np.float32)
    d_fg = np.linalg.norm(pixels - fg, axis=1)
    d_bg = np.linalg.norm(pixels - bg, axis=1)
    luma = np.array([.2126, .7152, .0722], np.float32)
    local = (to_core <= 10) & (to_exterior <= 18)
    if not local.any():
        return dict(status=NA, reason="No local pairs of colour witnesses")
    hits = (local & (np.linalg.norm(fg-bg, axis=1) >= 30) & (d_bg < .55*d_fg) & (d_bg < 28)
            & (fg @ luma < 110) & ((bg-fg) @ luma > 20) & (np.ptp(bg, axis=1) >= 24))
    marks = np.zeros(ring.shape, np.uint8)
    marks[ring] = hits
    _, _, stats, _ = cv2.connectedComponentsWithStats(marks)
    largest = int(stats[1:, cv2.CC_STAT_AREA].max(initial=0))
    pct = 100 * float(hits.sum()) / int(ring.sum())
    return dict(status=DEFECT if pct >= 2 and largest >= 32 else CLEAN,
                ring_px=int(ring.sum()), matched_px=int(hits.sum()), matched_pct=pct,
                largest_connected_px=largest, min_pct=2, min_connected_px=32)


def _edge_result(subjects, matte_dir, args, native_ids=None, folders=("layers_4k", "layers"),
                 plan=None, source_info=(None, None)):
    plan = plan or {}
    source, native_size = source_info
    source_spec = plan.get("source")
    rect = source_spec.get("active_rect_px") if isinstance(source_spec, dict) else None
    groups = {}
    if subjects:
        groups["manifest"] = subjects
    if matte_dir is not None:
        summary_path = matte_dir / "matte_summary.json"
        summary = _read_json(summary_path) if summary_path.is_file() else {}
        rect = rect or summary.get("active_rect")
        native_size = native_size or tuple(summary.get("size_4k", ()))
        if source is None:
            if summary.get("image") and rect:
                source, _ = _source_crop(dict(source=dict(path=summary["image"], active_rect_px=rect)),
                                         None, [matte_dir, STUDIO_ROOT])
            crop = matte_dir / "source_active_crop.png"
            if source is None and crop.is_file():
                source, _ = _source_crop({}, crop, [])
        for folder in folders:
            paths = {name: matte_dir / folder / (name + ".png")
                     for name in (SUBJECT_LAYERS if native_ids is None else native_ids)}
            groups[folder] = {k: p for k, p in paths.items() if native_ids is not None or p.is_file()}
    readings = {}
    statuses = set()
    for group, layer_map in groups.items():
        readings[group] = {}
        for name, value in layer_map.items():
            try:
                if isinstance(value, Path):
                    with Image.open(value) as im:
                        if "A" not in im.getbands() and "transparency" not in im.info:
                            raise ValueError(f"No matte alpha in {value}")
                        rgba = np.array(im.convert("RGBA"))
                else:
                    rgba = value
                item = _check_edge_halo(rgba, args.max_halo_p90, args.max_halo_gt25_pct)
                layer, aligned, coverage = rgba, source, None
                if source is not None:
                    if group == "manifest":
                        aligned, _, coverage, _ = _align_source(plan, source, rgba.shape[1::-1])
                    else:
                        if group == "layers_4k" and rect and (not native_size or native_size == rgba.shape[1::-1]):
                            x0, y0, x1, y1 = rect
                            if (rgba.shape[1::-1] != (x1-x0, y1-y0) and
                                    0 <= x0 < x1 <= rgba.shape[1] and 0 <= y0 < y1 <= rgba.shape[0]):
                                layer = rgba[y0:y1, x0:x1]
                        if source.shape[:2] != layer.shape[:2]:
                            sh, sw = source.shape[:2]
                            h, w = layer.shape[:2]
                            aligned = (cv2.resize(source, (w, h), interpolation=cv2.INTER_LINEAR)
                                       if sw*h == sh*w else None)
                rim = _solid_rim_bleed(layer, aligned, coverage)
                item["solid_rim_bleed"] = rim
                if rim["status"] == DEFECT:
                    item.update(status=DEFECT, reason="solid_rim_bleed")
                elif item["status"] == NA and rim["status"] == CLEAN:
                    item.update(status=CLEAN, reason="Binary alpha, opaque perimeter checked")
            except (OSError, ValueError) as exc:
                item = dict(status=UNKNOWN, reason=str(exc))
            statuses.add(item["status"])
            readings[group][name] = item
    status = next((s for s in (DEFECT, UNKNOWN, CLEAN) if s in statuses), NA)
    if not statuses and matte_dir is not None:
        status = UNKNOWN
    return finding("edge_halo_guard", status, "Transition luma and source-registered opaque perimeter", readings)


def _find_blueprint(explicit: str | None, search_dirs: list[Path]) -> Path | None:
    if explicit:
        return Path(explicit).resolve()
    for d in search_dirs:
        for ext in ("jpg", "jpeg", "png", "webp"):
            cand = d / f"bbox_and_layout_plan.{ext}"
            if cand.is_file():
                return cand.resolve()
    return None


def _source_crop(plan, explicit, dirs):
    source = plan.get("source", {})
    raw = source.get("path") if isinstance(source, dict) else source
    raw = raw or plan.get("source_4k") or plan.get("source_frame")
    if not raw and not explicit:
        return None, None
    path = Path(explicit) if explicit else _resolve_path(raw, dirs)
    if not path.is_file():
        if explicit:
            raise FileNotFoundError(path)
        return None, None
    with Image.open(path) as image:
        full_size = None if explicit else image.size
        rect = (source.get("active_rect_px") if isinstance(source, dict) else None)
        rect = rect or plan.get("active_rect_4k") or plan.get("active_crop") or plan.get("active_rect")
        if rect and not explicit:
            x0, y0, x1, y1 = rect
            if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
                raise ValueError("Source crop outside source image")
            image = image.crop(rect)
        return np.array(image.convert("RGB")), full_size


def _check_layers_manifest(entries, base, hero_hw, default_min_area_pct, max_islands, max_island_area,
                           subject_ids):
    layer_stats = {}
    island_stats = {}
    loaded_layers: dict[str, np.ndarray] = {}
    failures = []
    h, w = hero_hw
    total_px = float(h * w)

    for meta in entries:
        name = meta["id"]
        p = base / meta["path"] if meta["path"] else None
        if p is None or not p.is_file():
            layer_stats[name] = {"exists": False, "path": str(p) if p else None, "ok": False}
            failures.append(f"manifest.missing.{name}")
            continue

        # RGB files represent fully opaque layers, including historical base plates.
        rgba = _load_rgba(p)
        if rgba.shape[:2] != hero_hw:
            layer_stats[name] = {
                "exists": True,
                "path": str(p),
                "size": [rgba.shape[1], rgba.shape[0]],
                "expected_size": [w, h],
                "ok": False,
            }
            failures.append(f"manifest.size_mismatch.{name}")
            continue

        loaded_layers[name] = rgba
        active_mask = rgba[:, :, 3] > 0

        active_px = int(active_mask.sum())
        area_pct = round(100.0 * active_px / total_px, 4)
        min_pct = float(meta.get("min_area_pct", default_min_area_pct))
        if not 0 <= min_pct <= 100:
            raise ValueError(f"Invalid min_area_pct for {name}")
        ok = bool(active_px and 100.0 * active_px / total_px >= min_pct)

        ys, xs = np.where(active_mask)
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if active_px else None
        layer_stats[name] = {
            "exists": True,
            "path": str(p),
            "active_px": active_px,
            "area_pct": area_pct,
            "min_area_pct": min_pct,
            "bbox": bbox,
            "ok": ok,
        }
        if not ok:
            failures.append(f"manifest.empty.{name}")

        if name in subject_ids:
            bin_mask = (rgba[:, :, 3] >= 16).astype(np.uint8)
            n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
            small = [
                {
                    "area": int(stats[i, cv2.CC_STAT_AREA]),
                    "box": [
                        int(stats[i, cv2.CC_STAT_LEFT]),
                        int(stats[i, cv2.CC_STAT_TOP]),
                        int(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH]),
                        int(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT]),
                    ],
                }
                for i in range(1, n_lbl)
                if stats[i, cv2.CC_STAT_AREA] <= max_island_area
            ]
            layer_ok = len(small) <= max_islands
            island_stats[name] = {
                "total_components": max(0, n_lbl - 1),
                "small_islands": len(small),
                "max_allowed": max_islands,
                "samples": small[:8],
                "ok": layer_ok,
            }
            if not layer_ok:
                failures.append(f"matte.islands.{name}")

    return layer_stats, island_stats, loaded_layers, failures


def _check_clean_plate(
    bg_rgba: np.ndarray,
    subjects: dict[str, np.ndarray],
    source_active: np.ndarray,
    min_mad: float,
    max_corr: float,
    source_coverage=None,
) -> tuple[dict, bool]:
    union = np.zeros(bg_rgba.shape[:2], dtype=np.uint8)
    for rgba in subjects.values():
        union |= (rgba[:, :, 3] > 128).astype(np.uint8)
    if not np.any(union):
        return {"error": "subject_masks_empty"}, False

    eroded = cv2.erode(union, np.ones((7, 7), np.uint8)) > 0
    core = eroded if int(eroded.sum()) >= 100 else (union > 0)
    if source_coverage is not None and not source_coverage[core].all():
        return {"error": "subject_core_outside_source",
                "uncovered_core_px": int((~source_coverage[core]).sum())}, False

    bg_f = bg_rgba[:, :, :3].astype(np.float32)
    src_f = source_active.astype(np.float32)
    mad = float(np.abs(bg_f[core] - src_f[core]).mean())

    weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    bg_g = (bg_f @ weights)[core]
    src_g = (src_f @ weights)[core]
    if float(np.std(bg_g)) < 1e-4 or float(np.std(src_g)) < 1e-4:
        corr = 0.0
    else:
        corr = float(np.corrcoef(bg_g, src_g)[0, 1])

    ok = (mad >= min_mad) and (corr <= max_corr)
    info = {
        "core_px": int(core.sum()),
        "subjects": list(subjects),
        "mad": round(mad, 3),
        "min_mad": min_mad,
        "luma_corr": round(corr, 4),
        "max_luma_corr": max_corr,
        "ok": ok,
    }
    return info, ok


def _check_letterbox_and_watermark(
    hero_rgb: np.ndarray,
    watermark_rois: list[list[int]] | None,
    max_black_rows: int = 8,
) -> tuple[dict, list[str]]:
    h, w = hero_rgb.shape[:2]
    gray = hero_rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    row_mean = gray.mean(axis=1)
    row_std = gray.std(axis=1)
    black_row = (row_mean < 6.0) & (row_std < 3.0)

    top_black = 0
    while top_black < h and black_row[top_black]:
        top_black += 1
    bot_black = 0
    while bot_black < h and black_row[h - 1 - bot_black]:
        bot_black += 1

    failures = []
    if top_black >= max_black_rows or bot_black >= max_black_rows:
        failures.append("guard.letterbox_bars")

    wm_results = []
    if watermark_rois:
        edges = cv2.Canny(gray.astype(np.uint8), 60, 160)
        for roi in watermark_rois:
            x0, y0, x1, y1 = [max(0, int(v)) for v in roi]
            x1, y1 = min(w, x1), min(h, y1)
            if x1 <= x0 or y1 <= y0:
                continue
            patch_e = edges[y0:y1, x0:x1]
            edge_pct = round(100.0 * float((patch_e > 0).mean()), 3)
            wm_results.append({"roi": [x0, y0, x1, y1], "edge_pct": edge_pct})

    info = {
        "canvas": [w, h],
        "top_black_rows": top_black,
        "bottom_black_rows": bot_black,
        "max_black_rows_allowed": max_black_rows - 1,
        "watermark_rois": wm_results,
        "ok": not failures,
    }
    return info, failures


def _check_weapon_truncation(
    layer_stats: dict,
    expected_weapon_bbox: list[int] | None,
    min_width_ratio: float = 0.80,
) -> tuple[dict | None, list[str]]:
    if not expected_weapon_bbox or "weapon" not in layer_stats:
        return None, []
    wb = layer_stats["weapon"].get("bbox")
    if not wb:
        return {"expected": expected_weapon_bbox, "got": None, "ok": False}, ["weapon.missing_bbox"]
    exp_w = max(1, expected_weapon_bbox[2] - expected_weapon_bbox[0])
    got_w = wb[2] - wb[0]
    ratio = round(got_w / exp_w, 4)
    ok = ratio >= min_width_ratio
    res = {"expected": expected_weapon_bbox, "got": wb, "width_ratio": ratio, "min_ratio": min_width_ratio, "ok": ok}
    return res, ([] if ok else ["weapon.truncated"])


def _blade_profile_path(spec, anchors, size):
    points = [anchors[p] if isinstance(p, str) else p for p in spec["centerline"]]
    root = anchors.get("blade_root")
    if root is not None:
        index = next((i for i, p in enumerate(points) if np.allclose(p, root)), None)
        if index is None:
            raise ValueError("blade_root must lie on the blade path")
        tip = anchors.get("blade_tip")
        if index == len(points)-1 or (tip is not None and
                any(np.allclose(p, tip) for p in points[:index])):
            points = points[:index+1][::-1]
        else:
            points = points[index:]
    points = np.asarray(points, dtype=float) * size
    positions, normals = [], []
    for start, end in zip(points[:-1], points[1:]):
        dx, dy = end-start
        length = math.hypot(dx, dy)
        if length < 1:
            continue
        t = np.arange(math.ceil(length)) / length
        positions.append(start + t[:, None] * (end-start))
        normals.append(np.tile(np.array([-dy, dx])/length, (len(t), 1)))
    if not positions or sum(map(len, positions)) < 16:
        raise ValueError("Blade too short for two shoulder measurements")
    return np.concatenate(positions), np.concatenate(normals)


def _blade_alpha_samples(layer, rect, native_size, xy, plan, delivery):
    if layer is None or layer.ndim != 3 or layer.shape[2] != 4:
        raise ValueError("Registered RGBA weapon and occluder layers required")
    active = None if delivery else _native_crop(layer, rect, native_size)
    if active is not None:
        layer = active
        mapped = xy
    else:
        # A delivery layer lives on the framed canvas, including its crop and
        # offsets. Register sample centers instead of stretching its bbox.
        canvas = plan.get("canvas") or {}
        canvas_size = ((canvas.get("width"), canvas.get("height")) if isinstance(canvas, dict)
                       else tuple(canvas))
        if layer.shape[1::-1] != canvas_size:
            raise ValueError("Layer matches neither native source nor delivery canvas")
        mapping = framed_mapping(plan, canvas_size)
        size = np.subtract(rect[2:], rect[:2])
        mapped = np.rint((xy+.5)*[mapping.sx, mapping.sy]/size +
                         [mapping.tx-.5, mapping.ty-.5]).astype(int)
    h, w = layer.shape[:2]
    x, y = mapped[:, :, 0], mapped[:, :, 1]
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    return layer[y.clip(0, h-1), x.clip(0, w-1), 3], inside


def _nearby_distractors(notes, bbox, margin):
    import re
    result = []
    for item in notes.get("distractors", []):
        if isinstance(item, str):
            xs = re.findall(r"(?:^|[^a-zA-Z])x[=: ]*(\d+)", item, re.I)
            if any(bbox[0]-margin <= int(x) <= bbox[2]+margin for x in xs):
                result.append(item)
        elif isinstance(item, dict):
            box = item.get("bbox_px")
            if isinstance(box, list) and len(box) == 4 and (
                    box[0] <= bbox[2]+margin and box[2] >= bbox[0]-margin and
                    box[1] <= bbox[3]+margin and box[3] >= bbox[1]-margin):
                result.append(item)
    return result


def weapon_bloat(plan, source_rgb, native_layers, out_dir, *, native_size=None, delivery_ids=()):
    """Look for a localized one-sided bulge with background-like source pixels.

    Width is the contiguous run of alpha >= 128 on each normal; the opening
    estimates the shoulder of a local peak. A global taper or two-sided flare
    alone is not evidence. Readings and boxes use absolute source pixels.
    """
    name = "weapon_bloat_guard"
    spec = plan.get("weapon_check") or {}
    if not spec and plan.get("has_weapon") is False:
        return finding(name, NA, "Weapon-free plan")
    rect = (plan.get("source") or {}).get("active_rect_px") if isinstance(plan.get("source"), dict) else None
    if not rect or not spec.get("centerline") or source_rgb is None:
        return finding(name, UNKNOWN, "Source crop, weapon centerline and registered alpha required")
    native_size = tuple(native_size) if native_size is not None else source_rgb.shape[1::-1]
    source = _native_crop(source_rgb, rect, native_size)
    if source is None:
        return finding(name, UNKNOWN, "Cannot register source crop")
    h, w = source.shape[:2]
    try:
        positions, normals = _blade_profile_path(spec, plan.get("anchors", {}), (w, h))
        count = len(positions)
        radius = min(384, max(24, round(count*.18)))
        offsets = np.arange(-radius, radius+1)
        xy = np.rint(positions[:, None, :] + normals[:, None, :] * offsets[None, :, None]).astype(int)
        weapon_id = spec["layer_id"]
        alpha, inside = _blade_alpha_samples(native_layers.get(weapon_id), rect, native_size,
                                             xy, plan, weapon_id in delivery_ids)
        occluded = np.zeros(alpha.shape, dtype=bool)
        for key in spec.get("valid_occluders", []):
            cover, visible = _blade_alpha_samples(native_layers.get(key), rect, native_size,
                                                  xy, plan, key in delivery_ids)
            inside &= visible
            occluded |= cover >= 128
    except (KeyError, TypeError, ValueError) as exc:
        return finding(name, UNKNOWN, str(exc))
    inside &= ((xy[:, :, 0] >= 0) & (xy[:, :, 0] < w) &
               (xy[:, :, 1] >= 0) & (xy[:, :, 1] < h))
    opaque = (alpha >= 128) & inside
    sides = (opaque[:, radius::-1], opaque[:, radius:])
    widths = [np.argmax(np.column_stack((~side, np.ones(count, bool))), axis=1) for side in sides]
    left, right = widths
    # Only reject an occluder that intersects the measured section and its
    # exterior reference band, not an unrelated hand elsewhere on the normal.
    band = (offsets >= -left[:, None]-6) & (offsets <= right[:, None]+6)
    blocked = np.any(occluded & band, axis=1)
    valid = ((left > 0) & (right > 0) & (np.maximum(left, right) < radius-6)
             & ~blocked & ~np.any(~inside & band, axis=1))
    trim = max(3, round(count*.05))
    valid[:trim] = False
    valid[-max(2, round(count*.015)):] = False
    readings = dict(stations=count, measurable_stations=int(valid.sum()),
                    excluded_occluder_stations=int(blocked.sum()), alpha_threshold=128,
                    delivery_layers=sorted(delivery_ids), candidates=[])
    # Test only continuous observable stretches. A hand or missing section
    # must never supply a false low shoulder to a neighbouring bulge.
    min_support = max(12, round(count*.05))
    candidates = []
    for lo, hi in _runs(valid):
        if hi-lo < min_support:
            continue
        kernel = np.ones((min(hi-lo, max(7, round(count*.20))) | 1, 1), np.uint8)
        padding = len(kernel)
        def open_profile(profile):
            # Continue the observed endpoint. OpenCV's default finite-domain
            # opening can shorten a perfectly monotone taper at the tip.
            extended = np.pad(profile, ((padding, padding), (0, 0)), mode="edge")
            opened = cv2.morphologyEx(extended, cv2.MORPH_OPEN, kernel)
            return opened[padding:-padding].ravel()

        profiles = [cv2.medianBlur(s[lo:hi].astype("float32")[:, None], 5) for s in widths]
        shoulders = [open_profile(p) for p in profiles]
        total = profiles[0] + profiles[1]
        total_gain = total.ravel()-open_profile(total)
        for side, (p, baseline) in enumerate(zip(profiles, shoulders)):
            actual = p.ravel()
            other = profiles[1-side].ravel()
            gain = actual-baseline
            spiking = ((gain >= np.maximum(4, baseline*.48)) & (actual > 1.42*other)
                       & (total_gain >= .65*gain))
            for a, b in _runs(spiking):
                if b-a < max(4, .5*np.median(other[a:b])):
                    continue
                stations = np.arange(a+lo, b+lo)
                sign = 2*side-1
                real, ref = actual[a:b], baseline[a:b]
                def samples(depth):
                    idx = radius + sign*np.rint(depth).astype(int)
                    x, y = xy[stations, idx].T
                    return source[y, x, :3].astype(float)
                core = np.median([samples(ref*q) for q in (.12, .25, .4)], axis=0)
                lobe = np.median([samples(ref+(real-ref)*q) for q in (.4, .55, .7, .8)], axis=0)
                outside = np.median([samples(real+d) for d in (2, 4, 6)], axis=0)
                dc = np.linalg.norm(lobe-core, axis=1)
                db = np.linalg.norm(lobe-outside, axis=1)
                votes = (dc >= 32) & (dc >= 1.3*db+10)
                # A strong clean source silhouette excuses a genuine spur.
                blade_votes = (db >= 32) & (db >= 1.3*dc+10)
                inner = xy[stations, radius+sign*ref.astype(int)]
                outer = xy[stations, radius+sign*(real.astype(int)-1)]
                poly = np.concatenate((inner, outer[::-1])).astype(np.int32)
                bbox = (np.r_[poly.min(axis=0), poly.max(axis=0)+1] + rect[:2]*2).tolist()
                item = dict(side=("left", "right")[side], source_bbox_px=bbox,
                            station_count=b-a, peak_half_width_px=int(real.max()),
                            shoulder_half_width_px=float(np.median(ref)),
                            opposite_half_width_px=float(np.median(other[a:b])),
                            median_core_distance=round(float(np.median(dc)), 2),
                            median_outside_distance=round(float(np.median(db)), 2),
                            background_fraction=round(float(votes.mean()), 3),
                            nearby_distractors=_nearby_distractors(plan.get("scene_notes") or {}, bbox,
                                                                  int(np.median(ref))))
                readings["candidates"].append(item)
                status = DEFECT if votes.mean() >= .65 else CLEAN if blade_votes.mean() >= .65 else UNKNOWN
                candidates.append((status, item, poly))
    for status, item, poly in candidates:
        if status != DEFECT:
            continue
        evidence = {"panels": ["source", "weapon_alpha", "suspect_region"]}
        if out_dir is not None:
            margin = max(10, round(item["opposite_half_width_px"]))
            x0, y0 = np.maximum(poly.min(axis=0)-margin, 0)
            x1, y1 = np.minimum(poly.max(axis=0)+margin+1, (w, h))
            rgb = source[y0:y1, x0:x1, :3]
            yy, xx = np.indices(rgb.shape[:2])
            grid = np.stack((xx+x0, yy+y0), axis=-1)
            patch, _ = _blade_alpha_samples(native_layers[weapon_id], rect, native_size,
                                            grid, plan, weapon_id in delivery_ids)
            overlay = rgb.copy()
            cv2.polylines(overlay, [poly-[int(x0), int(y0)]], True, (255, 65, 40), 2)
            path = Path(out_dir)/"weapon_bloat_detail.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.concatenate((rgb, np.repeat(patch[:, :, None], 3, axis=2),
                                            overlay), axis=1)).save(path)
            evidence["image"] = str(path)
        return finding(name, DEFECT, evidence, readings)
    if valid.sum() < max(min_support, .60*(count-blocked.sum()-trim)) or any(
            s == UNKNOWN for s, _, _ in candidates):
        return finding(name, UNKNOWN, "Too few measurable stations or ambiguous source silhouette", readings)
    return finding(name, CLEAN, "Measured blade flanks have no confirmed background protrusion", readings)


def _native_crop(image, rect, native_size):
    """Accept only the original coordinate system or its unscaled active crop."""
    if image is None or image.ndim != 3:
        return None
    x0, y0, x1, y1 = rect
    if image.shape[:2] == (y1 - y0, x1 - x0):
        return image
    if (native_size == image.shape[1::-1] and 0 <= x0 < x1 <= image.shape[1]
            and 0 <= y0 < y1 <= image.shape[0]):
        return image[y0:y1, x0:x1]
    return None


def _runs(mask):
    boundary = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return [(int(a), int(b)) for a, b in boundary.reshape(-1, 2)]


def weapon_continuity(plan, source_rgb, native_layers, out_dir, *, native_size=None):
    """Test the source-visible blade, one native pixel along its polyline at a time."""
    name = "weapon_continuity"
    readings = {}

    def unresolved(reason):
        return finding(name, "insufficient_evidence", reason, readings)

    spec = plan.get("weapon_check") or {}
    if not spec and plan.get("has_weapon") is False:
        return finding(name, "not_applicable", "Delivery declared weapon-free", {}, required=False)
    rect = (plan.get("source") or {}).get("active_rect_px") if isinstance(plan.get("source"), dict) else None
    if not rect or not spec.get("centerline"):
        return unresolved("Native active rectangle and blade centerline required")
    if native_size is None and source_rgb is not None:
        native_size = source_rgb.shape[1::-1]
    if native_size:
        native_size = tuple(native_size)
    source = _native_crop(source_rgb, rect, native_size)
    weapon = _native_crop(native_layers.get(spec["layer_id"]), rect, native_size)
    if source is None or weapon is None or weapon.shape[2] != 4:
        return unresolved("Missing native source or registered weapon alpha")
    h, w = source.shape[:2]
    occlusion = np.zeros((h, w), bool)
    for layer_id in spec.get("valid_occluders", []):
        layer = _native_crop(native_layers.get(layer_id), rect, native_size)
        if layer is None or layer.shape[2] != 4:
            return unresolved(f"Missing native occluder alpha: {layer_id}")
        occlusion |= layer[:, :, 3] >= 128

    anchors = plan.get("anchors", {})
    points = [anchors[v] if isinstance(v, str) else v for v in spec["centerline"]]
    if "blade_root" in anchors:
        # The grip can be behind a perforated guard. Only sample the blade side.
        roots = [i for i, point in enumerate(points) if np.allclose(point, anchors["blade_root"])]
        if not roots:
            return unresolved("Cannot separate blade centerline from guard without blade_root on path")
        if roots[0] == len(points) - 1:
            points.reverse()
        else:
            points = points[roots[0]:]
    points = np.asarray(points, dtype=float) * [w, h]
    positions, normals = [], []
    for a, b in zip(points[:-1], points[1:]):
        delta = b - a
        length = np.linalg.norm(delta)
        if length < 1:
            continue
        t = np.arange(int(np.ceil(length))) / length
        positions.extend(a + t[:, None] * delta)
        normals.extend([np.array([-delta[1], delta[0]]) / length] * len(t))
    if len(positions) < 5:
        return unresolved("Centerline too short for a native-pixel run")
    positions = np.asarray(positions)
    # Look for two flanks which both contrast with the spine at the smallest
    # usable scale. This estimates the width from the original RGB, including
    # where the exported weapon alpha is entirely absent.
    offsets = np.arange(-65, 66)
    coords = np.rint(positions[:, None, :] + np.asarray(normals)[:, None, :] * offsets[None, :, None]).astype(int)
    xs, ys = coords[:, :, 0], coords[:, :, 1]
    inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    xs, ys = xs.clip(0, w-1), ys.clip(0, h-1)
    stripe = source[ys, xs, :3].astype(float)
    axis = len(offsets) // 2
    spine = stripe[:, axis:axis+1]
    distance = np.linalg.norm(stripe - spine, axis=2)
    known = np.zeros(len(positions), bool)
    missing = np.zeros_like(known)
    stripe_bounds = np.zeros((len(positions), 2), dtype=int)
    widths = []
    covered_px = 0
    for radius in (4, 8, 16, 32, 64):
        left, right = axis - radius, axis + radius
        left_dist = np.median(distance[:, left-1:left+2], axis=1)
        right_dist = np.median(distance[:, right-1:right+2], axis=1)
        contrast = np.minimum(left_dist, right_dist)
        usable = (~known & inside[:, left-1] & inside[:, right+1] & (contrast >= 32)
                  & ~occlusion[ys[:, axis], xs[:, axis]])
        for row in np.flatnonzero(usable):
            # Keep the connected inner part of the source stripe; anti-aliased
            # silhouette pixels and unrelated features beyond either flank stay out.
            threshold = max(15, contrast[row] * .50)
            edges_left = np.flatnonzero(distance[row, left:axis] > threshold)
            edges_right = np.flatnonzero(distance[row, axis+1:right+1] > threshold)
            if not edges_left.size or not edges_right.size:
                continue
            lo = left + edges_left[-1] + 1
            hi = axis + 1 + edges_right[0]
            x, y = xs[row, lo:hi], ys[row, lo:hi]
            # A hand can make the source stripe appear narrower. In that
            # case recover its cross-section from a neighbouring clean station.
            guard = slice(lo-1, hi+1)
            if occlusion[ys[row, guard], xs[row, guard]].any():
                continue
            stripe_bounds[row] = [lo, hi]
            widths.append(hi - lo)
            known[row] = True
            missing[row] = np.mean(weapon[y, x, 3] >= 32) < .50
    # Recover width near an occluder from the closest measured cross-section.
    # If the hand covers only the spine, its alpha excuses only the spine.
    # The exposed flanks still need blade-colored source pixels and weapon alpha.
    measured = np.flatnonzero(known)
    if measured.size:
        for row in np.flatnonzero(~known):
            ref = measured[np.abs(measured-row).argmin()]
            lo, hi = stripe_bounds[ref]
            band = slice(lo, hi)
            x, y = xs[row, band], ys[row, band]
            blocked = occlusion[y, x]
            if not blocked.any() or not inside[row, band].all():
                continue
            covered_px += int(blocked.sum())
            if blocked.all():
                known[row] = True
                continue
            visible = ~blocked
            delta = np.linalg.norm(stripe[row, band][visible] - stripe[ref, band][visible], axis=1)
            if np.mean(delta <= 32) >= .80:
                known[row] = True
                missing[row] = np.mean(weapon[y[visible], x[visible], 3] >= 32) < .50
    gaps = [(start, stop) for start, stop in _runs(missing) if stop-start >= 3]
    readings.update(native_active_rect_px=list(rect), stations=len(positions),
                    reliable_stations=int(known.sum()), occluded_pixel_samples=covered_px,
                    median_source_width_px=float(np.median(widths)) if widths else None)
    if gaps:
        start, stop = max(gaps, key=lambda pair: pair[1]-pair[0])
        xy = np.rint(positions[start:stop]).astype(int)
        margin = max(12, int(np.median(widths)))
        x0, y0 = np.maximum(xy.min(axis=0)-margin, 0)
        x1, y1 = np.minimum(xy.max(axis=0)+margin+1, [w,h])
        rgb = source[y0:y1, x0:x1, :3]
        alpha = weapon[y0:y1, x0:x1, 3]
        cover = occlusion[y0:y1, x0:x1]
        evidence = {"panels": ["native_source", "weapon_alpha", "accepted_occluder_alpha"]}
        if out_dir is not None:
            crop = np.concatenate((rgb, np.repeat(alpha[:, :, None], 3, axis=2),
                                   np.repeat(cover[:, :, None], 3, axis=2).astype("uint8") * 255), axis=1)
            path = Path(out_dir) / "weapon_continuity_detail.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(crop).save(path)
            evidence["image"] = str(path)
        readings.update(largest_gap_px=stop-start,
                        source_gap_endpoints_px=(xy[[0,-1]] + rect[:2]).tolist())
        return finding(name, "defect_found", evidence, readings)
    unknown = _runs(~known)
    if not widths or known.mean() < .90 or any(b-a >= 5 for a,b in unknown):
        return unresolved("Source contrast or occlusion evidence insufficient along blade")
    return finding(name, "checked_clean", "Source-visible blade sampled at native resolution", readings)


def _motion_vector(pose):
    """Continuous channels in canvas coordinates, including two independent scale axes."""
    scale = np.broadcast_to(np.asarray(pose.get("scale", 1), float), (2,))
    return np.array([*pose.get("offset", (0, 0)), *scale, pose.get("rotation_deg", 0),
                     pose.get("opacity", 1)], dtype=float)


def _motion_pivot(plan, pose):
    pivot = pose.get("pivot")
    if isinstance(pivot, str):
        pivot = plan["anchors"][pivot]
    return np.broadcast_to((.5, .5) if pivot is None else pivot, (2,)).astype(float)


def _moving_ranges(mask):
    """Inclusive frame intervals. A changed interval i connects frames i and i+1."""
    starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
    ends = np.flatnonzero(mask & ~np.r_[mask[1:], False]) + 1
    return list(zip(starts.tolist(), ends.tolist()))


def _curve_fit(samples, toward_hold):
    """Fit endpoint-normalized observed displacement, searching for the transition boundary."""
    samples = np.asarray(samples, float)
    if not toward_hold:
        samples = samples[::-1]
    direction = samples[0] - samples[-1]
    if np.linalg.norm(direction) < 2 or len(samples) < 5:
        return None
    progress = ((samples - samples[-1]) @ direction) / np.dot(direction, direction)
    residual = samples-samples[-1]-progress[:, None]*direction
    cross_error = float(np.mean(np.sum(residual**2, axis=1)) / np.dot(direction, direction))
    departed = np.flatnonzero(np.abs(1-progress) > .006)
    start = max(0, int(departed[0])-1) if departed.size else 0
    t = np.maximum(0, np.arange(len(samples))-start)
    fits = {}
    for power, name in ((1, "linear"), (2, "quadratic"), (3, "cubic")):
        fits[name] = min((float((cross_error+np.mean((np.maximum(0, 1-t/end)**power-progress)**2))**.5), end)
                         for end in range(3, max(4, len(samples)-start)))
    model = min(fits, key=fits.get)
    error, boundary = fits[model]
    return dict(model=model if error < .045 else "unresolved", duration=boundary, edge_delay=start,
                rmse=round(error, 5), linear_rmse=round(fits["linear"][0], 5))


def _motion_video(path, rows, base):
    """Measure trajectories of visible layer features at a quiet frame, in decoded pixels."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if len(frames) >= 1200:
                raise ValueError("motion scan supports clips up to 1200 decoded frames")
            width = min(480, image.shape[1])
            size = width, max(1, round(width * image.shape[0]/image.shape[1]))
            frames.append(cv2.cvtColor(cv2.resize(image, size, interpolation=cv2.INTER_AREA),
                                       cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()
    if not frames:
        raise ValueError("no decodable motion frames")
    if len(frames) < 5:
        return dict(fps=fps, frames=len(frames), zero_based=True, still_range=None, curves={})
    changes = np.array([cv2.absdiff(a, b).mean() for a, b in zip(frames, frames[1:])])
    stationary = [span for span in _moving_ranges(changes <= .035)
                  if span[0] > 0 and span[1] < len(frames)-1 and span[1]-span[0] >= 3]
    quiet = max(stationary, key=lambda span: span[1]-span[0], default=None)
    ref = sum(quiet)//2 if quiet else len(frames)//2
    points, owners = [], []
    covered = np.zeros_like(frames[ref])
    for row in reversed(rows):
        if not row.get("path"):
            continue
        with Image.open(base / row["path"]) as layer:
            alpha = np.asarray(layer.convert("RGBA").getchannel("A").resize(size, Image.Resampling.BOX))
        mask = ((alpha >= 100) & (covered < 80)).astype(np.uint8)
        covered = np.maximum(covered, alpha)
        corners = cv2.goodFeaturesToTrack(frames[ref], 64, .007, 3, mask=mask)
        if corners is not None:
            points.extend(corners)
            owners.extend([row["id"]] * len(corners))
    if not points:
        corners = cv2.goodFeaturesToTrack(frames[ref], 64, .007, 3)
        if corners is not None:
            points.extend(corners)
            owners.extend(["whole_frame"] * len(corners))
    trajectories = {}
    if points:
        origin = np.array(points, np.float32)
        owners = np.array(owners)
        series = {lid: np.zeros((len(frames), 2)) for lid in np.unique(owners)}
        for step in (-1, 1):
            pos = origin.copy()
            valid = np.ones(len(pos), bool)
            for i in range(ref+step, -1 if step < 0 else len(frames), step):
                pos, status, err = cv2.calcOpticalFlowPyrLK(frames[i-step], frames[i], pos, None,
                                                           winSize=(13, 13), maxLevel=2)
                valid &= (status.ravel() != 0) & (err.ravel() < 25)
                for lid, samples in series.items():
                    selected = valid & (owners == lid)
                    samples[i] = (np.median((pos-origin)[selected, 0], axis=0)
                                  if selected.sum() >= 3 else np.nan)
        for lid, samples in series.items():
            if not np.isfinite(samples).all():
                continue
            if quiet:
                fits = dict(entry=_curve_fit(samples[:ref+1], True), exit=_curve_fit(samples[ref:], False))
            else:
                fits = dict(whole=_curve_fit(samples, True))
            if all(fits.values()):
                trajectories[lid] = fits
    return dict(fps=fps, frames=len(frames), zero_based=True, still_range=quiet,
                still_mae_threshold=.035, curves=trajectories)


def _title_hull(path, canvas, mapping):
    with Image.open(path) as image:
        alpha = np.asarray(image.convert("RGBA").getchannel("A"))
        contours, _ = cv2.findContours((alpha >= 8).astype(np.uint8), cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            raise ValueError("empty title alpha")
        # Pillow uses half-open pixel boxes. Include the four corners of boundary pixels.
        hull = cv2.convexHull(np.concatenate(contours))[:, 0].astype(float)
        hull = np.concatenate([hull + corner for corner in ((0, 0), (1, 0), (0, 1), (1, 1))])
        uv = hull / image.size
    return uv * canvas if mapping is None else uv*[mapping.sx, mapping.sy]+[mapping.tx, mapping.ty]


def _verify_shared_timing(plan, base, video_path, video, intervals, members):
    """Replay a common three-state timing and perturb each group separately.

    Flat fills and translucent flares have few trackable corners. Compare their
    predicted pixels with the decoded clip under the common timing and a one-frame
    lead/lag, separately on entry and exit. Return normalized error margins.
    """
    draft = plan.get("motion_draft", {})
    layers, states = draft.get("layers", []), draft.get("states")
    if not layers or not states or not intervals:
        return {}
    if any(set(pose) - {"pivot", "scale", "offset"} for poses in states.values() for pose in poses.values()):
        return {}
    if any(row.get("blend_mode", "normal") not in ("normal", "over") for row in layers):
        return {}
    trace = next(iter(intervals))
    start, hold_a, hold_b, end = intervals[trace]
    powers = {"linear": 1, "quadratic": 2, "cubic": 3}
    entry_power = powers[video["curves"][trace]["entry"]["model"]]
    exit_power = powers[video["curves"][trace]["exit"]["model"]]
    captures = cv2.VideoCapture(str(video_path))
    try:
        w, h = captures.get(cv2.CAP_PROP_FRAME_WIDTH), captures.get(cv2.CAP_PROP_FRAME_HEIGHT)
        size = (min(240, int(w)), max(1, round(min(240, w)*h/w)))
        images = {}
        for row in layers:
            with Image.open(base / row["path"]) as im:
                # Resample in premultiplied space before transforming any pose.
                im = im.convert("RGBA").convert("RGBa")
                im.thumbnail((480, 480), Image.Resampling.BOX)
                images[row["id"]] = im.convert("RGBA")

        def tiles(frame, phase):
            if phase == "entry":
                keys = ("entry", "hold")
                t = 1-(1-np.clip((frame-start)/(hold_a-start), 0, 1))**entry_power
            else:
                keys = ("hold", "exit")
                t = np.clip((frame-hold_b)/(end-hold_b), 0, 1)**exit_power
            warped = {}
            for lid, im in images.items():
                a, b = (states[k].get(lid, {}) for k in keys)
                vector = _motion_vector(a)*(1-t) + _motion_vector(b)*t
                pose = dict(offset=vector[:2], scale=vector[2:4])
                if (pivot := b.get("pivot", a.get("pivot"))) is not None:
                    pose["pivot"] = pivot
                warped[lid] = framed_mapping(plan, size, pose).draw_layer(im, size)
            return warped

        def compose(tiles):
            image = Image.new("RGBA", size)
            for tile in tiles:
                image.alpha_composite(tile)
            return np.asarray(image.convert("RGB"), dtype=np.int16)

        margins = {}
        for phase, lo, hi in (("entry", start, hold_a), ("exit", hold_b, end)):
            totals = np.zeros((len(members), 2, 2))
            for f in np.unique(np.round(np.linspace(lo+1, hi-1, 4)).astype(int)):
                captures.set(cv2.CAP_PROP_POS_FRAMES, int(f))
                ok, decoded = captures.read()
                if not ok:
                    return {}
                obs = cv2.cvtColor(cv2.resize(decoded, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                common = tiles(f, phase)
                baseline = compose(common.values())
                error = np.abs(baseline-obs)
                for j, drift in enumerate((-1, 1)):
                    shifted = tiles(f+drift, phase)
                    for i, group in enumerate(members):
                        alt = compose(shifted[k] if k in group else value for k, value in common.items())
                        delta = np.abs(alt-baseline)
                        relevant = delta.max(axis=2) >= 2
                        totals[i,j,0] += (np.abs(alt-obs)-error)[relevant].sum()
                        totals[i,j,1] += delta[relevant].sum()
            for group, scores in zip(members, totals):
                margins.setdefault(group[0], {})[phase] = [
                    round(float(gain/mass), 4) if mass >= 120 else None for gain, mass in scores]
        return margins
    finally:
        captures.release()


def _group_separations(plan, frame_rows, groups):
    """Record the first frame at which a rigid member departs from its leader."""
    separated = []
    for group, members in groups.items():
        if not isinstance(members, (list, tuple)) or not members:
            raise ValueError(f"invalid member list for rigid group {group}")
        for row in frame_rows:
            transforms = []
            for lid in members:
                pose = row["layers"][lid]
                transforms.append(np.r_[_motion_vector(pose)[:5], _motion_pivot(plan, pose)])
            differing = [lid for lid, transform in zip(members[1:], transforms[1:])
                         if not np.allclose(transform, transforms[0], rtol=0, atol=1e-7)]
            if differing:
                separated.append(dict(group=group, frame=row["frame"], leader=members[0], members=differing))
                break
    return separated


def _evaluated_motion(plan, motion, canvas, eval_path, readings, issues):
    """Use the renderer's easing, wipe interpolation and zero-based frame convention."""
    if __package__:
        from .motion_draft_helper import evaluate_motion_draft
    else:
        from motion_draft_helper import evaluate_motion_draft
    cache = _read_json(Path(eval_path)) if eval_path else None
    if "motion_draft" in plan:
        evaluation_plan = plan
        if not plan.get("source", {}).get("active_rect_px"):
            evaluation_plan = dict(plan, source=dict(active_rect_px=[0, 0, *canvas]))
        try:
            result = evaluate_motion_draft(evaluation_plan)
        except ValueError:
            # A rejected pair of explicit tracks has no resolved group frames.
            # Evaluate those members individually to distinguish geometric separation
            # from other authoring errors (such as different opacity keyframes).
            tracks = motion.get("tracks", {})
            for name, members in motion.get("groups", {}).items():
                if not isinstance(members, list) or name in tracks:
                    continue
                explicit = [lid for lid in members if lid in tracks]
                if len(explicit) < 2:
                    continue
                individual = dict(motion, groups={}, tracks={lid: tracks[lid] for lid in explicit})
                poses = evaluate_motion_draft(dict(evaluation_plan, motion_draft=individual))
                split = _group_separations(plan, poses["frames"], {name: explicit})
                if split:
                    readings.setdefault("separated_groups", []).extend(split)
            if readings.get("separated_groups"):
                issues.append("group_decoupled")
            raise
        if cache is not None:
            # A stale cache must never change the evaluated poses or exempt a clipped title.
            def poses(doc):
                return [(row["frame"], {lid: {k:v for k,v in pose.items() if k != "canvas_bbox"}
                                        for lid, pose in row["layers"].items()}) for row in doc["frames"]]
            metadata = ("source_mode", "fps", "duration_frames", "canvas", "groups", "hold_range", "sample_frames")
            if poses(result) != poses(cache) or any(result[k] != cache.get(k) for k in metadata):
                raise ValueError("motion evaluation cache does not match current plan")
        return result
    if not cache:
        raise ValueError("missing motion tracks or three-state poses")
    return cache


def _clip_half_plane(points, normal, limit):
    """Clip an ordered convex ink boundary against one edge of a linear wipe."""
    if not len(points):
        return points
    distances = points @ normal - limit
    result = []
    for i, point in enumerate(points):
        previous = i - 1
        if (distances[i] < 0) != (distances[previous] < 0):
            weight = distances[previous] / (distances[previous]-distances[i])
            result.append(points[previous] + weight * (point - points[previous]))
        if distances[i] <= 0:
            result.append(point)
    return np.asarray(result)


def _revealed_title(points, wipe, canvas):
    if not wipe or float(wipe.get("progress", 1)) >= 1:
        return points
    progress = float(wipe["progress"])
    if progress <= 0:
        return points[:0]
    angles = {"left": 0, "right": 180, "up": 90, "down": 270}
    direction = str(wipe.get("dir", "left")).strip().lower()
    angle = float(wipe.get("angle_deg", 0)) if direction == "angle" else angles[direction]
    normal = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
    polygon = cv2.convexHull(points.astype(np.float32))[:, 0].astype(float)
    reference = np.array([[0,0], [0,canvas[1]], canvas, [canvas[0],0]])
    space = str(wipe.get("space", "layer")).strip().lower()
    if space not in ("canvas", "layer"):
        raise ValueError(f"Unknown wipe space: {space!r}")
    if space == "layer":
        visible = polygon
        for axis, limit in (([1,0], canvas[0]), ([-1,0], 0), ([0,1], canvas[1]), ([0,-1], 0)):
            visible = _clip_half_plane(visible, axis, limit)
        if len(visible):
            reference = visible
    extent = reference @ normal
    cutoff = extent.min() + progress * np.ptp(extent) + max(0, float(wipe.get("feather_px", 4)))*.5
    return _clip_half_plane(polygon, normal, cutoff)


def _motion_review(plan, manifest, base, video_path, eval_path, r, issues):
    motion = plan.get("motion_draft", {})
    if not isinstance(motion, dict) or not isinstance(motion.get("groups", {}), dict):
        raise ValueError("motion_draft and groups must be objects")
    rows = _layer_entries(manifest) if manifest else []
    canvas = motion.get("canvas", plan.get("canvas", plan.get("target_size")))
    if canvas is None:
        rect = (plan.get("source") or {}).get("active_rect_px")
        canvas = [rect[2]-rect[0], rect[3]-rect[1]] if rect else manifest.get("canvas")
    if canvas is None and eval_path:
        canvas = _read_json(Path(eval_path)).get("canvas")
    if isinstance(canvas, dict):
        canvas = [canvas["width"], canvas["height"]]
    canvas = np.asarray(canvas, dtype=float)
    if canvas.shape != (2,) or min(canvas) <= 0:
        raise ValueError("missing motion canvas")
    declared = {row["id"]: row for row in motion.get("layers", [])}
    layer_info = {row["id"]: row for row in rows}
    unknown = []
    trajectories, pivots, boxes = {}, {}, {}
    timings = {}
    evaluated = _evaluated_motion(plan, motion, canvas, eval_path, r, issues)
    timeline = evaluated["source_mode"] == "tracks"
    frame_rows = evaluated["frames"]
    if len(frame_rows) != evaluated["duration_frames"] or not frame_rows:
        raise ValueError("incomplete motion evaluation")
    frames = np.array([row["frame"] for row in frame_rows])
    if not np.array_equal(frames, np.arange(len(frames))):
        raise ValueError("motion evaluation frames must be contiguous and zero-based")
    split = _group_separations(plan, frame_rows, evaluated.get("groups", {}))
    if split:
        issues.append("group_decoupled")
        r["separated_groups"] = split
    absent_titles = [lid for lid, data in layer_info.items() if data.get("role") in TEXT_ROLES
                     and lid not in frame_rows[0]["layers"]]
    if absent_titles:
        unknown.append("title absent from motion layer list: " + ", ".join(absent_titles))
    for lid in frame_rows[0]["layers"]:
        poses = [row["layers"][lid] for row in frame_rows]
        values = np.array([_motion_vector(pose) for pose in poses])
        pivot_points = np.array([_motion_pivot(plan, pose) for pose in poses])
        # Relative to a fixed pivot, a pivot shift d adds d - rotate(scale*d)
        # to the layer translation. A fixed pivot adds no motion channel.
        delta = (pivot_points - pivot_points[0]) * canvas
        scaled = delta * values[:, 2:4]
        radians = np.radians(values[:, 4])
        c, s = np.cos(radians), np.sin(radians)
        pivot_shift = delta - np.column_stack((c*scaled[:, 0] - s*scaled[:, 1],
                                                s*scaled[:, 0] + c*scaled[:, 1]))
        wipes = [pose.get("wipe") for pose in poses]
        progress = np.clip([float(w.get("progress", 1)) if w else 1. for w in wipes], 0, 1)
        feather = [max(0., float(w.get("feather_px", 4))) if w and 0 < p < 1 else 0.
                   for w, p in zip(wipes, progress)]
        channels = np.column_stack((values, progress, feather, pivot_shift))
        if not np.isfinite(channels).all():
            raise ValueError("nonfinite pose: " + lid)
        derivatives = np.diff(channels, axis=0)
        moving = (np.abs(derivatives) > 1e-7).any(axis=1)
        visible = (values[:, 5] > 0) & (progress > 0)
        moving &= visible[1:] | visible[:-1]
        if moving.any():
            trajectories[lid] = channels
            pivots[lid] = pivot_points.tobytes() if any(
                p.get("pivot") is not None for p in poses) else None
            if timeline:
                timings[lid] = [(int(frames[i]), int(frames[j])) for i,j in _moving_ranges(moving)]
        info = layer_info.get(lid, {})
        if info.get("role") not in TEXT_ROLES and not any(word in lid.lower() for word in ("title", "type")):
            continue
        # Source-stage layers cover the active rect; delivered manifest layers already cover canvas.
        path = info.get("path")
        mapping = framed_mapping(plan, tuple(canvas)) if plan.get("source", {}).get("active_rect_px") else None
        hull_mapping = None if str(motion.get("layer_space", "source")).strip().lower() == "canvas" else mapping
        if lid in declared and declared[lid].get("path"):
            hull = _title_hull(base / declared[lid]["path"], canvas, hull_mapping)
        elif path and (base / path).is_file():
            hull = _title_hull(base / path, canvas, None)
        else:
            unknown.append("missing title alpha: " + lid)
            continue
        for idx, (frame, vector, wipe) in enumerate(zip(frames, values, wipes)):
            ox, oy, sx, sy, angle, opacity = vector
            if opacity <= .02:
                continue
            uv = pivot_points[idx]
            px = np.array(mapping.point(uv) if mapping else np.asarray(uv) * canvas)
            angle = math.radians(angle)
            c, s = math.cos(angle), math.sin(angle)
            pts = ((hull - px) * (sx, sy)) @ np.array([[c, s], [-s, c]]) + px + (ox, oy)
            pts = _revealed_title(pts, wipe, canvas)
            if not len(pts):
                continue
            corners = np.r_[pts.min(axis=0), pts.max(axis=0)]
            if (corners[:2] < -.5).any() or (corners[2:] > canvas+.5).any():
                boxes.setdefault(lid, []).append(dict(frame=int(frame) if timeline else frame_rows[idx]["state"],
                    bbox=[round(float(x)) for x in corners]))
    if boxes:
        issues.append("title_clipped")
    r["clipped_titles"] = boxes
    groups = evaluated.get("groups", {})
    def group_key(lid):
        for group, members in groups.items():
            if lid in members:
                return ("group", group)
        pivot = pivots[lid]
        if pivot is not None:
            return ("rigid", pivot, trajectories[lid].tobytes())
        return ("layer", lid)
    groups_by_key = {}
    for lid in trajectories:
        groups_by_key.setdefault(group_key(lid), []).append(lid)
    r["moving_groups"] = list(groups_by_key.values())
    if not trajectories:
        issues.append("no_motion")
        r["hold_static"] = True
    if timeline:
        r["moving_intervals"] = timings
        # Use union within each declared rigid group; compare each independent group's intervals.
        signatures = [sorted(set(span for lid in members for span in timings[lid]))
                      for members in groups_by_key.values()]
        if len(signatures) >= 2 and all(sig == signatures[0] for sig in signatures):
            issues.append("zero_stagger")
        linear = []
        metrics = {}
        for lid, values in trajectories.items():
            velocity = np.diff(values, axis=0)
            speed = np.linalg.norm(velocity[:, :2], axis=1)
            acceleration = np.linalg.norm(np.diff(velocity[:, :2], axis=0), axis=1)
            metrics[lid] = dict(peak_speed_px_per_frame=float(speed.max()),
                                peak_acceleration_px_per_frame2=float(acceleration.max(initial=0)))
            if len(velocity) >= 4 and np.allclose(velocity, velocity[0], atol=1e-6):
                linear.append(lid)
        r["offset_motion"] = metrics
        r["constant_velocity_tracks"] = linear
        if linear and len(linear) == len(trajectories):
            issues.append("constant_velocity")
        hold = evaluated.get("hold_range")
        if hold and trajectories:
            r["hold_static"] = hold[0] < hold[1] and not any(
                start < hold[1] and end > hold[0] for spans in timings.values() for start, end in spans)
    if video_path:
        video = _motion_video(video_path, rows, base)
        r["decoded_video"] = video
        if timeline:
            r["expected_video"] = dict(frames=evaluated["duration_frames"], fps=evaluated["fps"])
            if video["frames"] != evaluated["duration_frames"]:
                issues.append("video_frame_count_mismatch")
            if not math.isfinite(video["fps"]) or abs(video["fps"]-evaluated["fps"]) > .5:
                issues.append("video_fps_mismatch")
        curves = video["curves"]
        # Estimate the held interval independently of codec noise in individual frames.
        intervals = {}
        for lid, curve in curves.items():
            if "entry" in curve and all(f["model"] != "unresolved" for f in curve.values()):
                entry, exit_fit = curve["entry"], curve["exit"]
                last = video["frames"]-1-exit_fit["edge_delay"]
                intervals[lid] = [entry["edge_delay"], entry["edge_delay"]+entry["duration"],
                                  last-exit_fit["duration"], last]
        if intervals:
            spans = np.array(list(intervals.values()))
            start, end = int(spans[:, 1].max()), int(spans[:, 2].min())
            video["fitted_hold_range"] = [start, end] if end > start else None
            if video["still_range"] and end-start >= max(3, video["fps"]*.2):
                issues.append("frozen_hold")
        if not timeline:
            measured = [lid for lid in intervals if lid in trajectories]
            video["timed_layers"] = measured
            if len({group_key(lid) for lid in measured}) >= 2:
                if (np.ptp(np.array([intervals[lid] for lid in measured]), axis=0) <= 1).all():
                    margins = _verify_shared_timing(plan, base, video_path, video, intervals,
                                                    list(groups_by_key.values()))
                    video["one_frame_shift_error_margins"] = margins
                    if margins:
                        supported = all(val is not None and val > .02 for phases in margins.values()
                                        for scores in phases.values() for val in scores)
                    else:
                        supported = {group_key(lid) for lid in measured} == set(groups_by_key)
                    if supported:
                        issues.append("zero_stagger")
                    else:
                        unknown.append("common timing could not be verified for every moving group")
            elif len(groups_by_key) >= 2:
                unknown.append("insufficient independently tracked motion intervals")
        fits = [f for curve in curves.values() for f in curve.values()]
        if not fits:
            unknown.append("insufficient trackable video detail")
        elif all(f["model"] == "linear" for f in fits):
            issues.append("constant_velocity")
    elif not timeline:
        unknown.append("three poses do not determine velocity, acceleration or stagger; supply a preview")
    return unknown


def motion_guard(plan, manifest, base, video_path=None, eval_path=None):
    name = "motion_curve_and_clip_guard"
    no_plan = "motion_draft" not in (plan or {}) and not eval_path
    if no_plan and not video_path:
        return finding(name, NA, "No motion draft declared")
    readings, issues = {}, []
    try:
        if no_plan:
            decoded = _motion_video(video_path, _layer_entries(manifest) if manifest else [], Path(base))
            readings["decoded_video"] = decoded
            missing = ["Motion preview has no plan or evaluation for comparison"]
        else:
            missing = _motion_review(plan or {}, manifest or {}, Path(base), video_path, eval_path, readings, issues)
    except (KeyError, ValueError, OSError, TypeError, IndexError, cv2.error) as exc:
        missing = [str(exc)]
    readings.update(issues=issues, missing=missing)
    return finding(name, DEFECT if issues else UNKNOWN if missing else CLEAN,
                   "Title alpha bounds, independent group timing and motion curves", readings)


def draft_vs_hero(plan, manifest, hero_path, draft_path, out_dir):
    name = "draft_vs_hero_strip"
    if not draft_path:
        return finding(name, NA, "No chosen draft declared")
    try:
        from PIL import ImageOps
        with Image.open(draft_path) as d, Image.open(hero_path) as h:
            images = [d.convert("RGB"), h.convert("RGB")]
        panel = (640, max(1, round(640*h.height/h.width)))
        sheet = Image.new("RGB", (2*panel[0], panel[1]+184), "#20232b")
        draw = ImageDraw.Draw(sheet)
        anchors = (plan or {}).get("anchors", {})
        selected = [key for key in ("head_center", "grip", "blade_tip") if key in anchors]
        selected = selected or list(anchors)[:3] or ["center"]
        mapping = framed_mapping(plan, h.size) if (plan or {}).get("source", {}).get("active_rect_px") else None
        for i, im in enumerate(images):
            origin = i*panel[0]
            thumb = ImageOps.contain(im, panel, Image.Resampling.LANCZOS)
            sheet.paste(thumb, (origin+(panel[0]-thumb.width)//2, (panel[1]-thumb.height)//2))
            draw.text((origin+8,panel[1]+2), ("Chosen draft" if i==0 else "Hero")+"   |   1:1 crops",fill="white")
            for j, key in enumerate(selected):
                uv = anchors.get(key, (.5,.5))
                xy = np.array(mapping.point(uv))/h.size if mapping else np.asarray(uv)
                x, y = np.clip(xy, 0, 1)*im.size
                width = panel[0]//len(selected)
                x = max(0, min(im.width-width, round(x-width/2)))
                y = max(0, min(im.height-140, round(y-70)))
                crop = im.crop((x,y,min(im.width,x+width),min(im.height,y+140)))
                sheet.paste(crop,(origin+j*width,panel[1]+22))
                draw.text((origin+j*width+4,panel[1]+164), key,fill="white")
        output = Path(out_dir) / "draft_vs_hero_compare.jpg"
        output.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(output, quality=93)
        return finding(name, CLEAN, "Matched full views and native-pixel anchor crops for review",
                       dict(path=str(output), anchors=selected))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return finding(name, UNKNOWN, str(exc))


def _highlight_readings(rgb, mask):
    if mask is None or not np.any(mask):
        return dict(pixels=0, y220_pct=None, y240_pct=None, peak245_pct=None)
    selected = rgb[mask]
    y = selected.astype(np.float32) @ np.array([.2126,.7152,.0722], np.float32)
    return dict(pixels=len(y), y220_pct=100*float((y>220).mean()),
                y240_pct=100*float((y>240).mean()), peak245_pct=100*float((selected.max(axis=1)>=245).mean()))


def _local_contrast(gray):
    mean = cv2.blur(gray, (5,5))
    return np.sqrt(np.maximum(0, cv2.blur(gray * gray, (5,5)) - mean * mean))


def _detail_zone(rgb, source, box):
    h, w = rgb.shape[:2]
    x0,y0,x1,y1 = np.rint(np.asarray(box) * [w,h,w,h]).astype(int)
    data = {"canvas_box_px": [int(v) for v in (x0,y0,x1,y1)]}
    if x1-x0 < 5 or y1-y0 < 5:
        return "insufficient_evidence", data
    # Correlate textured 8x8 witnesses in and immediately around the zone.
    # A matching image size alone cannot establish source registration. Keep
    # witnesses separate so a genuine clipped region cannot corrupt every match.
    margin = max(12, min(64, max(x1-x0, y1-y0)//3))
    lx, ly = max(0,x0-margin), max(0,y0-margin)
    rx, ry = min(w,x1+margin), min(h,y1+margin)
    s = cv2.cvtColor(source[ly:ry,lx:rx,:3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    t = cv2.cvtColor(rgb[ly:ry,lx:rx,:3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    witnesses = 0
    interior_witnesses = 0
    # Sample up to ~256 spatially separated tiles regardless of delivery scale.
    stride = max(8, min(s.shape)//16)
    for i in range(0,s.shape[0]-7,stride):
        for j in range(0,s.shape[1]-7,stride):
            a, b = s[i:i+8,j:j+8], t[i:i+8,j:j+8]
            if a.std() < 5 or b.std() < 4:
                continue
            # Use high-frequency structure; two displaced brightness ramps
            # otherwise correlate almost perfectly.
            ga = a - cv2.blur(a, (3,3))
            gb = b - cv2.blur(b, (3,3))
            norm = np.linalg.norm(ga) * np.linalg.norm(gb)
            if norm >= 25 and float(np.sum(ga*gb)) >= .92*norm:
                witnesses += 1
                if x0 <= lx+j+4 < x1 and y0 <= ly+i+4 < y1:
                    interior_witnesses += 1
    data["aligned_texture_tiles"] = witnesses
    data["aligned_zone_tiles"] = interior_witnesses
    region = np.s_[y0-ly:y1-ly, x0-lx:x1-lx]
    detail_before = _local_contrast(s)[region]
    detail_after = _local_contrast(t)[region]
    textured = detail_before >= 5
    data["source_textured_px"] = int(textured.sum())
    if witnesses < 2 or textured.sum() < 16:
        return "insufficient_evidence", data
    src_patch = source[y0:y1,x0:x1,:3]
    dst_patch = rgb[y0:y1,x0:x1,:3]
    newly_clipped = (dst_patch >= 250) & (src_patch < 245)
    clipped_detail = np.zeros(textured.shape, bool)
    for channel in range(3):
        if np.any(newly_clipped[:, :, channel]):
            before = _local_contrast(source[ly:ry,lx:rx,channel].astype(np.float32))[region]
            after = _local_contrast(rgb[ly:ry,lx:rx,channel].astype(np.float32))[region]
            clipped_detail |= newly_clipped[:, :, channel] & (before >= 5) & (after <= 3)
    flat = textured & (detail_after <= np.minimum(3., detail_before*.18))
    for label, mask in (("new_saturated", newly_clipped.any(axis=2)),
                        ("new_clipped_flat", clipped_detail), ("lost_detail", flat)):
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        data[label+"_max_area"] = int(stats[1:,cv2.CC_STAT_AREA].max()) if n>1 else 0
        if n>1:
            x,y,bw,bh,_ = stats[1 + int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))]
            data[label+"_box_px"] = [int(x+x0),int(y+y0),int(x+x0+bw),int(y+y0+bh)]
    if max(data["lost_detail_max_area"], data["new_clipped_flat_max_area"]) >= 16:
        return "defect_found", data
    return ("checked_clean" if interior_witnesses else "insufficient_evidence"), data


def highlight_and_detail_check(plan, hero_rgb, source_active, bg_mask=None, paper_mask=None):
    name = "highlight_and_detail_check"
    hw = hero_rgb.shape[:2]
    readings = {k:_highlight_readings(hero_rgb[:,:,:3], mask) for k,mask in (
        ("full", np.ones(hw,bool)), ("background", bg_mask),
        ("non_paper", ~paper_mask.astype(bool) if paper_mask is not None else None))}
    zones = plan.get("protection_zones") or {}
    if not zones:
        return finding(name, "not_applicable", "No declared protection zones; domain readings only", readings, required=False)
    if source_active is None or source_active.shape[:2] != hw:
        return finding(name, "insufficient_evidence", "Need source registered to delivery canvas", readings)
    statuses = []
    readings["zones"] = {}
    for key, box in zones.items():
        status, data = _detail_zone(hero_rgb, source_active, box)
        readings["zones"][key] = dict(data, status=status)
        statuses.append(status)
    for status in ("defect_found","insufficient_evidence","checked_clean"):
        if status in statuses:
            return finding(name, status, "Source-registered texture and new saturated areas", readings)


def _linked_sources(socket):
    """Follow one output backwards, resolving each nested group *instance* and reroute.

    Yields (node, output socket) for processing and source nodes. A group output only
    reaches the interface inputs actually used by that output, even in reused groups.
    """
    pending = [(edge.from_socket, ()) for edge in socket.links]
    seen = set()
    while pending:
        source, stack = pending.pop()
        key = source, stack
        if key in seen:
            continue
        seen.add(key)
        node = source.node
        if node.mute:
            inputs = [edge.from_socket for edge in node.internal_links if edge.to_socket == source]
        elif node.type == "GROUP" and node.node_tree:
            output = next((n for n in node.node_tree.nodes if n.type == "GROUP_OUTPUT" and n.is_active_output), None)
            if output is None:
                raise ValueError(f"Missing active output on {node.name}")
            inputs = [s for s in output.inputs if s.identifier == source.identifier]
            stack = (*stack, node)
        elif node.type == "GROUP_INPUT" and stack:
            inputs = [s for s in stack[-1].inputs if s.identifier == source.identifier]
            stack = stack[:-1]
        else:
            yield node, source
            inputs = [s for s in node.inputs if s.enabled]
        pending.extend((edge.from_socket, stack) for s in inputs for edge in s.links)


def _sandbox_render(scene, directory):
    """Disable all compositor file sinks (also in nested groups) before inspection renders."""
    import bpy

    trees = set(bpy.data.node_groups)
    trees.update(getattr(s, "compositing_node_group", None) for s in bpy.data.scenes)
    for tree in filter(None, trees):
        for node in list(tree.nodes):
            if node.bl_idname == "CompositorNodeOutputFile":
                tree.nodes.remove(node)
    scene.render.use_file_extension = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_depth = "8"


def _render_still(scene, path):
    import bpy

    scene.render.filepath = str(path)
    if "FINISHED" not in bpy.ops.render.render(write_still=True, scene=scene.name) or not path.is_file():
        raise ValueError("Blender could not produce the requested delivery frame")


def _verify_glyph_pixels(scene, candidates):
    import bpy
    import numpy as np
    from tempfile import TemporaryDirectory

    def rendered_pixels(path):
        _render_still(scene, path)
        im = bpy.data.images.load(str(path), check_existing=False)
        try:
            im.colorspace_settings.name = "Non-Color"
            pixels = np.empty(len(im.pixels), dtype=np.float32)
            im.pixels.foreach_get(pixels)
            pixels = pixels.reshape(-1, 4)
            pixels[:, :3] *= pixels[:, 3:4]
            return pixels
        finally:
            bpy.data.images.remove(im)

    visible = set()
    with TemporaryDirectory(prefix="oneshot-glyph-") as tmp:
        path = Path(tmp) / "trace.png"
        _sandbox_render(scene, Path(tmp))
        baseline = rendered_pixels(path)
        for name in sorted(candidates):
            obj = scene.objects[name]
            obj.hide_render = True
            try:
                if np.any(np.abs(rendered_pixels(path) - baseline) > 1.01 / 255):
                    visible.add(name)
            finally:
                obj.hide_render = False
    return visible


def _inspect_scene_fonts(frame, has_text, layers=(), verified_source_ids=()):
    """Executed inside Blender's unsaved, factory-startup inspection process."""
    import bpy
    import hashlib
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    from pathlib import Path

    scene = bpy.context.scene
    if frame is not None:
        scene.frame_set(frame)
    findings = dict(frame=scene.frame_current, scene=scene.name, objects=[], image_planes={},
                    geometry={}, view_layers=[], unresolved=[])
    by_path = {}
    by_id = {row["id"]: row for row in layers}
    for row in layers:
        by_path.setdefault(Path(row["path"]), []).append(row)

    def geometry_layer(obj):
        original = obj.original
        kind = original.get("k2d_kind")
        bound = by_id.get(original.get("layer_id"))
        if kind == "text" or any(row and row["role"] in TEXT_ROLES for row in (bound, by_id.get(original.name))):
            return None
        if not bound and kind not in {"poly", "color", "gradient", "ring", "line", "shape", "shader",
                                      "path", "radial"}:
            return None
        path_spec = {}
        if kind == "path":
            try:
                path_spec = json.loads(original.get("k2d_source", "{}"))
            except (TypeError, ValueError):
                return None
        # A semantic geometry binding is not provenance for a raster. Textured
        # surfaces must resolve their actual image inputs, even in nested groups.
        for slot in obj.material_slots:
            mat = slot.material
            if mat and mat.node_tree:
                out = mat.node_tree.get_output_node("CYCLES" if scene.render.engine == "CYCLES" else "EEVEE")
                if not out:
                    return None
                for node, _ in _linked_sources(out.inputs["Surface"]):
                    if node.type == "TEX_IMAGE" and kind == "poly":
                        im = node.image
                        if (im and im.is_float and im.packed_file and im.alpha_mode == "CHANNEL_PACKED"
                                and im.colorspace_settings.name == "Non-Color"
                                and re.fullmatch(r"k2d_mask_poly_[a-f0-9]{10}", im.name)
                                and node.id_data.name == "blender2dkits.mask_polygon." + im.name):
                            continue
                    # shape.path_layer bakes signed distances and arc lengths into
                    # packed floating-point data textures consumed by its SVG shader.
                    if node.type == "TEX_IMAGE" and kind == "path" and path_spec.get("d"):
                        im = node.image
                        if (im and im.is_float and im.packed_file and im.alpha_mode == "CHANNEL_PACKED"
                                and im.colorspace_settings.name == "Non-Color"
                                and re.fullmatch(r"k2d_shape_[a-f0-9]{16}_(?:A|J|D2?|C)", im.name)
                                and node.id_data.name.startswith(("blender2dkits.shape_path.",
                                                                  "blender2dkits.shape_clip."))
                                and list(im.size) == path_spec.get("bake", {}).get("rect", [])[-2:]):
                            continue
                    if node.type in {"TEX_IMAGE", "TEX_ENVIRONMENT", "SCRIPT"}:
                        return None
        return bound["id"] if bound else kind

    def image_plane_layers(obj):
        """Trace a rectangular surface to its manifest image paths and roles."""
        mesh = obj.data
        if obj.original.get("k2d_kind") == "text":
            return []
        # An exported RGBA pass can have a different path from its source texture.
        # Support an explicit layer_id, or the exact kit image-layer ID.
        layer_id = obj.original.get("layer_id")
        if layer_id is None and obj.original.get("k2d_kind") == "image":
            layer_id = obj.original.name
        binding = by_id.get(layer_id)
        text_bindings = [row["id"] for row in (binding, by_id.get(obj.original.name))
                         if row and row["role"] in TEXT_ROLES]
        if any(key not in verified_source_ids for key in text_bindings):
            return []
        if len(mesh.vertices) != 4 or len(mesh.polygons) != 1:
            return []
        face = mesh.polygons[0]
        if len(face.vertices) != 4 or face.material_index >= len(obj.material_slots):
            return []
        points = [mesh.vertices[i].co for i in face.vertices]
        edges = [points[(i+1) % 4] - points[i] for i in range(4)]
        if any(edge.length == 0 for edge in edges):
            return []
        if ((edges[0] + edges[2]).length > 1e-5 * edges[0].length or
                abs(edges[0].normalized().dot(edges[1].normalized())) > 1e-5):
            return []
        material = obj.material_slots[face.material_index].material
        if not material or not material.node_tree:
            return []
        target = "CYCLES" if scene.render.engine == "CYCLES" else "EEVEE"
        output = material.node_tree.get_output_node(target)
        if output is None:
            return []
        # Follow only inputs feeding the rendered surface. A disconnected image
        # node is not evidence for the provenance of a visible texture.
        ids = set()
        uses_color = False
        for node, source in _linked_sources(output.inputs["Surface"]):
            if node.type == "TEX_IMAGE":
                image = node.image
                if not image or image.source != "FILE" or not image.filepath:
                    return []
                path = Path(bpy.path.abspath(image.filepath, library=image.library)).resolve()
                rows = by_path.get(path)
                # A binding can account for a renamed *identical* input, never
                # an arbitrary source. Validate packed bytes even if paths match.
                if image.packed_file or not rows:
                    candidates = rows or ([binding] if binding else [])
                    packed = image.packed_file
                    if packed:
                        digest = hashlib.sha256(packed.data).digest()
                    elif path.is_file():
                        with path.open("rb") as f:
                            digest = hashlib.file_digest(f, "sha256").digest()
                    else:
                        return []
                    rows = []
                    for candidate in candidates:
                        target_path = Path(candidate["path"])
                        if target_path.is_file():
                            with target_path.open("rb") as f:
                                if hashlib.file_digest(f, "sha256").digest() == digest:
                                    rows.append(candidate)
                if not rows or any(row["role"] in TEXT_ROLES and row["id"] not in verified_source_ids for row in rows):
                    return []
                ids.update(row["id"] for row in rows)
                uses_color |= source.name == "Color"
        return sorted(ids) if uses_color and all(key in ids for key in text_bindings) else []
    camera = scene.camera
    if camera is None or camera.data.type not in {"ORTHO", "PERSP"}:
        findings["unresolved"].append("No inspectable delivery camera")
        return findings
    compositor = getattr(scene, "compositing_node_group", None)
    sequencer = scene.sequence_editor
    if scene.render.use_sequencer and sequencer and sequencer.strips:
        findings["unresolved"].append("Final sequence visibility needs a render trace")
        return findings
    delivery_layers = None
    verify_final_pixels = False
    if scene.render.use_compositing and compositor and compositor.nodes:
        output = next((n for n in compositor.nodes if n.type == "GROUP_OUTPUT" and n.is_active_output), None)
        socket = output.inputs.get("Image") if output else None
        delivery_layers = set()
        for node, source in _linked_sources(socket) if socket else ():
            if node.bl_idname not in {"CompositorNodeRLayers", "NodeReroute", "CompositorNodeConvertColorSpace"}:
                verify_final_pixels = True
            if node.bl_idname == "CompositorNodeRLayers":
                if node.scene not in (None, scene) or not scene.view_layers.get(node.layer):
                    findings["unresolved"].append(f"External or unavailable render pass: {node.name}")
                else:
                    delivery_layers.add(node.layer)
            elif node.bl_idname in {"CompositorNodeImage", "CompositorNodeMovieClip", "CompositorNodeTexture"}:
                findings["unresolved"].append(f"External compositor source: {node.name}")
            elif not node.inputs and node.type not in {"RGB", "VALUE", "IMAGECOORDINATES"}:
                findings["unresolved"].append(f"Untraced compositor pixel source: {node.name}")
        if not delivery_layers:
            findings["unresolved"].append("No render pass feeds the final compositor output")
            return findings

    # The dependency graph supplied to background inspection uses viewport flags.
    # Mirror the render restrictions in memory, including viewport-hidden blockers.
    for collection in bpy.data.collections:
        collection.hide_viewport = collection.hide_render
    for obj in scene.objects:
        obj.hide_viewport = obj.hide_render or not obj.visible_camera
        for modifier in obj.modifiers:
            modifier.show_viewport = modifier.show_render

    def sync_layer(coll):
        coll.hide_viewport = coll.collection.hide_render
        for child in coll.children:
            sync_layer(child)

    def has_unresolved_material(obj):
        for slot in obj.material_slots:
            material = slot.material
            if not material:
                continue
            if not material.node_tree:
                if material.diffuse_color[3] < .999:
                    return True
                continue
            out = material.node_tree.get_output_node("CYCLES" if scene.render.engine == "CYCLES" else "EEVEE")
            if not out or not out.inputs["Surface"].is_linked:
                return True
            surface = out.inputs["Surface"].links[0].from_node
            if surface.type == "MIX_SHADER":
                # LayerMaterial.finish: Transparent / Emission gated by the
                # product of source alpha and animated layer opacity. Colour
                # inputs may contain gradients or nested shader effects.
                def upstream(socket):
                    return socket.links[0].from_node if socket.is_linked else None

                factor, transparent, ink = map(upstream, surface.inputs)
                if (transparent and transparent.type == "BSDF_TRANSPARENT" and ink and ink.type == "EMISSION"
                        and factor and factor.type == "MATH" and factor.operation == "MULTIPLY"
                        and all(not s.is_linked and s.default_value > 0 for s in list(factor.inputs)[:2])):
                    continue
            for node, _ in _linked_sources(out.inputs["Surface"]):
                if node.type in {"BSDF_TRANSPARENT", "HOLDOUT", "GROUP", "BSDF_GLASS", "VOLUME_ABSORPTION"}:
                    return True
                if node.type == "BSDF_PRINCIPLED":
                    if any(node.inputs[k].is_linked for k in ("Alpha", "Transmission Weight")):
                        return True
                    if node.inputs["Alpha"].default_value < .999 or node.inputs["Transmission Weight"].default_value > 0:
                        return True
        return False

    def camera_visibility(obj, transform, graph):
        # Probe real glyph faces with primary camera rays, accounting for holes,
        # depth clipping, render border, foreground geometry, and instancing.
        data = camera.data
        direction = camera.matrix_world.to_quaternion() @ Vector((0,0,-1))
        cx, cy = scene.render.resolution_x, scene.render.resolution_y
        x0, y0, x1, y1 = 0, 0, 1, 1
        if scene.render.use_border:
            x0, y0 = scene.render.border_min_x, scene.render.border_min_y
            x1, y1 = scene.render.border_max_x, scene.render.border_max_y
        bounds = [world_to_camera_view(scene, camera, transform @ Vector(p)) for p in obj.bound_box]
        if (max(p.z for p in bounds) < data.clip_start or min(p.z for p in bounds) > data.clip_end
                or (min(p.z for p in bounds) > 0 and (
                    max(p.x for p in bounds) < x0 or min(p.x for p in bounds) > x1
                    or max(p.y for p in bounds) < y0 or min(p.y for p in bounds) > y1))):
            return False
        mesh = obj.to_mesh()
        if not mesh:
            return None
        try:
            mesh.calc_loop_triangles()
            in_frame = False
            triangles = mesh.loop_triangles
            stride = max(1, (len(triangles) + 4095) // 4096)
            for index in range(0, len(triangles), stride):
                triangle = triangles[index]
                corners = [transform @ mesh.vertices[i].co for i in triangle.vertices]
                projected = [world_to_camera_view(scene, camera, p) for p in corners]
                if (max(p.x for p in projected) < x0 or min(p.x for p in projected) > x1 or
                        max(p.y for p in projected) < y0 or min(p.y for p in projected) > y1 or
                        max(p.z for p in projected) < data.clip_start or min(p.z for p in projected) > data.clip_end):
                    continue
                in_frame = True
                target = sum(corners, Vector()) / 3
                screen = world_to_camera_view(scene, camera, target)
                if not (x0<=screen.x<=x1 and y0<=screen.y<=y1 and data.clip_start<=screen.z<=data.clip_end):
                    continue
                # Quantize the ray to a delivery pixel center.
                width = max(1, int(cx * scene.render.resolution_percentage / 100))
                height = max(1, int(cy * scene.render.resolution_percentage / 100))
                u = (int(screen.x * width) + .5) / width
                v = (int(screen.y * height) + .5) / height
                tr, br, bl, tl = data.view_frame(scene=scene)
                local = bl + (br-bl)*u + (tl-bl)*v
                if data.type == "ORTHO":
                    local.z = -data.clip_start
                    origin = camera.matrix_world.normalized() @ local
                    ray = direction
                else:
                    ray = camera.matrix_world.to_quaternion() @ local.normalized()
                    origin = camera.matrix_world.translation + ray * (data.clip_start / ray.dot(direction))
                hit, location, _, _, first, _ = scene.ray_cast(graph, origin, ray)
                if hit and first == obj.original and (location-origin).dot(direction) <= data.clip_end-data.clip_start:
                    return True
            # A few rays cannot establish that *all* in-frame glyphs were occluded.
            return None if in_frame or stride > 1 else False
        finally:
            obj.to_mesh_clear()

    verify_objects = set()
    for layer in scene.view_layers:
        if not layer.use or delivery_layers is not None and layer.name not in delivery_layers:
            continue
        findings["view_layers"].append(layer.name)
        bpy.context.window.view_layer = layer
        sync_layer(layer.layer_collection)
        for obj in layer.objects:
            if not obj.hide_viewport:
                obj.hide_set(False, view_layer=layer)
        layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        for instance in graph.object_instances:
            obj = instance.object
            if obj.hide_render or not instance.show_self or not obj.visible_camera:
                continue
            # Converting a FONT to a mesh (or baking it into an image) destroys
            # the typeface link. Neither arbitrary object names nor a second,
            # legitimate live FONT establish the provenance of those pixels.
            if obj.type == "MESH" and obj.original.type == "MESH":
                matched = image_plane_layers(obj)
                if matched:
                    findings["image_planes"][obj.name] = matched
                elif (binding := geometry_layer(obj)) is not None:
                    findings["geometry"][obj.name] = binding
                elif camera_visibility(obj, instance.matrix_world.copy(), graph) is not False:
                    findings["unresolved"].append(f"Unattributed mesh or texture pixels: {obj.name}")
            if obj.type != "FONT" or not obj.data.body.strip():
                continue
            if obj.original.holdout_get(view_layer=layer) or obj.original.indirect_only_get(view_layer=layer):
                continue
            visible = camera_visibility(obj, instance.matrix_world.copy(), graph)
            if visible is False:
                continue
            if visible is None or has_unresolved_material(obj) or verify_final_pixels:
                verify_objects.add(obj.original.name)
            curve = obj.data
            fonts = {}
            for char, fmt in zip(curve.body, curve.body_format):
                if char.isspace():
                    continue
                key = ("font" + ("_bold" if fmt.use_bold else "") + ("_italic" if fmt.use_italic else ""))
                font = getattr(curve, key) or curve.font
                if font.name in fonts:
                    continue
                path = bpy.path.abspath(font.filepath, library=font.library)
                builtin = font.filepath == "<builtin>"
                fonts[font.name] = dict(path=path, packed=bool(font.packed_file), builtin=builtin,
                                        resolved=builtin or bool(font.packed_file) or Path(path).is_file())
            findings["objects"].append(dict(object=obj.name, body=curve.body, view_layer=layer.name, fonts=fonts,
                                            extrude=curve.extrude, bevel_depth=curve.bevel_depth))
    if verify_objects:
        visible = _verify_glyph_pixels(scene, verify_objects)
        findings["render_verified"] = sorted(visible)
        invisible = verify_objects - visible
        findings["objects"] = [row for row in findings["objects"] if row["object"] not in invisible]
    return findings


def font_and_2d_type_check(blend_path, *, has_text=None, frame=None, baked_text=False, layers=(),
                           sources=None, verified_source_ids=(), source_errors=()):
    import os
    import shutil
    import subprocess
    from tempfile import TemporaryDirectory

    name = "font_and_2d_type_check"
    sources = sources or {}
    source_defects = [s for r in sources.values() for s in r["defects"]]
    source_errors = list(source_errors) + [s for r in sources.values() for s in r["errors"]]
    evidence = dict(sources=sources, verified_source_ids=sorted(verified_source_ids), source_errors=source_errors)
    if not blend_path or not Path(blend_path).is_file():
        if source_defects:
            return finding(name, DEFECT, source_defects, evidence)
        if source_errors:
            return finding(name, UNKNOWN, source_errors, evidence)
        text_ids = {r["id"] for r in layers if r["role"] in TEXT_ROLES}
        if (not blend_path and not baked_text and text_ids and text_ids.issubset(verified_source_ids)):
            return finding(name, CLEAN, "Source lettering and visible PNG contributions replayed", evidence)
        if has_text is False and not baked_text and not blend_path:
            return finding(name, "not_applicable", "Confirmed text-free delivery", {}, required=False)
        return finding(name, "insufficient_evidence", "Missing delivery scene for font inspection", {})
    binary = os.environ.get("BLENDER_EXE") or shutil.which("blender") or "blender"
    with TemporaryDirectory(prefix="oneshot-font-") as tmp:
        result = Path(tmp) / "scene_fonts.json"
        options = Path(tmp) / "options.json"
        options.write_text(json.dumps(dict(frame=frame, has_text=has_text, layers=layers,
                                           verified_source_ids=sorted(verified_source_ids))), encoding="utf8")
        command = [binary, "-b", "--factory-startup", "--disable-autoexec", str(Path(blend_path).resolve()),
                   "--python-exit-code", "1", "-P", str(Path(__file__).resolve()), "--", "--inspect-fonts",
                   str(options), str(result)]
        try:
            proc = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  timeout=120, encoding="utf8", errors="replace")
            if proc.returncode or not result.exists():
                return finding(name, DEFECT if source_defects else UNKNOWN, source_defects or "Blender inspection failed",
                               dict(evidence, exit_code=proc.returncode, diagnostic=proc.stdout[-1500:]))
            readings = json.loads(result.read_text(encoding="utf8"))
        except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
            return finding(name, DEFECT if source_defects else UNKNOWN, source_defects or str(exc),
                           dict(evidence, diagnostic=str(exc)))
    readings["blend_file"] = str(blend_path)
    denied = _DENIED_FONT_FAMILIES
    readings.update(evidence)
    defects = list(source_defects)
    for obj in readings["objects"]:
        if obj["extrude"] > 0 or obj["bevel_depth"] > 0:
            defects.append(f"3D lettering: {obj['object']}")
        if not obj["fonts"]:
            readings["unresolved"].append(f"Font styles unavailable: {obj['object']}")
        for font, info in obj["fonts"].items():
            if not info["resolved"]:
                readings["unresolved"].append(f"Unresolved font: {font}")
            elif not check.check_font_compliance([font,info["path"]], banned_families=denied).ok:
                defects.append(f"Restricted font: {font}")
    if defects:
        return finding(name, "defect_found", defects, readings)
    if baked_text or readings["unresolved"] or source_errors:
        return finding(name, "insufficient_evidence", "Some lettering lacks traceable render evidence", readings)
    if readings["objects"]:
        return finding(name, "checked_clean", "Camera-visible glyphs and their used font styles inspected", readings)
    if verified_source_ids and all(row["id"] in verified_source_ids for row in layers if row["role"] in TEXT_ROLES):
        return finding(name, CLEAN, "Source lettering and visible PNG contributions replayed", readings)
    if has_text is False:
        return finding(name, "not_applicable", "Confirmed text-free delivery; no visible FONT objects", readings, required=False)
    return finding(name, "insufficient_evidence", "No traceable visible lettering in this scene", readings)


def _render_native_evidence(frame, layers, directory):
    """Executed in an unsaved copy of the delivery scene (autoexec disabled)."""
    import bpy

    scene = bpy.context.scene
    if frame is not None:
        scene.frame_set(frame)
    ids = {row["id"] for row in layers}
    bound = {key: [] for key in ids}
    for obj in scene.objects:
        key = obj.get("layer_id", obj.name)
        if key in bound and obj.type not in {"CAMERA", "LIGHT", "EMPTY"} and not obj.hide_render:
            bound[key].append(obj)
    readings = dict(frame=scene.frame_current, objects={k: [o.name for o in v] for k, v in bound.items()},
                    alternates={})
    folder = Path(directory)
    _sandbox_render(scene, folder)
    _render_still(scene, folder / "delivery.png")
    for index, (key, objects) in enumerate(sorted(bound.items())):
        if not objects:
            continue
        path = folder / f"without-{index}.png"
        for obj in objects:
            obj.hide_render = True
        try:
            _render_still(scene, path)
        finally:
            for obj in objects:
                obj.hide_render = False
        readings["alternates"][key] = path.name
    # Establish the source of a full-frame background plate. Only use a texture
    # as evidence if rendering the background by itself reproduces that texture.
    plates = readings["background_plates"] = {}
    for index, row in enumerate(layers):
        key = row["id"]
        if row["role"] not in {"background", "bg_base", "clean_plate"}:
            continue
        images = set()
        for obj in bound[key]:
            for slot in obj.material_slots:
                mat = slot.material
                if not mat or not mat.node_tree:
                    continue
                target = "CYCLES" if scene.render.engine == "CYCLES" else "EEVEE"
                out = mat.node_tree.get_output_node(target)
                if out:
                    images.update(n.image for n, s in _linked_sources(out.inputs["Surface"])
                                  if n.type == "TEX_IMAGE" and n.image and n.image.source == "FILE"
                                  and s.name == "Color")
        if not images:
            continue
        textures = []
        for j, image in enumerate(sorted(images, key=lambda i: i.name)):
            src = Path(bpy.path.abspath(image.filepath, library=image.library))
            if image.packed_file:
                src = folder / f"packed-{index}-{j}"
                src.write_bytes(image.packed_file.data)
            if src.is_file():
                textures.append(str(src.resolve()))
        if not textures:
            continue
        others = {o for o in scene.objects if o not in bound[key] and not o.hide_render
                  and o.type not in {"CAMERA", "LIGHT", "SPEAKER", "ARMATURE"}
                  and (o.type != "EMPTY" or o.is_instancer)}
        alternate = next((readings["alternates"][k] for k in readings["alternates"]
                          if set(bound[k]) == others), None)
        if not alternate:
            alternate = f"plate-{index}.png"
            for obj in others:
                obj.hide_render = True
            try:
                _render_still(scene, folder / alternate)
            finally:
                for obj in others:
                    obj.hide_render = False
        plates[key] = dict(isolated=alternate, textures=textures)
    return readings


def native_recomposition(blend_path, hero_path, frame, layers):
    """Replay the delivery at full resolution and ablate each disjoint bound layer.

    One code value per visible RGBA channel is the tolerance. Compare leave-one-out
    changes inside delivered alpha footprints; a decorative pixel elsewhere cannot
    substitute for an operator, weapon or hand. No exports or source scenes are saved.
    """
    import os
    import shutil
    import subprocess
    from tempfile import TemporaryDirectory

    readings = {"composite": "blender_native", "tolerance": 1}
    if not blend_path or not Path(blend_path).is_file():
        return finding("recomposition", UNKNOWN, "Missing Blender scene for delivery replay", readings)
    binary = os.environ.get("BLENDER_EXE") or shutil.which("blender") or "blender"
    with TemporaryDirectory(prefix="oneshot-replay-") as temp:
        folder = Path(temp)
        options, result = folder / "options.json", folder / "result.json"
        options.write_text(json.dumps(dict(frame=frame, layers=layers, directory=temp)), encoding="utf8")
        command = [binary, "-b", "--factory-startup", "--disable-autoexec", str(Path(blend_path).resolve()),
                   "--python-exit-code", "1", "-P", str(Path(__file__).resolve()), "--", "--inspect-native",
                   str(options), str(result)]
        try:
            process = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300,
                                     encoding="utf8", errors="replace")
            if process.returncode or not result.is_file():
                readings["diagnostic"] = process.stdout[-1500:]
                return finding("recomposition", UNKNOWN, "Blender delivery replay failed", readings)
            replay = _read_json(result)
            readings.update(frame=replay["frame"], objects=replay["objects"])
            baseline = _load_rgba(folder / "delivery.png")
            hero = _load_rgba(Path(hero_path))
            if hero.shape != baseline.shape:
                return finding("recomposition", DEFECT, "Replay resolution differs from hero", readings)
            diff = np.abs(baseline.astype(np.int16) - hero)
            diff[(baseline[:, :, 3] == 0) & (hero[:, :, 3] == 0)] = 0
            readings.update(max_channel_error=int(diff.max()), mismatched_pixels=int((diff.max(axis=2) > 1).sum()))
            if readings["mismatched_pixels"]:
                return finding("recomposition", DEFECT, "Replayed delivery differs from hero", readings)

            contributions = readings["visible_contribution"] = {}
            failures, unbound = [], []
            for row in layers:
                key = row["id"]
                if key not in replay["alternates"]:
                    unbound.append(key)
                    continue
                alternate = _load_rgba(folder / replay["alternates"][key])
                diff = np.abs(baseline.astype(np.int16) - alternate)
                changed = (diff.max(axis=2) > 1) & ((baseline[:, :, 3] > 0) | (alternate[:, :, 3] > 0))
                exported = _load_rgba(Path(row["path"]))
                if exported.shape != baseline.shape:
                    return finding("recomposition", DEFECT, f"Export size differs from replay: {key}", readings)
                footprint = exported[:, :, 3] > 8
                inside = int((changed & footprint).sum())
                role = _semantic_role(row)
                # Require spatially meaningful evidence for a key subject. The
                # allowance covers partial occlusion and equal colours under ink.
                minimum = max(1, math.ceil(.05 * int(footprint.sum()))) if role in SUBJECT_LAYERS else 1
                contributions[key] = dict(changed_pixels=int(changed.sum()), inside_alpha=inside,
                                          minimum_inside=minimum, footprint_pixels=int(footprint.sum()))
                if role in SUBJECT_LAYERS and inside < minimum:
                    failures.append(key)
            contradictions = {}
            for key, plate in replay["background_plates"].items():
                isolated = _load_rgba(folder / plate["isolated"])
                declared = _load_rgba(Path(next(r["path"] for r in layers if r["id"] == key)))
                for source in plate["textures"]:
                    try:
                        raw = _load_rgba(Path(source))
                    except OSError:
                        continue  # e.g. EXR textures unsupported by Pillow
                    if raw.shape != isolated.shape or not np.all(raw[:, :, 3] == 255):
                        continue
                    if np.max(np.abs(raw.astype(np.int16) - isolated)) > 1:
                        continue
                    mismatch = np.any(np.abs(isolated.astype(np.int16) - declared) > 1, axis=2)
                    if mismatch.any():
                        contradictions[key] = dict(isolated_vs_declared_pixels=int(mismatch.sum()),
                                                  source="full-frame texture reproduced in isolation")
                    elif np.max(np.abs(isolated.astype(np.int16) - hero)) <= 1:
                        contradictions[key] = dict(background_alone_reproduces_hero=True)
            if contradictions:
                readings["background_contradictions"] = contradictions
                return finding("recomposition", DEFECT, "Isolated full-frame texture contradicts layer delivery", readings)
            if failures:
                return finding("recomposition", DEFECT, {"unsubstantiated_subjects": failures}, readings)
            if unbound:
                return finding("recomposition", UNKNOWN, {"unbound_layers": unbound}, readings)
            if sum(r["inside_alpha"] >= r["minimum_inside"] for r in contributions.values()) < 2:
                return finding("recomposition", DEFECT, "Fewer than two independent visible layer contributions", readings)
        except (OSError, subprocess.TimeoutExpired, ValueError, KeyError) as exc:
            return finding("recomposition", UNKNOWN, str(exc), readings)
    return finding("recomposition", CLEAN, "Delivery replay and independent layer ablations", readings)


def _load_ui_font(size: int):
    candidates = [
        STUDIO_ROOT / "assets" / "fonts" / "Bahnschrift.ttf",
        STUDIO_ROOT / "assets" / "fonts" / "OPlusSans3-Bold.ttf",
        STUDIO_ROOT / "assets" / "fonts" / "Inter-Bold.otf",
        Path("C:/Windows/Fonts/bahnschrift.ttf"),
    ]
    for path in candidates:
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size)
            except OSError:
                continue
    return ImageFont.load_default()


def _auto_hd_zoom_crops(layer_stats: dict, w: int, h: int) -> list[tuple[str, tuple[int, int, int, int]]]:
    tile_w, tile_h = 420, 230

    def _clamp_box(cx: int, cy: int) -> tuple[int, int, int, int]:
        x0 = max(0, min(w - tile_w, cx - tile_w // 2))
        y0 = max(0, min(h - tile_h, cy - tile_h // 2))
        return (x0, y0, min(w, x0 + tile_w), min(h, y0 + tile_h))

    crops: list[tuple[str, tuple[int, int, int, int]]] = []
    op_b = (layer_stats.get("operator") or {}).get("bbox")
    we_b = (layer_stats.get("weapon") or {}).get("bbox")
    hf_b = (layer_stats.get("hand_front") or {}).get("bbox")

    if op_b:
        crops.append(("HEAD / UPPER", _clamp_box((op_b[0] + op_b[2]) // 2, op_b[1] + tile_h // 2 - 12)))
    else:
        crops.append(("UPPER CENTER", _clamp_box(w // 2, h // 3)))

    if hf_b:
        crops.append(("HAND / GUARD", _clamp_box((hf_b[0] + hf_b[2]) // 2 - 40, (hf_b[1] + hf_b[3]) // 2)))
    elif we_b:
        crops.append(("WEAPON HILT", _clamp_box(we_b[2] - 80, (we_b[1] + we_b[3]) // 2)))
    else:
        crops.append(("CENTER", _clamp_box(w // 2, h // 2)))

    if we_b:
        crops.append(("WEAPON MID", _clamp_box((we_b[0] + we_b[2]) // 2, (we_b[1] + we_b[3]) // 2)))
        crops.append(("WEAPON TIP", _clamp_box(we_b[0] + tile_w // 3, we_b[3] - tile_h // 3)))
    else:
        crops.append(("MID LEFT", _clamp_box(w // 3, h // 2)))
        crops.append(("LOWER RIGHT", _clamp_box((2 * w) // 3, (2 * h) // 3)))
    return crops


def _render_qa_zoom_collage(
    hero_rgb: np.ndarray,
    subjects: dict[str, np.ndarray],
    layer_stats: dict,
    out_path: Path,
    reference=None,
    labels=("HERO", "BASE"),
) -> Path:
    h, w = hero_rgb.shape[:2]
    white = Image.new("RGBA", (w, h), "white")
    for rgba in subjects.values():
        white.alpha_composite(Image.fromarray(rgba))
    third = (Image.fromarray(reference).convert("RGB") if reference is not None
             else Image.new("RGB", (w, h), (18, 18, 22)))
    rows = [(labels[0], Image.fromarray(hero_rgb)), ("CUTOUT / WHITE", white),
            (labels[1] if reference is not None else "NO REFERENCE", third)]
    crops = _auto_hd_zoom_crops(layer_stats, w, h)
    pad, title_h = 12, 28
    tile_w = max(96, max(box[2] - box[0] for _, box in crops))
    tile_h = max(box[3] - box[1] for _, box in crops)
    sheet = Image.new("RGB", (4*(tile_w+pad)+pad, 3*(tile_h+title_h+pad)+pad), (18, 21, 30))
    draw = ImageDraw.Draw(sheet)
    font = _load_ui_font(15)
    for row, (label, image) in enumerate(rows):
        y = pad + row*(tile_h+title_h+pad)
        for col, (_, box) in enumerate(crops):
            x = pad + col*(tile_w+pad)
            draw.text((x, y), f"{label}  {box[0]},{box[1]}", fill=(235, 240, 250), font=font)
            sheet.paste(image.crop(box), (x, y+title_h))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


def _blend_pass(base, pixels, row):
    """Float compositor buffers hold premultiplied sRGB code values, as in core.stack.

    Keep float precision between passes and round only when packing straight
    RGBA8. These are compositor code values. Blender's display transform on
    a translucent render is part of the blender_native verifier. The first
    pass supplies the backdrop. Normal is source-over. _blend_over
    keeps backdrop alpha, uses its buffer RGB and unpremultiplies the source.
    An alpha-zero source leaves the backdrop unchanged. For an opaque gray
    backdrop 200 and gray source 160 at alpha 128, Add gives 228 (clamp to
    255 before interpolating). Multiply gives 163, Screen gives 217.
    """
    src = pixels[..., :3].astype(np.float32) / 255
    a = pixels[..., 3:].astype(np.float32) * (row.get("opacity", 1) / 255)
    mode = layered_blend_mode(row.get("blend_mode", "normal"))
    if base is None:
        return np.concatenate((src * a, a), axis=2)
    b, ba = base[..., :3], base[..., 3:]
    if mode == "normal":
        return np.concatenate((b * (1-a) + src*a, ba * (1-a) + a), axis=2)
    if mode == "screen":
        color = b + src - b*src
    elif mode == "multiply":
        color = b*src
    elif mode == "overlay":
        color = np.where(b < .5, 2*b*src, 1 - 2*(1-b)*(1-src))
    elif mode == "soft-light":
        d = np.where(b < .25, ((16*b - 12)*b + 4)*b, np.sqrt(b))
        color = np.where(src < .5, b - (1-2*src)*b*(1-b), b + (2*src-1)*(d-b))
    else:
        color = np.minimum(1, b + src)
    return np.concatenate((b * (1-a) + color*a, ba), axis=2)


def _stack_pixels(tiles, entries, mode, skip=None):
    if mode == "srgb8_straight_over":
        result = Image.new("RGBA", (tiles[0].shape[1], tiles[0].shape[0]))
        for i, pixels in enumerate(tiles):
            if i != skip:
                result.alpha_composite(Image.fromarray(pixels))
        return np.asarray(result)
    base = None
    for i, (pixels, row) in enumerate(zip(tiles, entries, strict=True)):
        if i != skip:
            base = _blend_pass(base, pixels, row)
    if base is None:
        return np.zeros_like(tiles[0])
    a = base[..., 3:]
    base[..., :3] = np.divide(base[..., :3], a, out=np.zeros_like(base[..., :3]), where=a > 0)
    return np.uint8(np.rint(np.clip(base, 0, 1) * 255))


def _recompose(layers, hero, mode, entries=()):
    if mode not in ("srgb8_layered", "srgb8_straight_over") or not layers:
        return finding("recomposition", UNKNOWN, "Missing layer stack or unsupported composite mode",
                       {"composite": mode})
    if not entries:
        entries = [{} for _ in layers]
    # Work in strips, bounding scratch memory even for native-resolution stacks.
    h, w = hero.shape[:2]
    contributions = dict.fromkeys(layers, 0)
    max_delta = bad_px = 0
    worst_xy = None
    for top in range(0, h, 128):
        sl = slice(top, min(h, top + 128))
        tiles = [a[sl] for a in layers.values()]
        result = _stack_pixels(tiles, entries, mode)
        for i, name in enumerate(layers):
            without = _stack_pixels(tiles, entries, mode, skip=i)
            contributions[name] += int(np.any(result != without, axis=2).sum())
        diff = np.abs(result.astype(np.int16) - hero[sl].astype(np.int16))
        # Straight RGB has no defined visible value when both alpha values are zero.
        diff[(result[:, :, 3] == 0) & (hero[sl, :, 3] == 0)] = 0
        per_pixel = diff.max(axis=2)
        bad_px += int((per_pixel > 1).sum())
        if (peak := int(per_pixel.max())) > max_delta:
            y, x = np.unravel_index(per_pixel.argmax(), per_pixel.shape)
            max_delta, worst_xy = peak, [int(x), top + int(y)]
    visible = {name: dict(changed_pixels=n, note="visible difference" if n else
                          "no visible difference in this frame") for name, n in contributions.items()}
    return finding("recomposition", DEFECT if bad_px else CLEAN, f"{mode} in z_order",
                   dict(max_channel_error=max_delta, tolerance=1, mismatched_pixels=bad_px,
                        worst_xy=worst_xy, visible_contribution=visible))


def _semantic_role(row):
    aliases = {"subject": "operator", "character": "operator", "background": "bg_base",
               "clean_plate": "bg_base", "front_hand": "hand_front"}
    role = row["role"]
    return aliases.get(role, role)


def _scene_bodies(frame):
    """Cheap candidate text & font metadata collection. No render, mesh conversion or ray casts."""
    import bpy
    from pathlib import Path

    scene = bpy.context.scene
    if frame is not None:
        scene.frame_set(frame)
    tree = getattr(scene, "compositing_node_group", None)
    pass_names = None
    if scene.render.use_compositing and tree and tree.nodes:
        out = next((n for n in tree.nodes if n.type == "GROUP_OUTPUT" and n.is_active_output), None)
        if out and out.inputs.get("Image"):
            pass_names = {n.layer for n, _ in _linked_sources(out.inputs["Image"])
                          if n.bl_idname == "CompositorNodeRLayers" and n.scene in (None, scene)}

    def render_objects(collection):
        if collection.exclude or collection.collection.hide_render:
            return
        yield from collection.collection.objects
        for child in collection.children:
            yield from render_objects(child)

    bodies = set()
    fonts = []
    seen_objs = set()
    for layer in scene.view_layers:
        if not layer.use or pass_names is not None and layer.name not in pass_names:
            continue
        for obj in render_objects(layer.layer_collection):
            if obj.hide_render or not obj.visible_camera:
                continue
            if obj.type == "FONT":
                curve = obj.data
                if curve.body and curve.body.strip():
                    bodies.add(curve.body)
                    if obj.name not in seen_objs:
                        seen_objs.add(obj.name)
                        used = {}
                        for ch, fmt in zip(curve.body, curve.body_format):
                            if ch.isspace():
                                continue
                            key = "font" + ("_bold" if fmt.use_bold else "") + ("_italic" if fmt.use_italic else "")
                            font = getattr(curve, key) or curve.font
                            if font and font.name not in used:
                                fpath = bpy.path.abspath(font.filepath, library=font.library)
                                builtin = font.filepath == "<builtin>"
                                used[font.name] = dict(
                                    path=fpath, packed=bool(font.packed_file), builtin=builtin,
                                    resolved=builtin or bool(font.packed_file) or Path(fpath).is_file(),
                                )
                        fonts.append(dict(
                            object=obj.name, fonts=used,
                            extrude=float(curve.extrude), bevel_depth=float(curve.bevel_depth),
                        ))
            elif obj.get("k2d_kind") == "text":
                text_val = obj.get("k2d_text_text", "")
                if text_val and text_val.strip():
                    bodies.add(text_val)
    return dict(bodies=sorted(filter(None, bodies)), fonts=fonts)


def _cached_scene_text_meta(blend, frame, directory):
    stat = blend.stat()
    key = [2, str(blend.resolve()), stat.st_mtime_ns, stat.st_size, frame]
    cache = directory / "scene_copy.json"
    try:
        saved = _read_json(cache)
        if saved.get("fingerprint") == key and isinstance(saved.get("bodies"), list) and all(
                isinstance(v, str) for v in saved["bodies"]):
            fonts = saved.get("fonts")
            if isinstance(fonts, list):
                return dict(bodies=saved["bodies"], fonts=fonts), "hit"
    except (OSError, ValueError):
        pass
    binary = os.environ.get("BLENDER_EXE") or shutil.which("blender") or "blender"
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        options, result = Path(tmp) / "options.json", Path(tmp) / "copy.json"
        options.write_text(json.dumps({"frame": frame}), encoding="utf8")
        proc = subprocess.run([binary, "-b", "--factory-startup", "--disable-autoexec", str(blend.resolve()),
                               "--python-exit-code", "1", "-P", str(Path(__file__).resolve()), "--",
                               "--inspect-copy", str(options), str(result)], capture_output=True, timeout=45)
        if proc.returncode or not result.exists():
            raise ValueError("Blender could not read scene text")
        raw = json.loads(result.read_text(encoding="utf8"))
        if isinstance(raw, list):
            meta = dict(bodies=raw, fonts=[])
        elif isinstance(raw, dict):
            meta = dict(bodies=list(raw.get("bodies") or []), fonts=list(raw.get("fonts") or []))
        else:
            raise ValueError("Unexpected scene text payload")
        result.write_text(json.dumps(dict(fingerprint=key, **meta)), encoding="utf8")
        result.replace(cache)
    return meta, "miss"


def _cached_scene_bodies(blend, frame, directory):
    meta, cache = _cached_scene_text_meta(blend, frame, directory)
    return meta["bodies"], cache


_DENIED_FONT_FAMILIES = (
    (*(check.DEFAULT_BANNED_FONTS if not _WORKER else ()),
     "notoserifsc", "noto serif sc", "georgia", "agencyfb", "agency fb", "times new roman")
)
_PLACEHOLDER = re.compile(
    r"(?<![a-z0-9])(?:"
    r"protocol[ -]+(?:cut[ -]?in|zero|alpha|beta|init|override|unit|sync|mode)"
    r"|terminus[ -]+cut[ -]?in|cut[ -]in|keyframe|placeholder"
    r"|demo|sample|tactical[ -]+unit|test[ -]+title|system[ -]+override|lorem(?: ipsum)?"
    r")(?![a-z0-9])",
    re.I,
)
_DOUBLE_SLASH = re.compile(r"(?://|／／)")


# Inspect Chromium's parsed CSS and laid-out text. Its cascade, SVG inheritance,
# escaped identifiers and nested rules are the same ones used to export the art.
_INSPECT_DOCUMENT = r"""() => {
    const families = [], faces = [], styles = [], texts = new Set(), issues = [];
    let responsive = false;
    const clean = s => s.replace(/\s+/g, ' ').trim();
    function declarations(style) {
        if (!style) return;
        if (style.fontFamily) families.push(style.fontFamily);
        for (const key of ['transform', 'perspective', 'text-shadow']) {
            if (style.getPropertyValue(key)) styles.push([key, style.getPropertyValue(key)]);
        }
    }
    function rules(list) {
        for (const rule of list) {
            if (['CSSMediaRule','CSSContainerRule'].includes(rule.constructor.name)) responsive=true;
            declarations(rule.style);
            if (rule.type === CSSRule.FONT_FACE_RULE) {
                faces.push([rule.style.fontFamily, rule.style.getPropertyValue('src')]);
            }
            if (rule.cssRules) rules(rule.cssRules);
        }
    }
    for (const sheet of document.styleSheets) rules(sheet.cssRules);
    // CSSOM keeps only the last declaration of a repeated property. Inspect
    // authored alternatives as well, respecting quoted strings and functions.
    function authored(css) {
        let part='', depth=0;
        const blocks=[];
        function property() {
            const m=part.match(/^\s*([\w-]+)\s*:\s*([\s\S]+?)\s*(?:!important\s*)?$/i);
            if (!m) return;
            const key=m[1].toLowerCase(), value=m[2];
            if (key==='font-family') families.push(value);
            if (key==='src' && blocks.at(-1)==='@font-face') faces.push(['', value]);
            if (['perspective','transform','text-shadow'].includes(key)) styles.push([key,value]);
        }
        for (const [token] of css.matchAll(/\/\*[\s\S]*?\*\/|"(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\])*'|\\[\s\S]|[(){};]|[^/'"\\(){};]+|[\s\S]/g)) {
            if (token.startsWith('/*')) continue;
            if (token==='(') depth++;
            if (token===')') depth--;
            if (!depth && token==='{') { blocks.push(part.trim().toLowerCase()); part=''; }
            else if (!depth && (token===';' || token==='}')) {
                property(); part=''; if (token==='}') blocks.pop();
            } else part+=token;
        }
        property();
    }
    for (const el of document.querySelectorAll('style')) authored(el.textContent);
    for (const el of document.querySelectorAll('[style]')) authored(el.getAttribute('style'));
    // SVG documents opened on their own can get a browser-supplied XML viewer.
    // Inspect only the authored document and fail closed on parser errors.
    if (document.querySelector('parsererror')) issues.push('Invalid SVG document');
    const groups = new Map();
    const walker = document.createTreeWalker(document.documentElement, NodeFilter.SHOW_TEXT);
    while (walker.nextNode()) {
        const node = walker.currentNode, el = node.parentElement;
        if (!el || el.closest('head,style,script,title,desc,template,metadata')) continue;
        const svg = el.namespaceURI === 'http://www.w3.org/2000/svg';
        if (svg && !el.closest('text,tspan,textPath')) continue;
        let rendered = true;
        for (let a = el; a; a = a.parentElement) {
            const cs = getComputedStyle(a);
            if (cs.display === 'none' || cs.opacity === '0' || cs.contentVisibility === 'hidden') rendered = false;
        }
        const cs = getComputedStyle(el);
        if (!rendered || cs.visibility !== 'visible') continue;
        const range = new Range();
        range.selectNodeContents(node);
        if (!range.getClientRects().length && !svg) continue;
        for (let block = el; block; block = block.parentElement) {
            if (block.localName === 'text' || !['contents','inline'].includes(getComputedStyle(block).display)) {
                groups.set(block, (groups.get(block) || '') + node.data);
                break;
            }
        }
        if (!clean(node.data)) continue;
        texts.add(clean(node.data));
        families.push(cs.fontFamily);
        declarations(cs);
    }
    for (const line of groups.values()) if (clean(line)) texts.add(clean(line));
    for (const el of document.querySelectorAll('*')) {
        declarations(el.style);
        if (el.hasAttribute('font-family')) families.push(el.getAttribute('font-family'));
        if (el.hasAttribute('transform')) styles.push(['transform', el.getAttribute('transform')]);
        for (const key of ['backgroundImage','borderImageSource','maskImage','listStyleImage']) {
            const value=getComputedStyle(el)[key] || '';
            if (/url\(\s*["']?data:/i.test(value)) issues.push('Untraced embedded image: '+key);
        }
        for (const pseudo of ['::before','::after','::marker']) {
            const cs = getComputedStyle(el, pseudo);
            if (cs.content && !['none','normal','""',"''"].includes(cs.content)) {
                // CSSOM serializes literal generated strings with quotes.
                if (/^"[^"]*"$/.test(cs.content)) texts.add(cs.content.slice(1,-1));
                else issues.push('Unresolved generated content: ' + cs.content);
                families.push(cs.fontFamily);
                declarations(cs);
            }
        }
        if (el.localName==='script' && (!el.type || /javascript|module/i.test(el.type)))
            issues.push('Script-generated pixels cannot be inspected statically');
        if (['image','img','canvas','iframe','object','embed','video','input','textarea'].includes(el.localName))
            issues.push('Untraced pixel source: ' + el.localName);
    }
    return {texts:[...texts], families:[...new Set(families)], faces, styles, issues,
            responsive:responsive || !!document.querySelector('style[media]'), baseURI:document.baseURI};
}"""


# No driver installation or visible browser session. CDP disables page scripts,
# intercepts every request and permits only the declared document and local fonts.
# The same isolated page supplies exact export pixels and a no-lettering witness.
_SOURCE_BROWSER = r"""
const fs = require('node:fs'), path = require('node:path'), {spawn} = require('node:child_process');
async function main(job) {
    const child = spawn(job.browser, ['--headless=new','--no-sandbox','--disable-gpu','--disable-extensions',
        '--disable-background-networking','--allow-file-access-from-files','--hide-scrollbars',
        '--no-first-run','--remote-debugging-port=0','--user-data-dir='+job.directory,'about:blank'],
        {stdio:'ignore', windowsHide:true});
    let socket;
    const deadline=setTimeout(()=>{
        if (socket?.readyState===1) socket.send(JSON.stringify({id:0,method:'Browser.close'}));
        else child.kill();
        process.stderr.write('Document inspection timed out');
        process.exitCode=1;
    }, job.timeout*1000);
    try {
        const portFile = path.join(job.directory,'DevToolsActivePort');
        for (let n=0; !fs.existsSync(portFile) && n<200; n++) await new Promise(r=>setTimeout(r,50));
        const [port, endpoint] = fs.readFileSync(portFile,'utf8').trim().split(/\r?\n/);
        socket = new WebSocket('ws://127.0.0.1:'+port+endpoint);
        await new Promise((ok,fail)=>{socket.onopen=ok; socket.onerror=fail;});
        let id=0, sessionId, current, loaded, blocked;
        const waiting = new Map();
        function send(method, params={}, session=sessionId) {
            const seq=++id;
            return new Promise((ok,fail)=>{
                waiting.set(seq,{ok,fail});
                socket.send(JSON.stringify({id:seq,method,params,sessionId:session}));
            });
        }
        socket.onmessage = ({data})=>{
            const msg=JSON.parse(data);
            if (msg.id) {
                const p=waiting.get(msg.id);
                if (msg.error) p.fail(Error(msg.error.message)); else p.ok(msg.result);
                waiting.delete(msg.id);
            } else if (msg.method==='Page.loadEventFired' && loaded) { loaded(); loaded=null; }
            else if (msg.method==='Fetch.requestPaused') {
                const {requestId,resourceType,request}=msg.params;
                const allow = (resourceType==='Document' && request.url===current) ||
                              (resourceType==='Font' && /^file:\/\/\//i.test(request.url));
                if (!allow) blocked.push(request.url.slice(0,200));
                send(allow?'Fetch.continueRequest':'Fetch.failRequest',
                     allow?{requestId}:{requestId,errorReason:'BlockedByClient'});
            }
        };
        const {targetId} = await send('Target.createTarget',{url:'about:blank'});
        sessionId = (await send('Target.attachToTarget',{targetId,flatten:true})).sessionId;
        await send('Page.enable');
        await send('DOM.enable');
        await send('CSS.enable');
        await send('Emulation.setScriptExecutionDisabled',{value:true});
        await send('Emulation.setDefaultBackgroundColorOverride',{color:{r:0,g:0,b:0,a:0}});
        await send('Fetch.enable',{patterns:[{urlPattern:'*'}]});
        const results = [];
        async function evaluate(expression) {
            const r = await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});
            if (r.exceptionDetails) throw Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
            return r.result.value;
        }
        for (const doc of job.documents) {
          try {
            current=doc.url; blocked=[];
            await send('Emulation.setDeviceMetricsOverride',{width:doc.width,height:doc.height,
                       deviceScaleFactor:1,mobile:false});
            const ready = new Promise(ok=>{loaded=ok;});
            const nav = await send('Page.navigate',{url:current});
            if (nav.errorText) throw Error(nav.errorText);
            await ready;
            await evaluate('document.fonts.ready.then(()=>true)');
            const info = await evaluate('('+job.inspect+')()');
            // Catch OS fallback or a local() alias that names a different face.
            info.platformFonts=[];
            const {root} = await send('DOM.getDocument',{depth:-1});
            async function inspectFonts(node) {
                if (!node.children) return;
                if (node.nodeType===1 && node.children.some(c=>c.nodeType===3 && c.nodeValue.trim())) {
                    const {fonts}=await send('CSS.getPlatformFontsForNode',{nodeId:node.nodeId});
                    for (const font of fonts) if (font.glyphCount) info.platformFonts.push(font.familyName);
                }
                for (const c of node.children) await inspectFonts(c);
            }
            await inspectFonts(root);
            info.issues.push(...blocked.map(s=>'Blocked external input: '+s));
            if (doc.replay && !info.issues.length) {
                const save = async file=>{
                    const shot=await send('Page.captureScreenshot',{format:'png'});
                    fs.writeFileSync(file,Buffer.from(shot.data,'base64'));
                };
                await save(doc.replay);
                // Preserve layout and backgrounds while suppressing glyph paint.
                const {styleSheetId}=await send('CSS.createStyleSheet',{frameId:nav.frameId});
                await send('CSS.setStyleSheetText',{styleSheetId, text:
                    '* , *::before, *::after {-webkit-text-fill-color:transparent!important;'+
                    '-webkit-text-stroke-color:transparent!important;text-shadow:none!important}'+
                    'text,tspan,textPath {opacity:0!important}'});
                await save(doc.replay+'.muted.png');
            }
            results.push(info);
          } catch (e) {
            results.push({texts:[],families:[],faces:[],styles:[],platformFonts:[],issues:[String(e)]});
          }
        }
        process.stdout.write(JSON.stringify(results));
    } finally {
        clearTimeout(deadline);
        if (socket?.readyState===1) socket.send(JSON.stringify({id:0,method:'Browser.close'}));
        socket?.close();
        if (child.exitCode===null) {
            const timer=setTimeout(()=>child.kill(),1500);
            await new Promise(ok=>child.once('exit',ok)); clearTimeout(timer);
        }
    }
}
main(JSON.parse(fs.readFileSync(0,'utf8'))).catch(e=>{console.error(e);process.exitCode=1});
"""


def _source_browser(documents, directory):
    if __package__:
        from .render_html_layer import find_headless_browser
    else:
        from render_html_layer import find_headless_browser
    timeout = 30 + 6*len(documents)
    job = dict(browser=find_headless_browser(), documents=documents, directory=str(directory),
               inspect=_INSPECT_DOCUMENT, timeout=timeout)
    result = subprocess.run(["node", "-e", _SOURCE_BROWSER], input=json.dumps(job), capture_output=True,
                            encoding="utf8", errors="replace", timeout=timeout+10)
    if result.returncode:
        raise ValueError("HTML/SVG inspection failed: " + result.stderr[-1200:])
    return json.loads(result.stdout)


_FONT_URL = re.compile(r"""(url|local)\(\s*(?:"([^"]*)"|'([^']*)'|([^)]*?))\s*\)""", re.I)
_GENERIC = {"serif", "sans-serif", "monospace", "cursive", "fantasy", "system-ui", "emoji", "math",
            "fangsong", "ui-serif", "ui-sans-serif", "ui-monospace", "ui-rounded"}


def _extrusion_shadow(value):
    # A flat outline has offsets in different directions. Stacked hard shadows
    # at successive depths along one direction imitate an extruded letter.
    vectors = []
    for shadow in re.split(r",(?![^()]*\))", value):
        lengths = re.findall(r"(?:^|\s)([+-]?(?:\d*\.)?\d+)(?:px|em|rem|pt)?(?=\s|$)",
                             re.sub(r"\([^()]*\)", "", shadow).strip())
        if len(lengths) >= 2 and (len(lengths) < 3 or float(lengths[2]) == 0):
            x, y = map(float, lengths[:2])
            if (x or y) and any(abs(x*b-y*a) < 1e-6 and x*a+y*b > 0 and (x,y) != (a,b)
                                for a,b in vectors):
                return True
            vectors.append((x,y))
    return False


def _source_properties(path, info):
    defects, errors = set(), set(info["issues"])
    checked = set()
    face_sources = set()

    def font(name):
        checked.add(name)
        if (not check.check_font_compliance(name, banned_families=_DENIED_FONT_FAMILIES).ok
                or Path(name).name.casefold().startswith("st")):
            defects.add(f"Restricted font: {name}")

    for family_name in info["platformFonts"]:
        font(family_name)

    faces = set()
    for family, src in info["faces"]:
        family = family.strip("'\"")
        if family:
            font(family)
            faces.add(family.casefold())
        refs = list(_FONT_URL.finditer(src))
        if not refs:
            errors.add(f"Unresolved @font-face: {family}")
        for match in refs:
            value = next(s for s in match.groups()[1:] if s is not None)
            if match[1].lower() == "local":
                font(value)
                face_sources.add((family, "local", value))
                continue
            url = urlsplit(urljoin(info.get("baseURI", path.as_uri()), value))
            face_sources.add((family, "url", url.geturl()))
            if url.scheme != "file" or url.netloc not in ("", "localhost"):
                errors.add(f"Unresolved font URL: {value}")
                continue
            file = Path(url2pathname(url.path))
            font(file.name)
            try:
                # Inspect the internal family too: a renamed banned font must still fail.
                family_name, _ = ImageFont.truetype(str(file), 16).getname() if file.is_file() else (None, None)
                if not family_name:
                    raise OSError
                font(family_name)
            except (OSError, ValueError):
                errors.add(f"Missing or unreadable font file: {file}")
    for declaration in info["families"]:
        names = [s.strip().strip("'\"") for s in re.split(r""",(?=(?:[^"']|"[^"]*"|'[^']*')*$)""", declaration)]
        paired = False
        for s in names:
            if s.casefold() in _GENERIC and not paired:
                errors.add(f"Unverified generic font fallback: {declaration}")
            # Keep every explicitly banned name visible, including FangSong.
            if s.casefold() not in _GENERIC or s.casefold() == "fangsong":
                font(s)
            paired |= s.casefold() in faces
    for prop, value in info["styles"]:
        if ((prop == "perspective" and value != "none")
                or re.search(r"\b(?:perspective|rotate[xy]|translatez|matrix3d|rotate3d|translate3d)\s*\(", value, re.I)
                or (prop == "text-shadow" and _extrusion_shadow(value))):
            defects.add(f"3D lettering: {prop}: {value}")
    return dict(texts=info["texts"], fonts=sorted(checked), defects=sorted(defects), errors=sorted(errors),
                font_face_sources=[dict(family=f, kind=k, source=s) for f,k,s in sorted(face_sources) if f],
                responsive=info.get("responsive", False))


def _parse_html_svg_sources(manifest, base, *, replay_dir=None, scale=1):
    paths = list(manifest.get("source_html_files", ()))
    bound = set()
    for row in manifest.get("layers", ()) if manifest.get("manifest_version") == 2 else ():
        for key in ("source_html", "source_svg"):
            if key in row:
                paths.append(row[key])
                if row["role"] in TEXT_ROLES:
                    bound.add(row[key])
    records, documents = {}, []
    size = manifest.get("canvas", {})
    for raw in dict.fromkeys(paths):
        path = (base / raw).resolve()
        records[raw] = dict(texts=[], fonts=[], defects=[], errors=[])
        if not path.is_file():
            records[raw]["errors"].append(f"Missing HTML/SVG source: {path}")
            continue
        doc = dict(url=path.as_uri(), width=size.get("width", 1920)*scale, height=size.get("height", 960)*scale)
        if replay_dir and raw in bound:
            doc["replay"] = str(replay_dir / f"source-{scale}x-{len(documents)}.png")
        documents.append((raw, path, doc))
    if documents:
        try:
            with tempfile.TemporaryDirectory(prefix="oneshot-source-", ignore_cleanup_errors=True) as profile:
                data = _source_browser([item[2] for item in documents], Path(profile))
            for (raw, path, doc), info in zip(documents, data, strict=True):
                records[raw] = _source_properties(path, info)
                if doc.get("replay") and Path(doc["replay"]).is_file():
                    records[raw]["replay"] = doc["replay"]
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            for raw, _, _ in documents:
                records[raw]["errors"].append(str(exc))
    if scale == 1:
        # Fast/copy-only scans have no PNG replay to select a viewport.
        # Inspect responsive lettering at both supported export scales.
        responsive = [raw for raw,r in records.items() if r.get("responsive") and not r.get("replay")]
        if responsive:
            subset = dict(manifest, layers=[], source_html_files=responsive)
            for raw, alt in _parse_html_svg_sources(subset, base, scale=2).items():
                _merge_source_readings(records[raw], alt)
    return records


def _merge_source_readings(record, alternate):
    for key in ("texts", "fonts", "defects", "errors"):
        record[key] = sorted(set(record[key]).union(alternate[key]))


def _replay_rgba(path, size):
    rgba = _load_rgba(Path(path))
    if rgba.shape[1::-1] == size:
        return rgba
    # Match the production renderer's supersampled straight-alpha export.
    if __package__:
        from .render_html_layer import _downscale_rgba_premul
    else:
        from render_html_layer import _downscale_rgba_premul
    return _downscale_rgba_premul(rgba, *size)


def _same_visible_rgba(first, second):
    if first.shape != second.shape:
        return False
    active = (first[:, :, 3] | second[:, :, 3]) != 0
    return np.array_equal(first[active], second[active])


def _display_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from _display_strings(item)
    elif isinstance(value, dict):
        for key in ("title", "subtitle", "body", "text", "label", "kicker", "caption",
                    "headline", "eyebrow", "microcopy", "lines"):
            yield from _display_strings(value.get(key))


def _sourced_copy(value):
    """Accept {literal: source}, {text, source}, or a list of sourced records."""
    if isinstance(value, list):
        for item in value:
            yield from _sourced_copy(item)
    elif isinstance(value, dict):
        if "text" in value:
            if isinstance(value.get("source"), str) and value["source"].strip():
                yield from _display_strings(value["text"])
        else:
            for literal, source in value.items():
                if isinstance(source, dict):
                    source = source.get("source")
                if isinstance(source, str) and source.strip():
                    yield literal


def copy_placeholder_guard(plan, manifest, blend, directory, sources=None):
    fields, sourced = set(), set()
    sources = _parse_html_svg_sources(manifest, directory) if sources is None else sources
    for record in sources.values():
        fields.update(record["texts"])
    records = [plan, manifest]
    if isinstance(manifest.get("layers"), list):
        records.extend(manifest["layers"])
    for record in records:
        fields.update(_display_strings(record.get("display_copy")))
        for key in ("title_text", "subtitle_text", "caption_text"):
            fields.update(_display_strings(record.get(key)))
        if record.get("role") in TEXT_ROLES:
            for key in ("body", "text"):
                fields.update(_display_strings(record.get(key)))
        sourced.update(s.strip().casefold() for s in _sourced_copy(record.get("copy_provenance")))
    cache, error = None, None
    if blend is not None:
        try:
            bodies, cache = _cached_scene_bodies(blend, manifest.get("render_frame"), directory)
            fields.update(bodies)
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            error = str(exc)
    source = plan.get("source") or plan.get("source_4k") or plan.get("source_frame") or ""
    filename = Path(source.get("path", "") if isinstance(source, dict) else source).stem
    # Ignore resolution labels such as 4k and 1080p.
    numbers = {n.lstrip("0") or "0" for n in re.findall(r"(?<!\d)(\d+)(?![\dkp])", filename, re.I)}
    hits = []
    for line in sorted(fields):
        # Placeholders and AI double-slash dividers are never self-exemptible via copy_provenance;
        # copy_provenance only exempts legitimately sourced numeric tokens coinciding with filename numbers.
        tokens = [(m.group(), "placeholder") for m in _PLACEHOLDER.finditer(line)]
        tokens.extend((m.group(), "ai_double_slash") for m in _DOUBLE_SLASH.finditer(line))
        if line.strip().casefold() not in sourced:
            for m in re.finditer(r"(?<![a-z\d])(?:[fF](?=\d))?(\d+)([sSfF])?(?![a-z\d])", line):
                token, digits = m.group(0), m.group(1)
                if (digits.lstrip("0") or "0") in numbers and token.casefold() not in sourced:
                    tokens.append((token, "source_filename_number"))
        for token, kind in tokens:
            hits.append(dict(text=line, token=token, reason=kind))
    incomplete = [s for r in sources.values() for s in r["errors"]]
    status = DEFECT if hits else UNKNOWN if error or incomplete else CLEAN if fields else (
        NA if manifest.get("has_text", plan.get("has_text")) is False else UNKNOWN)
    return finding("copy_placeholder_guard", status, error or incomplete or "Scene, graphic sources and declared display copy",
                   dict(scene_cache=cache, texts=sorted(fields), matches=hits))


def font_fast_guard(plan, manifest, blend, directory, cli_fonts=None, sources=None):
    """Fast font compliance + 3D-extrusion guard using cached scene text metadata and declared font lists."""
    declared = []
    for source in (cli_fonts or (), manifest.get("fonts") or (), plan.get("fonts") or ()):
        if isinstance(source, (list, tuple)):
            for item in source:
                if isinstance(item, str) and item.strip():
                    declared.append(item.strip())
    scene_fonts = []
    cache, error = None, None
    if blend is not None:
        try:
            meta, cache = _cached_scene_text_meta(blend, manifest.get("render_frame"), directory)
            scene_fonts = meta.get("fonts") or []
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            error = str(exc)

    sources = _parse_html_svg_sources(manifest, directory) if sources is None else sources
    defects = [s for r in sources.values() for s in r["defects"]]
    incomplete = [s for r in sources.values() for s in r["errors"]]
    checked = []
    for path_or_name in dict.fromkeys(declared):
        checked.append(path_or_name)
        if not check.check_font_compliance([path_or_name], banned_families=_DENIED_FONT_FAMILIES).ok:
            defects.append(f"Restricted font: {path_or_name}")
    for obj in scene_fonts:
        if obj.get("extrude", 0.0) > 0 or obj.get("bevel_depth", 0.0) > 0:
            defects.append(f"3D lettering: {obj['object']}")
        for fname, info in (obj.get("fonts") or {}).items():
            fpath = info.get("path", "")
            checked.append(f"{fname} ({fpath})" if fpath else fname)
            if not check.check_font_compliance([fname, fpath], banned_families=_DENIED_FONT_FAMILIES).ok:
                defects.append(f"Restricted font: {fname}")

    has_text = manifest.get("has_text", plan.get("has_text"))
    readings = dict(scene_cache=cache, sources=sources, declared_fonts=list(dict.fromkeys(declared)),
                    scene_font_objects=scene_fonts, defects=defects)
    if defects:
        return finding("font_fast_guard", DEFECT, defects, readings)
    if incomplete:
        return finding("font_fast_guard", UNKNOWN, incomplete, readings)
    if error and not checked:
        return finding("font_fast_guard", UNKNOWN, error, readings)
    if checked or scene_fonts or any(r["fonts"] for r in sources.values()):
        return finding("font_fast_guard", CLEAN, "Declared and scene font compliance checked", readings)
    if has_text is False:
        return finding("font_fast_guard", NA, "Confirmed text-free delivery", readings, required=False)
    return finding("font_fast_guard", UNKNOWN, "No font declarations or scene FONT metadata found", readings)


def _zoom_location(args):
    if args.zoom_out:
        return None if args.zoom_out.lower() == "none" else Path(args.zoom_out)
    return Path(args.out).parent / "qa_zoom_100pct.png"


def _matte_bundle(args, checks, payload):
    plan_path = Path(args.plan) if args.plan else args.matte_dir.parent / "plan.json"
    plan = _read_json(plan_path) if plan_path.is_file() else {}
    source = _source_crop(plan, args.source_active, [plan_path.parent, STUDIO_ROOT])
    checks.append(_edge_result({}, args.matte_dir, args, plan=plan, source_info=source))
    zoom = _zoom_location(args)
    if zoom is None:
        return
    layers = {}
    for name in SUBJECT_LAYERS:
        path = args.matte_dir / "layers" / (name + ".png")
        if path.is_file():
            layers[name] = _load_rgba(path)
    if layers:
        first = next(iter(layers.values()))
        canvas = Image.new("RGBA", (first.shape[1], first.shape[0]), "black")
        stats = {}
        for name, layer in layers.items():
            image = Image.fromarray(layer)
            if image.size != canvas.size:
                raise ValueError("Matte layers have inconsistent dimensions")
            canvas.alpha_composite(image)
            stats[name] = {"bbox": image.getchannel("A").getbbox()}
        source_path = args.matte_dir / "source_active_crop.png"
        source = None
        if source_path.is_file():
            with Image.open(source_path) as im:
                source = im.convert("RGBA").resize(canvas.size, Image.Resampling.LANCZOS)
                source = np.array(source)
        _render_qa_zoom_collage(np.array(canvas.convert("RGB")), layers, stats, zoom,
                                source, ("CUTOUT / BLACK", "SOURCE"))
        payload["qa_zoom_100pct"] = str(zoom.resolve())


def _align_source(plan, source, size):
    """Transform the source crop and its normalized observations into hero coordinates."""
    draft = plan.get("motion_draft", {})
    if source is None:
        return None, plan, None, "Source unavailable"
    if "framing" not in plan and "framing" not in draft:
        resized = Image.fromarray(source).resize(size, Image.Resampling.LANCZOS)
        return np.asarray(resized), plan, None, None
    try:
        mapping = framed_mapping(plan, size)
    except (KeyError, TypeError, ValueError) as exc:
        return None, plan, None, f"Cannot map source framing: {exc}"
    projected = {}
    w, h = size
    for name, box in plan.get("protection_zones", {}).items():
        x0, y0 = mapping.point(box[:2])
        x1, y1 = mapping.point(box[2:])
        projected[name] = np.clip([x0 / w, y0 / h, x1 / w, y1 / h], 0, 1).tolist()
    warped = np.asarray(mapping.draw_layer(Image.fromarray(source), size))
    return warped[:, :, :3], dict(plan, protection_zones=projected), warped[:, :, 3] == 255, None


FAST_CHECKS = ("copy_placeholder", "font_fast", "weapon_bloat", "motion_guard", "draft_vs_hero",
               "edge_halo", "highlight_fast")
SCAN_IDS = dict(copy_placeholder="copy_placeholder_guard", font_fast="font_fast_guard",
                weapon_bloat="weapon_bloat_guard",
                motion_guard="motion_curve_and_clip_guard", draft_vs_hero="draft_vs_hero_strip",
                edge_halo="edge_halo_guard", clean_plate="clean_plate_subject_removal",
                weapon_continuity="weapon_continuity", recomposition="recomposition",
                font_2d="font_and_2d_type_check", highlight_detail="highlight_and_detail_check",
                letterbox="letterbox_guard", highlight_fast="highlight_fast")


class _Scan:
    """Load only the inputs needed by the selected checks and share expensive decodes."""
    def __init__(self, args, partial):
        self.args = args
        self.directory = Path(args.out).resolve().parent
        self.directory.mkdir(parents=True, exist_ok=True)
        hint = next((Path(v).resolve().parent for v in
                     (args.manifest, args.plan, args.hero, args.blend, args.matte_dir) if v), Path.cwd())
        self.manifest_path = Path(args.manifest).resolve() if args.manifest else hint / "layer_manifest.json"
        self.base = self.manifest_path.parent
        self.manifest = m = (_read_json(self.manifest_path) if self.manifest_path.exists() or not partial else {})
        if m:
            validate_layer_manifest(m)
        self.v2 = m.get("manifest_version") == 2
        self.hero_path = Path(args.hero).resolve() if args.hero else self.base / m.get("hero", "hero.png")
        self.plan_path = Path(args.plan).resolve() if args.plan else self.base / m.get("plan", "plan.json")
        if self.v2:
            for label, path in (("hero", self.hero_path), ("plan", self.plan_path)):
                if path.resolve() != (self.base / m[label]).resolve():
                    raise ValueError(f"--{label} conflicts with manifest.{label}")
        self.plan = _read_json(self.plan_path) if self.plan_path.is_file() else {}
        if self.plan:
            validate_plan_facts(self.plan)
        self.dirs = [self.plan_path.parent, self.base, self.hero_path.parent, STUDIO_ROOT]
        self.entries = _layer_entries(m) if m else []
        self.rows = {r["id"]: r for r in self.entries}
        self.subject_ids = [r["id"] for r in self.entries if _semantic_role(r) in SUBJECT_LAYERS]
        self.wc = self.plan.get("weapon_check") or {}
        if self.wc and m:
            weapon = self.rows[self.wc["layer_id"]]
            if any(self.rows[k]["z_order"] <= weapon["z_order"] for k in self.wc["valid_occluders"]):
                raise ValueError("Each valid_occluder must identify a layer in front of the weapon")
            if weapon["id"] not in self.subject_ids:
                self.subject_ids.append(weapon["id"])
        self.matte_dir = args.matte_dir
        if self.matte_dir is None and (self.base / "matte/layers_4k").is_dir():
            self.matte_dir = self.base / "matte"
        self.blend = Path(args.blend) if args.blend else self.base / m["blend_file"] if m.get("blend_file") else None
        if self.blend is None and (self.base / "scene.blend").is_file():
            self.blend = self.base / "scene.blend"
        self.scene_rows = [dict(r, path=str((self.base / r["path"]).resolve())) for r in self.entries]
        self.loaded = {}

    def layer(self, name):
        if name not in self.loaded:
            self.loaded[name] = _load_rgba(self.base / self.rows[name]["path"])
        return self.loaded[name]

    @cached_property
    def hero(self):
        return _load_rgba(self.hero_path)

    @cached_property
    def graphic_sources(self):
        sources = _parse_html_svg_sources(self.manifest, self.base, replay_dir=self.replay_dir)
        retry = []
        for row in self.entries:
            for field in ("source_html", "source_svg"):
                raw = row.get(field)
                record = sources.get(raw, {})
                if (row["role"] in TEXT_ROLES and record.get("replay") and not record["defects"]
                        and not record["errors"] and (self.base / row["path"]).is_file()
                        and not _same_visible_rgba(self.layer(row["id"]), _load_rgba(Path(record["replay"])))):
                    retry.append(row)
                    break
        if retry:
            # The studio exporter offers 1x and 2x viewports. Inspect both
            # sets of copy/fonts because responsive art can change at 2x.
            subset = dict(self.manifest, layers=retry, source_html_files=[])
            alternates = _parse_html_svg_sources(subset, self.base, replay_dir=self.replay_dir, scale=2)
            for raw, alt in alternates.items():
                record = sources[raw]
                _merge_source_readings(record, alt)
                if "replay" in alt:
                    record["replay_2x"] = alt["replay"]
        return sources

    @cached_property
    def source(self):
        return _source_crop(self.plan, self.args.source_active, self.dirs)

    @cached_property
    def aligned(self):
        return _align_source(self.plan, self.source[0], self.hero.shape[1::-1])

    @cached_property
    def subjects(self):
        return {k: self.layer(k) for k in self.subject_ids}

    @cached_property
    def background(self):
        return next((self.layer(r["id"]) for r in self.entries if _semantic_role(r) == "bg_base"), None)

    @cached_property
    def weapon_layers(self):
        layers, delivery = {}, []
        for k in [self.wc["layer_id"], *self.wc["valid_occluders"]]:
            path = self.matte_dir / "layers_4k" / (k + ".png") if self.matte_dir else None
            if path and path.is_file():
                layers[k] = _load_rgba(path)
            elif k in self.rows:
                layers[k] = self.layer(k)
                delivery.append(k)
        return layers, delivery

    def weapon(self, bloat):
        name = "weapon_bloat_guard" if bloat else "weapon_continuity"
        if not self.wc:
            declared = any(_semantic_role(r) == "weapon" for r in self.entries)
            return finding(name, UNKNOWN if declared or not self.manifest else NA, "No weapon centerline declared")
        layers, delivery = self.weapon_layers
        source, size = self.source
        if bloat:
            plan = self.plan
            if delivery and "canvas" not in plan and self.v2:
                plan = dict(plan, canvas=self.manifest["canvas"])
            return weapon_bloat(plan, source, layers, self.directory, native_size=size, delivery_ids=delivery)
        return weapon_continuity(self.plan, source, layers, self.directory, native_size=size)

    def recomposition(self):
        return self.recomposed

    @cached_property
    def recomposed(self):
        mode = self.manifest.get("composite", "srgb8_straight_over")
        if mode == "blender_native":
            return native_recomposition(self.blend, self.hero_path, self.manifest.get("render_frame"), self.scene_rows)
        layers = {r["id"]: self.layer(r["id"]) for r in self.entries}
        if any(a.shape != self.hero.shape for a in layers.values()):
            return finding("recomposition", UNKNOWN, "Layer dimensions differ from hero")
        return _recompose(layers, self.hero, mode, self.entries)

    def font_2d(self):
        m = self.manifest
        has_text = m.get("has_text", self.plan.get("has_text"))
        if has_text is not None and type(has_text) is not bool:
            raise ValueError("has_text must be boolean")
        if (any(r["role"] in TEXT_ROLES for r in self.entries)
                or has_text is None and (self.args.fonts or m.get("fonts") or self.plan.get("fonts"))):
            has_text = True
        sources = self.graphic_sources
        text = [r for r in self.entries if r["role"] in TEXT_ROLES]
        verified, errors = set(), []
        mode = m.get("composite", "srgb8_straight_over")
        for row in text:
            declared = [row[k] for k in ("source_html", "source_svg") if k in row]
            if not declared:
                continue
            key = row["id"]
            if mode not in ("srgb8_layered", "srgb8_straight_over"):
                errors.append(f"{key}: source PNG requires an sRGB8 layer stack")
                continue
            comp = self.recomposed
            visible = comp["readings"].get("visible_contribution", {}).get(key, {})
            if comp["status"] != CLEAN or not visible.get("changed_pixels"):
                errors.append(f"{key}: no verified PNG contribution in hero")
                continue
            for raw in declared:
                record = sources[raw]
                if record["defects"] or record["errors"] or not record["texts"] or not record.get("replay"):
                    errors.append(f"{key}: no verified source lettering in {raw}")
                    break
                if not self._source_matches_png(row, record, mode):
                    errors.append(f"{key}: source replay differs from PNG or glyphs do not contribute to hero")
                    break
            else:
                verified.add(key)
        return font_and_2d_type_check(
            self.blend, has_text=has_text, frame=m.get("render_frame"), layers=self.scene_rows,
            baked_text=bool(m.get("baked_text")) or any(r["role"] == "baked_text" and r["id"] not in verified
                                                       for r in text),
            verified_source_ids=verified, source_errors=errors, sources={
                raw: {k: v for k,v in r.items() if not k.startswith("replay")} for raw,r in sources.items()})

    def _source_matches_png(self, row, record, mode):
        with Image.open(self.base / row["path"]) as exported:
            if exported.format != "PNG":
                return False
        pixels = self.layer(row["id"])
        size = pixels.shape[1::-1]
        for replay in (record["replay"], record.get("replay_2x")):
            if replay and _same_visible_rgba(pixels, _replay_rgba(replay, size)):
                muted = _replay_rgba(replay + ".muted.png", size)
                break
        else:
            return False
        # A visible decoration beside completely occluded glyphs cannot certify typography.
        idx = self.entries.index(row)
        for y in range(0, len(pixels), 128):
            strip = slice(y, y+128)
            if np.array_equal(muted[strip], pixels[strip]):
                continue
            tiles = [self.layer(r["id"])[strip] for r in self.entries]
            original = _stack_pixels(tiles, self.entries, mode)
            tiles[idx] = muted[strip]
            without = _stack_pixels(tiles, self.entries, mode)
            if np.any(np.any(original != without, axis=2) & ((original[:,:,3] | without[:,:,3]) != 0)):
                return True
        return False

    def clean_plate(self):
        name = "clean_plate_subject_removal"
        if not self.subject_ids:
            return finding(name, NA if self.manifest else UNKNOWN, "No subject role declared")
        aligned, _, coverage, error = self.aligned
        if self.args.skip_clean_plate or self.background is None or aligned is None:
            return finding(name, UNKNOWN, error or "Missing base or source, or check skipped")
        info, ok = _check_clean_plate(self.background, self.subjects, aligned, self.args.min_clean_plate_mad,
                                      self.args.max_clean_plate_corr, coverage)
        return finding(name, UNKNOWN if "error" in info else CLEAN if ok else DEFECT,
                       "Source vs base under subject core", info)

    def highlight_detail(self, hero=None):
        aligned, plan, _, _ = self.aligned
        masks = []
        for path in (self.args.bg_mask, self.args.paper_mask or self.manifest.get("paper_mask")
                     or self.plan.get("paper_mask")):
            if path:
                with Image.open(_resolve_path(path, self.dirs)) as im:
                    mask = np.array(im.convert("L")) > 0
                if mask.shape != self.hero.shape[:2]:
                    raise ValueError("Mask dimensions differ from hero")
                masks.append(mask)
            else:
                masks.append(None)
        if masks[0] is None:
            if self.subjects:
                masks[0] = ~np.logical_or.reduce([a[:, :, 3] > 8 for a in self.subjects.values()])
            elif self.background is not None:
                masks[0] = self.background[:, :, 3] > 8
        return highlight_and_detail_check(plan, (self.hero if hero is None else hero)[:, :, :3], aligned, *masks)

    def edge_halo(self):
        if not self.subject_ids and not self.matte_dir:
            return finding("edge_halo_guard", NA, "No subject layers or matte directory")
        return _edge_result(self.subjects, self.matte_dir, self.args,
                            self.subject_ids or None, ("layers_4k",) if self.v2 else ("layers_4k", "layers"),
                            self.plan, self.source)

    def highlight_fast(self):
        rgb = self.hero[:, :, :3]
        visible = self.hero[:, :, 3] > 0
        full = _highlight_readings(rgb, visible)
        if not full["pixels"]:
            return finding("highlight_fast", UNKNOWN, "No visible hero pixels", full)
        background = visible.copy()
        for layer in self.subjects.values():
            background &= layer[:, :, 3] <= 8
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        contrast = _local_contrast(gray)[background]
        telemetry = dict(non_subject_px=contrast.size, window_px=5,
                         flat_fraction=float((contrast < 3).mean()) if contrast.size else None)
        limits = dict(y240_pct=.5 if self.args.max_y240_pct is None else self.args.max_y240_pct,
                      peak245_pct=5 if self.args.max_peak245_pct is None else self.args.max_peak245_pct)
        if self.args.max_y220_pct is not None:
            limits["y220_pct"] = self.args.max_y220_pct
        exceeded = [k for k, limit in limits.items() if full[k] > limit]
        return finding("highlight_fast", DEFECT if exceeded else CLEAN, "Visible hero highlight shares",
                       dict(full=full, limits=limits, exceeded=exceeded, graphic_detail_telemetry=telemetry))

    def letterbox(self):
        guard, errors = _check_letterbox_and_watermark(self.hero[:, :, :3], self.plan.get("watermark_rois"))
        return finding("letterbox_guard", DEFECT if errors else CLEAN, "Black border rows", guard)

    def copy_placeholder(self):
        return copy_placeholder_guard(self.plan, self.manifest, self.blend, self.directory, self.graphic_sources)

    def font_fast(self):
        return font_fast_guard(self.plan, self.manifest, self.blend, self.directory, self.args.fonts, self.graphic_sources)

    @cached_property
    def motion_video(self):
        if self.args.motion_video:
            return self.args.motion_video
        candidate = _resolve_path("motion_preview.mp4", [self.plan_path.parent, self.base])
        return candidate if candidate.is_file() else None

    def motion_guard(self):
        plan = self.plan
        draft = plan.get("motion_draft", {})
        if self.base != self.plan_path.parent and isinstance(draft, dict) and draft.get("layers"):
            entries = [dict(r, path=str((self.plan_path.parent / r["path"]).resolve())) if r.get("path") else r
                       for r in draft["layers"]]
            plan = dict(plan, motion_draft=dict(draft, layers=entries))
        return motion_guard(plan, self.manifest, self.base, self.motion_video, self.args.motion_eval)

    def draft_vs_hero(self):
        draft = self.args.draft or self.manifest.get("chosen_draft") or self.plan.get("chosen_draft")
        if not draft:
            return finding("draft_vs_hero_strip", NA, "No selected draft declared")
        path = (Path(draft) if self.args.draft else self.base / draft
                if self.manifest.get("chosen_draft") else self.plan_path.parent / draft)
        return draft_vs_hero(self.plan, self.manifest, self.hero_path, path, self.directory)


def _static_bundle(args, checks, payload, selected=None):
    scan = _Scan(args, partial=selected is not None)
    with tempfile.TemporaryDirectory(prefix="oneshot-qa-") as tmp:
        scan.replay_dir = Path(tmp) if selected is None or "font_2d" in selected else None
        _run_scan(scan, args, checks, payload, selected)


def _run_scan(scan, args, checks, payload, selected):
    stats = {}
    if selected is None:
        m, hero = scan.manifest, scan.hero
        h, w = hero.shape[:2]
        if scan.v2 and (m["canvas"]["width"], m["canvas"]["height"]) != (w, h):
            checks.append(finding("canvas", DEFECT, "Declared canvas differs from hero",
                                  dict(canvas=m["canvas"], hero_size=[w, h])))
        if not scan.plan_path.is_file():
            checks.append(finding("plan", UNKNOWN, f"Missing plan: {scan.plan_path}"))
        stats, islands, scan.loaded, errors = _check_layers_manifest(
            scan.entries, scan.base, (h, w), args.min_area_pct if args.min_area_pct is not None else
            (0 if scan.v2 else .005), args.max_islands, args.max_island_area, scan.subject_ids)
        checks.append(finding("layer_manifest", DEFECT if errors else CLEAN, str(scan.manifest_path),
                              dict(manifest_version=m.get("manifest_version", 1), layers=stats,
                                   matte_islands=islands, errors=errors)))
        if args.blueprint or not args.allow_no_blueprint:
            bp = _find_blueprint(args.blueprint, scan.dirs[:-1])
            if bp and bp.is_file():
                with Image.open(bp) as im:
                    checks.append(finding("blueprint_exists", CLEAN if im.width >= 1280 else DEFECT,
                                          str(bp), {"size": list(im.size)}))
            else:
                checks.append(finding("blueprint_exists", UNKNOWN, "Blueprint unavailable"))
        trunc, errors = _check_weapon_truncation(stats, scan.plan.get("expected_weapon_bbox")
                                                or m.get("expected_weapon_bbox"))
        if trunc:
            checks.append(finding("weapon_no_truncation", DEFECT if errors else CLEAN, "Legacy horizontal bbox", trunc))
        selected = [k for k in SCAN_IDS if k not in ("motion_guard", "draft_vs_hero", "font_fast", "highlight_fast")]
        if args.draft or scan.manifest.get("chosen_draft") or scan.plan.get("chosen_draft"):
            selected.append("draft_vs_hero")
        if "motion_draft" in scan.plan or scan.motion_video or args.motion_eval:
            selected.append("motion_guard")
    for key in selected:
        try:
            if key in ("weapon_bloat", "weapon_continuity"):
                row = scan.weapon(bloat=key == "weapon_bloat")
            else:
                row = getattr(scan, key)()
            checks.append(row)
        except (OSError, ValueError, KeyError, TypeError, IndexError, cv2.error) as exc:
            checks.append(finding(SCAN_IDS[key], UNKNOWN, str(exc)))
    if args.notext and "highlight_detail" in selected:
        notext = _load_rgba(Path(args.notext))
        if notext.shape != scan.hero.shape:
            raise ValueError("--notext must match hero dimensions")
        checks.append(dict(scan.highlight_detail(notext), id="notext_highlight_and_detail_check"))
    zoom = _zoom_location(args)
    if zoom and (payload["scope"] == "full_static" or args.zoom_out):
        crop_stats = {_semantic_role(row): stats[row["id"]] for row in scan.entries if row["id"] in stats}
        _render_qa_zoom_collage(scan.hero[:, :, :3], scan.subjects, crop_stats, zoom, scan.background)
        payload["qa_zoom_100pct"] = str(zoom.resolve())


def main(argv=None):
    started = time.perf_counter()
    p = argparse.ArgumentParser(description="Single-command static QA bundle for OneShot Cutin")
    p.add_argument("--hero", help="Main static hero PNG/JPG path")
    p.add_argument("--matte-dir", type=Path, help="Check layers_4k and layers. May be used without --hero.")
    p.add_argument("--max-halo-p90", type=float, default=22.0)
    p.add_argument("--max-halo-gt25-pct", type=float, default=10.0)
    p.add_argument("--notext", default=None, help="Optional text-free hero PNG path")
    p.add_argument("--manifest", default=None, help="Layer manifest (v1 dictionary or v2 ordered entries)")
    p.add_argument("--plan", default=None, help="Optional plan.json path")
    p.add_argument("--blueprint", default=None, help="Optional Stage 1 bbox_and_layout_plan.* path")
    p.add_argument("--source-active", default=None, help="Optional active-cropped source frame PNG/JPG")
    p.add_argument("--bg-mask", default=None, help="Optional explicit background mask PNG")
    p.add_argument("--paper-mask", help="Canvas-aligned bright-paper mask (white marks paper)")
    p.add_argument("--fonts", nargs="*", default=None, help="Explicit font file paths")
    p.add_argument("--allow-no-fonts", action="store_true", help="Legacy flag; font evidence is evaluated independently")
    p.add_argument("--allow-no-blueprint", action="store_true", help="Skip blueprint existence check")
    p.add_argument("--skip-clean-plate", action="store_true", help="Skip clean_plate_subject_removal check")
    for option in ("--max-y240-pct", "--max-y220-pct", "--max-peak245-pct"):
        p.add_argument(option, type=float, help="Override fast highlight limit (percentage of visible hero)")
    p.add_argument("--min-area-pct", type=float, default=None)
    p.add_argument("--min-clean-plate-mad", type=float, default=12.0)
    p.add_argument("--max-clean-plate-corr", type=float, default=0.55)
    p.add_argument("--max-islands", type=int, default=15)
    p.add_argument("--max-island-area", type=int, default=24)
    p.add_argument("--zoom-out", default=None, help="100%% 4x3 QA zoom collage path or 'none'")
    p.add_argument("--out", default=None, help="Output JSON report path")
    p.add_argument("--blend", help="Delivered Blender scene for font and geometry inspection")
    p.add_argument("--fast", action="store_true", help="Scan copy, fonts, highlights, matte edges, blade, motion and draft")
    p.add_argument("--checks", help="Comma-separated selection: " + ", ".join(SCAN_IDS))
    p.add_argument("--draft", type=Path, help="Chosen composition thumbnail")
    p.add_argument("--motion-video", type=Path, help="Decoded motion preview for timing measurements")
    p.add_argument("--motion-eval", type=Path, help="Evaluated motion timeline JSON")
    args = p.parse_args(argv)
    if not args.out:
        args.out = "qa_report.json"
    matte_only = bool(args.matte_dir and not (args.hero or args.manifest))
    checks = []
    payload = dict(scope="fast_scan" if args.fast else "selected_checks" if args.checks is not None
                   else "matte_only" if matte_only else "full_static",
                   aesthetic_verdict="pending_user_review", checks=checks)
    try:
        for value in vars(args).values():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("Thresholds must be finite")
        if (any(not 0 <= v <= 100 for v in (args.max_y220_pct, args.max_y240_pct, args.max_peak245_pct)
                if v is not None)
                or min(args.max_halo_p90, args.min_clean_plate_mad, args.max_island_area, args.max_islands) < 0
                or not 0 <= args.max_halo_gt25_pct <= 100
                or not -1 <= args.max_clean_plate_corr <= 1
                or args.min_area_pct is not None and not 0 <= args.min_area_pct <= 100):
            raise ValueError("Invalid measurement threshold")
        if args.fast or args.checks is not None:
            selected = (list(dict.fromkeys(k.strip() for k in args.checks.split(",")))
                        if args.checks is not None else FAST_CHECKS)
            if unknown := set(selected).difference(SCAN_IDS):
                raise ValueError(f"Unknown check selection: {sorted(unknown)}")
            _static_bundle(args, checks, payload, selected)
        elif matte_only:
            _matte_bundle(args, checks, payload)
        else:
            _static_bundle(args, checks, payload)
    except (OSError, ValueError, KeyError, TypeError, IndexError, cv2.error) as exc:
        checks.append(finding("input", UNKNOWN, str(exc)))
    code = 0
    if any(c["status"] == DEFECT for c in checks):
        code = 1
    elif any(c["required"] and c["status"] == UNKNOWN for c in checks):
        code = 2
    payload["exit_code"] = code
    payload["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
    out = Path(args.out)
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    except OSError as exc:
        print(f"Cannot write report to {out}: {exc}", file=sys.stderr)
        return code or 2
    print(json.dumps(dict(scope=payload["scope"], aesthetic_verdict=payload["aesthetic_verdict"],
                          report=str(out.resolve()), checks={c["id"]: c["status"] for c in checks},
                          elapsed_ms=payload["elapsed_ms"], exit_code=code)))
    return code


if _WORKER:
    options = _read_json(Path(sys.argv[-2]))
    if _WORKER == "--inspect-copy":
        data = _scene_bodies(**options)
    elif _WORKER == "--inspect-native":
        data = _render_native_evidence(**options)
    else:
        data = _inspect_scene_fonts(**options)
    Path(sys.argv[-1]).write_text(json.dumps(data), encoding="utf8")
elif __name__ == "__main__":
    sys.exit(main())
