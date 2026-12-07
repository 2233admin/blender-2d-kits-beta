"""Deterministic 4K AI matting bridge (SAM2.1 Hiera Large -> ViTMatte Base 1K -> EDT despill & 4-BG 100% QA).

Runs in three isolated local Python environments via subprocesses while keeping all
segmentation, trimap generation, alpha matting, and color extrapolation at native 4K:
  1. Step 1 (`envs/sam2`): SAM2.1 Hiera Large CUDA point/box segmentation -> raw 4K binary masks.
  2. Step 2 (`ComfyUI/python_embeded`): ViTMatte Base 1K CUDA over overlapping 1024x1024 4K tiles -> continuous 4K alpha.
  3. Step 3 (studio `.venv`): contract alpha, unmix colors from eroded foreground/background seeds,
     and suppress bright dark-material fringes at native and premultiplied-Lanczos output scales.
     Export straight-alpha RGBA and a four-background native-resolution inspection sheet.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

STUDIO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAM2_PYTHON = os.environ.get("SAM2_PYTHON", sys.executable)
DEFAULT_SAM2_CKPT = os.environ.get("SAM2_CKPT", "")
DEFAULT_SAM2_CFG = os.environ.get("SAM2_CFG", "configs/sam2.1/sam2.1_hiera_l.yaml")
DEFAULT_VITMATTE_PYTHON = os.environ.get("VITMATTE_PYTHON", sys.executable)
DEFAULT_VITMATTE_DIR = os.environ.get("VITMATTE_DIR", "")


# ---------------------------------------------------------------------------
# Worker 1: SAM2.1 CUDA (imports only numpy, PIL, torch, sam2)
# ---------------------------------------------------------------------------
def _worker_sam2(args: argparse.Namespace) -> None:
    import numpy as np
    from PIL import Image
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    t0 = time.time()
    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    layers = prompts.get("layers", {})
    if not layers:
        raise ValueError("prompts JSON must define non-empty 'layers'")

    out_dir = Path(args.work_dir) / "sam2_raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_sam2(args.sam2_cfg, args.sam2_ckpt, device=device)
    predictor = SAM2ImagePredictor(model)

    img_np = np.array(Image.open(args.image).convert("RGB"))
    stats = {}

    with torch.inference_mode(), torch.autocast(
        device, dtype=torch.bfloat16 if device == "cuda" else torch.float32
    ):
        predictor.set_image(img_np)
        for name, spec in layers.items():
            pos = spec.get("pos_points") or []
            neg = spec.get("neg_points") or []
            box = spec.get("box")
            if not pos and not neg and box is None:
                raise ValueError(f"layer {name!r} needs box or points")

            coords = np.array(pos + neg, dtype=np.float32) if (pos or neg) else None
            labels = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int32) if (pos or neg) else None
            box_arr = np.array(box, dtype=np.float32) if box is not None else None

            masks, scores, logits = predictor.predict(
                point_coords=coords,
                point_labels=labels,
                box=box_arr,
                multimask_output=True,
            )
            best = int(np.argmax(scores))
            masks2, scores2, _ = predictor.predict(
                point_coords=coords,
                point_labels=labels,
                box=box_arr,
                mask_input=logits[best : best + 1],
                multimask_output=False,
            )
            mask_u8 = (masks2[0] > 0).astype(np.uint8) * 255
            Image.fromarray(mask_u8).save(out_dir / f"{name}.png")
            stats[name] = {"score": round(float(scores2[0]), 4), "fg_px": int((mask_u8 > 0).sum())}

    (out_dir / "sam2_stats.json").write_text(
        json.dumps({"device": device, "sec": round(time.time() - t0, 3), "layers": stats}, indent=2),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Worker 2: ViTMatte Base 1K CUDA (imports only numpy, PIL, torch, scipy, transformers)
# ---------------------------------------------------------------------------
def _make_trimap(mask_bool: "np.ndarray", erode_px: int, dilate_px: int) -> "np.ndarray":
    import numpy as np
    import scipy.ndimage as nd

    if erode_px > 0:
        r_e = erode_px
        yy, xx = np.ogrid[-r_e : r_e + 1, -r_e : r_e + 1]
        se_e = (xx * xx + yy * yy) <= (r_e * r_e + 0.25)
        fg = nd.binary_erosion(mask_bool, structure=se_e)
    else:
        fg = mask_bool.copy()

    if dilate_px > 0:
        r_d = dilate_px
        yy, xx = np.ogrid[-r_d : r_d + 1, -r_d : r_d + 1]
        se_d = (xx * xx + yy * yy) <= (r_d * r_d + 0.25)
        fg_or_unk = nd.binary_dilation(mask_bool, structure=se_d)
    else:
        fg_or_unk = mask_bool.copy()

    tri = np.zeros(mask_bool.shape, dtype=np.uint8)
    tri[fg_or_unk] = 128
    tri[fg] = 255
    return tri


def _tile_starts(length: int, tile_size: int, overlap: int) -> list[int]:
    if length <= tile_size:
        return [0]
    stride = tile_size - overlap
    starts = list(range(0, length - tile_size + 1, stride))
    if starts[-1] + tile_size < length:
        starts.append(length - tile_size)
    return starts


def _blend_window_1d(size: int, fade_left: int, fade_right: int) -> "np.ndarray":
    import numpy as np

    w = np.ones(size, dtype=np.float32)
    if fade_left > 0:
        t = np.linspace(0.0, math.pi * 0.5, fade_left, endpoint=False, dtype=np.float32)
        w[:fade_left] = np.sin(t) ** 2 + 1e-3
    if fade_right > 0:
        t = np.linspace(0.0, math.pi * 0.5, fade_right, endpoint=False, dtype=np.float32)
        w[-fade_right:] = np.cos(t) ** 2 + 1e-3
    return w


def _worker_vitmatte(args: argparse.Namespace) -> None:
    import numpy as np
    from PIL import Image
    import scipy.ndimage as nd
    import torch
    from transformers import VitMatteForImageMatting, VitMatteImageProcessor

    t0 = time.time()
    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    layers = prompts.get("layers", {})
    raw_dir = Path(args.work_dir) / "sam2_raw"
    out_dir = Path(args.work_dir) / "vitmatte_alpha"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = VitMatteImageProcessor.from_pretrained(args.vitmatte_dir, local_files_only=True)
    model = VitMatteForImageMatting.from_pretrained(args.vitmatte_dir, local_files_only=True).to(device).eval()

    img_pil = Image.open(args.image).convert("RGB")
    w_img, h_img = img_pil.size
    tile_size = args.tile_size
    overlap = args.tile_overlap

    stats = {}
    for name, spec in layers.items():
        mask_raw = np.array(Image.open(raw_dir / f"{name}.png").convert("L")) > 127

        # Remove tiny isolated binary specks before narrow trimap generation.
        min_island = int(spec.get("min_island_area", args.min_island_area))
        if min_island > 0:
            lbl, n_comp = nd.label(mask_raw)
            if n_comp > 0:
                areas = np.bincount(lbl.ravel())
                keep = areas >= min_island
                keep[0] = False
                mask_raw = keep[lbl]

        erode_px = int(spec.get("erode", args.erode))
        dilate_px = int(spec.get("dilate", args.dilate))
        # Adaptive safety cap: preserve solid core on thin layers (e.g. hand_front / slim blades).
        fg_area = int(mask_raw.sum())
        if fg_area > 0 and erode_px > 2:
            while erode_px > 2:
                cand = _make_trimap(mask_raw, erode_px=erode_px, dilate_px=dilate_px)
                if int((cand == 255).sum()) >= max(32, int(0.18 * fg_area)):
                    tri = cand
                    break
                erode_px -= 1
            else:
                tri = _make_trimap(mask_raw, erode_px=erode_px, dilate_px=dilate_px)
        else:
            tri = _make_trimap(mask_raw, erode_px=erode_px, dilate_px=dilate_px)

        acc = np.zeros((h_img, w_img), dtype=np.float32)
        wsum = np.zeros((h_img, w_img), dtype=np.float32)
        xs = _tile_starts(w_img, tile_size, overlap)
        ys = _tile_starts(h_img, tile_size, overlap)

        tiles_run = 0
        for yi, y0 in enumerate(ys):
            y1 = min(y0 + tile_size, h_img)
            wy = _blend_window_1d(y1 - y0, overlap if yi > 0 else 0, overlap if yi < len(ys) - 1 else 0)
            for xi, x0 in enumerate(xs):
                x1 = min(x0 + tile_size, w_img)
                tri_patch = tri[y0:y1, x0:x1]
                if not np.any(tri_patch == 128):
                    continue
                tiles_run += 1
                wx = _blend_window_1d(x1 - x0, overlap if xi > 0 else 0, overlap if xi < len(xs) - 1 else 0)
                win = wy[:, None] * wx[None, :]

                img_patch = img_pil.crop((x0, y0, x1, y1))
                tri_pil = Image.fromarray(tri_patch)
                inputs = proc(images=img_patch, trimaps=tri_pil, return_tensors="pt").to(device)
                with torch.inference_mode(), torch.autocast(
                    device, dtype=torch.bfloat16 if device == "cuda" else torch.float32
                ):
                    pred = model(**inputs).alphas[0, 0].float().cpu().numpy()

                pred = pred[: (y1 - y0), : (x1 - x0)]
                acc[y0:y1, x0:x1] += pred * win
                wsum[y0:y1, x0:x1] += win

        alpha = np.zeros((h_img, w_img), dtype=np.float32)
        valid = wsum > 0
        alpha[valid] = np.clip(acc[valid] / wsum[valid], 0.0, 1.0)
        alpha[tri == 255] = 1.0
        alpha[tri == 0] = 0.0
        alpha_u8 = np.rint(alpha * 255.0).astype(np.uint8)
        Image.fromarray(alpha_u8).save(out_dir / f"{name}.png")
        stats[name] = {
            "erode": erode_px,
            "dilate": dilate_px,
            "tiles_run": tiles_run,
            "unknown_px": int((tri == 128).sum()),
            "fg_px": int((alpha_u8 >= 128).sum()),
        }

    (out_dir / "vitmatte_stats.json").write_text(
        json.dumps({"device": device, "sec": round(time.time() - t0, 3), "layers": stats}, indent=2),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Step 3: Post-process (EDT foreground color extrapolation, 4K & active crop, 4-BG 100% QA)
# ---------------------------------------------------------------------------
def _edt_despill_rgba(src_rgb: "np.ndarray", alpha_u8: "np.ndarray", defringe_strength: float) -> "np.ndarray":
    import cv2
    import numpy as np

    a_f = alpha_u8.astype(np.float32) / 255.0
    c = 14.0 / 255.0
    a_prime = np.clip((a_f - c) / (1.0 - c), 0.0, 1.0) ** 1.18
    a = np.rint(a_prime * 255.0).astype(np.uint8)
    a[a < 6] = 0
    a_prime[a == 0] = 0.0
    rgb = src_rgb.copy()

    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    core = cv2.erode((a >= 248).astype(np.uint8), k7) > 0
    if not core.any():
        core = a >= 248
    if not core.any():
        core = a >= 246
    edge = (a > 0) & ~core

    if core.any() and edge.any() and defringe_strength > 0:
        def nearest_color(seed):
            _, labels = cv2.distanceTransformWithLabels(
                (~seed).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE,
                labelType=cv2.DIST_LABEL_PIXEL,
            )
            return src_rgb[seed][labels[edge] - 1].astype(np.float32)

        f_core = nearest_color(core)
        bg_pure = cv2.erode((a == 0).astype(np.uint8), k7) > 0
        if not bg_pure.any():
            bg_pure = a == 0
        observed = src_rgb[edge].astype(np.float32)
        coverage = a_prime[edge, None]
        if bg_pure.any():
            b_est = nearest_color(bg_pure)
            f_unmix = np.clip((observed - (1.0 - coverage) * b_est)
                              / np.maximum(coverage, 0.15), 0.0, 255.0)
        else:
            # No visible background sample exists for a full-frame matte.
            f_unmix = observed
        w_fg = np.clip((1.0 - coverage) ** 0.75 * 1.15, 0.35, 1.0)
        extrap = w_fg * f_core + (1.0 - w_fg) * f_unmix
        rec709 = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        core_luma = f_core @ rec709
        halo = ((observed @ rec709 - core_luma) > 12.0) & (core_luma < 85.0)
        extrap[halo] = 0.92 * f_core[halo] + 0.08 * f_unmix[halo]
        strength = min(defringe_strength / 0.92, 1.0)
        rgb[edge] = np.rint(observed + strength * (extrap - observed)).astype(np.uint8)

    out = np.zeros((src_rgb.shape[0], src_rgb.shape[1], 4), dtype=np.uint8)
    nz = a > 0
    out[nz, :3] = rgb[nz]
    out[:, :, 3] = a
    return _stabilize_dark_contours(out, min(defringe_strength / 0.92, 1.0))


def _stabilize_dark_contours(rgba: "np.ndarray", strength: float = 1.0) -> "np.ndarray":
    """Recover dark contour color from the interior at this pixel footprint; keep coverage."""
    import cv2
    import numpy as np

    if strength <= 0:
        return rgba
    alpha = rgba[:, :, 3]
    partial = (alpha > 0) & (alpha < 250)
    if not partial.any():
        return rgba
    # A diagonal strip can survive elliptical erosion without containing a full
    # sampling footprint. Use an inscribed opaque square as the second reference.
    stable = cv2.erode((alpha >= 250).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    if not stable.any():
        return rgba
    _, labels = cv2.distanceTransformWithLabels(
        (~stable).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE,
        labelType=cv2.DIST_LABEL_PIXEL,
    )
    rgb = rgba[:, :, :3]
    inside = rgb[stable][labels[partial] - 1].astype(np.float32)
    edge = rgb[partial].astype(np.float32)
    luma = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    interior_y = inside @ luma
    delta = edge @ luma - interior_y
    # Softly roll off positive contamination on dark materials. Smoothly
    # release the correction on bright metal, skin and other lit materials.
    dark_weight = np.clip((105.0 - interior_y) / 20.0, 0, 1)
    excess = np.maximum(delta - 12.0, 0.0)
    weight = strength * dark_weight * excess / (excess + 6.0)
    rgb[partial] = np.rint(edge + weight[:, None] * (inside - edge)).astype(np.uint8)
    return rgba


def _premul_lanczos_crop_resize(rgba: "np.ndarray", crop_box: tuple[int, int, int, int],
                                out_size: tuple[int, int], defringe_strength: float = 0.92) -> "np.ndarray":
    import numpy as np
    from PIL import Image

    x0, y0, x1, y1 = crop_box
    sub = rgba[y0:y1, x0:x1]
    if (sub.shape[1], sub.shape[0]) == out_size:
        return sub.copy()

    def resize_plane(values):
        return np.asarray(Image.fromarray(values).resize(out_size, Image.Resampling.LANCZOS))

    alpha = sub[:, :, 3].astype(np.float32) / 255.0
    filtered_alpha = resize_plane(alpha)
    tw, th = out_size
    out = np.zeros((th, tw, 4), dtype=np.uint8)
    coverage = np.rint(np.clip(filtered_alpha, 0, 1) * 255).astype(np.uint8)
    visible = coverage >= 2
    out[visible, 3] = coverage[visible]
    for channel in range(3):
        premul = resize_plane(sub[:, :, channel] * alpha)
        straight = premul[visible] / filtered_alpha[visible]
        out[visible, channel] = np.rint(np.clip(straight, 0, 255)).astype(np.uint8)

    # Resampling creates new partial coverage along the output pixel grid.
    return _stabilize_dark_contours(out, min(defringe_strength / 0.92, 1.0))


def _bbox_from_alpha(alpha_u8: "np.ndarray", thresh: int = 16) -> list[int] | None:
    import numpy as np

    ys, xs = np.where(alpha_u8 >= thresh)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _count_small_islands(alpha_u8: "np.ndarray", thresh: int = 16, max_island_area: int = 24) -> int:
    import cv2
    import numpy as np

    mask = (alpha_u8 >= thresh).astype(np.uint8)
    num, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return int(sum(1 for i in range(1, num) if stats[i, cv2.CC_STAT_AREA] <= max_island_area))


def _load_ui_font(size: int):
    from PIL import ImageFont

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


def _auto_qa_crops(union_alpha: "np.ndarray", layer_alphas: dict[str, "np.ndarray"], w: int, h: int) -> list[dict]:
    bbox = _bbox_from_alpha(union_alpha)
    if bbox is None:
        return [{"name": "CENTER 100%", "box": [w // 2 - 220, h // 2 - 170, w // 2 + 220, h // 2 + 170]}]
    x0, y0, x1, y1 = bbox
    crops = []
    # Top/head region
    cx_top = (x0 + x1) // 2 if "operator" not in layer_alphas else (
        (_bbox_from_alpha(layer_alphas["operator"])[0] + _bbox_from_alpha(layer_alphas["operator"])[2]) // 2
        if _bbox_from_alpha(layer_alphas["operator"]) else (x0 + x1) // 2
    )
    top_y = y0 if "operator" not in layer_alphas or _bbox_from_alpha(layer_alphas["operator"]) is None else _bbox_from_alpha(layer_alphas["operator"])[1]
    crops.append({
        "name": "TOP / HEAD 100%",
        "box": [max(0, cx_top - 220), max(0, top_y - 20), min(w, cx_top + 220), min(h, top_y + 320)],
    })
    # Lower / hem / boots region (catches bloated coat/leg rims missed by upper-only QA tiles)
    op_bbox = _bbox_from_alpha(layer_alphas["operator"]) if "operator" in layer_alphas else None
    if op_bbox is not None and (op_bbox[3] - op_bbox[1]) >= 280:
        ocx = (op_bbox[0] + op_bbox[2]) // 2
        bot_y = op_bbox[3]
        crops.append({
            "name": "LOWER / HEM 100%",
            "box": [max(0, ocx - 220), max(0, bot_y - 320), min(w, ocx + 220), min(h, bot_y + 20)],
        })
    # Mid / overlap region
    if "hand_front" in layer_alphas and _bbox_from_alpha(layer_alphas["hand_front"]) is not None:
        hx0, hy0, hx1, hy1 = _bbox_from_alpha(layer_alphas["hand_front"])
        hcx, hcy = (hx0 + hx1) // 2, (hy0 + hy1) // 2
        crops.append({
            "name": "HAND / GRIP 100%",
            "box": [max(0, hcx - 220), max(0, hcy - 170), min(w, hcx + 220), min(h, hcy + 170)],
        })
    if "weapon" in layer_alphas and _bbox_from_alpha(layer_alphas["weapon"]) is not None:
        wx0, wy0, wx1, wy1 = _bbox_from_alpha(layer_alphas["weapon"])
        wmx, wmy = (wx0 + wx1) // 2, (wy0 + wy1) // 2
        crops.append({
            "name": "WEAPON MID 100%",
            "box": [max(0, wmx - 220), max(0, wmy - 170), min(w, wmx + 220), min(h, wmy + 170)],
        })
        crops.append({
            "name": "WEAPON TIP 100%",
            "box": [max(0, wx0 - 40), max(0, wy1 - 240), min(w, wx0 + 400), min(h, wy1 + 100)],
        })
    return crops[:5]


def _render_four_bg_qa_sheet(
    src_rgb: "np.ndarray",
    rgba_layers: dict[str, "np.ndarray"],
    qa_crops: list[dict],
    out_path: Path,
) -> None:
    import numpy as np
    from PIL import Image, ImageDraw

    h, w = src_rgb.shape[:2]
    comp = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    for arr in rgba_layers.values():
        comp = Image.alpha_composite(comp, Image.fromarray(arr))
    comp_np = np.array(comp)

    union_a = comp_np[:, :, 3]
    if not qa_crops:
        qa_crops = _auto_qa_crops(union_a, {k: v[:, :, 3] for k, v in rgba_layers.items()}, w, h)

    bgs = [
        ("SRC", None),
        ("BLACK", (0, 0, 0)),
        ("WHITE", (255, 255, 255)),
        ("MAGENTA", (255, 0, 255)),
    ]

    pad = 16
    row_head = 34
    col_w = 440
    row_blocks = []
    for item in qa_crops:
        bx0, by0, bx1, by1 = item["box"]
        bx0, by0 = max(0, int(bx0)), max(0, int(by0))
        bx1, by1 = min(w, int(bx1)), min(h, int(by1))
        cw, ch = max(1, bx1 - bx0), max(1, by1 - by0)
        # Keep true 1:1 100% pixels; cap overly large box cleanly by center-cropping to col_w
        if cw > col_w:
            dx = (cw - col_w) // 2
            bx0 += dx
            bx1 = bx0 + col_w
            cw = col_w
        row_blocks.append((item["name"], (bx0, by0, bx1, by1), cw, ch))

    sheet_w = pad * 5 + col_w * 4
    sheet_h = 56 + sum(row_head + ch + pad for _, _, _, ch in row_blocks) + pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (20, 24, 34))
    draw = ImageDraw.Draw(sheet)
    f_title = _load_ui_font(24)
    f_sub = _load_ui_font(18)

    draw.text((pad, 14), "4K NATIVE 100% CUTOUT QA (SRC / BLACK / WHITE / MAGENTA)", fill=(235, 240, 250), font=f_title)
    y_cursor = 56
    for title, (bx0, by0, bx1, by1), cw, ch in row_blocks:
        draw.text((pad, y_cursor + 4), f"{title}  [{bx0},{by0},{bx1},{by1}]  ({cw}x{ch} 1:1)", fill=(180, 210, 255), font=f_sub)
        y_cursor += row_head
        sub_rgba = Image.fromarray(comp_np[by0:by1, bx0:bx1])
        sub_src = Image.fromarray(src_rgb[by0:by1, bx0:bx1])
        x_off = (col_w - cw) // 2
        for ci, (bg_name, bg_col) in enumerate(bgs):
            px = pad + ci * (col_w + pad) + x_off
            if bg_col is None:
                tile = sub_src
            else:
                canvas = Image.new("RGBA", (cw, ch), (*bg_col, 255))
                canvas.alpha_composite(sub_rgba)
                tile = canvas.convert("RGB")
            sheet.paste(tile, (px, y_cursor))
            draw.text((px + 6, y_cursor + 4), bg_name, fill=(255, 230, 120) if bg_name != "WHITE" else (20, 20, 20), font=f_sub)
        y_cursor += ch + pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=95)


def _run_pipeline(args: argparse.Namespace) -> None:
    import numpy as np
    from PIL import Image

    t_total = time.time()
    prompts_path = Path(args.prompts).resolve()
    prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
    image_path = Path(args.image).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    keep_work = bool(args.keep_work)
    work_dir = Path(args.work_dir).resolve() if args.work_dir else Path(tempfile.mkdtemp(prefix="ai_matte_"))
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Step 1: SAM2.1 CUDA
        cmd1 = [
            args.sam2_python,
            "-B",
            str(Path(__file__).resolve()),
            "--worker",
            "sam2",
            "--image",
            str(image_path),
            "--prompts",
            str(prompts_path),
            "--work-dir",
            str(work_dir),
            "--sam2-ckpt",
            args.sam2_ckpt,
            "--sam2-cfg",
            args.sam2_cfg,
        ]
        subprocess.run(cmd1, check=True)

        # Step 2: ViTMatte Base 1K CUDA
        cmd2 = [
            args.vitmatte_python,
            "-B",
            str(Path(__file__).resolve()),
            "--worker",
            "vitmatte",
            "--image",
            str(image_path),
            "--prompts",
            str(prompts_path),
            "--work-dir",
            str(work_dir),
            "--vitmatte-dir",
            args.vitmatte_dir,
            "--erode",
            str(args.erode),
            "--dilate",
            str(args.dilate),
            "--min-island-area",
            str(args.min_island_area),
            "--tile-size",
            str(args.tile_size),
            "--tile-overlap",
            str(args.tile_overlap),
        ]
        subprocess.run(cmd2, check=True)

        # Step 3: EDT despill, optional subtract_layers, 4K + active crop export, 4-BG QA sheet
        t3 = time.time()
        src_rgb = np.array(Image.open(image_path).convert("RGB"))
        h_img, w_img = src_rgb.shape[:2]
        alpha_dir = work_dir / "vitmatte_alpha"

        raw_alphas = {
            name: np.array(Image.open(alpha_dir / f"{name}.png").convert("L"))
            for name in prompts["layers"]
        }

        layers_4k_dir = out_dir / "layers_4k"
        layers_4k_dir.mkdir(parents=True, exist_ok=True)

        active_rect = prompts.get("active_rect")
        if args.active_rect:
            active_rect = [int(v) for v in args.active_rect.split(",")]
        out_size = prompts.get("out_size", [1920, 886])
        if args.out_size:
            out_size = None if args.out_size.lower() == "none" else [int(v) for v in args.out_size.split(",")]

        if active_rect is None and out_size is not None:
            tw, th = out_size
            target_ar = tw / th
            cur_ar = w_img / h_img
            if abs(cur_ar - target_ar) < 1e-3:
                active_rect = [0, 0, w_img, h_img]
            elif cur_ar < target_ar:
                nh = int(round(w_img / target_ar))
                y0 = (h_img - nh) // 2
                active_rect = [0, y0, w_img, y0 + nh]
            else:
                nw = int(round(h_img * target_ar))
                x0 = (w_img - nw) // 2
                active_rect = [x0, 0, x0 + nw, h_img]

        layers_crop_dir = out_dir / "layers"
        if active_rect is not None and out_size is not None:
            layers_crop_dir.mkdir(parents=True, exist_ok=True)
            ax0, ay0, ax1, ay1 = active_rect
            bg_crop = Image.fromarray(src_rgb[ay0:ay1, ax0:ax1]).resize(tuple(out_size), Image.Resampling.LANCZOS)
            bg_crop.save(out_dir / "source_active_crop.png")

        rgba_layers_4k = {}
        layer_summary = {}
        for name, spec in prompts["layers"].items():
            alpha_u8 = raw_alphas[name].copy()
            for sub_name in spec.get("subtract_layers", []):
                if sub_name in raw_alphas:
                    sub_a = raw_alphas[sub_name].astype(np.float32) / 255.0
                    alpha_u8 = np.rint(alpha_u8.astype(np.float32) * (1.0 - sub_a)).astype(np.uint8)

            defringe = float(spec.get("defringe", args.defringe))
            min_isl = int(spec.get("min_island_area", args.min_island_area))
            rgba_4k = _edt_despill_rgba(src_rgb, alpha_u8, defringe_strength=defringe)
            if min_isl > 0:
                import cv2 as _cv2
                n_lbl, lbl_map, st, _ = _cv2.connectedComponentsWithStats((rgba_4k[:, :, 3] >= 16).astype(np.uint8), connectivity=8)
                for cid in range(1, n_lbl):
                    if int(st[cid, _cv2.CC_STAT_AREA]) < min_isl:
                        rgba_4k[lbl_map == cid] = 0
            rgba_layers_4k[name] = rgba_4k
            out_4k_path = layers_4k_dir / f"{name}.png"
            Image.fromarray(rgba_4k).save(out_4k_path)

            entry = {
                "path_4k": str(out_4k_path),
                "bbox_4k": _bbox_from_alpha(rgba_4k[:, :, 3]),
                "nonzero_px_4k": int((rgba_4k[:, :, 3] >= 16).sum()),
                "isolated_islands_4k": _count_small_islands(rgba_4k[:, :, 3]),
            }
            if active_rect is not None and out_size is not None:
                rgba_crop = _premul_lanczos_crop_resize(rgba_4k, tuple(active_rect), tuple(out_size), defringe)
                out_crop_path = layers_crop_dir / f"{name}.png"
                Image.fromarray(rgba_crop).save(out_crop_path)
                entry["path_crop"] = str(out_crop_path)
                entry["bbox_crop"] = _bbox_from_alpha(rgba_crop[:, :, 3])
                entry["nonzero_px_crop"] = int((rgba_crop[:, :, 3] >= 16).sum())
                entry["isolated_islands_crop"] = _count_small_islands(rgba_crop[:, :, 3])
            layer_summary[name] = entry

        qa_sheet_path = out_dir / "cutout_100pct_qa.jpg"
        _render_four_bg_qa_sheet(src_rgb, rgba_layers_4k, prompts.get("qa_crops") or [], qa_sheet_path)

        sam2_stats = json.loads((work_dir / "sam2_raw" / "sam2_stats.json").read_text(encoding="utf-8"))
        vit_stats = json.loads((work_dir / "vitmatte_alpha" / "vitmatte_stats.json").read_text(encoding="utf-8"))
        summary = {
            "image": str(image_path),
            "size_4k": [w_img, h_img],
            "active_rect": active_rect,
            "out_size": out_size,
            "qa_sheet": str(qa_sheet_path),
            "timing_sec": {
                "sam2": sam2_stats["sec"],
                "vitmatte": vit_stats["sec"],
                "postprocess": round(time.time() - t3, 3),
                "total": round(time.time() - t_total, 3),
            },
            "sam2": sam2_stats,
            "vitmatte": vit_stats,
            "layers": layer_summary,
        }
        summary_path = out_dir / "matte_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    finally:
        if not keep_work and not args.work_dir and work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="4K SAM2.1 + ViTMatte + EDT despill matting bridge")
    p.add_argument("--worker", choices=["sam2", "vitmatte"], default=None, help="Internal subprocess mode")
    p.add_argument("--image", required=True, help="Input 4K source image path")
    p.add_argument("--prompts", required=True, help="Prompts JSON path")
    p.add_argument("--out-dir", default=".", help="Output directory for RGBA layers and QA sheet")
    p.add_argument("--work-dir", default=None, help="Intermediate working directory")
    p.add_argument("--keep-work", action="store_true", help="Keep intermediate sam2/vitmatte masks")
    p.add_argument("--active-rect", default=None, help="Active 4K crop x0,y0,x1,y1")
    p.add_argument("--out-size", default=None, help="Downsampled crop size W,H (e.g. 1920,886) or 'none'")
    p.add_argument("--erode", type=int, default=5, help="Trimap inner erosion radius in 4K px (auto-capped on thin layers)")
    p.add_argument("--dilate", type=int, default=5, help="Trimap outer dilation radius in 4K px")
    p.add_argument("--min-island-area", type=int, default=64, help="Min binary island area before ViTMatte")
    p.add_argument("--defringe", type=float, default=0.92, help="Foreground RGB extrapolation weight on edge")
    p.add_argument("--tile-size", type=int, default=1024, help="ViTMatte 4K tile size")
    p.add_argument("--tile-overlap", type=int, default=128, help="ViTMatte tile overlap")
    p.add_argument("--sam2-python", default=DEFAULT_SAM2_PYTHON)
    p.add_argument("--sam2-ckpt", default=DEFAULT_SAM2_CKPT)
    p.add_argument("--sam2-cfg", default=DEFAULT_SAM2_CFG)
    p.add_argument("--vitmatte-python", default=DEFAULT_VITMATTE_PYTHON)
    p.add_argument("--vitmatte-dir", default=DEFAULT_VITMATTE_DIR)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.worker == "sam2":
        _worker_sam2(args)
    elif args.worker == "vitmatte":
        _worker_vitmatte(args)
    else:
        _run_pipeline(args)


if __name__ == "__main__":
    main()
