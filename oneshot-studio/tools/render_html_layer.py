"""First-class headless HTML/SVG-to-transparent-PNG 2D graphic layer renderer.

Renders crisp pure-2D vector art, clipPath figure-ground inverted typography,
variable-weight fonts, and editorial SVG layouts into exact-resolution straight
RGBA PNG layers without opening any visible browser window.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np


_BROWSER_CANDIDATES = (
    os.environ.get("ONESHOT_HEADLESS_BROWSER") or "",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
)


def find_headless_browser() -> str:
    for cand in _BROWSER_CANDIDATES:
        if cand and Path(cand).is_file():
            return str(Path(cand))
    for name in ("msedge", "microsoft-edge", "chrome", "chromium", "chromium-browser", "google-chrome", "google-chrome-stable"):
        found = shutil.which(name)
        if found:
            return found
    raise FileNotFoundError(
        "No headless Chromium/Edge browser found. Install Microsoft Edge/Chrome "
        "or set ONESHOT_HEADLESS_BROWSER."
    )


def _downscale_rgba_premul(rgba: np.ndarray, width: int, height: int) -> np.ndarray:
    """Premultiplied Lanczos/area downscale with strict [0, 1] alpha clamping (zero ringing)."""
    if rgba.shape[1] == width and rgba.shape[0] == height:
        return rgba
    rgb = rgba[:, :, :3].astype(np.float32) / 255.0
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
    interp = cv2.INTER_AREA if (width < rgba.shape[1] or height < rgba.shape[0]) else cv2.INTER_CUBIC
    premul = cv2.resize(rgb * a, (width, height), interpolation=interp)
    a_r = np.clip(cv2.resize(a, (width, height), interpolation=interp)[..., None], 0.0, 1.0)
    rgb_r = np.zeros_like(premul)
    nz = a_r[..., 0] > 1e-4
    rgb_r[nz] = np.clip(premul[nz] / a_r[nz], 0.0, 1.0)
    out = np.empty((height, width, 4), dtype=np.uint8)
    out[:, :, :3] = np.rint(rgb_r * 255.0).astype(np.uint8)
    out[:, :, 3] = np.rint(a_r[..., 0] * 255.0).astype(np.uint8)
    return out


def render_html_layer(
    html_path: str | Path,
    out_png: str | Path,
    width: int = 1920,
    height: int = 960,
    *,
    transparent: bool = True,
    supersample: int = 1,
    virtual_time_ms: int = 2500,
    browser_exe: str | None = None,
) -> dict:
    """Render an HTML/SVG document headlessly into an exact straight-RGBA PNG."""
    src = Path(html_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"HTML/SVG source not found: {src}")
    dst = Path(out_png).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid target size: {width}x{height}")
    scale = max(1, int(supersample))
    render_w = width * scale
    render_h = height * scale

    exe = browser_exe or find_headless_browser()
    url = src.as_uri()

    with tempfile.TemporaryDirectory(prefix="oneshot-html-layer-") as tmp:
        profile_dir = Path(tmp) / "profile"
        raw_png = Path(tmp) / "raw.png"
        cmd = [
            exe,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            "--disable-extensions",
            "--disable-background-networking",
            "--allow-file-access-from-files",
            f"--user-data-dir={profile_dir}",
            f"--window-size={render_w},{render_h}",
            "--force-device-scale-factor=1",
            f"--virtual-time-budget={int(virtual_time_ms)}",
            f"--screenshot={raw_png}",
        ]
        if transparent:
            cmd.append("--default-background-color=00000000")
        cmd.append(url)

        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=90,
        )
        if not raw_png.is_file():
            raise RuntimeError(
                f"Headless render failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-800:]}"
            )
        img = cv2.imread(str(raw_png), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise RuntimeError(f"Could not decode rendered PNG: {raw_png}")
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
        elif img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        if img.shape[1] != width or img.shape[0] != height:
            img = _downscale_rgba_premul(img, width, height)
        cv2.imwrite(str(dst), img, [cv2.IMWRITE_PNG_COMPRESSION, 6])

    active_px = int((img[:, :, 3] > 0).sum())
    return {
        "source_html": str(src),
        "out_png": str(dst),
        "size": [int(img.shape[1]), int(img.shape[0])],
        "supersample": scale,
        "transparent": bool(transparent),
        "active_px": active_px,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Headless HTML/SVG-to-RGBA PNG 2D layer renderer.")
    ap.add_argument("html", help="Input .html or .svg file path")
    ap.add_argument("out", help="Output .png path")
    ap.add_argument("--width", type=int, default=1920, help="Target output width (default 1920)")
    ap.add_argument("--height", type=int, default=960, help="Target output height (default 960)")
    ap.add_argument("--opaque", action="store_true", help="Disable transparent background")
    ap.add_argument("--supersample", type=int, default=1, help="Integer supersample factor (1 or 2)")
    ap.add_argument("--virtual-time-ms", type=int, default=2500, help="Virtual time budget for font load")
    args = ap.parse_args(argv)

    result = render_html_layer(
        args.html,
        args.out,
        width=args.width,
        height=args.height,
        transparent=not args.opaque,
        supersample=args.supersample,
        virtual_time_ms=args.virtual_time_ms,
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
