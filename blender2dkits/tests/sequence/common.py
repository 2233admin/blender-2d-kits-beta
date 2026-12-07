"""Shared helpers for the sequence tests (PNG read/write without PIL, via zlib / bpy)."""
import struct
import zlib
from pathlib import Path

import numpy as np


def write_png(path, arr):
    """uint8 HxWx3 -> PNG (8-bit RGB)."""
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w, _ = arr.shape
    raw = b''.join(b'\x00' + arr[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c = struct.pack('>I', len(data)) + tag + data
        return c + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
                           + chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))


def read_png(path):
    """PNG -> float64 HxWx3 code values 0..255 (top row first), no colour management."""
    import bpy
    img = bpy.data.images.load(str(Path(path).resolve()), check_existing=False)
    try:
        img.colorspace_settings.name = 'Non-Color'
        img.alpha_mode = 'CHANNEL_PACKED'
        w, h = img.size
        a = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(a)
        return np.rint(a.reshape(h, w, 4)[::-1, :, :3] * 255).astype(np.float64)
    finally:
        bpy.data.images.remove(img)
