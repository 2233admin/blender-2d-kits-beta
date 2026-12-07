"""Shared helpers of the shape tests: PASS/FAIL bookkeeping, Node + sharp (librsvg) reference renders, edge statistics."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
from blender2dkits import core, text   # noqa: E402

FAIL = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


_NODE_JS = r"""
const fs=require('fs');const job=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
const sharp=require(job.sharp);
(async()=>{for(const it of job.items){
  const {data,info}=await sharp(Buffer.from(fs.readFileSync(it.svg,'utf8'))).ensureAlpha().raw().toBuffer({resolveWithObject:true});
  fs.writeFileSync(it.out,data);
  it.w=info.width;it.h=info.height;it.ch=info.channels;}
  fs.writeFileSync(job.result,JSON.stringify(job.items));})().catch(e=>{console.error(e);process.exit(1);});
"""


def sharp_render(svgs, work):
    """[svg text, ...] -> [RGB uint8 arrays (H, W, 3)] rasterised by sharp (librsvg). Every svg should start with an opaque background."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    js = work / "_ref.cjs"
    js.write_text(_NODE_JS, encoding="utf8")
    items = []
    for i, s in enumerate(svgs):
        (work / f"ref{i}.svg").write_text(s, encoding="utf8")
        items.append({"svg": str(work / f"ref{i}.svg"), "out": str(work / f"ref{i}.raw")})
    job = work / "_job.json"
    res = work / "_res.json"
    job.write_text(json.dumps({"sharp": text._sharp_module(), "items": items, "result": res.as_posix()}), encoding="utf8")
    r = subprocess.run([text._find_node(), str(js), str(job)], capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise RuntimeError("sharp failed: " + r.stderr[-600:])
    out = []
    for it in json.loads(res.read_text()):
        a = np.frombuffer(Path(it["out"]).read_bytes(), np.uint8).reshape(it["h"], it["w"], it["ch"])
        out.append(a[..., :3].astype(np.float64))
    return out


def edge_stats(ours, ref, palette):
    """ours, ref: (H, W, 3) code values. `palette`: the exact colours (RGB 0..255) a fully covered / empty pixel can have.
    Returns dict: plain_max (max |diff| on pixels where both agree they are palette colours or the reference is),
    edge_n, edge_mean, edge_max, edge_p99 (pixels where ref or ours is not a palette colour)."""
    d = np.abs(ours - ref).max(2)
    def is_pal(a):
        m = np.zeros(a.shape[:2], bool)
        for c in palette:
            m |= (np.abs(a - np.array(c, float)).max(2) < 0.5)
        return m
    pal_o, pal_r = is_pal(ours), is_pal(ref)
    plain = pal_o & pal_r
    edge = ~plain
    dd = d[edge]
    return {"plain_max": float(d[plain].max()) if plain.any() else 0.0, "plain_n_bad": int((d[plain] > 1).sum()),
            "edge_n": int(edge.sum()), "edge_mean": float(dd.mean()) if dd.size else 0.0,
            "edge_max": float(dd.max()) if dd.size else 0.0, "edge_p99": float(np.percentile(dd, 99)) if dd.size else 0.0}


def hex_rgb(c):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def write_png(path, arr):
    """RGB uint8 (H, W, 3) -> PNG (no external libraries)."""
    import struct
    import zlib
    arr = np.ascontiguousarray(np.clip(arr, 0, 255), dtype=np.uint8)
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c_ = struct.pack(">I", len(data)) + tag + data
        return c_ + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def save_triptych(path, ours, ref, gain=4):
    """ours | reference | |difference| x gain side by side (for looking at where the error is)."""
    d = np.repeat((np.abs(ours - ref).max(2) * gain)[..., None], 3, 2)
    write_png(path, np.concatenate([ours, ref, d], 1))
