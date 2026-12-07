"""False-pass regressions from the review package audit, using only synthetic inputs."""
import csv
import io
import json
import sys
import subprocess
import struct
import zlib
from contextlib import redirect_stdout
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np
from blender2dkits import check, review
from blender2dkits.review.config import scaled_config
from blender2dkits.review.frames import align, load_rgba, numbers
from blender2dkits.review.measures import geometry
from blender2dkits.review.transition import best_iou
from blender2dkits.review.cli import main

ROOT = Path(__file__).resolve().parents[2]


def invalid(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Invalid input accepted")


def contracts():
    invalid(lambda:numbers("8-4,10"))
    for change in [{"texture":{"energy_delta":float("nan")}}, {"curve":{"power":float("inf")}},
                   {"motion":{"stride":0}}, {"transition":{"dx":[]}}, {"motion":{"inlier_ratio":1.5}},
                   {"transition":{"scale_range":[1,2,0]}},{"edge":{"canny":[110,40]}}]:
        invalid(lambda:review.load_config(change))
    base = review.load_config({"preset":"occluded_overlay"})
    scaled = scaled_config(base,(2160,3840))
    assert scaled["shape"]["min_area"]==4*base["shape"]["min_area"]
    assert scaled["transition"]["dx"][-1]==2*base["transition"]["dx"][-1]
    assert scaled["transition"]["opening"] in (9,11)
    assert base["motion"]["inlier_ratio"]!=review.load_config()["motion"]["inlier_ratio"]
    tile = np.arange(48,dtype="B").reshape(4,4,3)
    assert np.array_equal(align(tile,(7,3),cv),align(tile,(7,3),None))
    mask = np.zeros((64,64),"B")
    mask[3:13,5:15]=1
    shape = geometry(cv,mask,base["shape"])
    assert abs(shape["circularity"]-np.pi/4)<1e-6
    ink = np.zeros_like(mask)
    ink[3:54,3] = 1
    target = np.roll(ink,4,axis=1)
    cfg = dict(base["transition"],downsample=4,dx=[4],dy=[0],scale_range=[1,1,.1])
    assert best_iou(cv,ink,target,cfg)==(1.,1.,4,0)
    assert best_iou(cv,ink,ink,dict(cfg,dx=[28]))==(0.,1.,28,0)
    target = np.roll(target,1,axis=1)
    assert best_iou(cv,ink,target,cfg)[0]==0  # coarse occupied cells overlap, native lines do not


def environment():
    env = run_path(str(ROOT/"tools/review_env.py"))
    url = "https://alice:secret@example.invalid/private/token?key=hidden"
    def fail(cmd,**kw):
        return SimpleNamespace(returncode=1,stdout="",stderr="alice secret hidden "+url)
    buf = io.StringIO()
    with redirect_stdout(buf):
        try:
            env["install"]("python",url,[url+"2"],runner=fail)
        except RuntimeError as error:
            buf.write(str(error))
    assert "All pip indices failed" in buf.getvalue()
    assert not any(word in buf.getvalue() for word in ("alice","secret","hidden","private","example.invalid"))
    with patch.object(sys,"argv",["review_env.py","--check"]),patch("subprocess.run") as runner:
        assert env["main"]()==0
    probe = runner.call_args.args[0][-1]
    assert "(3,13)" in probe and "from blender2dkits.review._runner import review" in probe
    subprocess.run([sys.executable,"-c",probe],check=True)
    old = subprocess.run([sys.executable,"-c","import sys; sys.version_info=(3,12); "+probe],capture_output=True)
    assert old.returncode!=0 and b"3.13+" in old.stderr


def packets(tmp):
    ref,proto,out = [tmp/n for n in ("reference","prototype","output")]
    def run(images,copies,measure,**kw):
        for directory,frames in ((ref,images),(proto,copies)):
            for i,img in enumerate(frames):
                check.write_png(directory/f"F{i}.png",img)
        return review.review(ref,proto,list(range(len(images))),explore=True, out=out,gif=False,measures=measure,**kw)
    g = np.full((64,96,3),128,"B")
    rgba = np.dstack([g,np.full(g.shape[:2],255,"B")])
    invisible = rgba.copy()
    invisible[:,:,3]=0
    r = run([rgba],[invisible],"M1")
    assert not r.ok and [v["metric"] for v in r.flags]==["alpha"]
    with patch.dict(sys.modules,{"cv2":None}):
        assert any(f["metric"]=="alpha" for f in run([rgba],[invisible],"M1").flags)
    # A 16-bit PNG color key has to be evaluated before quantization.
    # These two grayscale samples round to exactly the same 8-bit value.
    def chunk(tag,payload):
        return struct.pack(">I",len(payload))+tag+payload+struct.pack(">I",zlib.crc32(tag+payload))
    keyed = (b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",2,1,16,0,0,0,0))
             +chunk(b"tRNS",struct.pack(">H",5200))+chunk(b"IDAT",zlib.compress(b"\0"+struct.pack(">HH",5200,5201)))
             +chunk(b"IEND",b""))
    (proto/"key1.png").write_bytes(keyed)
    for backend in (cv,None):
        assert np.array_equal(load_rgba(proto,"F{frame}.png",0,None,backend),invisible)
        assert load_rgba(proto,"key{frame}.png",1,None,backend)[0,:,3].tolist()==[0,255]
    hidden = invisible.copy()
    hidden[:,:,:3] = 17
    assert not run([hidden],[invisible],"M1").flags
    stripe = np.tile(np.arange(1280)%2*255,(32,1)).astype("B")
    stripe = np.repeat(stripe[:,:,None],3,axis=2)
    r = run([stripe],[255-stripe],"M1")
    assert r.keyframe_previews[0]["native_mae"]==255 and r.keyframe_previews[0]["preview_scale"]==.5
    crop = cv.imread(str(out/"blind/crop_01.png"))
    assert np.array_equal(crop[:,:256],stripe[:,:256])
    assert "pairs/pair_01.jpg" in (out/"blind/PROMPT.md").read_text(encoding="utf8")
    a,b = g.copy(),g.copy()
    a[4:16,4:16]=10
    b[4:16,24:36]=10
    r = run([a],[b],"M4")
    assert any(f["metric"]=="object" for f in r.flags) and any(f["metric"]=="plate" for f in r.flags)
    with (out/"m4_shape.csv").open() as fp:
        assert next(csv.DictReader(fp))["iou_50"]==""
    r = run([g],[g[:,:48]],"M1")
    assert not r.ok and any(f["metric"]=="aspect" for f in r.flags)
    meta=r.source_alignment[0]["prototype"]
    assert meta["source"]==[48,64] and meta["fitted"]==[48,64] and meta["scale"]==[1,1]
    r = run([g],[g[:,:48]],"M1",config={"inputs":{"aspect":"stretch","path_mode":"relative"}})
    assert not r.flags and r.source_alignment[0]["prototype"]["filter"]=="bilinear"
    for path in (out/"summary.json",out/"VERDICT.md"):
        assert str(tmp) not in path.read_text(encoding="utf8")
    red,blue=(240,12,8),(8,12,240)
    a[:]=red
    a[:,:10]=blue
    b[:]=blue
    b[:,:10]=red
    r = run([a,a,a],[b,b,a],"M2",keyframes=[0,2],config={"color":{"clusters":2}})
    assert any(v["metric"]=="weight_tv" for v in r.flags)
    flash=run([a,a,a],[a,b,a],"M2",keyframes=[0,2])
    assert [(v["metric"],v["frame"]) for v in flash.flags]==[("distribution_tv",1)]
    r = run([g],[g+2],"M6")
    assert r.status["M6"]=="INCOMPLETE" and not r.ok and r.comparable_counts["M6"]["comparable_scale"]==0
    assert main([str(ref),str(proto),"0","--measures","M6","--out",str(out),"--no-gif"])==1
    rng = np.random.default_rng(31)
    noise = rng.integers(0,255,g.shape,dtype="B")
    small=noise[:8,:8]
    short=run([small],[small^2],"M6")
    assert short.status["M6"]=="INCOMPLETE" and short.evidence["M6"][0]["evidence_sigma"]=="incomplete"
    assert short.comparable_counts["M6"]["comparable_scale"]==1
    r = run([noise],[g],"M6")
    assert {"high_frequency","scale"} <= {v["metric"] for v in r.flags} and not r.ok
    waiver=tmp/"waivers.json"
    waiver.write_text(json.dumps([dict(id=f["id"],reason=f["metric"],evidence="F0") for f in r.flags]))
    r=run([noise],[g],"M6",waivers=waiver)
    assert r.gate["status"]=="INCOMPLETE" and not r.gate["unresolved"] and not r.ok
    # A white plate is revealed through a bright cover. Nothing darkens.
    plate = g.copy()+110
    start=plate.copy()
    start[:,15:85]=160
    later=start.copy()
    later[:,15:50]=238
    r = run([start,later,plate],[start+2,start+2,plate],"M9")
    assert r.status["M9"]=="INCOMPLETE" and any(v["metric"]=="p50" for v in r.flags)
    moving = np.roll(noise,5,axis=1)
    r = run([noise,noise,noise],[noise^2,moving,noise^2],"M7",layers={"subject":(0,0,96,64)})
    motion_flag = next(v for v in r.flags if v["metric"]=="displacement")
    assert np.isclose(motion_flag["threshold"],.003*np.hypot(96,64))
    assert {(v["frame"],v["end"]) for v in r.evidence["M7"]}=={(0,1),(1,2)}
    blank=noise.copy()
    blank[:,:48]=128
    layers={"subject":(0,0,46,64),"background":(52,0,42,64)}
    r = run([blank,blank],[blank^2,blank^2],"M7",layers=layers)
    assert not r.ok and r.status["M7"]=="INCOMPLETE" and r.comparable_counts["M7"]["comparable_scale"]==1
    r=run([noise,noise],[blank,blank],"M7",layers=layers)
    assert any(v["metric"]=="tracking" for v in r.flags)
    with patch("blender2dkits.review._runner.mkdtemp",return_value=str(tmp/"packet-default")) as allocate:
        r=review.review(ref,ref,[0],explore=True, measures="M1",gif=False)
    allocate.assert_called_once()
    assert Path(r.out)==tmp/"packet-default"
    assert "(redacted)" in (Path(r.out)/"VERDICT.md").read_text(encoding="utf8")


def run():
    contracts()
    environment()
    with TemporaryDirectory() as directory:
        packets(Path(directory))
    print("PASS audit input integrity, evidence, motion, color, geometry, calibration, environment and privacy")
