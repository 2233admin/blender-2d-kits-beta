"""Synthetic reference, asset and delivery regressions. Run via cv_part.py."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2 as cv
import numpy as np

from blender2dkits import review, check
from blender2dkits.review.prediction import scan
from blender2dkits.review.diagnostics import chromatic, diagnose
from blender2dkits.review.cli import main

CFG = {"breakdown":{"encoder":False,"tile":48,"cumulative":40},
       "transition":{"downsample":1,"dx":[-4,0,4],"dy":[0],"scale_range":[1,1,.1],"opening":1}}


def motion_cases():
    cfg = review.load_config(CFG)
    rng = np.random.default_rng(23)
    img = cv.GaussianBlur(rng.integers(0,255,(96,144,3),dtype="B"),(3,3),0)
    def analyze(frames):
        ids = list(range(len(frames)))
        return scan(cv,dict(enumerate(frames)),ids,cfg)[0]
    for zoom in (False,True):
        seq = []
        for i in range(12):
            matrix = cv.getRotationMatrix2D((72,48),0,1+i*.008)
            if not zoom:
                matrix = np.float32([[1,0,i*2],[0,1,0]])
            seq.append(cv.warpAffine(img,matrix,(144,96),borderMode=cv.BORDER_REFLECT))
        rows = analyze(seq)
        assert not any(r["key_frame"] for r in rows[1:-1]), rows
    for kind in ("flash","element","cut"):
        seq = [img]*12
        event = img.copy()
        if kind=="element":
            event[12:40,10:35] = 245
        else:
            event.fill(255 if kind=="flash" else 20)
        seq[5:6 if kind=="flash" else 12] = [event]*(1 if kind=="flash" else 7)
        rows = analyze(seq)
        assert "prediction spike" in rows[5]["reasons"] and rows[5]["spiking_tiles"]
        assert rows[4]["key_frame"] and rows[6]["key_frame"]
        if kind!="element":
            assert kind in rows[5]["reasons"]
    rows = analyze([np.full_like(img,20+5*i) for i in range(14)])
    assert any("segment start" in r["reasons"] for r in rows[1:-1])
    assert not any("prediction spike" in r["reasons"] for r in rows)
    with patch("blender2dkits.review.prediction.encoder", return_value=(
            {f:{"pict_type":"I" if f in (0,4) else "P","pkt_size":15000 if f==8 else 75}
             for f in range(12)}, "synthetic")):
        rows=analyze([img]*12)
        assert "encoder I-frame" in rows[4]["reasons"] and rows[8]["packet_spike"]
        assert rows[8]["encoder_agreement"]=="encoder only" and not rows[2]["key_frame"]
        rows=analyze([img]*8+[np.zeros_like(img)]*4)
        assert rows[8]["encoder_agreement"]=="both"
    with patch("shutil.which",return_value=None):
        from blender2dkits.review.prediction import encoder
        assert not encoder([img],[0],review.load_config()["breakdown"])[0]


def asset_cases():
    rng = np.random.default_rng(19)
    clean = np.zeros((128,128,4),"B")
    cv.fillPoly(clean,[np.int32([[22,27],[52,18],[69,35],[56,49],[59,66],[38,71],[28,54]])],
                (180,65,30,255))
    def flags(a):
        return set(review.asset_check(a)["assets"][0]["flags"])
    assert flags(clean)==set(),flags(clean)
    def shape(draw):
        a = np.zeros_like(clean)
        draw(a)
        return a
    square = shape(lambda a:cv.rectangle(a,(23,23),(103,103),(50,50,50,255),-1))
    assert {"square","straight","mirror","radial"} <= flags(square)
    spots = np.zeros_like(clean)
    for p in ((22,35),(60,98),(103,48),(66,36)):
        cv.circle(spots,p,10,(90,180,20,255),-1)
    assert "round_blobs" in flags(spots)
    semi = clean.copy()
    ring = (cv.dilate(clean[:,:,3],np.ones((5,5),"B"))>clean[:,:,3])
    semi[ring] = (30,230,100,150)
    assert "fringe" in flags(semi) and "grey_rim" not in flags(semi)
    semi[ring] = (150,150,150,150)
    assert {"fringe","grey_rim"} <= flags(semi)
    texture = np.full_like(clean,255)
    assert not flags(texture), flags(texture)
    block = texture.copy()
    block[32:66,45:79,:3] = 25
    assert "square" in flags(block) and "square" not in flags(texture)
    texture[:,:,:3] = np.tile(rng.integers(0,255,(8,8,3),dtype="B"),(16,16,1))
    assert "repeat" in flags(texture)


def packet_cases(tmp):
    im = np.full((64,96,3),130,"B")
    frames = {i:im.copy() for i in range(6)}
    frames[3][15:35,12:40]=230
    dest = tmp/"packet"
    report = review.breakdown(frames,dest,CFG)
    assert main(["breakdown",str(dest),"--check"])==1
    assert not review.mark_viewed(dest,list(report["mandatory"]))["ok"]
    assert review.mark_viewed(dest,report["required"])["ok"]
    assert main(["breakdown",str(dest),"--check"])==0
    source = tmp/"numbered"
    source.mkdir()
    check.write_png(source/"img_0001.png",im)
    assert main(["breakdown",str(source),"--out",str(tmp/"single"),"--ref-pattern","img_{frame:04d}.png"])==0
    assert json.loads((tmp/"single/segments.json").read_text())==[dict(start=1,end=1,plate=1)]
    asset = tmp/"square.png"
    rgba = np.zeros((72,72,4),"B")
    rgba[6:66,6:66] = [10,120,25,255]
    check.write_png(asset,rgba)
    assert main(["asset-check",str(asset),"--out",str(tmp/"assets.json")])==1
    assert "square" in json.loads((tmp/"assets.json").read_text())["assets"][0]["flags"]
    for name in ("threshold","canny","transfer","material","morphology","rings","chromatic","sharpness","hue"):
        with (dest/(name+".csv")).open() as fp:
            row = next(csv.DictReader(fp))
        assert (dest/row["sheet"]).is_file(),name
    pair = cv.imread(str(dest/"tiles/3/0_0.png"))
    assert np.array_equal(pair[:,:48,::-1],frames[2][:48,:48])
    assert np.array_equal(pair[:,48:,::-1],frames[3][:48,:48])
    # Check encoder alignment on hosts with x264 support.
    from blender2dkits.review.prediction import encoder
    codes,state=encoder(frames,list(frames),review.load_config()["breakdown"])
    if codes:
        assert codes[0]["pict_type"]=="I" and all(int(v["pkt_size"])>0 for v in codes.values())
    print("Encoder test:",state)


def diagnostic_cases():
    cfg = review.load_config(CFG)
    base = np.full((96,144,3),180,"B")
    def inspect(frames):
        data = {}
        def emit(name,f,values,sheet):
            data[name,f]=values
        hints = diagnose(cv,frames,list(range(len(frames))),[dict(start=0,end=len(frames)-1,plate=len(frames)-1)],cfg,emit)
        return data,hints
    data,hints = inspect([base,base])
    assert not hints,hints
    assert not any(v["changed"] for v in data["threshold",1]+data["canny",1])
    assert all(v["plate_delta"]==0 for v in data["material",0])
    assert all(v["laplacian_rms"]==0 for v in data["sharpness",0])
    assert data["morphology",0][0]["recover"]==0 and data["transfer",0][0]["iou"]==0
    ink = base.copy()
    ink[:]=130
    ink[30:55,45:70]=20
    hole = np.full_like(base,130)
    hole[30:55,49:74]=180
    next_hole = hole.copy()
    next_hole[28:57,46:77]=180
    next_hole[12:22,12:22]=180
    later=next_hole.copy()
    later[28:57,46:77]=130
    data,hints=inspect([ink,hole,next_hole,later,base])
    assert data["transfer",0][0]["iou"]==1 and data["transfer",0][0]["dx"]==4
    assert data["morphology",1][0]["speed_px_per_frame"]>0 and data["morphology",1][0]["seeds"]==1
    assert data["morphology",2][0]["recover"]>.5
    assert any(v["changed"] for v in data["threshold",1]) and any(v["changed"] for v in data["canny",1])
    assert max(v["plate_delta"] for v in data["material",1])>0
    assert max(v["laplacian_rms"] for v in data["sharpness",1])>0
    assert len(set(v["coverage"] for v in data["rings",2]))>1
    for medium in ("DOF","water","waves","splash","volume"):
        assert "3D layer candidate - "+medium in hints,medium
    assert "radial wipe" in hints
    flare=base.copy()
    flare[:]=35
    cv.circle(flare,(44,42),8,(255,255,255),-1)
    assert "3D layer candidate - lens flare" in inspect([flare,flare])[1]
    gradient=np.repeat(np.arange(144,dtype="B")[None,:,None],96,axis=0).repeat(3,axis=2)
    assert "flat tonal gradient" in inspect([gradient,gradient])[1]
    hsv=np.full_like(base,255)
    hsv[:,:,0]=np.arange(base.shape[1])[None,:]
    rainbow=cv.cvtColor(hsv,cv.COLOR_HSV2RGB)
    _,hints=inspect([rainbow,np.roll(rainbow,50,axis=1),base])
    assert "rainbow or iridescent fill" in hints and "thin-film-like changing hue" in hints
    rng=np.random.default_rng(35)
    wave=rng.integers(40,210,base.shape[:2],dtype="B")
    band=np.zeros_like(wave,bool)
    band[25:50,30:60]=True
    sample=np.stack([wave,wave,wave],axis=2)
    sample[20:55,25:65,0]=np.roll(wave,3,axis=1)[20:55,25:65]
    assert chromatic(cv,sample,band,cfg["breakdown"])["red_dx"]==3
    assert chromatic(cv,base,band,cfg["breakdown"])["red_dx"] is None
    sample[:,:,0]=np.roll(wave,3,axis=1)
    _,hints=inspect([sample,sample])
    assert all("3D layer candidate - "+n in hints for n in ("glass","refraction"))


def gate_cases(tmp):
    dirs = [tmp/"ref",tmp/"proto"]
    for d in dirs:
        d.mkdir()
    plate=np.full((96,144,3),210,"B")
    for i in range(4):
        for j,d in enumerate(dirs):
            rgb=plate.copy() if i<2 else plate//2
            if i==0:
                cv.circle(rgb,(42,44),18,(15,15,15),-1)
                if j:
                    rgb=cv.GaussianBlur(rgb,(0,0),3)
                    cv.rectangle(rgb,(70,38),(98,42),(25,25,25),-1)
                    rgb[20:22,75:77]=0
            check.write_png(d/f"F{i}.png",rgb)
    segments=[dict(start=0,end=1),dict(start=2,end=3)]
    def run(a,b,**kw):
        return review.review(a,b,explore=True, out=tmp/"ab",gif=False,segments=segments,config={"calibration_resolution":[144,96]},**kw)
    baseline = tmp/"baseline"
    for f in range(4):
        rgb = cv.imread(str(dirs[0]/f"F{f}.png"))[:,:,::-1]
        check.write_png(baseline/f"F{f}.png",rgb+2)
    for dim in ("M3","M8","M9","M4"):
        r=run(dirs[0],baseline,measures=dim)
        assert not r.flags,r
        with next((tmp/"ab").glob(dim.lower()+"_*.csv")).open() as fp:
            rows=list(csv.DictReader(fp))
        if dim=="M9":
            assert [int(s["frame"]) for s in rows]==[0,2]
        if dim=="M3":
            assert float(rows[1]["ref_coverage"])==0 and float(rows[2]["ref_coverage"])==0
        if dim=="M8":
            assert float(rows[1]["ref_cell_0"])==0
    r=run(*dirs,measures="M4")
    dark = [f for f in r.flags if f["metric"]=="dark_blob_distribution"]
    assert len(dark)==1 and dark[0]["frame"]==0
    keys=dark[0]["evidence"]
    assert any(k.startswith("width_") for k in keys) and any(k.startswith("roundness_") for k in keys),keys
    assert any(k.startswith("dark_count") for k in keys)
    assert not r.gate["ok"] and r.frame_count==4 and r.coverage["full_range"]
    w=tmp/"waivers.json"
    w.write_text(json.dumps([dict(id=f["id"],reason="Synthetic fixture") for f in r.flags]))
    waived=run(*dirs,measures="M4",waivers=w)
    assert not waived.ok and waived.gate["errors"]
    w.write_text('[{"id":"unknown","reason":"stale"}]')
    assert run(*dirs,measures="M4",waivers=w).gate["errors"]
    r=run(*dirs,measures="M1",downscale=2,stride=2)
    assert r.resolution==[72,48] and r.coverage["frames"]==[0,2] and not r.coverage["full_range"]


def native_tiles(tmp):
    base = np.full((2160,3840,3),150,"B")
    detail = base.copy()
    detail[2000:2070,3700:3790] = 235
    images = {0:base,1:detail,2:base,3:base}
    folder = tmp/"native"
    result = review.breakdown(images,folder,{"breakdown":{"encoder":False}})
    assert result["resolution"]==[3840,2160] and result["frame_count"]==4
    with (folder/"frames.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    assert "3584_2048" in rows[1]["spiking_tiles"], rows[1]
    edge = cv.imread(str(folder/"tiles/1/3584_2048.png"))
    assert np.array_equal(edge[:,256:,::-1],detail[2048:,3584:])
    print("PASS native 3840x2160 localized insertion and exact partial edge tile")


def run():
    motion_cases()
    asset_cases()
    diagnostic_cases()
    with TemporaryDirectory() as root:
        packet_cases(Path(root))
        gate_cases(Path(root))
        native_tiles(Path(root))
    print("PASS prediction, assets, reference diagnostics, tiles, segmented plates, blob spectra and waivers")
