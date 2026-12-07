"""Synthetic independently authored blind submissions and public subjects CLI checks."""
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2 as cv
import numpy as np

from blender2dkits import review,check


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data),encoding="utf8")


def first_pass(out,reviewer,observations,text):
    packet = json.loads((out/"checklist.json").read_bytes())["packet"]
    folder = out/"blind"/"pass1"
    save(folder/"elements.json",dict(packet=packet,reviewer=reviewer,pairs=observations))
    (folder/"REPORT.md").write_text(text,encoding="utf8")


def second_pass(out,reviewer,observations,text):
    challenge = json.loads((out/"blind"/"challenge.json").read_bytes())["id"]
    record = dict(challenge=challenge,reviewer=reviewer,text=text)
    save(out/"blind"/"pass2"/"elements.json",dict(record,pairs=observations))
    return {"pass":2,**record}


def empty_observations(sheet):
    return {str(i):{"A":[],"B":[]} for i in range(1,len(sheet["pairs"])+1)}


def leaking_sky(tmp):
    h,w = 560,920
    center = np.array([377,286])
    y,x = np.indices((h,w))
    image = np.empty((h,w,3),"B")
    image[:] = (79,55,96)
    # A wide sky band touches the east ray and the frame border. It passes
    # the loose pale mask and draws its centroid far away from the white core.
    sky = (x>=center[0]+65)&(abs(y-center[1])<20+.10*(x-center[0]))
    gradient = ((x-center[0])*14/w).astype(int)
    for i,base in enumerate((161,190,218)):
        image[:,:,i][sky] = (base+gradient[sky]).astype("B")
    for radius,phase,fill in ((205,0,(232,210,222)),(145,np.pi/8,(255,255,255))):
        t = phase+np.arange(16)*np.pi/8
        length = np.where(np.arange(16)%2,.32*radius,radius)
        pts = center+np.stack([np.sin(t)*length,-np.cos(t)*length],axis=1)
        cv.fillPoly(image,[np.rint(pts).astype("i")],fill)
    sat = cv.cvtColor(image,cv.COLOR_RGB2HSV)[:,:,1]
    light = cv.cvtColor(image,cv.COLOR_RGB2LAB)[:,:,0]
    _,labels,stats,centers = cv.connectedComponentsWithStats(((sat<80)&(light>150)).astype("B"))
    idx = labels[center[1],center[0]]
    assert idx and stats[idx,0]+stats[idx,2]==w and np.linalg.norm(centers[idx]-center)>40
    check.write_png(tmp/"sky.png",image)
    subject = review.inspect_subjects(tmp/"sky.png",tmp/"sky.png",tmp/"sky-packet")["proto"]["subjects"][0]
    layers = subject["layers"]
    assert subject["spike_geometry"]["headline"]=="layered 8+8 = 16" and [l["count"] for l in layers]==[8,8]
    assert all(l["regular"] and np.linalg.norm(l["center_px"]-center)<10 for l in layers)
    assert np.allclose(np.abs(layers[1]["offsets_deg"]),22.5,atol=3)
    assert subject["bbox"][0]+subject["bbox"][2]<center[0]+215
    from blender2dkits.review.shape_claims import agrees,text_issues
    assert not agrees(subject,"spikes",10)
    assert not text_issues("B: outer star has eight tips. Inner star has eight tips.",
                           {1:([],[subject])},[1],"blind")


def private_f0042(tmp):
    directory = os.environ.get("BLENDER2DKITS_F0042_DIR")
    if not directory or not all((Path(directory)/name).is_file() for name in ("A.png","B.png")):
        print("SKIP F0042 subject check: private image pair unavailable")
        return
    src = Path(directory)
    report = review.inspect_subjects(src/"A.png",src/"B.png",tmp/"private-f0042")
    ref,proto = (report[side]["subjects"][0] for side in ("ref","proto"))
    assert ref["spikes"]==8 and ref["spike_geometry"]["regular"] and ref["spike_geometry"]["symmetric"]
    assert proto["spike_geometry"]["headline"]=="layered 8+8 = 16"
    outer,inner = proto["layers"]
    assert outer["count"]==inner["count"]==8 and outer["spacing_std_deg"]<4
    assert np.linalg.norm(np.array(outer["center_px"])-[928,412])<10
    assert all(16<=abs(d)<=25 for d in inner["offsets_deg"])
    print("PASS private F0042 reference and two-layer prototype",flush=True)


def cli(tmp):
    from subject_cases import star
    tmp.mkdir()
    a,b = star(8,True),star(16,False)
    # Two nested eight-point masks rotate relative to each other.
    from math import pi
    layered = np.full_like(a,70)
    for size,intensity,offset in ((200,190,0),(120,250,pi/8)):
        t = np.arange(16)*pi/8+offset
        rad = np.where(np.arange(16)%2,size*.43,size)
        points = np.rint(np.stack([480+rad*np.cos(t),270+rad*np.sin(t)],axis=1)).astype("i")
        cv.fillPoly(layered,[points],(intensity,)*3)
    check.write_png(tmp/"A.png",a)
    shift = 45
    check.write_png(tmp/"B.png",np.roll(b,shift,axis=1))
    output = tmp/"cli"
    result = subprocess.run([sys.executable,"-m","blender2dkits.review","subjects",str(tmp/"A.png"),
                             str(tmp/"B.png"),"--out",str(output)],cwd=Path(__file__).resolve().parents[3],
                            capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    report = json.loads((output/"subjects.json").read_bytes())
    assert report["schema_version"]==1 and "yellow" in report["panel_hues"]
    assert report["ref"]["subjects"][0]["spike_geometry"]["count"]==8
    assert len(report["ref"]["subjects"][0]["profiles"]["pale"]["radial_profile_px"])==360
    assert report["proto"]["subjects"][0]["spike_geometry"]["count"]==16
    inventory = report["ref"]["colours"]["yellow"]
    assert inventory["count"]>0 and all(set(c)=={"area","bbox","elongation"} for c in inventory["components"])
    assert any(e["ref"] and e["proto"] is None for e in report["elements"])
    overlay = cv.imread(str(output/"overlay.png"))
    assert overlay.shape[0]>2*a.shape[0] and overlay.shape[1]==a.shape[1]
    # A real missing contour leaves gaps on the otherwise untouched B image.
    dashed = np.all(overlay[a.shape[0]:2*a.shape[0]]==[90,105,255],axis=2)
    assert dashed.any() and cv.connectedComponents(dashed.astype("B"))[0]>2
    figure = np.all(a==[250,225,10],axis=2).astype("B")
    contours = cv.findContours(figure,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    figure[:] = 0
    cv.drawContours(figure,contours,-1,1,4)
    assert np.count_nonzero(dashed & np.roll(figure,shift,axis=1))>3*np.count_nonzero(dashed & figure)
    assert cv.imread(str(output/"masks.png")).shape[0]>a.shape[0]
    check.write_png(tmp/"layered.png",layered)
    # The inner, rotated polygon supplies a strictly separate high-luma contour.
    layers = review.inspect_subjects(tmp/"layered.png",tmp/"layered.png",out=tmp/"layers")["ref"]["subjects"][0]["layers"]
    assert len(layers)>=2 and any(l["offset_from_first_deg"] is not None and abs(l["offset_from_first_deg"])>8 for l in layers),layers
    # A split star carries its own profile bbox even on the compact full-review path.
    for f in (41,42):
        check.write_png(tmp/"sequence-ref"/f"F{f}.png",a)
        check.write_png(tmp/"sequence-proto"/f"F{f}.png",a if f==41 else layered)
    packet = tmp/"sequence-packet"
    result = review.review(tmp/"sequence-ref",tmp/"sequence-proto",out=packet,workers=1,explore=True,gif=False)
    flag = next(f for f in result.flags if f["frame"]==42 and f["metric"]=="object"
                and f["proto"] and f["proto"]["spike_geometry"]["mask"]=="core_layers")
    summary = json.loads((packet/"summary.json").read_bytes())
    measured = summary["spike_geometry"]["42"]["proto"][0]
    assert "bbox" in flag["proto"]["spike_geometry"]
    assert measured["bbox"]==flag["proto"]["bbox"] and measured["headline"]=="layered 8+8 = 16"
    leaking_sky(tmp)
    private_f0042(tmp)
    print("PASS subjects CLI, mask ladder, native inventories, layered angular offset and overlays",flush=True)
