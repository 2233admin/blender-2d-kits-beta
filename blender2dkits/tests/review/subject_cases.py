"""End-to-end located star evidence and gate-owned visual questions."""
import json
import hashlib
from pathlib import Path

import cv2 as cv
import numpy as np
from blender2dkits import check,review
from blender2dkits.review import attempts
from blender2dkits.review.spatial import edge_comparison,edge_groups
from blender2dkits.review.frames import tile_statistics
from blender2dkits.review.objects import Scene
from blender2dkits.review.config import load_config,scaled_config
from blender2dkits.review.shape_claims import text_issues
from blind_cases import first_pass,second_pass,cli


def star(points,figure):
    image = np.full((540,960,3),110,"B")
    angle = np.arange(2*points)*np.pi/points
    radius = np.where(np.arange(2*points)%2,86,194)
    vertices = np.rint(np.stack([480+radius*np.cos(angle),270+radius*np.sin(angle)],axis=1)).astype("i")
    cv.fillPoly(image,[vertices],(250,250,250))
    if figure:
        cv.circle(image,(480,238),24,(250,225,10),-1)
        cv.ellipse(image,(480,290),(41,49),0,0,360,(250,225,10),-1)
        cv.line(image,(441,323),(466,329),(30,220,80),4)
    return image


def pale_star_geometry():
    image = np.empty((512,512,3),"B")
    image[:] = (30,55,170)
    theta = np.arange(16)*np.pi/8
    radii = np.where(np.arange(16)%2,56,123)
    radii[[0,8]] = 184
    vertices = np.rint(256+np.stack([radii*np.sin(theta),-radii*np.cos(theta)],axis=1)).astype("i")
    cv.fillPoly(image,[vertices],(155,150,148))
    cv.ellipse(image,(254,262),(23,30),0,0,360,(235,170,5),-1)
    scene = Scene(cv,image,scaled_config(load_config(),image.shape[:2]))
    subject = scene.describe(next(o for o in scene.candidates() if o["kind"]=="bright"))
    geometry = subject["spike_geometry"]
    assert geometry["mask"]=="pale" and geometry["count"]==8 and geometry["regular"],geometry
    assert geometry["symmetric"] and geometry["mirror_iou"]>.95 and geometry["spacing_std_deg"]<4
    tips = np.asarray(geometry["tip_angles_deg"])
    lengths = np.asarray(geometry["tip_radii_px"])
    for angle in range(0,360,45):
        distance = abs((tips-angle+180)%360-180)
        i = distance.argmin()
        assert distance[i]<=4 and (lengths[i]>150 if angle%180==0 else 95<lengths[i]<130),geometry
    measured = {42:([subject],[subject])}
    assert not text_issues("Pair 1 A subject 1: eight points, regular, mirror-symmetric.",measured,[42],"blind")
    assert not text_issues("F0042 ref: the star is not asymmetric. The figure is asymmetric.",measured,[42],"blind")
    assert not text_issues("Pair 1 A: regular eight-pointed star. Two tips are longer.",measured,[42],"blind")
    assert len(text_issues("第1对 上图 主体1：不规则，不对称，十六角星。",measured,[42],"blind"))==3


def run(tmp):
    pale_star_geometry()
    a,b = star(8,True),star(16,False)
    for f in (41,42,43):
        for folder,img in (("ref",a),("proto",b if f==42 else a)):
            check.write_png(tmp/folder/f"F{f}.png",img)
    out = tmp/"packet"
    cli(tmp/"standalone")
    bd = tmp/"breakdown"
    r = review.breakdown(tmp/"ref",bd,{"breakdown":{"encoder":False}},fps=60)
    review.mark_viewed(bd,r["required"])
    def compare():
        return review.review(tmp/"ref",tmp/"proto",keyframes=[41],measures="M4,M5",
                             main_agent="agent:main",out=out,breakdown_dir=bd,workers=1,gif=False,
                             config={"gate":{"worst_k":1}},fps=60,explore=True,clock=lambda:1234)
    result = compare()
    assert result.keyframes==[41] and set(map(int,result.checklist["frames"]))=={42,*map(int,r["mandatory"])}
    assert result.checklist["pairs"]["42"].startswith("blind/pairs/")
    assert all(p.suffix in (".jpg",".png") for p in (out/"blind/pairs").iterdir())
    obj = next(f for f in result.flags if f["metric"]=="object" and f["ref"]["kind"]=="bright")
    assert obj["evidence"]["spikes"]==[8,16] and obj["evidence"]["yellow"][0]>.05
    assert obj["evidence"]["yellow"][1]==0
    assert obj["bbox"]==obj["ref"]["bbox"]
    edge = [f for f in result.flags if f["metric"]=="edge_disagreement"]
    assert edge and all(all(t["edge_pixels"]>=200 and t["disagreement"]>.6 for t in g["tiles"]) for g in edge)
    _,edge_tiles = edge_comparison(cv,a,b)
    boxes,ranked = attempts.overview_boxes(42,a.shape[:2],result.flags,tile_statistics(a,b)[0],edge_tiles)
    assert boxes[0]["bbox"]==obj["bbox"] and "spikes 8->16" in boxes[0]["label"]
    assert ranked[0]["edge_score"]>0
    identical = edge_comparison(cv,a,np.roll(a,2,axis=1))[1]
    assert not list(edge_groups(identical,.6))
    assert edge_comparison(cv,np.full_like(a,10),np.full_like(a,240))[1]==[]

    def observations(sheet):
        rows = {}
        for i,f in enumerate(sorted(map(int,sheet["pairs"])),1):
            rows[str(i)] = {side:[dict(subject=1,note="Pointed central star.",source="measured",mask_recipe="pale",
                                       geometry=dict(count=16 if f==42 and side=="B" else 8,symmetric=True,regular=True))]
                            for side in ("A","B")}
        return rows

    reviewer_id = "reviewer:independent"
    initial = {i:{panel:[dict(subject=1,note="Central pointed shape.")] for panel in ("A","B")}
               for i in observations(result.checklist)}
    first_pass(out,reviewer_id,initial,"Pair 02 A subject 1: the star looks asymmetric.")
    def submit(proto_spikes,reviewer,regular=True,blind_text="B has more star points and a white core on the middle pair.",
               change=None):
        sheet = json.loads((out/"checklist.json").read_bytes())
        for f,cells in sheet["frames"].items():
            for cell in cells.values():
                cell.update(decision="different" if f=="42" else "same",reason="Inspected the central figure and star.")
            for side in ("ref","proto"):
                plain = f=="42" and side=="proto"
                sheet["quiz"][f][side] = dict(subjects=1,details=[dict(spikes=proto_spikes if plain else 8,
                    regular=regular if plain else True,symmetric=True,strokes=0 if plain else 1,
                    interior_colours=["grey","white"] if plain else ["grey","white","yellow","green"])])
        if (out/"blind/challenge.json").is_file():
            observed = observations(sheet)
            if change:
                observed["2"]["A"][0].update(change)
            sheet["blind"] = second_pass(out,reviewer,observed,blind_text)
        (out/"checklist.json").write_text(json.dumps(sheet),encoding="utf8")

    submit(8,"reviewer:independent")
    wrong = compare()
    assert wrong.gate["status"]=="INCOMPLETE" and any("visual answer contradicts measurement at F0042" in s for s in wrong.gate["incomplete"]),wrong.gate
    challenge = json.loads((out/"blind/challenge.json").read_bytes())
    assert any("symmetric=False" in issue for issue in challenge["contradictions"])
    assert (out/challenge["measurements"]["2"]["path"]).is_file()
    submit(16,"agent:main")
    same_agent = compare()
    assert "blind" in same_agent.gate["incomplete"] and not same_agent.ok
    for change in ({"source":"visual"},{"mask_recipe":"dark"},{"geometry":{"count":9,"regular":True,"symmetric":True}}):
        submit(16,reviewer_id,change=change)
        assert compare().gate["status"]=="INCOMPLETE",change
    submit(16,"reviewer:independent",regular=False,blind_text="Pair 02 A subject 1: an asymmetric, sixteen-pointed star.")
    contradicted = compare()
    issues = contradicted.gate["incomplete"]
    assert contradicted.gate["status"]=="INCOMPLETE"
    assert all(any(k in s and "F0042" in s for s in issues) for k in ("regular measured True","symmetric=False","spikes=16")),issues
    submit(16,"reviewer:independent",blind_text="Pair 02 A: eight points, regular spacing and mirror-symmetric. Panel B has sixteen points.")
    checked = compare()
    assert not checked.gate["incomplete"] and checked.gate["status"]=="ESCALATE",checked.gate
    assert checked.checklist["blind"]["elements_sha256"]==hashlib.sha256((out/"blind/pass2/elements.json").read_bytes()).hexdigest()
    measured = json.loads((out/"summary.json").read_bytes())["spike_geometry"]["42"]
    assert measured["ref"][0]["count"]==8 and measured["proto"][0]["count"]==16
    packet = (out/"ESCALATION.md").read_text(encoding="utf8")
    assert "Box 1" in packet and "spikes 8->16" in packet and "yellow" in packet
    first_pass(out,reviewer_id,initial,"Changed first-pass annotation.")
    stale = compare()
    assert stale.gate["status"]=="INCOMPLETE" and any("challenge issued" in s for s in stale.gate["incomplete"])
    print("PASS located star, native edge groups, escalation ranking, gate-owned quiz and blind reviewer",flush=True)
