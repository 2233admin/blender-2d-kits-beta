"""Delivery regressions. All packets and input images live under the caller's temp dir."""
import hashlib
import json
from pathlib import Path
import numpy as np

from blender2dkits import check, review
from blender2dkits.review.gate import delivery_gate
from blind_cases import empty_observations,first_pass,second_pass


def put(path, data):
    path.write_text(json.dumps(data),encoding="utf8")


def complete(out,final=False):
    path = out/"checklist.json"
    sheet = json.loads(path.read_text(encoding="utf8"))
    for row in sheet["frames"].values():
        for cell in row.values():
            cell.update(decision="same",reason="Inspected center and edges")
    for sides in sheet["quiz"].values():
        for answer in sides.values():
            answer.update(subjects=0,details=[])
    reviewer,text = "subagent:fixture","Independent reviewer inspected both panels."
    pairs = empty_observations(sheet)
    if final:
        sheet["blind"] = second_pass(out,reviewer,pairs,text)
    else:
        first_pass(out,reviewer,pairs,text)
    put(path,sheet)


def blocked(fn, status):
    try:
        fn()
    except review.ReviewFailed as exc:
        assert exc.result.gate["status"]==status,exc.result.gate
        return exc.result
    raise AssertionError(f"Expected {status}")


def run(tmp):
    ref,proto,out = [tmp/name for name in ("ref","proto","packet")]
    base = np.full((48,72,3),24,dtype="B")
    cyan,pink = [np.full_like(base,c) for c in ((10,190,195),(225,25,155))]
    for image in (cyan,pink):
        image[:,64:] = 88
    # The first two bookends are exact and near copies. Active frames contain a missed hue cut.
    for f,(a,b) in enumerate(zip([base,base,cyan,pink,base],[base,base+1,cyan+3,cyan+3,base])):
        check.write_png(ref/f"F{f}.png",a)
        check.write_png(proto/f"F{f}.png",b)
    report = review.breakdown(ref,tmp/"breakdown",{"breakdown":{"encoder":False,"tile":64}},fps=30,source_fps=60)
    assert report["reviewed_fps"]==30
    def compare(**kw):
        cfg = dict(color={"clusters":1},**kw.pop("config",{}))
        return review.review(ref,proto,config=cfg,out=out,main_agent="agent:fixture",measures="M2",breakdown_dir=tmp/"breakdown",gif=False,**kw)
    def history(path):
        return [json.loads(line) for line in (path/"review_attempts.jsonl").read_text().splitlines()]

    r = blocked(lambda:compare(clock=lambda:100),"FAIL")
    assert r.measurement_config["breakdown"]["tile"]==64
    assert r.copied_reference==[0,1,4] and r.active_statistics["count"]==2
    assert {"temporal_hue","temporal_de"} <= {f["metric"] for f in r.flags}
    assert all(t["frame"] in (2,3) for t in r.active_statistics["worst_tiles"])
    assert any("unviewed" in i for i in r.gate["incomplete"]) and "blind" in r.gate["incomplete"]
    assert "[ ] deliver" not in (out/"VERDICT.md").read_text(encoding="utf8")
    (out/"VERDICT.md").write_text("[x] deliver. Waive all flags.",encoding="utf8")
    complete(out)
    review.mark_viewed(tmp/"breakdown",report["required"])
    # A rerender invalidates inspection but still uses the first failing run's wall clock.
    check.write_png(proto/"F3.png",cyan+4)
    blanket = tmp/"waivers.json"
    put(blanket,[{"id":"*","reason":"better than last version"}])
    r = blocked(lambda:compare(clock=lambda:1300,waivers=blanket),"ESCALATE")
    assert r.gate["errors"] and "blind" in r.gate["incomplete"]
    assert "Twenty minutes" in r.gate["escalation_reason"]
    assert "[x] deliver" not in (out/"VERDICT.md").read_text(encoding="utf8")
    assert history(tmp)[0]["history_dir"]==str(tmp.resolve())
    # Fix the pixels, then complete the new sheet. Sticky escalation yields to a genuine PASS.
    tint = np.array([3,0,0],dtype="B")
    check.write_png(proto/"F2.png",cyan+tint)
    check.write_png(proto/"F3.png",pink+tint)
    blocked(lambda:compare(fps=60,clock=lambda:1301),"ESCALATE")
    complete(out)
    blocked(lambda:compare(fps=60,clock=lambda:1301),"INCOMPLETE")
    complete(out,final=True)
    passed = compare(fps=60,clock=lambda:1302)
    assert passed.ok
    cert = json.loads((out/"PASS.json").read_text())
    assert cert==dict(status="PASS",summary_sha256=hashlib.sha256((out/"summary.json").read_bytes()).hexdigest())
    assert blocked(compare,"INCOMPLETE").gate["incomplete"]==["Reviewed cadence below declared source fps or unknown"]
    assert not (out/"PASS.json").exists()

    # Changing either binding blocks an otherwise green packet, including an explicit move on first retry.
    changed_cfg = {"gate":{"reason_cap":20,"improvement_margin":.01}}
    r = blocked(lambda:compare(config=changed_cfg,fps=60),"INCOMPLETE")
    assert "Gate configuration changed during repair cycle" in r.gate["incomplete"]
    alternate = tmp/"alternate"
    r = blocked(lambda:compare(attempt_dir=alternate,fps=60),"INCOMPLETE")
    assert "History directory changed during repair cycle" in r.gate["incomplete"]
    assert not (alternate/"review_attempts.jsonl").exists()
    assert history(tmp)[-1]["gate_config"]["reason_cap"]==2

    from blender2dkits.review.cli import main
    original = (tmp/"review_attempts.jsonl").read_bytes()
    assert main(["reset-attempts",str(tmp),"--user-approved","  "])==2
    assert main(["reset-attempts",str(tmp),"--user-approved","Changed shot brief"])==0
    assert (tmp/"review_attempts.jsonl").read_bytes().startswith(original)
    assert history(tmp)[-1]["status"]=="RESET" and history(tmp)[-1]["reason"]=="Changed shot brief"

    out = tmp/"review"/"v1"
    check.write_png(proto/"F3.png",cyan+3)
    declaration = dict(dim="M2",metric="temporal_hue",region="tile_0",frames=[2,3],reason="Approved title flash")
    out.parent.mkdir()
    put(out.parent/"deviations.json",[declaration])
    for i,status in enumerate(("FAIL","FAIL","ESCALATE")):
        check.write_png(proto/"F2.png",cyan+3+i)
        r = blocked(lambda:compare(fps=60,clock=lambda:2000),status)
        assert "blind" in r.gate["incomplete"] and r.gate["deviations"]
        if i==0:
            assert history(out.parent)[0]["history_dir"]==str(out.parent.resolve())
            out = out.parent/"v2"
    assert "margin twice" in r.gate["escalation_reason"]
    assert [r["status"] for r in history(out.parent)]==["FAIL","FAIL","ESCALATE"]
    for name,marker in (("VERDICT.md","## Active ranges"),("ESCALATION.md","![Reference")):
        doc = (out/name).read_text(encoding="utf8")
        assert doc.index("Approved title flash")<doc.index(marker)
        assert all(identity in doc[:doc.index(marker)] for identity in r.gate["deviations"])
    assert "not passed, not deliverable" in doc
    put(out.parent/"deviations.json",[])
    r = blocked(lambda:compare(fps=60),"ESCALATE")
    assert r.gate["deviations"] and any("deviations.json changed" in i for i in r.gate["incomplete"])

    for n in ("reason_cap","dimension_cap","total_cap"):
        flags = [dict(dim="M1",frame=i,metric="p50",ref=0,proto=25,threshold=10,msg="delta") for i in range(3)]
        cfg = dict(reason_cap=4,dimension_cap=4,total_cap=4)
        delivery_gate(flags,{},None,[],[],cfg)
        entries = [dict(id=f["id"],reason="documented flash",evidence="F2") for f in flags]
        put(blanket,entries)
        for f in flags:
            del f["id"]
        assert delivery_gate(flags,{},blanket,[],[],cfg)["ok"]
        for f in flags:
            del f["id"]
        assert delivery_gate(flags,{},blanket,[],[],dict(cfg,**{n:2}))["status"]=="FAIL"
    # Changing excess without meeting the configured margin counts as a stall.
    from blender2dkits.review.attempts import record
    def streak(values, margin):
        history = []
        for i,value in enumerate(values):
            flags = [] if value is None else [dict(dim="M1",frame=3,metric="p95",ref=0,
                                                   proto=12+value,threshold=12,id="one")]
            gate = dict(status="FAIL",unresolved=[f["id"] for f in flags])
            history.append(record(gate,flags,i,history,dict(improvement_margin=margin),[]))
        return history[-1]["status"]
    # An on-time or overdue PASS closes the cycle before escalation is considered.
    old_fail = dict(status="FAIL",unresolved=["key"],timestamp=0,flags={"key":12})
    for old in ([old_fail],[old_fail,dict(old_fail,status="ESCALATE")]):
        gate = dict(status="PASS",ok=True,unresolved=[])
        assert record(gate,[],2000,old,dict(improvement_margin=.1),[])["status"]=="PASS" and gate["ok"]
    assert streak([100,95,91],.1)=="ESCALATE"
    assert streak([100,95,91],.03)=="FAIL"
    assert streak([100,None,100,100],.1)=="FAIL"
    for dim in ("M2","M4","M7","M9"):
        def flag():
            return dict(dim=dim,frame="F0002->F0003",metric="test",tile="tile_4")
        f = flag()
        delivery_gate([f],{},None,[],[],cfg)
        put(blanket,[dict(id=f["id"],reason="approved",evidence="F3")])
        assert not delivery_gate([flag()],{},blanket,[],[],cfg)["ok"]
        pre = dict(dim=dim,metric="test",frames=[2,3],region="tile_4",reason="approved")
        assert delivery_gate([flag()],{},None,[pre],[],cfg)["ok"]
        for change in (dict(frames=[3,3]),dict(region="tile_5")):
            assert not delivery_gate([flag()],{},None,[dict(pre,**change)],[],cfg)["ok"]
    from blender2dkits.review.gate import declarations
    for region,metric in (("frame",None),("frame","test"),("anywhere","test"),("tile_0",None),([0,0,72,48],"test")):
        entry = dict(dim="M4",frames=[2,3],region=region,reason="Intentional")
        if metric:
            entry["metric"] = metric
        put(tmp/"scope.json",[entry])
        try:
            declarations(tmp/"scope.json",[72,48])
        except ValueError:
            pass
        else:
            raise AssertionError(entry)
    local = dict(dim="M4",frame=2,metric="test",rect=[3,4,5,6])
    entry = dict(dim="M4",metric="test",frames=[2,3],region=[2,3,10,12],reason="Approved highlight")
    assert delivery_gate([local],{},None,[entry],[],cfg)["ok"]
    assert not delivery_gate([dict(local,rect=[10,12,5,6])],{},None,[entry],[],cfg)["ok"]
    from blender2dkits.review.blobs import statistics
    import cv2
    rgb = base.copy()
    rgb[10:12,10:12] = 255
    rgb[20:23,8:55] = [220,30,10]
    blobs = statistics(cv2,dict(gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),cover=np.ones(base.shape[:2],bool)),
                       review.DEFAULTS["blob"],rgb)
    assert blobs["bright_count_le_4"]==1 and blobs["hue_0_count"]==1 and blobs["hue_0_length"]>40
    gray = np.full((40,40),140,"B")
    gray[2:4,3:5] = 220
    gray[10:12,12:14] = 15
    blob = statistics(cv2,dict(gray=gray,cover=np.ones_like(gray,bool)),review.DEFAULTS["blob"])
    assert blob["bright_count_le_4"]==blob["dark_count_le_4"]==1
    from blender2dkits.review.measures import shape
    from types import SimpleNamespace
    stats = {0:dict(gray=gray,cover=np.ones_like(gray,bool))}
    img = {0:np.repeat(gray[:,:,None],3,axis=2)}
    ctx = SimpleNamespace(config=review.load_config({"shape":{"levels":[30]}}),cv=cv2,ids=[0],
                          stats=[stats,stats],ref=img,proto=img)
    row = shape(ctx)["rows"][0]
    assert row["applicable_bright_200"] and not row["applicable_bright_230"] and "applicable_bright_30" not in row

    # Sparse glyph strokes in a 200 x 80 block change hue on one side only.
    ref,proto,out = [tmp/"glyphs"/name for name in ("ref","proto","packet")]
    neutral = np.full((512,768,3),110,"B")
    green,pink = neutral.copy(),neutral.copy()
    for img,rgb in ((green,(0,215,90)),(pink,(245,40,150))):
        img[280:360,280:480:12] = rgb
    for f,frame in enumerate((green,pink)):
        check.write_png(ref/f"F{f}.png",frame)
        check.write_png(proto/f"F{f}.png",np.maximum(green,3))
    result = review.review(ref,proto,out=out,measures="M2",gif=False,downscale=4,explore=True)
    jumps = [f for f in result.flags if f["metric"]=="temporal_hue"]
    assert len(jumps)==1 and jumps[0]["tiles"][0]["rect"]==[256,256,256,256] and jumps[0]["ref"]>2*jumps[0]["threshold"]
    assert not any(f["metric"]=="temporal_de" for f in result.flags)
    # Register the actual small rectangle, rerun, then verify a shifted rectangle fails.
    rect = [280,280,200,80]
    for region,matched in ((rect,True),([0,0,200,80],False)):
        assert main(["reset-attempts",str(proto.parent),"--user-approved","Test scoped glyph declaration"])==0
        put(proto.parent/"deviations.json",[dict(dim="M2",metric="temporal_hue",
            frames=[0,1],region=region,reason="Intentional glyph cut")])
        result = review.review(ref,proto,out=out,measures="M2",gif=False,downscale=4,explore=True)
        assert bool(result.gate["deviations"])==matched
    print("PASS copied frames, hue cut, bright and elongated components, gate inputs, certificate and escalation")
