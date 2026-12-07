"""Noise, aggregation, bounded scores and native escalation evidence regressions."""
import csv
from types import SimpleNamespace

import cv2 as cv
import numpy as np

from blender2dkits import check, review
from blender2dkits.review import attempts
from blender2dkits.review.color import temporal_flags, tile_colors
from blender2dkits.review.gate import delivery_gate
from blender2dkits.review.measures import shape, relative


def temporal_components():
    def grid(bins):
        histograms = np.eye(13)[bins]
        return [([(i%3)*256,(i//3)*256,256,256],np.zeros(3),hist) for i,hist in enumerate(histograms)]
    still = grid([0]*6)
    def compare(a,b,**opts):
        cfg = dict(review.DEFAULTS["color"],**opts)
        return temporal_flags([still,still],[grid(a),grid(b)],"F0001->F0002",{},cfg,256)
    zero = [0]*6
    assert not compare([2,0,0,0,2,0],zero)  # diagonal, 60 degrees
    assert not compare([0,0,2,2,0,0],zero)  # end of row does not wrap
    assert not compare([2,0,0,0,0,0],[0,2,0,0,0,0])  # opposite jumping sides
    assert not compare([2,2,0,0,0,0],zero,min_tiles=3)
    flags = compare([2,2,0,0,0,0],zero)
    assert len(flags)==1 and flags[0]["metric"]=="temporal_hue"
    assert [t["tile"] for t in flags[0]["tiles"]]==["tile_0","tile_1"]
    assert np.isclose(flags[0]["excess"],.5)
    declarations = [dict(dim="M2",metric="temporal_hue",frames=[1,2],region=f"tile_{i}",reason="Approved")
                    for i in range(2)]
    assert not delivery_gate(flags,{},None,declarations[:1],[],review.DEFAULTS["gate"])["ok"]
    assert delivery_gate(flags,{},None,declarations,[],review.DEFAULTS["gate"])["ok"]
    assert not compare([2,0,0,0,0,0],zero,jump_hue=30)  # exactly twice
    flags = compare([2,4,0,0,0,0],zero)
    assert len(flags)==1 and flags[0]["ref"]==120 and flags[0]["excess"]==2
    assert len(compare([4,0,0,0,0,0],zero))==1


def compression_noise(tmp):
    # Two code values straddling the saturation mask cannot produce a strong single-tile jump.
    def neutral_tile(red):
        image = np.full((256,256,3),110,"B")
        image[:,:,0] = red
        return tile_colors(cv,image,review.DEFAULTS["breakdown"])
    still,perturbed = neutral_tile(127),neutral_tile(129)
    assert not temporal_flags([still,still],[still,perturbed],"F0000->F0001",{},review.DEFAULTS["color"],256)
    # Both sequences include the same localized movement and saturated colour cut.
    rng = np.random.default_rng(735)
    y,x = np.mgrid[:288,:544]
    background = np.stack([80+x%100,80+y%100,90+(x+y)%90],axis=-1).astype("B")
    for f in range(4):
        ref = background.copy()
        ref[20:100,20+f:220+f] = (20,200,40) if f<2 else (220,40,180)
        noisy = np.clip(ref.astype(int)+rng.integers(-2,3,ref.shape),0,255).astype("B")
        encoded = cv.imencode(".jpg",noisy[:,:,::-1],[cv.IMWRITE_JPEG_QUALITY,94])[1]
        proto = cv.imdecode(encoded,cv.IMREAD_COLOR)[:,:,::-1]
        check.write_png(tmp/"ref"/f"F{f}.png",ref)
        check.write_png(tmp/"proto"/f"F{f}.png",proto)
    r = review.review(tmp/"ref",tmp/"proto",out=tmp/"packet",measures="M2",gif=False,explore=True)
    assert r.active_statistics["count"]==4 and not any(f["metric"].startswith("temporal") for f in r.flags)


def elongated():
    def image(length):
        rgb = np.zeros((64,96,3),"B")
        rgb[12,10:10+length] = (240,20,10)
        rgb[30,10:10+length] = (20,240,10)
        return rgb
    a,b = image(60),image(12)
    stats = [{0:dict(gray=cv.cvtColor(v,cv.COLOR_RGB2GRAY),cover=np.ones(v.shape[:2],bool))} for v in (a,b)]
    ctx = SimpleNamespace(config=review.load_config(),cv=cv,ids=[0],ref={0:a},proto={0:b},stats=stats)
    result = shape(ctx)
    hue = [f for f in result["flags"] if f["metric"]=="coloured_elongated_structures"]
    assert len(hue)==1 and not any(f["metric"].startswith("hue_") for f in result["flags"])
    for band in ("0","60"):
        detail = hue[0]["evidence"][band]
        assert detail["count"]["ref"]==detail["count"]["proto"]==1
        assert detail["length"]["ref"]==59 and detail["length"]["proto"]==11


def bipolar_distributions():
    ref = np.full((80,108,3),140,"B")
    proto = ref.copy()
    for y,level in ((16,20),(48,240)):
        for i,size in enumerate((2,3,7)):
            x = 16+i*24
            proto[y:y+size,x:x+size] = level
    stats = [{f:dict(gray=im[:,:,0],cover=np.ones(im.shape[:2],bool)) for f in (0,1)}
             for im in (ref,proto)]
    ctx = SimpleNamespace(config=review.load_config(),cv=cv,ids=[0,1],stats=stats,
                          ref=dict.fromkeys((0,1),ref),proto=dict.fromkeys((0,1),proto))
    result = shape(ctx)
    for frame in ctx.ids:
        flags = [f for f in result["flags"] if f["frame"]==frame and f["metric"]!="shape"]
        assert [f["metric"] for f in flags]==["dark_blob_distribution","bright_blob_distribution"]
        for polarity,f in zip(("dark","bright"),flags):
            detail = f["evidence"]
            for size in (4,16,64):
                bin_name = f"{polarity}_count_le_{size}"
                d = detail[bin_name]
                assert d["ref"]==0 and d["proto"]==1 and d["error"]==1
                assert result["rows"][frame]["proto_"+bin_name]==1
            prefix = "bright_" if polarity=="bright" else ""
            assert detail[prefix+"roundness_p50"]["error"] is None
            assert attempts.excess(f)==max(d["threshold_units"] for d in detail.values())


def packet(tmp):
    a = np.full((545,2074,3),(24,28,226),"B")
    a[:256,:256] = (241,23,183)
    b = a.copy()
    b[:256,:256] = (25,45,252)
    b[:256,256:512] = (160,34,222)
    b[512:,2048:] = (235,22,169)
    frame = 61
    near_zero = dict(id="bad",dim="M4",frame=frame,metric="shape",ref={"50/count":1e-12},
                     proto={"50/count":1e6},threshold=[.5,.5],msg="Components differ")
    ordinary = dict(id="p",dim="M1",frame=frame,metric="p95",ref=0,proto=36,threshold=12,msg="Exposure differs")
    assert relative(1e-12,.2)<.21
    assert attempts.excess(near_zero)==10 and attempts.excess(ordinary)==2
    flags = [near_zero,ordinary]
    gate = dict(status="FAIL",unresolved=["bad","p"])
    cfg = review.DEFAULTS["gate"]
    history = []
    for i in range(3):
        history.append(attempts.record(gate,flags,i,history,cfg,[]))
    assert history[-1]["status"]=="ESCALATE" and sorted(history[-1]["flags"].values())==[2,10]
    ranks = attempts.severity(flags,[frame],1)
    assert ranks[0]["excess"]==12 and ranks[0]["dimensions"]=={"M1":1,"M4":1}
    ctx = SimpleNamespace(native_pair=lambda f:(a,b),config=review.DEFAULTS,out=tmp,cv=cv)
    attempts.packet(ctx,ranks,history,{})
    report = (tmp/"ESCALATION.md").read_text(encoding="utf8")
    assert "M1 1, M4 1" in report and "M4/shape (1)" in report and "12.00" in report
    assert "history.csv" in report and len(list(csv.reader((tmp/"escalation/history.csv").read_text().splitlines())))==3
    def read(suffix):
        return cv.imread(str(tmp/"escalation"/("F0061"+suffix+".png")))[:,:,::-1]
    overview = cv.imread(str(tmp/"escalation/F0061.jpg"))[:,:,::-1]
    width = 1920
    h,w = a.shape[:2]
    height = round(h*width/w)
    assert overview.shape[1]==width and overview.shape[0]>3*height
    assert "Top reference, middle prototype, bottom tile-MAE heatmap" in report
    panels = [overview[i*height:(i+1)*height] for i in range(3)]
    # Sample the actual JPEG away from text, outlines and chroma boundaries.
    # The high-error tile stays magenta in the reference and blue in the prototype.
    for panel,source in zip(panels,(a,b)):
        for x in (100,350,800):
            assert np.allclose(panel[round(100*height/h),round(x*width/w)],source[100,x],atol=3)
    hot,cold = panels[2][100,100].astype(int),panels[2][100,800].astype(int)
    assert hot[0]>hot[1]+80 and cold.max()-cold.min()<=3
    legend = overview[3*height:]
    assert (legend.max(2)-legend.min(2)).max()>80 and (legend.min(2)>200).any()

    # Before JPEG encoding, resizing and the numbered outlines are the only
    # permitted changes to the colour panels. Include the partial edge tile.
    tiles,_ = attempts.tile_statistics(a,b)
    worst = sorted(tiles,key=lambda t:(-t["mae"],-t["peak"]))[:3]
    boxes,_ = attempts.overview_boxes(frame,a.shape[:2],[],tiles,[])
    raw = attempts.overview(ctx,a,b,tiles,boxes)
    protected = np.ones((height,width),bool)
    for t in worst:
        x,y = round(t["x"]*width/w),round(t["y"]*height/h)
        right = round(min(t["x"]+256,w)*width/w)
        bottom = round(min(t["y"]+256,h)*height/h)
        roi = protected[y:bottom,x:right]
        roi[:2] = roi[-2:] = roi[:,:2] = roi[:,-2:] = False
        protected[y+2:y+20,x+2:x+17] = False
        for i in range(3):
            panel = raw[i*height:(i+1)*height]
            assert (panel[y,(x+right)//2]==[255,225,0]).all()
            assert (panel[y+4:y+19,x+4:x+15]==[255,225,0]).all(axis=2).any()
    for i,source in enumerate((a,b)):
        expected = cv.resize(source,(width,height),interpolation=cv.INTER_AREA)
        assert np.array_equal(raw[i*height:(i+1)*height][protected],expected[protected])

    _,edge_tiles = attempts.edge_comparison(cv,a,b)
    _,ranked = attempts.overview_boxes(frame,a.shape[:2],[],tiles,edge_tiles)
    for i,tile in enumerate(ranked[:3],1):
        x,y = tile["x"],tile["y"]
        value = abs(a[y+10,x+10].astype(int)-b[y+10,x+10]).max()
        crop = read(f"_tile{i}")
        ref,proto,diff = np.hsplit(crop,3)
        assert np.array_equal(ref,a[y:y+256,x:x+256]) and np.array_equal(proto,b[y:y+256,x:x+256])
        assert (diff[0,0]==[0,255,255]).all() and (diff[10,10]==value).all()
        assert f"tile{i}.png" in report


def run(tmp):
    temporal_components()
    compression_noise(tmp/"compression")
    elongated()
    bipolar_distributions()
    packet(tmp/"escalation-test")
    print("PASS temporal coherence and JPEG noise, skeleton lengths, bounded stall scores and escalation images")
