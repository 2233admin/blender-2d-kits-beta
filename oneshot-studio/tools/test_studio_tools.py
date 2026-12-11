"""Engineering regression fixtures. All generated input and output lives in temporary storage."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent


def _test_font() -> Path:
    candidates = [
        ROOT / "assets/fonts/Inter-Bold.otf",
        ROOT / "assets/fonts/Bahnschrift.ttf",
        Path("C:/Windows/Fonts/bahnschrift.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("C:/Windows/Fonts/segoeuib.ttf"),
        Path("/System/Library/Fonts/Helvetica.ttc"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError("No compliant test font found on system")
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(ROOT / "vendor" if (ROOT / "vendor" / "blender2dkits").is_dir() else ROOT.parent))
import motion_draft_helper as draft
import run_static_qa_bundle as qa


def dump(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def blade_fixture(shape):
    width, height = 280, 128
    rgba = np.zeros((height, width, 4), np.uint8)
    source = np.full((height, width, 3), (40, 45, 62), np.uint8)
    cover = np.zeros_like(rgba)
    for x in range(12, 265):
        half_width = 7 if shape != "taper" else round(4+.085*(x-12))
        rgba[64-half_width:65+half_width, x] = (213, 217, 240, 255)
    # True wide blade with a local single-sided spur and distinct silhouette.
    if shape == "solid_spur":
        rgba[28:64, 122:154] = (213, 217, 240, 255)
    source[rgba[:, :, 3] > 0] = rgba[:, :, :3][rgba[:, :, 3] > 0]
    if shape in ("attached", "masked", "ambiguous"):
        rgba[28:57, 122:154, 3] = 255
    if shape == "masked":
        cover[25:57, 119:157, 3] = 255
    if shape == "ambiguous":
        source[:] = 50
    plan = dict(source={"active_rect_px": [10, 4, 10+width, 4+height]},
                canvas=dict(width=width//2, height=height//2),
                anchors={"blade_root": [15/width, .5], "tip": [260/width, .5]},
                weapon_check=dict(layer_id="knife", centerline=["blade_root", "tip"],
                                  valid_occluders=["hand"]))
    return plan, source, dict(knife=rgba, hand=cover)


class StudioCase(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)

    def bundle(self, *args):
        out = self.tmp / "report.json"
        out.unlink(missing_ok=True)
        run = subprocess.run([sys.executable, "-B", str(TOOLS / "run_static_qa_bundle.py"),
                              *map(str, args), "--out", str(out)], cwd=ROOT,
                             capture_output=True, encoding="utf-8", errors="replace", timeout=180)
        self.assertTrue(out.is_file(), run.stderr + run.stdout)
        report = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(report["aesthetic_verdict"], "pending_user_review")
        rows = report["checks"]
        self.assertEqual(len(rows), len({r["id"] for r in rows}))
        for row in rows:
            self.assertEqual(set(row), {"id", "status", "required", "evidence", "readings"})
            self.assertIs(type(row["required"]), bool)
            self.assertIn(row["status"], ("defect_found", "checked_clean", "insufficient_evidence", "not_applicable"))
        expected = 1 if any(r["status"] == "defect_found" for r in rows) else (
            2 if any(r["required"] and r["status"] == "insufficient_evidence" for r in rows) else 0)
        self.assertEqual(run.returncode, expected, run.stdout + run.stderr)
        self.assertNotRegex(run.stdout, r"\bPASS\b")
        return run.returncode, report, {r["id"]: r for r in rows}


class FastScanTests(StudioCase):
    def test_layered_vectors_against_core_render(self):
        from blender2dkits import core
        modes = ("normal", "multiply", "screen", "overlay", "soft-light", "add")
        scene = core.new_scene("Blend swatches", 1, 1, width=96, height=16)
        core.color_layer("back", (0, 0, 96, 16), "#c82850", z=0)
        for i, mode in enumerate(modes):
            core.color_layer(mode, (i*16, 0, 16, 16), "#a0d070", z=i+1, opacity=128/255, blend=mode)
        rendered = qa._load_rgba(Path(core.render(scene, [1], self.tmp)[0]))
        back = np.array([[[200, 40, 80, 255]]], dtype=np.uint8)
        source = np.array([[[160, 208, 112, 128]]], dtype=np.uint8)
        for i, mode in enumerate(modes):
            with self.subTest(mode=mode):
                codes = qa._stack_pixels([back, source], [{}, dict(blend_mode=mode)], "srgb8_layered")
                np.testing.assert_allclose(rendered[8, 16*i+8], codes[0, 0], atol=1)

    def test_copy_cache_fingerprint_requires_current_scene(self):
        from unittest.mock import patch
        blend = self.tmp / "fixture.blend"
        blend.write_bytes(b"fixture")

        def worker(command, **kwargs):
            dump(Path(command[-1]), [str(blend.stat().st_size)])
            return subprocess.CompletedProcess(command, 0)

        with patch.object(qa.subprocess, "run", side_effect=worker) as launch:
            read = lambda: qa._cached_scene_bodies(blend, 1, self.tmp)
            self.assertEqual(read(), (["7"], "miss"))
            self.assertEqual(read(), (["7"], "hit"))
            blend.write_bytes(b"edited scene")
            self.assertEqual(read(), (["12"], "miss"))
            self.assertEqual(launch.call_count, 2)

    def test_synthetic_delivery_full_and_fast(self):
        import bpy
        from blender2dkits import core

        plan, source, layers = blade_fixture("attached")
        height, width = source.shape[:2]
        size = (width, height)
        plan["canvas"] = dict(width=width, height=height)
        plan["source"] = dict(path="sample_take_0042.png", active_rect_px=[0, 0, *size])
        Image.fromarray(source).save(self.tmp / plan["source"]["path"])
        layers["hand"][80:90, 10:20] = (160, 90, 40, 255)
        images = {k: Image.fromarray(v) for k, v in layers.items()}
        images["type"] = Image.new("RGBA", size)
        images["type"].paste("white", (8, 8, 64, 24))
        images["base"] = Image.new("RGBA", size, "#413958")
        entries = []
        hero = images["base"].copy()
        for z, (key, role) in enumerate((("base", "background"), ("knife", "weapon"),
                                          ("hand", "front_hand"), ("type", "title"))):
            path = key + ".png"
            images[key].save(self.tmp / path)
            hero.alpha_composite(images[key])
            entries.append(dict(id=key, role=role, path=path, z_order=z))
        hero.save(self.tmp / "hero.png")
        plan["motion_draft"] = dict(
            layers=entries, duration_frames=16,
            tracks={k: dict(keyframes=[dict(frame=0, offset=[dx, 0]), dict(frame=15)])
                    for k, dx in (("type", -20), ("knife", 12))})
        dump(self.tmp / "plan.json", plan)
        manifest = self.tmp / "layer_manifest.json"
        dump(manifest, dict(manifest_version=2, plan="plan.json", hero="hero.png", layers=entries,
                            canvas=plan["canvas"], blend_file="scene.blend", has_text=True))
        scene = core.new_scene("Generated text", 1, 1, width=width, height=height)
        font = bpy.data.curves.new("caption", "FONT")
        font.body = "042   PROTOCOL CUT-IN"
        scene.collection.objects.link(bpy.data.objects.new("caption", font))
        bpy.ops.wm.save_as_mainfile(filepath=str(self.tmp / "scene.blend"))
        for options, scope, cache in ((["--fast"], "fast_scan", "miss"), ([], "full_static", "hit")):
            code, report, checks = self.bundle("--manifest", manifest, *options)
            self.assertEqual((code, report["scope"]), (1, scope))
            self.assertGreater(report["elapsed_ms"], 0)
            copy = checks["copy_placeholder_guard"]
            self.assertEqual(copy["readings"]["scene_cache"], cache)
            self.assertEqual({m["token"] for m in copy["readings"]["matches"]}, {"042", "PROTOCOL CUT-IN"})
            self.assertEqual(checks["weapon_bloat_guard"]["status"], qa.DEFECT)
            self.assertTrue((self.tmp / "weapon_bloat_detail.png").is_file())
            motion = checks["motion_curve_and_clip_guard"]["readings"]
            self.assertEqual(set(motion["issues"]), {"zero_stagger", "title_clipped"})
            self.assertEqual(motion["clipped_titles"]["type"][0]["bbox"][0], -12)
            self.assertEqual("recomposition" in checks, scope == "full_static")

    def test_partial_scan_copy_scope_and_provenance(self):
        plan = self.tmp / "plan.json"
        dump(plan, dict(source=dict(path="synthetic_take_0042.png"), scene="TEST TITLE",
                        display_copy=["CARTOGRAPHER", {"text": "UNIT 042", "path": "SAMPLE"}],
                        copy_provenance=[dict(text="042", source="licensed unit roster")]))
        code, _, checks = self.bundle("--fast", "--plan", plan, "--checks", "copy_placeholder")
        self.assertEqual(code, 0, checks)
        self.assertEqual(list(checks), ["copy_placeholder_guard"])
        self.assertEqual(checks["copy_placeholder_guard"]["readings"]["texts"], ["CARTOGRAPHER", "UNIT 042"])
        data = qa._read_json(plan)
        data["display_copy"].extend(["DEMO", "scut-in", "042"])
        data["copy_provenance"] = {"042": ""}
        dump(plan, data)
        code, _, checks = self.bundle("--plan", plan, "--checks", "letterbox,copy_placeholder")
        self.assertEqual(code, 1, checks)
        self.assertEqual(checks["letterbox_guard"]["status"], qa.UNKNOWN)
        self.assertEqual({m["token"] for m in checks["copy_placeholder_guard"]["readings"]["matches"]},
                         {"042", "DEMO"})

    def test_songti_kaiti_fast_font_and_double_slash_guard(self):
        plan = self.tmp / "plan.json"
        dump(plan, dict(
            source=dict(path="sample_take_0042s_4k.png"),
            display_copy=["EDITION // 042S", "OPERATOR // PROTOCOL ZERO"],
            fonts=["C:/Windows/Fonts/simsun.ttc", "C:/Windows/Fonts/simkai.ttf", "NotoSerifSC-VF.ttf"],
        ))
        code, _, checks = self.bundle("--fast", "--plan", plan, "--checks", "copy_placeholder,font_fast")
        self.assertEqual(code, 1, checks)
        copy_matches = checks["copy_placeholder_guard"]["readings"]["matches"]
        reasons = {m["reason"] for m in copy_matches}
        tokens = {m["token"] for m in copy_matches}
        self.assertTrue({"ai_double_slash", "source_filename_number", "placeholder"} <= reasons, copy_matches)
        self.assertIn("042S", tokens)
        self.assertIn("//", tokens)
        self.assertIn("PROTOCOL ZERO", tokens)
        font_defects = checks["font_fast_guard"]["readings"]["defects"]
        self.assertEqual(len(font_defects), 3, font_defects)

        # Self-written copy_provenance cannot exempt // or placeholder phrases
        dump(plan, dict(
            source=dict(path="sample_take_0042s_4k.png"),
            display_copy=["管理员 // ENDFIELD", "PROTOCOL CUT-IN"],
            copy_provenance={"管理员 // ENDFIELD": "self excuse", "PROTOCOL CUT-IN": "self excuse", "//": "self excuse"},
            fonts=["assets/fonts/OPlusSans3-Bold.ttf"],
        ))
        code, _, checks = self.bundle("--fast", "--plan", plan, "--checks", "copy_placeholder,font_fast")
        self.assertEqual(code, 1, checks)
        self.assertEqual({m["reason"] for m in checks["copy_placeholder_guard"]["readings"]["matches"]},
                         {"ai_double_slash", "placeholder"})

        # Clean sans-serif fonts and clean copy without // pass fast check cleanly
        dump(plan, dict(
            source=dict(path="sample_take_0042s_4k.png"),
            display_copy=["ENDMINISTRATOR", "管理员"],
            fonts=["assets/fonts/DINishExpanded-Black.ttf", "assets/fonts/OPlusSans3-Bold.ttf"],
        ))
        code, _, checks = self.bundle("--fast", "--plan", plan, "--checks", "copy_placeholder,font_fast")
        self.assertEqual(code, 0, checks)
        self.assertEqual(checks["copy_placeholder_guard"]["status"], qa.CLEAN)
        self.assertEqual(checks["font_fast_guard"]["status"], qa.CLEAN)

        # Extra banned Songti/Kaiti/Fangsong/SourceHanSerif tokens via --fonts
        for bad_font in ("NSimSun.ttc", "KaiTi.ttf", "FangSong.ttf", "SourceHanSerifSC-Bold.otf", "宋体.ttf", "楷体.ttf"):
            with self.subTest(bad_font=bad_font):
                code, _, checks = self.bundle("--fast", "--plan", plan, "--checks", "font_fast", "--fonts", bad_font)
                self.assertEqual(code, 1, checks)
                self.assertEqual(checks["font_fast_guard"]["status"], qa.DEFECT)

    def test_layered_pixel_vectors(self):
        # Three equal RGB channels, opaque backdrop 200. Row 2 has source
        # alpha 128. Normal uses source-over, Add clamps before weighting.
        for mode, expected in (("normal", 180), ("over", 180), ("multiply", 163),
                               ("screen", 217), ("overlay", 207), ("soft-light", 203),
                               ("add", 228), ("linear-dodge", 228), ("plus-lighter", 228)):
            back = np.full((1, 3, 4), 200, np.uint8)
            back[..., 3] = 255
            src = np.full_like(back, 160)
            src[..., 3] = [0, 128, 255]
            rows = [{}, dict(blend_mode=mode)]
            result = qa._stack_pixels([back, src], rows, "srgb8_layered")
            with self.subTest(mode=mode):
                self.assertEqual(result[0, 0].tolist(), [200, 200, 200, 255])
                self.assertEqual(result[0, 1].tolist(), [expected]*3 + [255])
                half = qa._stack_pixels([back, src], [{}, dict(blend_mode=mode, opacity=128/255)],
                                        "srgb8_layered")
                self.assertEqual(half[0, 2].tolist(), result[0, 1].tolist())
        # Keep backdrop alpha for a non-normal pass, including transparent backdrop.
        back[..., 3] = [0, 128, 255]
        src[:] = 255
        actual = qa._stack_pixels([back, src], [{}, dict(blend_mode="multiply")], "srgb8_layered")
        np.testing.assert_array_equal(actual, [[[0, 0, 0, 0], [200, 200, 200, 128], [200, 200, 200, 255]]])

    def test_layered_recomposition_cli(self):
        # 64 -> Screen(128)=159.87 -> Add(32)=191.87 -> Multiply(128)=96.31
        # -> Normal(32, 50% opacity)=64.16, quantified only at the end.
        layers = []
        for i, (mode, value) in enumerate((("normal", 64), ("screen", 128), ("add", 32),
                                            ("multiply", 128), ("over", 32))):
            path = f"layer_{i}.png"
            layers.append(dict(id=f"ink{i}", role="graphic", path=path, z_order=i, blend_mode=mode,
                               opacity=.5 if i == 4 else 1))
            Image.new("RGBA", (8, 9), (value,)*3+(255,)).save(self.tmp/path)
        manifest = self.tmp / "layer_manifest.json"
        dump(manifest, dict(manifest_version=2, hero="hero.png", plan="plan.json", layers=layers,
                            composite="srgb8_layered", canvas=dict(width=8, height=9)))
        for value, expected_code in ((64, 0), (65, 0), (66, 1)):
            Image.new("RGBA", (8, 9), (value,)*3+(255,)).save(self.tmp/"hero.png")
            code, _, checks = self.bundle("--manifest", manifest, "--checks", "recomposition")
            self.assertEqual(code, expected_code, checks)
            self.assertEqual(checks["recomposition"]["readings"]["max_channel_error"], value-64)


class GraphicSourceTests(StudioCase):
    size = (512, 192)

    def write_title(self, suffix="svg"):
        font = _test_font().as_uri()
        svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="512" height="192">
        <style>@font-face {{font-family: Edition; src: url("{font}")}}</style>
        <text x="20" y="64" font-size="40" font-family="Edition, sans-serif">RIVER<tspan>BED</tspan></text>
        </svg>'''
        path = self.tmp / ("design." + suffix)
        path.write_text(svg if suffix == "svg" else '<!doctype html><body style="margin:0">'+svg+'</body>',
                        encoding="utf8")
        return path

    def delivery(self):
        from render_html_layer import render_html_layer
        source = self.write_title()
        render_html_layer(source, self.tmp / "type.png", *self.size)
        base = Image.new("RGBA", self.size, "#746891")
        actor = Image.new("RGBA", self.size)
        actor.paste((23, 34, 41, 255), (345, 50, 440, 182))
        base.save(self.tmp / "base.png")
        actor.save(self.tmp / "actor.png")
        frame = Image.alpha_composite(base, actor)
        frame.save(self.tmp / "take_0042.png")
        with Image.open(self.tmp / "type.png") as title:
            Image.alpha_composite(frame, title.convert("RGBA")).save(self.tmp / "hero.png")
        dump(self.tmp / "plan.json", dict(source=dict(path="take_0042.png", active_rect_px=[0,0,*self.size])))
        Image.new("RGB", (1280, 200)).save(self.tmp / "bbox_and_layout_plan.png")
        rows = [dict(id=k, path=k+".png", role=r, z_order=i)
                for i,(k,r) in enumerate([("base","background"),("actor","subject"),("type","text")])]
        rows[-1]["source_svg"] = source.name
        m = dict(manifest_version=2, canvas=dict(width=512, height=192), layers=rows,
                 plan="plan.json", hero="hero.png", composite="srgb8_layered")
        manifest = self.tmp / "layer_manifest.json"
        dump(manifest, m)
        return manifest, m

    def test_html_copy_css_fonts_and_fallbacks_from_disk(self):
        manifest, m = self.delivery()
        html = self.tmp / "more.html"
        html.write_text('''<!doctype html><title>IGNORE TITLE</title>
            <style>@font-face {font-family: Alias;src:url("missing.ttf"),url("NotoSerifSC.otf")}
            .hidden {display:none} .depth {transform:perspective(40px) rotateX(30deg)}
            .stack {text-shadow:1px 1px #333,2px 2px #333,3px 3px #333}</style>
            <body style="font-family:Alias,sans-serif"><p>EDITION /<span>/ 04</span>2S</p>
            <span class="hidden">IGNORE HIDDEN</span><!-- IGNORE COMMENT -->
            <script type="application/json">"IGNORE SCRIPT"</script>
            <svg><text font-family="Georgia"><tspan>MARK</tspan></text></svg></body>''', encoding="utf8")
        m["source_html_files"] = [html.name]
        dump(manifest, m)
        code, _, checks = self.bundle("--manifest", manifest, "--checks", "copy_placeholder,font_fast,font_2d")
        self.assertEqual(code, 1, checks)
        copy = checks["copy_placeholder_guard"]["readings"]
        self.assertEqual({r["token"] for r in copy["matches"]}, {"//", "042S"})
        self.assertIn("MARK", copy["texts"])
        self.assertNotIn("IGNORE", " ".join(copy["texts"]))
        for key in ("font_fast_guard", "font_and_2d_type_check"):
            detail = checks[key]["readings"]["sources"][html.name]
            self.assertIn("missing.ttf", " ".join(detail["errors"]))
            for needle in ("NotoSerifSC", "Georgia", "text-shadow", "perspective"):
                self.assertIn(needle, " ".join(detail["defects"]))
            self.assertEqual(checks[key]["status"], qa.DEFECT)

    def test_full_layered_source_and_clean_matte(self):
        manifest, m = self.delivery()
        for mode, suffix in [("srgb8_layered", "svg"), ("srgb8_straight_over", "html")]:
            m["composite"] = mode
            row = m["layers"][-1]
            row.pop("source_svg", None)
            row["source_"+suffix] = self.write_title(suffix).name
            dump(manifest, m)
            code, _, checks = self.bundle("--manifest", manifest)
            self.assertEqual(code, 0, checks)
            self.assertEqual(checks["edge_halo_guard"]["status"], qa.CLEAN)
            self.assertEqual(checks["font_and_2d_type_check"]["readings"]["verified_source_ids"], ["type"])

    def test_supersampled_responsive_copy_checked_at_export_size(self):
        from render_html_layer import render_html_layer
        manifest, m = self.delivery()
        html = self.tmp / "responsive.html"
        font = _test_font().as_uri()
        html.write_text(f'''<!doctype html><style>
            @font-face {{font-family:Edition;src:url("{font}")}}
            body {{font:40px Edition}} .wide {{display:none}}
            @media (min-width:800px) {{.wide {{display:block}}}}</style>
            <div>RIVER</div><div class="wide">042S</div>''', encoding="utf8")
        row = m["layers"][-1]
        del row["source_svg"]
        row["source_html"] = html.name
        dump(manifest, m)
        render_html_layer(html, self.tmp / "type.png", *self.size, supersample=2)
        with Image.open(self.tmp / "take_0042.png") as frame, Image.open(self.tmp / "type.png") as title:
            Image.alpha_composite(frame.convert("RGBA"), title.convert("RGBA")).save(self.tmp / "hero.png")
        code, _, checks = self.bundle("--manifest", manifest)
        self.assertEqual(checks["font_and_2d_type_check"]["status"], qa.CLEAN, checks)
        self.assertEqual(code, 1, checks)
        self.assertEqual([h["token"] for h in checks["copy_placeholder_guard"]["readings"]["matches"]], ["042S"])
        self.assertEqual(self.bundle("--manifest", manifest, "--fast", "--checks", "copy_placeholder")[0], 1)

    def test_font_face_files_generics_and_overridden_declarations(self):
        font = _test_font().as_uri()
        absent = (self.tmp / "missing-font.ttf").as_uri()
        html = self.tmp / "unused.html"
        html.write_text(f'''<style>@font-face {{font-family:A;src:url("{absent}");src:url("{font}")}}
            .unused {{font-family:STHeiti;font-family:A}}
            .turn {{transform:rotateY(15deg)}} .depth {{transform:translateZ(1px)}}
            </style><p style="font-family:sans-serif">RIVER</p>''', encoding="utf8")
        r = qa._parse_html_svg_sources(dict(source_html_files=[html.name]), self.tmp)[html.name]
        self.assertIn("missing-font.ttf", " ".join(r["errors"]))
        self.assertIn("generic font", " ".join(r["errors"]))
        for needle in ("STHeiti", "rotateY", "translateZ"):
            self.assertIn(needle, " ".join(r["defects"]))

    def test_unrelated_missing_and_invisible_source_has_no_authority(self):
        manifest, m = self.delivery()
        src = self.tmp / m["layers"][-1]["source_svg"]
        original = src.read_text(encoding="utf8")
        for content in (original.replace("RIVER", "VALLEY"), original.replace("<text ", '<text opacity="0" '),
                        None):
            if content is None:
                src.unlink()
            else:
                src.write_text(content, encoding="utf8")
            code, _, checks = self.bundle("--manifest", manifest, "--checks", "font_2d")
            self.assertEqual((code, checks["font_and_2d_type_check"]["status"]), (2, qa.UNKNOWN))
        src.write_text(original, encoding="utf8")
        m["source_html_files"] = [m["layers"][-1].pop("source_svg")]
        m["layers"][-1]["verified_source_ids"] = ["type"]
        dump(manifest, m)
        self.assertEqual(self.bundle("--manifest", manifest, "--checks", "font_2d")[0], 2)

    def test_blender_image_plane_must_bind_verified_export(self):
        import bpy
        from blender2dkits import core
        manifest, m = self.delivery()
        scene = core.new_scene("Source image plane", 1, 1, width=512, height=192)
        plane = core.image_layer("type", str(self.tmp / "type.png"), z=2)
        core.as_object(plane)["layer_id"] = "type"
        core.finalize(scene)
        m["blend_file"] = "scene.blend"
        dump(manifest, m)
        bpy.ops.wm.save_as_mainfile(filepath=str(self.tmp / "scene.blend"))
        code, _, checks = self.bundle("--manifest", manifest, "--checks", "font_2d")
        self.assertEqual(code, 0, checks)
        self.assertEqual(checks["font_and_2d_type_check"]["readings"]["image_planes"]["type"], ["type"])
        for im in bpy.data.images:
            if im.filepath and Path(bpy.path.abspath(im.filepath)).name == "type.png":
                im.filepath = str(self.tmp / "base.png")
        bpy.ops.wm.save_as_mainfile(filepath=str(self.tmp / "scene.blend"))
        self.assertEqual(self.bundle("--manifest", manifest, "--checks", "font_2d")[0], 2)

    def test_visible_decoration_cannot_certify_covered_glyphs(self):
        from render_html_layer import render_html_layer
        manifest, m = self.delivery()
        src = self.tmp / "design.svg"
        src.write_text(src.read_text(encoding="utf8").replace(
            "</svg>", '<rect x="300" y="12" width="20" height="20" fill="red"/></svg>'), encoding="utf8")
        render_html_layer(src, self.tmp / "type.png", *self.size)
        cover = Image.new("RGBA", self.size)
        cover.paste("navy", (0, 0, 285, 85))
        cover.save(self.tmp / "cover.png")
        with Image.open(self.tmp / "take_0042.png") as frame, Image.open(self.tmp / "type.png") as title:
            hero = Image.alpha_composite(frame.convert("RGBA"), title.convert("RGBA"))
            Image.alpha_composite(hero, cover).save(self.tmp / "hero.png")
        m["layers"].append(dict(id="cover", role="graphic", path="cover.png", z_order=3))
        dump(manifest, m)
        code, _, checks = self.bundle("--manifest", manifest, "--checks", "font_2d,recomposition")
        self.assertEqual(checks["recomposition"]["readings"]["visible_contribution"]["type"]["changed_pixels"], 400)
        self.assertEqual((code, checks["font_and_2d_type_check"]["status"]), (2, qa.UNKNOWN))

    def test_fast_paper_glare_flatness_and_no_subjects(self):
        hero = self.tmp / "hero.png"
        paper = Image.new("RGB", (100,100), "#ECE6D9")
        paper.save(hero)
        code, _, checks = self.bundle("--hero", hero, "--checks", "highlight_fast,edge_halo")
        self.assertEqual(code, 0, checks)
        self.assertEqual(checks["edge_halo_guard"]["status"], qa.NA)
        r = checks["highlight_fast"]["readings"]
        self.assertEqual(r["graphic_detail_telemetry"]["flat_fraction"], 1.)
        self.assertEqual([r["full"][k] for k in ("y220_pct","y240_pct","peak245_pct")], [100,0,0])
        paper.paste("#fafafa", (20, 20, 35, 35))
        paper.save(hero)
        code, _, checks = self.bundle("--hero", hero, "--checks", "highlight_fast")
        self.assertEqual((code, checks["highlight_fast"]["readings"]["exceeded"]), (1, ["y240_pct"]))

    def test_opaque_rim_and_bright_blade(self):
        source = np.full((96, 144, 3), [133, 114, 206], np.uint8)
        source[20:76, 24:120] = [30, 37, 44]
        rgba = np.dstack((source, np.zeros(source.shape[:2], np.uint8)))
        rgba[20:76, 24:120, 3] = 255
        self.assertEqual(qa._solid_rim_bleed(rgba, source)["status"], qa.CLEAN)
        rgba[16:80, 20:124, 3] = 255
        self.assertEqual(qa._solid_rim_bleed(rgba, source)["status"], qa.DEFECT)
        source[20:76, 24:120] = [211, 219, 232]
        rgba[:, :, :3] = source
        self.assertEqual(qa._solid_rim_bleed(rgba, source)["status"], qa.CLEAN)


class ProjectionTests(StudioCase):
    def test_subpixel_dark_edge_uses_premultiplied_color(self):
        # A fully transparent white neighbor must contribute zero light.
        pixels = np.array([[[0, 0, 0, 192], [255, 255, 255, 0]]], np.uint8)
        image = draft.CanvasMapping(2, 1, -.5, 0).draw_layer(Image.fromarray(pixels), (1, 1))
        self.assertEqual(image.getpixel((0, 0)), (0, 0, 0, 96))

    def test_draft_raster_and_blender_camera(self):
        import bpy
        from blender2dkits import core
        from bpy_extras.object_utils import world_to_camera_view
        from mathutils import Vector

        canvas = (600, 300)
        scene = core.new_scene("projection", 1, 3, width=600, height=300)
        bpy.context.view_layer.update()
        # A visible 10px square centered on absolute source (170,110).
        active = np.zeros((160, 200, 4), np.uint8)
        active[75:85, 125:135] = [255, 24, 24, 255]
        Image.fromarray(active).save(self.tmp / "mark.png")
        framing = {"crop": [70, 50, 230, 170], "scale": [.9, 1.05], "offset": [7, -3]}
        states = {
            "entry": {"marker": {"pivot": "grip", "scale": .75, "offset": [-60, -18]}},
            "hold": {"marker": {"pivot": "grip", "scale": [1.1, .9], "offset": [10, 2]}},
            "exit": {"marker": {"pivot": "grip", "scale": .85, "offset": [105, 25]}},
        }
        plan = {
            "source": {"active_rect_px": [40, 30, 240, 190]},
            "anchors": {"mark": [.65, .5], "grip": [.5, .4]},
            "canvas": {"width": 600, "height": 300},
            "motion_draft": {"framing": framing, "states": states,
                             "layers": [{"id": "marker", "path": "mark.png"}]},
        }
        path, png = self.tmp / "plan.json", self.tmp / "draft.png"
        dump(path, plan)
        draft.write_draft(path, png, width=240)
        with Image.open(png) as im:
            sheet = np.array(im)
        # Independently place the marker on the actual kit's 1px = 0.01BU plane.
        marker = np.array([(170-70)*600/160*.9+7, (110-50)*300/120*1.05-3])
        pivot = np.array([(140-70)*600/160*.9+7, (94-50)*300/120*1.05-3])
        for i, poses in enumerate(states.values()):
            pose = poses["marker"]
            expected = pivot + (marker-pivot)*pose["scale"] + pose["offset"]
            mapping = draft.canvas_mapping(plan, canvas, framing, pose)
            actual = mapping.point(plan["anchors"]["mark"])
            world = draft.camera_world_point(scene, actual, canvas, depth=10)
            rig = Vector((expected[0]*core.S, -expected[1]*core.S, 0))
            np.testing.assert_allclose(world, rig, atol=2e-6)
            ndc = world_to_camera_view(scene, scene.camera, rig)
            xy = np.array([ndc.x*240, (1-ndc.y)*120])
            panel = sheet[:120, i*240:(i+1)*240]
            y, x = np.where(panel[:, :, 0] > 150)
            self.assertGreater(len(x), 5)
            np.testing.assert_allclose([x.mean()+.5, y.mean()+.5], xy, atol=.55)


class WeaponBloatTests(StudioCase):
    def test_profile_uses_both_sides_and_source(self):
        for kind, status in (("taper", qa.CLEAN), ("solid_spur", qa.CLEAN),
                             ("attached", qa.DEFECT), ("masked", qa.CLEAN),
                             ("ambiguous", qa.UNKNOWN)):
            with self.subTest(kind=kind):
                row = qa.weapon_bloat(*blade_fixture(kind), self.tmp)
                self.assertEqual(row["status"], status, row)
                if kind == "attached":
                    self.assertTrue(Path(row["evidence"]["image"]).is_file())
                    candidate, = row["readings"]["candidates"]
                    self.assertEqual(candidate["source_bbox_px"][:3:2], [132, 164])
                    self.assertEqual(candidate["side"], "left")
                elif kind == "masked":
                    self.assertGreater(row["readings"]["excluded_occluder_stations"], 20)

    def test_framed_delivery_fallback(self):
        plan, source, layers = blade_fixture("attached")
        # Cropped and downsampled delivery. A simple bbox stretch places the
        # suspected shoulder on different source pixels.
        plan["framing"] = {"crop": [40, 20, 240, 120]}
        size = (140, 64)
        mapping = draft.framed_mapping(plan, size)
        delivery = {k: np.array(mapping.draw_layer(Image.fromarray(v), size))
                    for k, v in layers.items()}
        row = qa.weapon_bloat(plan, source, delivery, self.tmp, delivery_ids=delivery)
        self.assertEqual(row["status"], qa.DEFECT, row)
        x0, _, x1, _ = row["readings"]["candidates"][0]["source_bbox_px"]
        self.assertAlmostEqual(x0, 132, delta=2)
        self.assertAlmostEqual(x1, 164, delta=2)

    def test_attached_blade_remains_continuous(self):
        plan, source, layers = blade_fixture("attached")
        self.assertEqual(qa.weapon_continuity(plan, source, layers, self.tmp)["status"], qa.CLEAN)
        self.assertEqual(qa.weapon_bloat(plan, source, layers, self.tmp)["status"], qa.DEFECT)


class DetectorTests(StudioCase):
    def blade_inputs(self, variant):
        w, h = 220, 96
        src = np.full((h, w, 3), 42, np.uint8)
        blade = np.zeros((h, w, 4), np.uint8)
        hand = blade.copy()
        blade[44:53, 50:194] = [209, 210, 224, 255]
        # A genuine hollow guard, separate from the blade root.
        blade[32:65, 20:53] = [164, 165, 190, 255]
        blade[38:59, 26:46] = 0
        src[blade[:, :, 3] > 0] = blade[:, :, :3][blade[:, :, 3] > 0]
        if variant in ("gap", "covered", "uncovered"):
            blade[:, 116:131] = 0
        if variant in ("covered", "uncovered"):
            x = 116 if variant == "covered" else 93
            hand[36:61, x:x+15] = [134, 100, 81, 255]
            src[hand[:, :, 3] > 0] = [134, 100, 81]
        if variant == "ambiguous":
            src[:] = 42
        plan = {
            "source": {"active_rect_px": [12, 8, 12+w, 8+h]},
            "anchors": {"grip": [30/w, .5], "blade_root": [55/w, .5], "tip": [191/w, .5]},
            "weapon_check": {"layer_id": "steel", "centerline": ["blade_root", "tip"],
                             "valid_occluders": ["fingers"]},
        }
        return plan, src, {"steel": blade, "fingers": hand}

    def test_weapon(self):
        for case, expected in [("gap", "defect_found"), ("intact", "checked_clean"),
                               ("covered", "checked_clean"), ("uncovered", "defect_found"),
                               ("ambiguous", "insufficient_evidence")]:
            with self.subTest(case=case):
                row = qa.weapon_continuity(*self.blade_inputs(case), self.tmp)
                self.assertEqual(row["status"], expected, row)
                if case == "gap":
                    self.assertEqual(row["readings"]["largest_gap_px"], 15)
                    self.assertTrue(Path(row["evidence"]["image"]).is_file())

    def test_native_weapon_cli(self):
        plan, src, layers = self.blade_inputs("gap")
        # Delivery layers are half resolution. The native masks cover the *whole*
        # source frame, including the active-rectangle offset.
        layers["fingers"][42:51, 22:31] = [130, 82, 70, 255]
        native_dir = self.tmp / "matte/layers_4k"
        native_dir.mkdir(parents=True)
        framed = np.zeros((120, 255, 3), np.uint8)
        framed[8:104, 12:232] = src
        Image.fromarray(framed).save(self.tmp / "source.png")
        plan["source"]["path"] = "source.png"
        dump(self.tmp / "plan.json", plan)
        bg = Image.new("RGBA", (110, 48), (67, 55, 80, 255))
        bg.save(self.tmp / "bg.png")
        entries = [{"id": "bg", "path": "bg.png", "role": "background", "z_order": 0}]
        hero = bg.copy()
        for i, (name, rgba) in enumerate(layers.items(), 1):
            full = np.zeros((120, 255, 4), np.uint8)
            full[8:104, 12:232] = rgba
            Image.fromarray(full).save(native_dir / (name+".png"))
            delivery = Image.fromarray(rgba).resize(bg.size, Image.Resampling.BOX)
            delivery.save(self.tmp / (name+".png"))
            hero.alpha_composite(delivery)
            entries.append({"id": name, "path": name+".png", "z_order": i,
                            "role": "weapon" if i == 1 else "front_hand"})
        hero.save(self.tmp / "hero.png")
        path = self.tmp / "manifest.json"
        dump(path, {"manifest_version": 2, "plan": "plan.json", "hero": "hero.png", "has_text": False,
                    "canvas": {"width": 110, "height": 48}, "layers": entries})
        code, _, checks = self.bundle("--manifest", path)
        self.assertEqual(code, 1)
        row = checks["weapon_continuity"]
        self.assertEqual(row["status"], "defect_found", row)
        self.assertEqual(row["readings"]["largest_gap_px"], 15)
        self.assertEqual(row["readings"]["source_gap_endpoints_px"], [[128, 56], [142, 56]])
        self.assertTrue(Path(row["evidence"]["image"]).is_file())

    def test_protection_zone(self):
        rng = np.random.default_rng(439)
        src = rng.integers(50, 179, (120, 180, 3), dtype=np.uint8)
        plan = {"protection_zones": {"face_box": [.2, .2, .8, .8]}}
        good = src.copy()
        good[:, :25] = 255   # Bright paper outside the protected region.
        bad = good.copy()
        bad[44:80, 75:115] = 255
        for hero, status in ((good, "checked_clean"), (bad, "defect_found"),
                             (np.roll(src, 16, axis=1), "insufficient_evidence")):
            with self.subTest(status=status):
                paper = np.zeros(src.shape[:2], bool)
                paper[:, :25] = True
                row = qa.highlight_and_detail_check(plan, hero, src, ~paper, paper)
                self.assertEqual(row["status"], status, row)
                if status == "checked_clean":
                    for domain in ("full", "background", "non_paper"):
                        for key in ("y220_pct", "y240_pct", "peak245_pct"):
                            self.assertAlmostEqual(row["readings"][domain][key],
                                                   100*25/180 if domain == "full" else 0)

    def test_edge_evidence(self):
        layer = np.zeros((72, 72, 4), dtype=np.uint8)
        layer[18:52, 14:58] = [241, 234, 216, 255]
        self.assertEqual(qa._check_edge_halo(layer, 22, 10)["status"], "not_applicable")
        layer[17, 14:58] = [250, 250, 250, 124]
        row = qa._check_edge_halo(layer, 22, 10)
        self.assertEqual((row["status"], row["n_dark_edge"]), ("insufficient_evidence", 0))
        self.assertIsNone(row.get("p90_delta"))

    def test_scene_text(self):
        import bpy
        from blender2dkits import core

        scene = core.new_scene("font fixture", 1, 2, width=240, height=100)
        # One visible single-face FONT and one excluded extruded object.
        curve = bpy.data.curves.new("letter", "FONT")
        curve.body = "A"
        curve.size = .48
        curve.font = bpy.data.fonts.load(str(_test_font()))
        text = bpy.data.objects.new("foreground", curve)
        scene.collection.objects.link(text)
        text.location = (.3, -.7, .2)
        other = text.copy()
        other.data = curve.copy()
        other.data.extrude = .1
        other.hide_render = True
        scene.collection.objects.link(other)
        path = self.tmp / "text.blend"
        for extrude, expected in ((0., "checked_clean"), (.12, "defect_found")):
            with self.subTest(extrude=extrude):
                curve.extrude = extrude
                bpy.ops.wm.save_as_mainfile(filepath=str(path))
                row = qa.font_and_2d_type_check(path, has_text=True)
                self.assertEqual(row["status"], expected, row)
                obj, = row["readings"]["objects"]
                actual, = obj["fonts"].values()
                self.assertEqual(Path(actual["path"]).name, _test_font().name)
        missing = qa.font_and_2d_type_check(None, has_text=True)
        self.assertEqual(missing["status"], "insufficient_evidence")
        # A flat visible object plus known baked text cannot certify every font.
        curve.extrude = 0.
        curve.keyframe_insert("bevel_depth", frame=1)
        curve.bevel_depth = .04
        curve.keyframe_insert("bevel_depth", frame=2)
        scene.frame_set(1)
        bpy.ops.wm.save_as_mainfile(filepath=str(path))
        row = qa.font_and_2d_type_check(path, has_text=True, frame=1, baked_text=True)
        self.assertEqual(row["status"], "insufficient_evidence", row)
        row = qa.font_and_2d_type_check(path, has_text=True, frame=2)
        self.assertEqual(row["status"], "defect_found", row)


class MotionGuardTests(StudioCase):
    def track_fixture(self):
        shape = Image.new("RGBA", (120, 72))
        shape.paste((220, 180, 80, 255), (10, 15, 48, 35))
        shape.save(self.tmp / "type.png")
        rows = [dict(id="type", role="title", path="type.png", z_order=1),
                dict(id="actor", role="character", path="type.png", z_order=0)]
        m = dict(manifest_version=2, layers=rows, canvas=dict(width=120,height=72))
        wipe = dict(dir="right", progress=.3, feather_px=0)
        keys = [dict(frame=0, offset=[-20, 0], wipe=wipe),
                dict(frame=5, offset=[0, 0], ease="ease_out_cubic"),
                dict(frame=10, offset=[2, 0]), dict(frame=16, offset=[4, 0])]
        tracks = dict(type=dict(keyframes=keys), actor=dict(keyframes=[
            dict(frame=3, offset=[10, 0]), dict(frame=9, offset=[1, 0]), dict(frame=16)]))
        motion = dict(fps=24, duration_frames=17, hold_range=[6, 10], tracks=tracks,
                      layers=[dict(id=r["id"],path=r["path"]) for r in rows])
        return dict(canvas=m["canvas"], source=dict(active_rect_px=[0,0,120,72]), motion_draft=motion), m

    def test_staggered_masked_tracks_and_evaluated_cache(self):
        plan, manifest = self.track_fixture()
        cache = self.tmp / "evaluated.json"
        dump(cache, draft.evaluate_motion_draft(plan, self.tmp))
        for evaluated in (None, cache):
            row = qa.motion_guard(plan, manifest, self.tmp, eval_path=evaluated)
            self.assertEqual(row["status"], "checked_clean", row)
            self.assertFalse(row["readings"]["hold_static"])
            self.assertGreater(row["readings"]["offset_motion"]["type"]["peak_acceleration_px_per_frame2"], 0)
        # The opposite wipe exposes the left part of the ink outside the canvas.
        plan["motion_draft"]["tracks"]["type"]["keyframes"][0]["wipe"]["dir"] = "left"
        stale = qa.motion_guard(plan, manifest, self.tmp, eval_path=cache)
        self.assertEqual(stale["status"], "insufficient_evidence", stale)
        row = qa.motion_guard(plan, manifest, self.tmp)
        self.assertEqual(row["readings"]["issues"], ["title_clipped"], row)
        self.assertEqual(row["readings"]["clipped_titles"]["type"][0]["bbox"][0], -10)

    def test_mechanical_whole_clip_and_rigid_group(self):
        plan, manifest = self.track_fixture()
        motion = plan["motion_draft"]
        for lid in motion["tracks"]:
            motion["tracks"][lid]["keyframes"] = [dict(frame=0, offset=[0, 0]),
                                                   dict(frame=16, offset=[24, 0], ease="linear")]
        row = qa.motion_guard(plan, manifest, self.tmp)
        self.assertEqual(set(row["readings"]["issues"]), {"constant_velocity", "zero_stagger"}, row)
        motion["groups"] = dict(gripped=["actor", "type"])
        grouped = qa.motion_guard(plan, manifest, self.tmp)
        self.assertEqual(grouped["readings"]["issues"], ["constant_velocity"], grouped)

    def test_group_track_inheritance_and_midflight_separation(self):
        plan, manifest = self.track_fixture()
        motion = plan["motion_draft"]
        motion["groups"] = {"assembly": ["type", "actor"]}
        keys = [dict(frame=0), dict(frame=5, offset=[10, 0]), dict(frame=16)]
        for leader in ("assembly", "actor"):
            motion["tracks"] = {leader: dict(keyframes=keys)}
            row = qa.motion_guard(plan, manifest, self.tmp)
            self.assertEqual(row["status"], qa.CLEAN, row)
            self.assertEqual(row["readings"]["moving_groups"], [["type", "actor"]])
        motion["tracks"]["type"] = dict(keyframes=[keys[0], dict(frame=5, scale=1.3), keys[-1]])
        row = qa.motion_guard(plan, manifest, self.tmp)
        self.assertEqual(row["status"], qa.DEFECT)
        self.assertIn("group_decoupled", row["readings"]["issues"])
        split, = row["readings"]["separated_groups"]
        self.assertTrue(0 < split["frame"] < 16)

    def test_legacy_rigid_pose_channels(self):
        plan, manifest = self.track_fixture()
        motion = plan["motion_draft"]
        motion["groups"] = {"rig": ["type", "actor"]}
        motion["tracks"] = {}
        plan["anchors"] = {"center": [.5, .5]}
        motion["states"] = {k: {lid: dict(offset=[i, 0]) for lid in ("type", "actor")}
                            for i, k in enumerate(("entry", "hold", "exit"))}
        for field, value in (("pivot", [.6, .5]), ("offset", [1, 2]), ("scale", 1.25), ("rotation_deg", 15)):
            with self.subTest(field=field):
                motion["states"]["hold"]["actor"] = dict(dict(offset=[1, 0]), **{field: value})
                row = qa.motion_guard(plan, manifest, self.tmp)
                self.assertIn("group_decoupled", row["readings"]["issues"])
                self.assertEqual(row["readings"]["separated_groups"][0]["frame"], 1)
        motion["states"]["hold"]["actor"] = dict(offset=[1, 0], pivot="center", opacity=.25)
        row = qa.motion_guard(plan, manifest, self.tmp)
        self.assertNotIn("group_decoupled", row["readings"]["issues"])

    def test_default_source_empty_tracks_and_canvas_fallback(self):
        plan = dict(source=dict(active_rect_px=[10, 15, 110, 75]), target_size=[150, 90],
                    motion_draft=dict(tracks={"source": dict(keyframes=[dict(frame=0), dict(frame=5, scale=2)])}))
        for target in (True, False):
            if not target:
                del plan["target_size"]
            cache = self.tmp / "evaluation.json"
            dump(cache, draft.evaluate_motion_draft(plan))
            row = qa.motion_guard(plan, {}, self.tmp, eval_path=cache)
            self.assertEqual(row["status"], qa.CLEAN, row)
        plan["motion_draft"]["tracks"] = {"undeclared": {}}
        row = qa.motion_guard(plan, {}, self.tmp)
        self.assertEqual(row["status"], qa.UNKNOWN, row)
        self.assertIn("unknown layer in tracks", str(row["readings"]["missing"]))
        plan["motion_draft"]["tracks"] = {}
        row = qa.motion_guard(plan, {}, self.tmp)
        self.assertEqual(row["status"], qa.UNKNOWN, row)
        self.assertEqual(row["readings"]["moving_groups"], [["source"]])
        plan["motion_draft"]["states"] = {name: {} for name in ("entry", "hold", "exit")}
        row = qa.motion_guard(plan, {}, self.tmp)
        self.assertEqual(row["status"], qa.DEFECT, row)
        self.assertIn("no_motion", row["readings"]["issues"])

    def test_static_tracks_feather_motion_and_stale_samples(self):
        plan = dict(source=dict(active_rect_px=[0, 0, 80, 64]),
                    motion_draft=dict(duration_frames=13, tracks={"source": {}}))
        row = qa.motion_guard(plan, {}, self.tmp)
        self.assertEqual(row["status"], qa.DEFECT, row)
        self.assertTrue(row["readings"]["hold_static"])
        self.assertIn("no_motion", row["readings"]["issues"])
        wipe = dict(progress=.5, dir="  RiGhT ", space=" LAYER ")
        plan["motion_draft"]["tracks"]["source"] = dict(keyframes=[
            dict(frame=0, wipe=dict(wipe, feather_px=1)), dict(frame=12, wipe=dict(wipe, feather_px=12))])
        row = qa.motion_guard(plan, {}, self.tmp)
        self.assertEqual(row["status"], qa.CLEAN, row)
        self.assertFalse(row["readings"]["hold_static"])
        cache = self.tmp / "evaluation.json"
        data = draft.evaluate_motion_draft(plan)
        data["sample_frames"]["hold"] += 1
        dump(cache, data)
        row = qa.motion_guard(plan, {}, self.tmp, eval_path=cache)
        self.assertEqual(row["status"], qa.UNKNOWN, row)
        self.assertIn("cache", str(row["readings"]["missing"]))
        plan, manifest = self.track_fixture()
        plan["motion_draft"]["tracks"]["type"]["keyframes"][0]["wipe"].update(wipe, progress=.3)
        self.assertEqual(qa.motion_guard(plan, manifest, self.tmp)["status"], qa.CLEAN)

    def test_decoded_duration_and_half_fps_tolerance(self):
        import cv2
        plan = dict(source=dict(active_rect_px=[0, 0, 80, 64]),
                    motion_draft=dict(fps=24, duration_frames=3, tracks={"source": {
                        "keyframes": [dict(frame=0), dict(frame=2, offset=[8, 0])]}}))
        for count, fps, problems in ((3, 24.5, set()), (4, 23, {"video_frame_count_mismatch", "video_fps_mismatch"})):
            video = self.tmp / "short.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), fps, (80, 64))
            self.assertTrue(writer.isOpened())
            try:
                for f in range(count):
                    writer.write(np.full((64, 80, 3), 30*f, dtype=np.uint8))
            finally:
                writer.release()
            row = qa.motion_guard(plan, {}, self.tmp, video)
            self.assertEqual(set(row["readings"]["issues"]), problems, row)
            self.assertEqual(row["status"], qa.DEFECT if problems else qa.UNKNOWN)
            self.assertEqual(row["readings"]["decoded_video"]["frames"], count)

    def test_decoded_cubic_motion_and_hold(self):
        import cv2
        width, height = 160, 96
        rng = np.random.default_rng(19)
        entries, layers = [], {}
        for lid, y in (("title", 8), ("paint", 56)):
            image = np.zeros((height, width, 4), np.uint8)
            image[y:y+30, 14:88, :3] = rng.integers(30, 250, (30, 74, 3), dtype=np.uint8)
            image[y:y+30, 14:88, 3] = 255
            layers[lid] = Image.fromarray(image)
            layers[lid].save(self.tmp / (lid+".png"))
            entries.append(dict(id=lid, path=lid+".png", role=lid, z_order=len(entries)))
        offsets = dict(entry=dict(title=-28, paint=36), hold=dict(title=0, paint=0),
                       exit=dict(title=-22, paint=40))
        draft_plan = dict(layers=entries, states={state: {lid: dict(offset=[x, 0]) for lid, x in pose.items()}
                                                  for state, pose in offsets.items()})
        plan = dict(source=dict(active_rect_px=[0, 0, width, height]), motion_draft=draft_plan)
        video = self.tmp / "timed.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 24, (width, height))
        self.assertTrue(writer.isOpened())
        try:
            for f in range(37):
                t = (max(0, (12-f)/12) if f < 12 else max(0, (f-23)/13)) ** 3
                phase = offsets["entry" if f < 12 else "exit"]
                frame = Image.new("RGBA", (width, height), "black")
                for lid, layer in layers.items():
                    frame.alpha_composite(layer, (round(t * phase[lid]), 0))
                writer.write(cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGBA2BGR))
        finally:
            writer.release()
        row = qa.motion_guard(plan, dict(manifest_version=2, layers=entries), self.tmp, video)
        evidence = row["readings"]
        self.assertEqual(set(evidence["issues"]), {"title_clipped", "frozen_hold", "zero_stagger"}, row)
        self.assertEqual([box["bbox"][0] for box in evidence["clipped_titles"]["title"]], [-14, -8])
        decoded = evidence["decoded_video"]
        self.assertEqual((decoded["frames"], decoded["fps"]), (37, 24))
        self.assertEqual([f["model"] for f in decoded["curves"]["title"].values()], ["cubic", "cubic"])

    def test_decoded_linear_translation(self):
        import cv2
        video = self.tmp / "constant.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (128, 72))
        texture = np.random.default_rng(8).integers(0, 256, (40, 50, 3), dtype=np.uint8)
        try:
            for i in range(21):
                frame = np.zeros((72, 128, 3), dtype=np.uint8)
                frame[16:56, 16+2*i:66+2*i] = texture
                writer.write(frame)
        finally:
            writer.release()
        decoded = qa._motion_video(video, [], self.tmp)
        self.assertIsNone(decoded["still_range"])
        fit = decoded["curves"]["whole_frame"]["whole"]
        self.assertEqual((fit["model"], fit["edge_delay"], fit["duration"]), ("linear", 0, 20))

    def test_draft_strip_has_native_pixel_crops(self):
        draft_path = self.tmp / "draft.jpg"
        hero_path = self.tmp / "hero.png"
        Image.new("RGB", (320,180), "blue").save(draft_path)
        Image.new("RGB", (960,540), "red").save(hero_path)
        check = qa.draft_vs_hero({}, {}, hero_path, draft_path, self.tmp)
        self.assertEqual(check["status"], "checked_clean", check)
        with Image.open(check["readings"]["path"]) as image:
            self.assertEqual(image.size, (1280, 544))
            self.assertGreater(image.getpixel((25, 50))[2], 245)
            self.assertGreater(image.getpixel((665, 50))[0], 245)
            self.assertGreater(image.getpixel((25, 400))[2], 245)
            self.assertGreater(image.getpixel((665, 400))[0], 245)


class ManifestBundleTests(StudioCase):
    def fixture(self):
        size = (72, 48)
        base = Image.new("RGBA", size, (97, 110, 77, 255))
        covered = Image.new("RGBA", size)
        covered.paste((191, 23, 110, 255), (14, 12, 20, 15))
        paint = Image.new("RGBA", size)
        paint.paste((21, 89, 180, 255), (10, 9, 26, 23))
        paint.paste((210, 25, 77, 64), (30, 15, 38, 30))
        expected = base.copy()
        # Numeric fixture for the straight source-over transition over an opaque base.
        expected.paste((21, 89, 180, 255), (10, 9, 26, 23))
        expected.paste((125, 89, 77, 255), (30, 15, 38, 30))
        for name, image in (("base", base), ("covered", covered), ("paint", paint), ("hero", expected)):
            image.save(self.tmp / (name + ".png"))
        plan = {"source": {"path": "base.png", "active_rect_px": [0, 0, *size]}}
        dump(self.tmp / "plan.json", plan)
        manifest = {
            "manifest_version": 2, "canvas": {"width": 72, "height": 48},
            "hero": "hero.png", "plan": "plan.json", "has_text": False,
            "layers": [{"id": id_, "path": id_+".png", "z_order": z, "role": role}
                       for id_, z, role in (("paint", 9, "graphic"), ("base", -2, "background"),
                                            ("covered", 4, "graphic"))],
        }
        path = self.tmp / "layer_manifest.json"
        dump(path, manifest)
        Image.new("RGB", (1280, 80)).save(self.tmp / "bbox_and_layout_plan.png")
        return path, manifest

    def test_v2_blueprint_discovery(self):
        path, _ = self.fixture()
        bp = self.tmp / "bbox_and_layout_plan.png"
        for width, code, status in [(1280, 0, "checked_clean"), (1279, 1, "defect_found"),
                                    (0, 2, "insufficient_evidence")]:
            if width:
                Image.new("RGB", (width, 80)).save(bp)
            else:
                bp.unlink()
            actual, _, checks = self.bundle("--manifest", path)
            self.assertEqual(actual, code, checks)
            self.assertEqual(checks["blueprint_exists"]["status"], status)
        code, _, checks = self.bundle("--manifest", path, "--allow-no-blueprint")
        self.assertEqual(code, 0, checks)
        self.assertNotIn("blueprint_exists", checks)

    def test_full_report_exit_codes_include_copy_and_discovered_motion(self):
        import cv2
        path, _ = self.fixture()
        plan_path = self.tmp / "plan.json"
        plan = qa._read_json(plan_path)
        code, _, checks = self.bundle("--manifest", path)
        self.assertEqual(code, 0, checks)
        self.assertEqual(checks["weapon_bloat_guard"]["status"], qa.NA)
        self.assertEqual(checks["copy_placeholder_guard"]["status"], qa.NA)
        self.assertNotIn("motion_curve_and_clip_guard", checks)
        dump(plan_path, dict(plan, display_copy=["PROTOCOL CUT-IN"]))
        code, _, checks = self.bundle("--manifest", path)
        self.assertEqual(code, 1)
        self.assertEqual([k for k, v in checks.items() if v["status"] == qa.DEFECT], ["copy_placeholder_guard"])
        dump(plan_path, plan)
        video = self.tmp / "motion_preview.mp4"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 24, (72, 48))
        self.assertTrue(writer.isOpened())
        try:
            for f in range(8):
                writer.write(np.full((48, 72, 3), f+70, dtype=np.uint8))
        finally:
            writer.release()
        code, _, checks = self.bundle("--manifest", path)
        self.assertEqual(code, 2, checks)
        motion = checks["motion_curve_and_clip_guard"]
        self.assertEqual(motion["status"], qa.UNKNOWN)
        self.assertEqual(motion["readings"]["decoded_video"]["frames"], 8)

    def test_finalized_image_planes_and_live_or_converted_type(self):
        import bpy
        from blender2dkits import core
        from PIL import ImageDraw

        path, manifest = self.fixture()
        size = (72, 48)
        scene = core.new_scene("image planes and title", 1, 1, width=72, height=48)
        with Image.open(self.tmp / "base.png") as im:
            base = im.convert("RGBA")
        actor = Image.new("RGBA", size)
        actor.paste((190, 163, 114, 255), (3, 5, 15, 39))
        actor.save(self.tmp / "actor.png")
        plate = Image.alpha_composite(base, actor)
        plate.save(self.tmp / "source.png")
        dump(self.tmp / "plan.json", dict(source=dict(path="source.png", active_rect_px=[0, 0, *size])))
        core.image_layer("plane-base", str(self.tmp / "base.png"), z=0)
        actor.save(self.tmp / "actor-input.png")
        plane = core.image_layer("plane-actor", str(self.tmp / "actor-input.png"), z=1)
        core.as_object(plane)["layer_id"] = "actor"
        title = Image.new("RGBA", size)
        draw = ImageDraw.Draw(title)
        font = bpy.data.fonts.load(str(_test_font()))
        for i, char in enumerate("AB"):
            curve = bpy.data.curves.new(char, "FONT")
            curve.body, curve.font, curve.size = char, font, .18
            glyph = bpy.data.objects.new("glyph-" + char, curve)
            core.register_layer(glyph, z=10 + i)
            glyph.location = (.25 + .18*i, -.30, .2)
            bpy.context.view_layer.update()
            evaluated = glyph.evaluated_get(bpy.context.evaluated_depsgraph_get())
            mesh = evaluated.to_mesh()
            mesh.calc_loop_triangles()
            for tri in mesh.loop_triangles:
                verts = [glyph.matrix_world @ mesh.vertices[v].co for v in tri.vertices]
                draw.polygon([(v.x/core.S, -v.y/core.S) for v in verts], fill="white")
            evaluated.to_mesh_clear()
        title.save(self.tmp / "title.png")
        Image.alpha_composite(plate, title).save(self.tmp / "hero.png")
        manifest.update(has_text=True, blend_file="planes.blend", layers=[
            dict(id=name, path=name+".png", role=role, z_order=i)
            for i, (name, role) in enumerate((("base", "background"), ("actor", "subject"), ("title", "title")))])
        dump(path, manifest)
        core.finalize(scene)
        blend = self.tmp / "planes.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend))
        code, _, checks = self.bundle("--manifest", path)
        row = checks["font_and_2d_type_check"]
        self.assertEqual(row["status"], "checked_clean", row)
        self.assertEqual(code, 0, checks)
        self.assertEqual(row["readings"]["image_planes"], {"plane-base": ["base"], "plane-actor": ["actor"]})
        self.assertEqual(len(row["readings"]["objects"]), 2)

        manifest["layers"][1]["role"] = "title"
        dump(path, manifest)
        code, _, checks = self.bundle("--manifest", path)
        self.assertEqual(code, 2, checks)
        self.assertIn("plane-actor", " ".join(checks["font_and_2d_type_check"]["readings"]["unresolved"]))

        manifest["layers"][1]["role"] = "subject"
        dump(path, manifest)
        bpy.ops.object.select_all(action="DESELECT")
        bpy.context.view_layer.objects.active = glyph
        glyph.select_set(True)
        bpy.ops.object.convert(target="MESH")
        self.assertEqual(bpy.context.object.type, "MESH")
        bpy.ops.wm.save_as_mainfile(filepath=str(blend))
        code, _, checks = self.bundle("--manifest", path)
        row = checks["font_and_2d_type_check"]
        self.assertEqual((code, row["status"]), (2, "insufficient_evidence"), row)
        self.assertEqual(len(row["readings"]["objects"]), 1)
        self.assertIn("glyph-B", " ".join(row["readings"]["unresolved"]))

    def test_reframed_source_protection_and_clean_plate(self):
        path, manifest = self.fixture()
        size = (128, 96)
        manifest["canvas"] = dict(width=128, height=96)
        manifest["layers"] = [dict(id="base", role="background", path="base.png", z_order=0),
                              dict(id="actor", role="subject", path="actor.png", z_order=1)]
        dump(path, manifest)
        source = np.random.default_rng(21).integers(45, 198, (160, 256, 3), dtype=np.uint8)
        Image.fromarray(source).save(self.tmp / "source.png")
        rect = [16, 8, 240, 152]
        plan = {"source": {"active_rect_px": rect, "path": "source.png"},
                "protection_zones": {"face_box": [96/224, 48/144, 144/224, 80/144]}}
        # (96,40) maps to (8,6); crop, scale and offset yield one source pixel per hero pixel.
        framing = dict(crop=[96,40,160,88], scale=.5, offset=[8,6])
        reference = Image.fromarray(source[34:130, 88:216]).convert("RGBA")
        face = (24, 22, 72, 54)
        for nested, bad in ((False, False), (True, True)):
            shot = dict(plan, motion_draft={"framing": framing}) if nested else dict(plan, framing=framing)
            dump(self.tmp / "plan.json", shot)
            base = reference.copy() if bad else Image.new("RGBA", size, (45, 57, 75, 255))
            actor = Image.new("RGBA", size)
            actor.paste(reference.crop(face), face)
            if bad:
                actor.paste("white", (40, 30, 57, 45))
            base.save(self.tmp / "base.png")
            actor.save(self.tmp / "actor.png")
            Image.alpha_composite(base, actor).save(self.tmp / "hero.png")
            code, _, checks = self.bundle("--manifest", path)
            self.assertEqual(code, int(bad), checks)
            status = "defect_found" if bad else "checked_clean"
            detail = checks["highlight_and_detail_check"]
            self.assertEqual(detail["readings"]["zones"]["face_box"]["canvas_box_px"], list(face))
            self.assertEqual(detail["status"], status, detail)
            plate = checks["clean_plate_subject_removal"]
            self.assertEqual(plate["status"], status, plate)
            if bad:
                self.assertEqual(plate["readings"]["mad"], 0.)
        dump(self.tmp / "plan.json", dict(plan, framing={"warp": "lens_distortion"}))
        code, _, checks = self.bundle("--manifest", path)
        self.assertEqual(code, 2, checks)
        for name in ("clean_plate_subject_removal", "highlight_and_detail_check"):
            self.assertEqual(checks[name]["status"], "insufficient_evidence")

    def test_recomposition_and_exit_codes(self):
        path, manifest = self.fixture()
        code, _, checks = self.bundle("--manifest", path)
        self.assertEqual(code, 0, checks)
        comp = checks["recomposition"]
        self.assertEqual(comp["status"], "checked_clean")
        self.assertEqual(comp["readings"]["visible_contribution"]["covered"]["changed_pixels"], 0)
        self.assertTrue((self.tmp / "qa_zoom_100pct.png").is_file())
        self.assertEqual(checks["font_and_2d_type_check"]["status"], "not_applicable")

        with Image.open(self.tmp / "hero.png") as im:
            fake = im.copy()
        fake.paste((255, 165, 81, 255), (10, 3, 24, 11))
        fake.save(self.tmp / "hero.png")
        dump(path, dict(manifest, has_text=True))
        code, _, checks = self.bundle("--manifest", path)
        self.assertEqual(code, 1, checks)
        self.assertEqual(checks["recomposition"]["status"], "defect_found")
        self.assertEqual(checks["font_and_2d_type_check"]["status"], "insufficient_evidence")
        dump(path, dict(manifest, composite="linear_add"))
        code, _, checks = self.bundle("--manifest", path)
        self.assertEqual(code, 2, checks)
        self.assertEqual(checks["recomposition"]["status"], "insufficient_evidence")
        dump(path, dict(manifest, manifest_version=99))
        code, _, checks = self.bundle("--manifest", path)
        self.assertEqual(code, 2)
        self.assertIn("manifest_version", str(checks))


class NativeSceneTests(StudioCase):
    def test_false_no_text_flag_and_different_bound_texture(self):
        import bpy
        from blender2dkits import core

        scene = core.new_scene("Unattributed pixels", 1, 1, width=64, height=48)
        source, delivered = self.tmp / "source.png", self.tmp / "delivered.png"
        Image.new("RGB", (64, 48), "white").save(source)
        Image.new("RGB", (64, 48), "black").save(delivered)
        plane = core.image_layer("impostor", str(source), z=0)
        plane.obj["layer_id"] = "plate"
        curve = bpy.data.curves.new("letter", "FONT")
        curve.body, curve.size = "A", .2
        glyph = bpy.data.objects.new("anonymous", curve)
        core.register_layer(glyph, z=1)
        glyph.location = (.05, -.28, .2)
        bpy.ops.object.select_all(action="DESELECT")
        bpy.context.view_layer.objects.active = glyph
        glyph.select_set(True)
        bpy.ops.object.convert(target="MESH")
        core.finalize(scene)
        path = self.tmp / "unattributed.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(path))
        row = qa.font_and_2d_type_check(path, has_text=False,
                                        layers=[dict(id="plate", role="background", path=str(delivered))])
        self.assertEqual(row["status"], "insufficient_evidence", row)
        self.assertIn("impostor", str(row["readings"]["unresolved"]))
        self.assertIn("anonymous", str(row["readings"]["unresolved"]))

    def test_kit_geometry_multipass_glare_and_transparent_text(self):
        import bpy
        from blender2dkits import core, shape, text

        scene = core.new_scene("Optical type", 1, 1, width=96, height=64)
        shape.set_cache_dir(self.tmp / "shapes")
        self.addCleanup(shape.set_cache_dir, None)
        core.color_layer("base", (0, 0, 96, 64), "#393034", z=0)
        core.poly_layer("triangle", [(4, 8), (23, 8), (3, 33)], "#426bef", z=1, blend="screen")
        core.poly_layer("smooth", [(42, 49), (49, 60), (54, 48)], "#75bfca", aa=True, z=1.5)
        shape.path_layer("chevron", "M 5 44 L 30 48 L 15 59 Z", fill="#dd5931", z=2)
        text.text_layer("ink", "AB", font=str(_test_font()), size_px=28,
                        x=34, y=35, engine="native", z=3, opacity=.72)
        core.finalize(scene)
        tree = scene.compositing_node_group
        out = next(n for n in tree.nodes if n.type == "GROUP_OUTPUT" and n.is_active_output)
        src = out.inputs["Image"].links[0].from_socket
        glare = tree.nodes.new("CompositorNodeGlare")
        tree.links.new(src, glare.inputs["Image"])
        tree.links.new(glare.outputs["Image"], out.inputs["Image"])
        path = self.tmp / "optics.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(path))
        row = qa.font_and_2d_type_check(path, has_text=True)
        self.assertEqual(row["status"], "checked_clean", row)
        self.assertEqual({o["body"] for o in row["readings"]["objects"]}, {"AB"})
        self.assertIn("triangle", row["readings"]["geometry"])
        self.assertIn("smooth", row["readings"]["geometry"])
        self.assertIn("chevron", row["readings"]["geometry"])
        self.assertGreaterEqual(len(row["readings"]["view_layers"]), 2)
        self.assertEqual(row["readings"]["render_verified"], ["ink"])

    def test_native_replay_rejects_fake_subject_and_wrong_hero(self):
        import bpy
        from blender2dkits import core

        scene = core.new_scene("Layer replay", 1, 1, width=64, height=48)
        core.color_layer("base", (0, 0, 64, 48), "#444444", z=0)
        actor = core.poly_layer("native mesh", [(8, 6), (38, 6), (8, 36)], "#fc9812", z=1)
        actor.obj["layer_id"] = "subject"
        core.finalize(scene)
        blend, hero = self.tmp / "scene.blend", self.tmp / "hero.png"
        rows = [dict(id=name, role=role, path=str(self.tmp / (name + ".png")))
                for name, role in (("base", "background"), ("subject", "character"))]
        Image.new("RGB", (64, 48), "#444444").save(rows[0]["path"])
        mask = Image.new("RGBA", (64, 48))
        from PIL import ImageDraw
        ImageDraw.Draw(mask).polygon([(8, 6), (38, 6), (8, 36)], fill="#fc9812")
        mask.save(rows[1]["path"])
        bpy.ops.wm.save_as_mainfile(filepath=str(blend))
        qa._render_still(scene, hero)
        manifest = self.tmp / "layer_manifest.json"
        dump(manifest, dict(manifest_version=2, composite="blender_native", canvas=dict(width=64, height=48),
                            hero=hero.name, plan="plan.json", blend_file=blend.name, render_frame=1,
                            layers=[dict(r, z_order=i, path=Path(r["path"]).name) for i, r in enumerate(rows)]))
        code, _, checks = self.bundle("--manifest", manifest, "--checks", "recomposition")
        self.assertEqual((code, checks["recomposition"]["status"]), (0, "checked_clean"), checks)
        row = qa.native_recomposition(blend, Path(rows[0]["path"]), 1, rows)
        self.assertEqual(row["status"], "defect_found", row)
        self.assertGreater(row["readings"]["mismatched_pixels"], 0)
        # Put the complete flat hero on the back plane, plus a dummy "subject"
        # whose ablation affects no subject pixels. Frame replay alone succeeds.
        scene = core.new_scene("Baked substitute", 1, 1, width=64, height=48)
        core.image_layer("base", str(hero), z=1)
        core.color_layer("subject", (45, 36, 2, 2), "#111111", z=0)
        core.finalize(scene)
        bpy.ops.wm.save_as_mainfile(filepath=str(blend))
        row = qa.native_recomposition(blend, hero, 1, rows)
        self.assertEqual(row["status"], "defect_found", row)
        self.assertEqual(row["readings"]["mismatched_pixels"], 0)
        self.assertEqual(row["readings"]["visible_contribution"]["subject"]["inside_alpha"], 0)
        # A visibly contributing decoy in the opposite corner is insufficient too.
        scene.objects["subject"].location.z = .05
        bpy.ops.wm.save_as_mainfile(filepath=str(blend))
        counterfeit = self.tmp / "with-decoy.png"
        qa._render_still(scene, counterfeit)
        row = qa.native_recomposition(blend, counterfeit, 1, rows)
        self.assertEqual(row["status"], "defect_found", row)
        self.assertGreater(row["readings"]["visible_contribution"]["subject"]["changed_pixels"], 0)
        self.assertEqual(row["readings"]["visible_contribution"]["subject"]["inside_alpha"], 0)
        # No subject role. The dot really changes four pixels, but the claimed
        # clean plate differs from the full-frame texture visible underneath.
        dot = Image.new("RGBA", (64, 48))
        dot.paste((17, 17, 17, 255), (45, 36, 47, 38))
        detail = self.tmp / "dot.png"
        dot.save(detail)
        graphics = [rows[0], dict(id="subject", role="graphic", path=str(detail))]
        row = qa.native_recomposition(blend, counterfeit, 1, graphics)
        self.assertEqual(row["status"], "defect_found", row)
        self.assertGreater(row["readings"]["background_contradictions"]["base"]["isolated_vs_declared_pixels"], 0)
        # A legitimately subtle overlay on a truthfully exported plate is valid.
        graphics[0] = dict(rows[0], path=str(hero))
        row = qa.native_recomposition(blend, counterfeit, 1, graphics)
        self.assertEqual(row["status"], "checked_clean", row)


class LegacyBundleTests(StudioCase):
    def matte(self, halo=False):
        layer = np.zeros((80, 96, 4), np.uint8)
        layer[12:60, 15:75] = (240 if halo else 40,)*3 + (120,)
        layer[14:58, 17:73] = (40, 40, 40, 255)
        return Image.fromarray(layer)

    def test_matte(self):
        for folder in ("layers_4k", "layers"):
            directory = self.tmp / "matte" / folder
            directory.mkdir(parents=True)
            for name in qa.SUBJECT_LAYERS:
                self.matte().save(directory / (name + ".png"))
        code, report, checks = self.bundle("--matte-dir", self.tmp / "matte")
        self.assertEqual((code, report["scope"]), (0, "matte_only"))
        self.assertEqual(checks["edge_halo_guard"]["status"], qa.CLEAN)
        self.assertTrue((self.tmp / "qa_zoom_100pct.png").is_file())

    def test_legacy_layer_stack_and_defects(self):
        source = Image.fromarray(np.random.default_rng(45).integers(72, 230, (80, 96, 3), dtype=np.uint8))
        source.save(self.tmp / "plate.png")
        dump(self.tmp / "plan.json", dict(source=dict(path="plate.png", active_rect_px=[0, 0, 96, 80])))
        layers = {}
        hero = source.convert("RGBA")
        for name in qa.LEGACY_ORDER:
            layer = source.convert("RGBA") if name == "bg_base" else self.matte(halo=True)
            hero.alpha_composite(layer)
            layer.save(self.tmp / (name+".png"))
            layers[name] = name+".png"
        hero.save(self.tmp / "hero.png")
        dump(self.tmp / "layer_manifest.json", dict(layers=layers, hero="hero.png"))
        code, report, checks = self.bundle("--hero", self.tmp / "hero.png")
        self.assertEqual((code, report["scope"]), (1, "full_static"))
        self.assertEqual(checks["layer_manifest"]["status"], qa.CLEAN)
        self.assertEqual(checks["recomposition"]["status"], qa.CLEAN)
        self.assertEqual(checks["edge_halo_guard"]["status"], qa.DEFECT)
        self.assertEqual(checks["clean_plate_subject_removal"]["status"], qa.DEFECT)
        self.assertEqual(checks["weapon_continuity"]["status"], qa.UNKNOWN)
        self.assertTrue((self.tmp / "qa_zoom_100pct.png").is_file())


class SkillCopyTests(unittest.TestCase):
    def test_skill_copies_match_sources(self):
        import sync_skills
        problems = sync_skills.stale(sync_skills.plan())
        self.assertEqual(problems, [], "run: python tools/sync_skills.py")


if __name__ == "__main__":
    unittest.main()
