"""Source-path contracts for version 2 graphic layers."""
import unittest

from blender2dkits.workflows.oneshot_cutin.spec import validate_layer_manifest


class GraphicSourceManifestTests(unittest.TestCase):
    def setUp(self):
        self.layer = dict(id="title", role="text", path="title.png", z_order=1)
        self.manifest = dict(manifest_version=2, canvas=dict(width=512, height=192),
                             hero="hero.png", plan="plan.json", layers=[self.layer])

    def test_relative_source_paths(self):
        self.layer.update(source_html="design/title.html", source_svg="../art/mark.SVG")
        self.manifest["source_html_files"] = ["other.html", "../art/mark.SVG"]
        self.assertTrue(validate_layer_manifest(self.manifest))

    def test_layer_source_types(self):
        for key, value in [("source_html", "a.svg"), ("source_svg", "a.html"), ("source_svg", None),
                           ("source_html", "/absolute.html"), ("source_html", "C:/outside.html"),
                           ("source_svg", "https://example.com/a.svg"), ("source_svg", "C:a.svg")]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate_layer_manifest(dict(self.manifest, layers=[dict(self.layer, **{key: value})]))

    def test_top_level_source_types(self):
        for value in ["a.html", None, [1], ["image.png"], ["file:///art.svg"]]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_layer_manifest(dict(self.manifest, source_html_files=value))
