"""Print the `_VERIFIED_RAW` block of translate_data.py from the running Blender (which node types nodes.new accepts).

Run:  python blender2dkits/tools/run.py blender2dkits/tests/translate_data/list_native.py
Paste the printed block into translate_data.py when Blender is upgraded. Not part of the test (the test needs no Blender).
"""
import textwrap

import bpy

cands = set()
for name in dir(bpy.types):
    cls = getattr(bpy.types, name)
    try:
        if issubclass(cls, bpy.types.Node):
            cands.add(getattr(cls, "bl_idname", name) or name)
    except TypeError:
        pass


def creatable(tree, prefixes):
    ok = []
    for idn in sorted(cands):
        if not idn.startswith(prefixes):
            continue
        try:
            n = tree.nodes.new(idn)
        except Exception:
            continue
        ok.append(idn)
        tree.nodes.remove(n)
    return ok


mat = bpy.data.materials.new("list_native")
raw = {
    'compositor': creatable(bpy.data.node_groups.new("c", "CompositorNodeTree"), ('Compositor', 'ShaderNode', 'FunctionNode')),
    'shader': creatable(mat.node_tree, ('ShaderNode',)),
    'geometry': creatable(bpy.data.node_groups.new("g", "GeometryNodeTree"), ('GeometryNode', 'FunctionNode', 'ShaderNode')),
    'fmodifier': ['FModifier:' + i.identifier for i in bpy.types.FModifier.bl_rna.properties['type'].enum_items
                  if i.identifier != 'NULL'],
    'constraint': ['Constraint:' + i.identifier for i in bpy.types.Constraint.bl_rna.properties['type'].enum_items],
    'modifier': ['Modifier:' + i.identifier for i in bpy.types.Modifier.bl_rna.properties['type'].enum_items],
}
print(f"# Blender {bpy.app.version_string}")
print("_VERIFIED_RAW = {")
for k, v in raw.items():
    print(f"    '{k}': '''")
    for line in textwrap.wrap(' '.join(v), 112, break_on_hyphens=False, break_long_words=False):
        print('        ' + line)
    print("    ''',")
print("}")
