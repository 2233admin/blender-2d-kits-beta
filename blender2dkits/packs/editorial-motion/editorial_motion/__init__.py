"""An external pack. The planning catalog is readable without Blender."""
PLUGIN = {'id': 'editorial_motion', 'version': '0.1.0',
          'min_toolkit': '0.1.0', 'techniques': 'techniques.json',
          'doc': 'Editorial composition, lettering and shot transitions.'}


def reveal_word(layer, rect, first, last):
    """Reveal one outlined or native word with a layer-relative left-to-right wipe."""
    from blender2dkits import mask

    x, y, width, height = rect
    if last <= first or width <= 0 or height <= 0:
        raise ValueError('Expected a positive box and an increasing frame range')
    gate = mask.add_mask(layer, 'rect', rect=(x, y, 1, height), follow=True)
    gate.key('W', 0, first, curve='ease-out')
    gate.key('W', width, last)
    return gate
