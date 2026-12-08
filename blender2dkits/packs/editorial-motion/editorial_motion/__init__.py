"""An external pack. The planning catalog is readable without Blender."""
import json
from pathlib import Path

PLUGIN = {'id': 'editorial_motion', 'version': '0.1.0',
          'min_toolkit': '0.1.0', 'techniques': 'techniques.json',
          'doc': 'Editorial composition, lettering and shot transitions.'}

DIRECTIONS = ('left-to-right', 'right-to-left', 'top-to-bottom', 'bottom-to-top')


def reveal_word(layer, rect, first, last, direction='left-to-right', curve='ease-out'):
    """Reveal one outlined or native word with a layer-relative wipe.

    direction: 'left-to-right' (default; the left edge stays and the window grows to the right), 'right-to-left', 'top-to-bottom' or
    'bottom-to-top'. curve: the easing of the first key (any curve name `core.key` takes; default 'ease-out'); the window reaches the
    full box at `last`."""
    from blender2dkits import mask

    x, y, width, height = rect
    if last <= first or width <= 0 or height <= 0:
        raise ValueError('Expected a positive box and an increasing frame range')
    if direction not in DIRECTIONS:
        raise ValueError(f'direction must be one of {DIRECTIONS} (got {direction!r})')
    horizontal = direction in DIRECTIONS[:2]
    reverse = direction in ('right-to-left', 'bottom-to-top')
    size = width if horizontal else height
    # start as a 1 px sliver on the fixed edge, grow to the full box; a reverse wipe moves the near edge (X / Y) as the size grows
    sliver = (x + width - 1 if reverse else x, y, 1, height) if horizontal else (x, y + height - 1 if reverse else y, width, 1)
    gate = mask.add_mask(layer, 'rect', rect=sliver, follow=True)
    grow, pos, origin = ('W', 'X', x) if horizontal else ('H', 'Y', y)
    gate.key(grow, 0, first, curve=curve)
    gate.key(grow, size, last)
    if reverse:
        gate.key(pos, origin + size, first, curve=curve)
        gate.key(pos, origin, last)
    return gate


def _roles():
    path = Path(__file__).with_name('techniques.json')
    return json.loads(path.read_text(encoding='utf8')).get('ink_roles', {})


def resolve_ink(label, palette, strict=False, roles=None):
    """Map a source colour label ('orange', 'near black', 'yellow/black/blue', ...) to the caller's palette.

    The ink values in techniques.json are what the ORIGINAL film used, not defaults to copy. `palette` maps either the source label itself or its
    ROLE (see the catalog's `ink_roles`: accent, highlight, secondary, shadow, ground, inherit) to your colour, e.g.
    ``{'accent': '#ff4d2e', 'ground': '#101418'}``; the label wins over the role. A label with several parts ('yellow/black/blue') gives a
    list, one entry per part. 'inherit' and anything the palette does not cover stay as they are, or raise KeyError with strict=True. `roles` overrides the catalog's `ink_roles`."""
    roles = _roles() if roles is None else roles
    if label in palette:
        return palette[label]
    parts = [p.strip() for p in str(label).split('/')]
    out = []
    for part in parts:
        role = roles.get(part)
        if part in palette:
            out.append(palette[part])
        elif role in palette:
            out.append(palette[role])
        elif strict and role != 'inherit':
            raise KeyError(f'palette has neither {part!r} nor its role {role!r}')
        else:
            out.append(part)
    return out[0] if len(out) == 1 else out


def plan(library, study, *, frame=None, palette=None, strict=False):
    """`techniques.plan` with the colours mapped to your palette: every record's `ink` parameter goes through `resolve_ink`.

    Without `palette` the result is exactly `techniques.plan` (the source film's colour labels). Records otherwise keep their frames, steps
    and evidence; only `parameters['ink']` changes (and `parameters_source['ink']` keeps the original label)."""
    try:
        from blender2dkits.techniques import plan as base
    except ImportError:
        from techniques import plan as base
    records = base(library, study, frame=frame)
    if palette is None:
        return records
    for r in records:
        if 'ink' in r['parameters']:
            r['parameters_source'] = {'ink': r['parameters']['ink']}
            r['parameters'] = dict(r['parameters'], ink=resolve_ink(r['parameters']['ink'], palette, strict, library.get('ink_roles')))
    return records
