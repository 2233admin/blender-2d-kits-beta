"""Bootstrap sys.path before importing blender2dkits in Blender scripts."""
import os
from pathlib import Path
import sys


def bootstrap(include_venv=False, font_dirs=None):
    root = Path(__file__).resolve().parent
    pkg_parent = root / "vendor" if (root / "vendor" / "blender2dkits").is_dir() else root.parent
    sys.path[:] = [e for e in sys.path if Path(e).resolve() != pkg_parent]
    sys.path.insert(0, str(pkg_parent))
    if font_dirs:
        os.environ.setdefault("BLENDER2DKITS_FONT_DIRS", str(font_dirs))
    elif (root / "assets" / "fonts").is_dir():
        os.environ.setdefault("BLENDER2DKITS_FONT_DIRS", str(root / "assets" / "fonts"))
    if include_venv:
        for p in [root / ".venv/Lib/site-packages", *sorted((root / ".venv/lib").glob("python*/site-packages"))]:
            if p.is_dir() and str(p) not in sys.path:
                sys.path.append(str(p))
