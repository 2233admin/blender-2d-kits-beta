"""Generate the studio's skill copies from their single sources.

Sources:
  blender2dkits/skill/        -> oneshot-studio/skills/blender2dkits/
  oneshot-studio/skills/*     -> oneshot-studio/.claude/skills/*

Markdown links that climb out of a skill folder (``](../``) are rewritten so they
still resolve from the copy's location. ``--check`` changes nothing and exits 1
when any copy is stale.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parent.parent
REPO = STUDIO.parent
KIT_SKILL = REPO / "blender2dkits" / "skill"
SKILLS = STUDIO / "skills"
CLAUDE_SKILLS = STUDIO / ".claude" / "skills"

_UP_LINK = re.compile(r"\]\((\.\./[^)\s]*)\)")


def _rewrite(text: str, src_dir: Path, dest_dir: Path) -> str:
    def fix(m: re.Match) -> str:
        target = (src_dir / m.group(1)).resolve()
        rel = os.path.relpath(target, dest_dir).replace(os.sep, "/")
        return f"]({rel})"
    return _UP_LINK.sub(fix, text)


def _expected(src_root: Path, dest_root: Path) -> dict[Path, bytes]:
    out: dict[Path, bytes] = {}
    for src in sorted(p for p in src_root.rglob("*") if p.is_file()):
        rel = src.relative_to(src_root)
        dest = dest_root / rel
        data = src.read_bytes()
        if src.suffix == ".md":
            data = _rewrite(data.decode("utf8"), src.parent, dest.parent).encode("utf8")
        out[dest] = data
    return out


def plan() -> dict[Path, bytes]:
    files = _expected(KIT_SKILL, SKILLS / "blender2dkits")
    generated = SKILLS / "blender2dkits"
    studio_skills = {p: d for p, d in _expected(SKILLS, SKILLS).items() if generated not in p.parents}
    studio_skills.update(files)
    for path, data in studio_skills.items():
        rel = path.relative_to(SKILLS)
        dest = CLAUDE_SKILLS / rel
        if path.suffix == ".md":
            data = _rewrite(data.decode("utf8"), path.parent, dest.parent).encode("utf8")
        files[dest] = data
    return files


def stale(files: dict[Path, bytes]) -> list[str]:
    problems = [str(p.relative_to(REPO)) for p, d in files.items() if not p.is_file() or p.read_bytes() != d]
    for root in (SKILLS / "blender2dkits", CLAUDE_SKILLS):
        for p in root.rglob("*"):
            if p.is_file() and p not in files:
                problems.append(f"{p.relative_to(REPO)} (no source)")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="report stale copies, change nothing")
    args = ap.parse_args()
    files = plan()
    problems = stale(files)
    if args.check:
        for p in problems:
            print(f"stale: {p}")
        return 1 if problems else 0
    for p in problems:
        path = REPO / p.removesuffix(" (no source)")
        if p.endswith("(no source)"):
            path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(files[path])
        print(f"synced: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
