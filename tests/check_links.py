"""Check that relative links in the repo's Markdown files point to files that exist.

Usage: python tests/check_links.py        (exit 1 and a list if any link is broken)
External (http/https/mailto) links and pure anchors are skipped; `#anchor` suffixes are ignored.
"""
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent
LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)|!\[[^\]]*\]\(([^)\s]+)\)")
FENCE = re.compile(r"^\s*(```|~~~)")


def tracked_markdown():
    try:
        out = subprocess.run(["git", "ls-files", "*.md"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.split()
        files = [ROOT / p for p in out if not p.startswith("tools/ProteinMPNN") and
                 not p.startswith("tools/ThermoMPNN") and not p.startswith("tools/StaB-ddG")]
        if files:
            return files
    except (OSError, subprocess.CalledProcessError):
        pass
    return [p for p in ROOT.rglob("*.md") if "tools" not in p.relative_to(ROOT).parts[:1]
            and ".git" not in p.parts]


def main():
    bad = []
    for md in tracked_markdown():
        in_fence = False
        for n, line in enumerate(md.read_text(encoding="utf-8").splitlines(), 1):
            if FENCE.match(line):
                in_fence = not in_fence
            if in_fence:
                continue
            for m in LINK.finditer(re.sub(r"`[^`]*`", "", line)):
                target = (m.group(1) or m.group(2)).split("#")[0]
                if not target or re.match(r"^[a-z]+:", target):
                    continue
                if not (md.parent / unquote(target)).exists():
                    bad.append(f"{md.relative_to(ROOT)}:{n}: {target}")
    if bad:
        print("broken relative links:\n  " + "\n  ".join(bad))
        return 1
    print("links OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
