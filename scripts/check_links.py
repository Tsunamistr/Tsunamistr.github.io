"""Check every internal link and image reference in the generated site.

    python scripts/check_links.py

Exits non-zero when something is broken, so CI can gate on it.
"""
import re
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP = ("http", "mailto:", "#", "data:", "javascript:")

pages = [ROOT / "index.html"]
for sec in ("cda", "ai", "huawei"):
    d = ROOT / sec
    if not d.exists():
        continue
    idx = d / "index.html"
    if idx.exists():
        pages.append(idx)
    pages.extend(sorted((d / "notes").glob("*.html")))

bad = []
count = 0

for page in pages:
    html = page.read_text(encoding="utf-8")
    for m in re.finditer(r'(?:href|src)="([^"]+)"', html):
        url = m.group(1)
        if url.startswith(SKIP):
            continue
        path = urllib.parse.unquote(url.split("#")[0].split("?")[0])
        if not path:
            continue
        count += 1
        if not (page.parent / path).resolve().exists():
            bad.append((page.relative_to(ROOT).as_posix(), url))

print(f"checked {count} links across {len(pages)} pages; missing {len(bad)}")
for b in bad[:30]:
    print("   ", b)

sys.exit(1 if bad else 0)
