"""Download the pinned KaTeX release into the vendored folder (the blog's only network code; run once).

    python -m blog.run_fetch_katex [--blog_config configs/blog.yaml]

Fetches katex.min.js, katex.min.css, contrib/auto-render.min.js, LICENSE and every woff2 font the CSS
references, from jsDelivr's copy of the npm package at `katex_version`, into `katex_dir`.
"""

import argparse
import urllib.request
from pathlib import Path

from blog.assets import KATEX_CSS, KATEX_FILES, katex_font_files
from blog.config import DEFAULT_BLOG_CONFIG, load_blog_config

CDN_ROOT = "https://cdn.jsdelivr.net/npm/katex@{version}/"
USER_AGENT = "Mozilla/5.0 (compatible; static-site-fetch)"   # generic; says nothing about the project
LICENSE_FILE = "LICENSE"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--blog_config", default=str(DEFAULT_BLOG_CONFIG))
    args = parser.parse_args()
    cfg = load_blog_config(args.blog_config)
    root = CDN_ROOT.format(version=cfg.katex_version)
    fetch(root + LICENSE_FILE, cfg.katex_dir / LICENSE_FILE)
    for name in KATEX_FILES:
        fetch(root + "dist/" + name, cfg.katex_dir / name)
    css = (cfg.katex_dir / KATEX_CSS).read_text(encoding="utf-8")
    fonts = katex_font_files(css)
    for name in fonts:
        fetch(root + "dist/" + name, cfg.katex_dir / name)
    print(f"KaTeX {cfg.katex_version}: {len(KATEX_FILES)} files and {len(fonts)} fonts in {cfg.katex_dir}")


def fetch(url: str, dest: Path) -> None:
    """Download `url` to `dest` (creating its folder); HTTP errors propagate."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        body = response.read()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(body)
    print(f"  {dest.name} ({len(body):,} bytes)")


if __name__ == "__main__":
    main()
