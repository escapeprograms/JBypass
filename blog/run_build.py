"""Build the self-contained blog page.

    python -m blog.run_build [--blog_config configs/blog.yaml]

Writes `out_file` from the config (creating its folder) and prints its path and size. Needs the vendored
KaTeX (python -m blog.run_fetch_katex); no network, no model.
"""

import argparse

from blog.config import DEFAULT_BLOG_CONFIG, load_blog_config
from blog.page import build_page


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--blog_config", default=str(DEFAULT_BLOG_CONFIG))
    args = parser.parse_args()
    cfg = load_blog_config(args.blog_config)
    page = build_page(cfg)
    cfg.out_file.parent.mkdir(parents=True, exist_ok=True)
    cfg.out_file.write_text(page, encoding="utf-8")
    print(f"wrote {cfg.out_file} ({cfg.out_file.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
