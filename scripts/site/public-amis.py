#!/usr/bin/env python3
"""public-amis.py limited|open|status -- one switch for how the AWS AMIs are described.

limited: AWS holds the release account to a few public AMIs per region (5
until the raise is approved), so only recent releases are public, and every
instruction adds the import image (your own AMI in your own account).
open: every release is public again: the text from before the limit.

It sets `public_amis:` in scripts/site/families/release.yml (the model pages
and /images read it) and, in the Markdown files below, switches the marked
blocks: the active variant is plain text, the other one sits in an HTML
comment, so GitHub shows only the active one.

    <!-- public-amis:limited -->
    ...shown...
    <!-- /public-amis:limited -->
    <!-- public-amis:open (switched off)
    ...hidden...
    /public-amis:open -->

Regenerate the site afterwards (ruby scripts/site/models.rb <gh-pages
checkout>, and scripts/dist/site-images.sh for /images).
"""
import pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
FILES = ["README.md", "docs/DISTRIBUTION.md", "docs/RELEASE-NOTES.md"]
CONFIG = ROOT / "scripts/site/families/release.yml"
MODES = ("limited", "open")

BLOCK = re.compile(
    r"<!-- public-amis:(?P<v>[a-z]+)(?P<off> \(switched off\))? *(?:-->)?\n(?P<body>.*?)\n?"
    r"(?:<!-- /public-amis:(?P=v) -->|/public-amis:(?P=v) -->)",
    re.S)


def render(v, body, active):
    if "-->" in body:
        sys.exit("a public-amis:%s block holds '-->', which would end the comment early" % v)
    if active:
        return "<!-- public-amis:%s -->\n%s\n<!-- /public-amis:%s -->" % (v, body, v)
    return "<!-- public-amis:%s (switched off)\n%s\n/public-amis:%s -->" % (v, body, v)


def current():
    m = re.search(r"^public_amis: *(\S+)", CONFIG.read_text(), re.M)
    return m.group(1) if m else "open"


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in MODES + ("status",):
        sys.exit("usage: public-amis.py limited|open|status")
    if sys.argv[1] == "status":
        print(current())
        return
    mode = sys.argv[1]
    cfg = CONFIG.read_text()
    cfg, n = re.subn(r"^public_amis: *\S+", "public_amis: " + mode, cfg, flags=re.M)
    if n != 1:
        sys.exit("%s: no public_amis line" % CONFIG)
    CONFIG.write_text(cfg)
    for name in FILES:
        p = ROOT / name
        text = p.read_text()
        seen = set()

        def swap(m):
            seen.add(m.group("v"))
            return render(m.group("v"), m.group("body"), m.group("v") == mode)
        new = BLOCK.sub(swap, text)
        if seen and seen != set(MODES):
            sys.exit("%s: blocks for %s only; each place needs both variants" % (name, sorted(seen)))
        p.write_text(new)
        print("%s: %s" % (name, "switched to " + mode if seen else "no blocks"))
    print("release.yml: public_amis: " + mode)


main()
