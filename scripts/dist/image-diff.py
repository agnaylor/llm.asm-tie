#!/usr/bin/env python3
"""image-diff.py -- what differs between two builds of an artifact, file by
file: two container images, or two raw bare-metal images.

  image-diff.py A_REF B_REF [--platform linux/amd64] [--expect-same PATH ...] [--markdown FILE]
      container images in a registry (crane export / crane config; a
      registry on 127.0.0.1 is reached over plain HTTP)
  image-diff.py --raw A.img B.img [--expect-same PATH ...] [--markdown FILE]
      raw images: the files of their FAT system partition (mtools)

Prints each file that is only in one of them or whose bytes differ (size,
sha256), the files that are the same, and for containers the labels and the
config (entrypoint, environment, user) that differ. --expect-same names
files that must be identical: exit status 1 if one is not (or is missing
from either). --markdown appends the report as a table (for
$GITHUB_STEP_SUMMARY).
"""
import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile


def crane(*a, binary=False):
    r = subprocess.run(["crane"] + list(a), capture_output=True)
    if r.returncode:
        sys.exit("image-diff: crane %s: %s" % (" ".join(a), r.stderr.decode(errors="replace").strip()[-400:]))
    return r.stdout if binary else r.stdout.decode()


def image_files(ref, platform):
    """{path: (size, sha256)} of the image's flattened file system, without
    keeping the files: the export is read as a stream."""
    p = subprocess.Popen(["crane", "export", "--platform", platform, ref, "-"], stdout=subprocess.PIPE)
    files = {}
    with tarfile.open(fileobj=p.stdout, mode="r|") as t:
        for m in t:
            name = "/" + m.name.lstrip("./")
            if m.isfile():
                h = hashlib.sha256()
                f = t.extractfile(m)
                for b in iter(lambda: f.read(1 << 22), b""):
                    h.update(b)
                files[name] = (m.size, h.hexdigest())
            elif m.issym():
                files[name] = (0, "-> " + m.linkname)
    if p.wait():
        sys.exit("image-diff: crane export %s failed" % ref)
    return files


def image_config(ref, platform):
    c = json.loads(crane("config", "--platform", platform, ref))
    cfg = c.get("config") or {}
    return cfg.get("Labels") or {}, {k: cfg.get(k) for k in ("Entrypoint", "Cmd", "Env", "User", "ExposedPorts",
                                                               "Healthcheck", "WorkingDir")}


def raw_files(img):
    out = tempfile.mkdtemp(prefix="raw-diff.")
    env = dict(os.environ, MTOOLS_SKIP_CHECK="1")
    r = subprocess.run(["mcopy", "-s", "-n", "-i", img + "@@1048576", "::/", out], capture_output=True, env=env)
    if r.returncode:
        sys.exit("image-diff: mcopy %s: %s" % (img, r.stderr.decode(errors="replace")))
    files = {}
    for d, _, fs in os.walk(out):
        for f in fs:
            p = os.path.join(d, f)
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for b in iter(lambda: fh.read(1 << 22), b""):
                    h.update(b)
            files["/" + os.path.relpath(p, out)] = (os.path.getsize(p), h.hexdigest())
            os.unlink(p)
    return files


def compare(fa, fb):
    rows = []
    for k in sorted(set(fa) | set(fb)):
        a, b = fa.get(k), fb.get(k)
        state = "same" if a == b else ("only in A" if b is None else ("only in B" if a is None else "differs"))
        rows.append((k, state, a, b))
    return rows


def short(x):
    return "-" if x is None else "%d B %s" % (x[0], x[1][:12] if not x[1].startswith("->") else x[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--platform", action="append")
    ap.add_argument("--expect-same", nargs="*", default=[])
    ap.add_argument("--markdown")
    o = ap.parse_args()
    out = io.StringIO()
    bad = []
    sets = [("raw", raw_files(o.a), raw_files(o.b), None)] if o.raw else []
    for plat in ([] if o.raw else (o.platform or ["linux/amd64"])):
        la, ca = image_config(o.a, plat)
        lb, cb = image_config(o.b, plat)
        sets.append((plat, image_files(o.a, plat), image_files(o.b, plat), (la, lb, ca, cb)))
    print("A = %s\nB = %s" % (o.a, o.b))
    out.write("A `%s`, B `%s`\n\n" % (o.a, o.b))
    for plat, fa, fb, cfg in sets:
        rows = compare(fa, fb)
        same = [r for r in rows if r[1] == "same"]
        diff = [r for r in rows if r[1] != "same"]
        print("\n%s: %d files the same, %d not" % (plat, len(same), len(diff)))
        out.write("**%s**: %d files the same, %d not\n\n| file | A | B | |\n|---|---|---|---|\n" % (plat, len(same), len(diff)))
        for k, st, a, b in diff + [r for r in same if r[0] in o.expect_same or len(same) <= 12]:
            print("  %-10s %-40s A %-28s B %s" % (st, k, short(a), short(b)))
            out.write("| `%s` | %s | %s | %s |\n" % (k, short(a), short(b), st))
        for p in o.expect_same:
            r = next((x for x in rows if x[0] == p), None)
            if r is None or r[1] != "same":
                bad.append("%s %s: %s" % (plat, p, r[1] if r else "in neither"))
        if cfg:
            la, lb, ca, cb = cfg
            ld = {k: (la.get(k), lb.get(k)) for k in sorted(set(la) | set(lb)) if la.get(k) != lb.get(k)}
            cd = {k: (ca.get(k), cb.get(k)) for k in ca if ca.get(k) != cb.get(k)}
            out.write("\n| label / config | A | B |\n|---|---|---|\n")
            for k, (x, y) in list(ld.items()) + list(cd.items()):
                print("  label/config %s: A %r, B %r" % (k, x, y))
                out.write("| `%s` | %s | %s |\n" % (k, x, y))
            if not ld and not cd:
                print("  labels and config: the same")
                out.write("| (labels and config the same) | | |\n")
        out.write("\n")
    for b in bad:
        print("NOT THE SAME: " + b)
        out.write("**not the same**: %s\n\n" % b)
    if o.markdown:
        with open(o.markdown, "a") as f:
            f.write(out.getvalue())
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
