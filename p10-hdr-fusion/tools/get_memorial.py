#!/usr/bin/env python3
"""Download a real exposure bracket: Debevec's Memorial Church (16 shots, 1/1024 s to 32 s),
as shipped with OpenCV's test data (opencv_extra). Images (c) Paul Debevec; for testing only.

  python tools/get_memorial.py data/memorial
  python hdr_merge.py data/memorial -o out/memorial
"""
import sys
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/cv/hdr/exposures/"


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/memorial")
    out.mkdir(parents=True, exist_ok=True)
    lst = urllib.request.urlopen(BASE + "list.txt", timeout=30).read().decode()
    (out / "list.txt").write_text(lst)
    names = [ln.split()[0] for ln in lst.splitlines() if ln.strip()]
    for n in names:
        if not (out / n).exists():
            (out / n).write_bytes(urllib.request.urlopen(BASE + n, timeout=60).read())
            print("  ", n)
    print(f"{len(names)} exposures -> {out}  (list.txt holds 1/exposure-time, OpenCV's convention)")


if __name__ == "__main__":
    main()
