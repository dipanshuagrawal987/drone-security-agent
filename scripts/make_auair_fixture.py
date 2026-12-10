"""Builds the small AU-AIR test fixture in tests/fixtures/auair_mini/.

The tests must never touch the 2.3 GB image zip, so this script copies one
short stretch of real frames once:
  * annotations.json - the original annotation items for those frames, with
    the same field names (typos included) and the same 1920x1080 box
    coordinates, plus the file's categories / info / licence entries
  * images/*.jpg     - the matching frames, shrunk to 640 px wide

Run it again only if the stretch should change:

    python scripts/make_auair_fixture.py
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import get_settings  # noqa: E402

OUT = ROOT / "tests" / "fixtures" / "auair_mini"

README = """# AU-AIR mini fixture (for tests only)

{n} consecutive real frames from AU-AIR session {session} ({start} to {end},
positions {lo}-{hi} in time order), used by the automatic tests so they never
need the 2.3 GB dataset.

* `annotations.json`: the original annotation items for these frames, unchanged
  (same field names, including the dataset's own typos `image_width:` and
  `longtitude`; boxes in the original 1920x1080 pixel coordinates).
* `images/`: the same frames, shrunk to {width} px wide (JPEG quality {quality}).

Rebuild with `python scripts/make_auair_fixture.py`.

**Source and licence.** Bozcan & Kayacan, "AU-AIR: A Multi-modal UAV Dataset for
Low Altitude Traffic Surveillance", ICRA 2020. https://bozcani.github.io/AU-AIR-dataset.html
Licensed under Creative Commons Attribution-NonCommercial-ShareAlike
(http://creativecommons.org/licenses/by-nc-sa/2.0/). These derived copies are
shared under the same licence, for non-commercial use.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="20190829091111")
    ap.add_argument("--start", type=int, default=1410, help="first position in time order")
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--quality", type=int, default=70)
    args = ap.parse_args()

    import cv2
    import numpy as np

    s = get_settings()["auair"]
    with zipfile.ZipFile(ROOT / s["annotations_zip"]) as z:
        data = json.loads(z.read("annotations.json"))

    items = [a for a in data["annotations"] if f"_{args.session}_" in a["image_name"]]
    items.sort(key=lambda a: float(a["time"]["ms"]))
    chosen = items[args.start:args.start + args.count]
    if not chosen:
        raise SystemExit("no frames in that range")

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "images").mkdir(parents=True)
    with zipfile.ZipFile(ROOT / s["data_zip"]) as zi:
        for a in chosen:
            buf = np.frombuffer(zi.read(f"images/{a['image_name']}"), dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            h = int(round(img.shape[0] * args.width / img.shape[1]))
            small = cv2.resize(img, (args.width, h), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(OUT / "images" / a["image_name"]), small,
                        [cv2.IMWRITE_JPEG_QUALITY, args.quality])

    out = {"info": data.get("info"), "licenses": data.get("licenses"),
           "categories": data["categories"], "annotations": chosen}
    (OUT / "annotations.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    def stamp(a):
        t = a["time"]
        from datetime import datetime, timedelta
        start = datetime(t["year"], t["month"], t["day"], t["hour"], t["min"], t["sec"])
        return (start + timedelta(milliseconds=t["ms"])).strftime("%H:%M:%S.%f")[:-3]

    (OUT / "README.md").write_text(README.format(
        n=len(chosen), session=args.session, start=stamp(chosen[0]), end=stamp(chosen[-1]),
        lo=args.start, hi=args.start + len(chosen) - 1, width=args.width, quality=args.quality),
        encoding="utf-8")
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"Wrote {len(chosen)} frames to {OUT} ({size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
