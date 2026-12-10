# AU-AIR mini fixture (for tests only)

100 consecutive real frames from AU-AIR session 20190829091111 (09:18:09.000 to 09:18:28.800,
positions 1410-1509 in time order), used by the automatic tests so they never
need the 2.3 GB dataset.

* `annotations.json`: the original annotation items for these frames, unchanged
  (same field names, including the dataset's own typos `image_width:` and
  `longtitude`; boxes in the original 1920x1080 pixel coordinates).
* `images/`: the same frames, shrunk to 640 px wide (JPEG quality 70).

Rebuild with `python scripts/make_auair_fixture.py`.

**Source and licence.** Bozcan & Kayacan, "AU-AIR: A Multi-modal UAV Dataset for
Low Altitude Traffic Surveillance", ICRA 2020. https://bozcani.github.io/AU-AIR-dataset.html
Licensed under Creative Commons Attribution-NonCommercial-ShareAlike
(http://creativecommons.org/licenses/by-nc-sa/2.0/). These derived copies are
shared under the same licence, for non-commercial use.
