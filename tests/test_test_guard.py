"""The test suite itself must never read the 2.3 GB AU-AIR zips."""
import zipfile

import pytest

from src.edge.auair_source import AuairDataset


def test_opening_the_real_dataset_fails_in_tests(tmp_path):
    fake = tmp_path / "auair2019data.zip"
    with zipfile.ZipFile.__mro__[1](fake, "w") as z:      # the real ZipFile class, to create a stand-in file
        z.writestr("images/x.jpg", b"")
    with pytest.raises(RuntimeError, match="must not open the real AU-AIR dataset"):
        AuairDataset(annotations=tmp_path / "annotations.json", images=fake).read_image_bytes("x.jpg")
