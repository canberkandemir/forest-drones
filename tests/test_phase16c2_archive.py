import hashlib
from zipfile import ZipFile

import pytest

from scripts.verify_phase16c2_archive import verify_archive


def test_archive_provenance(tmp_path):
    path = tmp_path / "fixture.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("directory/", "")
        archive.writestr("directory/member", "abc")
    data = path.read_bytes()
    digest = hashlib.md5(data, usedforsecurity=False).hexdigest()
    result = verify_archive(path, len(data), digest)
    assert result["sha256"] == hashlib.sha256(data).hexdigest()
    assert (result["files"], result["uncompressed_bytes"]) == (1, 3)
    with pytest.raises(ValueError, match="size"):
        verify_archive(path, len(data) + 1, digest)
    with pytest.raises(ValueError, match="MD5"):
        verify_archive(path, len(data), "0" * 32)
