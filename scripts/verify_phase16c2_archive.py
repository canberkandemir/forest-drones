"""Verify the official AIResQ benchmark ZIP in place, without extracting it."""
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile


def verify_archive(path: Path, size: int, published_md5: str) -> dict:
    if path.stat().st_size != size:
        raise ValueError("archive size mismatch")
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            md5.update(chunk)
            sha256.update(chunk)
    if md5.hexdigest() != published_md5:
        raise ValueError("archive MD5 mismatch")
    with ZipFile(path) as archive:
        failed = archive.testzip()
        if failed is not None:
            raise ValueError(f"ZIP CRC failure: {failed}")
        files = [entry for entry in archive.infolist() if not entry.is_dir()]
    return {"bytes": size, "md5": published_md5, "sha256": sha256.hexdigest(),
            "files": len(files), "uncompressed_bytes": sum(f.file_size for f in files)}


if __name__ == "__main__":
    root = Path(os.environ["LOGXY_DATA_ROOT"])
    archive_path = root / "airesq" / "AIResQ_Benchmark.zip"
    print(json.dumps(verify_archive(archive_path, 1609176235, "6a7e8920ee62c6c8234e0f08e631410a"), indent=2))
