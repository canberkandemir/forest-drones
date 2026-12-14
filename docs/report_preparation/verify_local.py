"""Read-only verification of the private workbook and the shortlisted local figures."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent


def verify(root):
    summary = json.loads((HERE / "report_readiness_summary.json").read_text())
    book = root / "final_selection/LogXY_Benchmark_20261213_selection.xlsx"
    assert hashlib.sha256(book.read_bytes()).hexdigest() == summary["workbook_sha256"]
    with ZipFile(book) as z:
        sheets = ElementTree.fromstring(z.read("xl/workbook.xml")).find("{*}sheets")
        assert len(sheets) == summary["workbook_sheets"]

    def check(row):
        path = (root / row["path"]).resolve()
        assert path.is_relative_to(root.resolve())
        data = path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == row["sha256"], row["path"]
        assert data.startswith(b"\x89PNG\r\n\x1a\n")
        assert int.from_bytes(data[16:20], "big") == int(row["width"])
        assert int.from_bytes(data[20:24], "big") == int(row["height"])
        return 1

    with (HERE / "assets.psv").open(encoding="utf8") as f, ThreadPoolExecutor(max_workers=4) as pool:
        count = sum(pool.map(check, csv.DictReader(f, delimiter="|")))
    assert count == summary["figures"]
    print(f"Verified {len(sheets)} workbook sheets and {count} local figure hashes and dimensions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", type=Path)
    verify(parser.parse_args().outputs)
