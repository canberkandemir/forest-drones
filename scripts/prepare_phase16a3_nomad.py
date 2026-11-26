#!/usr/bin/env python3
"""Prepare the fixed Phase 16A.3 NOMAD bounded subset and optionally download it."""

from __future__ import annotations

import argparse
import hashlib
import html.parser
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

from forestpersons.nomad import (
    activity_for_frame, assert_nomad_isolation,
    select_balanced_actor_rows,
    validate_nomad_split,
)


ROOT_IMAGES_FOLDER = "14oxtWhFOoRRHIKBYFMSU945cTeUrT2Zr"
CALIBRATION_ACTORS = (1, 2)
EVALUATION_ACTORS = (6, 21, 39, 41, 78, 79, 84, 96)
SEED = 20261126


class _AnchorParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__(); self.rows: list[tuple[str, str]] = []; self._href = None; self._text = []
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a": self._href = dict(attrs).get("href"); self._text = []
    def handle_data(self, data: str) -> None:
        if self._href is not None: self._text.append(data)
    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._href is not None:
            self.rows.append((self._href, "".join(self._text).strip())); self._href = None


def list_drive_folder(folder_id: str) -> list[tuple[str, str, bool]]:
    url = "https://drive.google.com/embeddedfolderview?" + urllib.parse.urlencode({"id": folder_id})
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        text = response.read().decode("utf-8")
    parser = _AnchorParser(); parser.feed(text)
    result = []
    for href, name in parser.rows:
        folder = re.search(r"/drive/folders/([-\w]{20,})", href)
        file = re.search(r"/file/d/([-\w]{20,})/view", href)
        if folder: result.append((folder.group(1), name, True))
        elif file: result.append((file.group(1), name, False))
    return result


def drive_index(actor_ids: set[int]) -> dict[str, str]:
    actor_folders = {name: file_id for file_id, name, is_folder in list_drive_folder(ROOT_IMAGES_FOLDER) if is_folder}
    result: dict[str, str] = {}
    for actor_id in sorted(actor_ids):
        actor_name = f"Actor{actor_id:03d}"
        for distance_id, _, is_folder in list_drive_folder(actor_folders[actor_name]):
            if not is_folder: continue
            for file_id, file_name, child_folder in list_drive_folder(distance_id):
                if not child_folder: result[file_name] = file_id
    return result


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""): digest.update(chunk)
    return digest.hexdigest()


def download(file_id: str, target: Path) -> None:
    if target.exists(): return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".partial")
    for attempt in range(8):
        url = "https://drive.usercontent.google.com/download?" + urllib.parse.urlencode(
            {"id": file_id, "export": "download", "confirm": "t",
             "uuid": f"phase16a3-{time.time_ns()}-{attempt}"}
        )
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://drive.google.com/"})
        with urllib.request.urlopen(request, timeout=180) as response:
            content_type = response.headers.get("Content-Type", "")
            if "text/html" in content_type:
                time.sleep(2); continue
            with temporary.open("wb") as handle:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk: break
                    handle.write(chunk)
        temporary.replace(target)
        return
    if temporary.exists(): temporary.unlink()
    raise RuntimeError(f"Drive quota prevented downloading {target.name} after 8 attempts")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--activity-labels", type=Path, required=True)
    parser.add_argument("--water-activity-labels", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    annotations = json.loads(args.annotations.read_text(encoding="utf-8"))
    metadata = {int(row["id"]): row for row in json.loads(args.metadata.read_text(encoding="utf-8"))}
    activities = json.loads(args.activity_labels.read_text(encoding="utf-8"))
    water_activities = json.loads(args.water_activity_labels.read_text(encoding="utf-8"))
    calibration = [row for actor in CALIBRATION_ACTORS for row in select_balanced_actor_rows(annotations, actor_id=actor, count=100, seed=SEED)]
    evaluation = [row for actor in EVALUATION_ACTORS for row in select_balanced_actor_rows(annotations, actor_id=actor, count=100, seed=SEED)]
    for row in calibration + evaluation:
        row["location"] = metadata[row["actor_id"]]["environmental"]["location"]
        row["activity"] = activity_for_frame(
            activities, actor_id=row["actor_id"], distance_m=row["distance_m"],
            frame_index=row["frame_index"],
        )
        row["water_activity"] = activity_for_frame(
            water_activities, actor_id=row["actor_id"], distance_m=row["distance_m"],
            frame_index=row["frame_index"],
        )
    assert_nomad_isolation(calibration, evaluation)
    if {row["location"] for row in calibration} & {row["location"] for row in evaluation}:
        raise ValueError("NOMAD location overlap between calibration and evaluation")
    args.manifest_dir.mkdir(parents=True, exist_ok=True)
    if any(args.manifest_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty {args.manifest_dir}")
    index = drive_index(set(CALIBRATION_ACTORS + EVALUATION_ACTORS))
    selected = calibration + evaluation
    missing_index = sorted({row["file_name"] for row in selected} - set(index))
    if missing_index: raise ValueError(f"Drive index missing {len(missing_index)} selected files")
    if args.download:
        for number, row in enumerate(selected, 1):
            download(index[row["file_name"]], args.data_root / "images" / row["file_name"])
            if number % 25 == 0: print(f"downloaded {number}/{len(selected)}", flush=True)
    for name, rows in (("calibration200", calibration), ("evaluation800", evaluation)):
        (args.manifest_dir / f"{name}.json").write_text(json.dumps({"images": rows}, indent=2) + "\n")
    audit = {
        "protocol": "phase16a3_nomad_bounded_actor_location_disjoint_v1",
        "seed": SEED,
        "official_annotation_sha256": sha256(args.annotations),
        "official_metadata_sha256": sha256(args.metadata),
        "official_activity_sha256": sha256(args.activity_labels),
        "official_water_activity_sha256": sha256(args.water_activity_labels),
        "calibration": validate_nomad_split(calibration, args.data_root / "images"),
        "evaluation": validate_nomad_split(evaluation, args.data_root / "images"),
        "calibration_locations": sorted({row["location"] for row in calibration}),
        "evaluation_locations": sorted({row["location"] for row in evaluation}),
        "actor_disjoint": True, "location_disjoint": True,
        "full_dataset_benchmark": False,
    }
    (args.manifest_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__": main()
