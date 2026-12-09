"""Audit released AIResQ image/label pairs directly inside the verified ZIP."""
import argparse
from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

from PIL import Image


def person_box(line, width, height):
    category, *values = line.split()
    if category != "0" or len(values) != 4:
        raise ValueError("unexpected category or coordinate count")
    cx, cy, w, h = map(float, values)
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in (cx, cy, w, h)) or min(w, h) <= 0:
        raise ValueError("invalid normalized box")
    corners = (cx-w/2, cy-h/2, cx+w/2, cy+h/2)
    if min(corners) < -0.000002 or max(corners) > 1.000002:
        raise ValueError("box extends outside canvas")
    return [corners[0]*width, corners[1]*height, w*width, h*height]


def audit(path):
    images, boxes, issues = [], [], []
    modes, hashes, small_hashes = Counter(), Counter(), []
    missing = empty = multiple = duplicates = 0
    with ZipFile(path) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names):
            raise ValueError("duplicate archive member name")
        labels = {p for p in names if p.startswith("Benchmark/labels/") and p.lower().endswith(".txt")}
        members = sorted(p for p in names if p.startswith("Benchmark/images/") and not p.endswith("/"))
        for i, member in enumerate(members, 1):
            with Image.open(io.BytesIO(archive.read(member))) as im:
                im.load()
                w, h = im.size
                modes[str((im.mode,w,h))] += 1
                hashes[hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()] += 1
                thumb = list(im.convert("L").resize((9,8)).getdata())
                dh = sum(int(thumb[y*9+x] > thumb[y*9+x+1]) << (8*y+x) for y in range(8) for x in range(8))
                small_hashes.append(dh)
            label = "Benchmark/labels/" + Path(member).stem + ".txt"
            if label not in labels:
                missing += 1
                continue
            labels.remove(label)
            images.append(dict(id=i,file_name=member,width=w,height=h))
            seen = set()
            lines = archive.read(label).decode("utf-8-sig").splitlines()
            for n,line in enumerate(lines,1):
                if not line.strip():
                    continue
                try:
                    bbox = person_box(line,w,h)
                except ValueError as exc:
                    issues.append([label,n,str(exc)])
                    continue
                duplicates += tuple(bbox) in seen
                seen.add(tuple(bbox))
                boxes.append(dict(id=len(boxes)+1,image_id=i,category_id=1,bbox=bbox,area=bbox[2]*bbox[3],iscrowd=0))
            empty += not any(s.strip() for s in lines)
            multiple += len(seen)>1
    near = sum((a^b).bit_count()<=3 for i,a in enumerate(small_hashes) for b in small_hashes[:i])
    return dict(images=images,annotations=boxes,categories=[dict(id=1,name="person")]), dict(
        readable=len(members), eligible_with_label=len(images), explicit_empty=empty,missing=missing,
        orphan_labels=sorted(labels), invalid=issues, duplicate_boxes=duplicates,multiple_person_images=multiple,
        decoded_duplicate_images=sum(n-1 for n in hashes.values()),dhash_pairs_distance_le3=near,
        formats=dict(modes), people=len(boxes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    coco, report = audit(args.archive)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"audit.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({k:len(v) if isinstance(v,list) else v for k,v in report.items()}))
    if report["invalid"] or report["orphan_labels"] or report["duplicate_boxes"]:
        raise SystemExit("Review annotation exceptions before releasing targets")
    (args.out/"targets.json").write_text(json.dumps(coco))
