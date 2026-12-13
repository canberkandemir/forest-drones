"""Generate workbook tables or append the new OOXML sheets without mutating old parts."""

import copy, os, sys, json, zipfile, math, xml.etree.ElementTree as ET
from pathlib import Path
import openpyxl
from openpyxl.utils import get_column_letter
from build import read


def prepare():
    tables = []

    def add(name, note, table, keys, widths):
        headers = keys.split()

        def value(k, v):
            if not v:
                return None
            return float(v) if k in "R25 R50 AP50 FP25 FP50 FROC25 margin threshold".split() else v

        rows = [
            [value(k, r[k]) for k in headers] for r in read(Path(os.environ["FS"]) / f"final_{table}.csv")
        ]
        tables.append(dict(name=name, note=note, headers=headers, rows=rows, widths=widths))

    add(
        "Decisions",
        "Separate protocols. Only compare within the indicated groups.",
        "model_selection",
        "method use_case status rationale limitation comparison pareto",
        [240, 185, 120, 365, 365, 150, 110],
    )
    add(
        "Operating points",
        "Ranked FROC at 0.425 differs from actual FP. Blank cells indicate unavailable values.",
        "model_selection",
        "method protocol budget_metric margin R25 R50 AP50 FROC25 FP25 FP50",
        [245, 365, 120, 100, 100, 100, 100, 100, 100, 100],
    )
    add(
        "Routing",
        "Independent validation required for every route. Manual means withhold automated decisions.",
        "pipeline_routing",
        "condition profile prerequisite alternative boundary evidence",
        [230, 150, 340, 155, 365, 260],
    )
    add(
        "Calibration",
        "Blank thresholds include fold-dependent policies. See the calibration manifest for settings.",
        "calibration_manifest",
        "id method threshold calibration protocol",
        [140, 230, 110, 370, 365],
    )
    add(
        "Weights",
        "Verified locally by SHA-256. Paths are relative to the data root.",
        "checkpoint_manifest",
        "identifier backbone head training_set training sha256 path",
        [230, 150, 150, 160, 235, 365, 405],
    )
    add(
        "Camera",
        "Software compatibility only. Validate on independent native captures before use.",
        "camera_requirements",
        "requirement interface validation_or_fallback",
        [195, 410, 410],
    )
    Path("tables.json").write_text(json.dumps(tables, allow_nan=False))


def preserve(dest):
    dest = Path(dest)
    final = dest
    assert not dest.exists()
    dest = Path("verified-draft.xlsx")
    tables = json.loads(Path("tables.json").read_text())
    old = zipfile.ZipFile(os.environ["MR13_HISTORY"])
    new = zipfile.ZipFile("candidate.xlsx")
    added = {}
    ids = range(111, 111 + len(tables))
    for name, child in [
        ("xl/workbook.xml", "sheets"),
        ("xl/_rels/workbook.xml.rels", None),
        ("[Content_Types].xml", None),
        ("xl/styles.xml", "styles"),
    ]:
        a, b = [ET.fromstring(z.read(name)) for z in [old, new]]
        if child == "styles":
            offsets = {k: len(a.find("{*}" + k)) for k in ["fonts", "fills", "cellXfs", "borders"]}
            for k in offsets:
                orig = a.find("{*}" + k)
                src = b.find("{*}" + k)
                if k == "cellXfs":
                    for xf in src:
                        for key in ("font", "fill", "border"):
                            xf.set(key + "Id", str(int(xf.get(key + "Id", 0)) + offsets[key + "s"]))
                        if xf.get("numFmtId") == "200":
                            xf.set("numFmtId", "165")
                orig.extend(src)
                orig.set("count", str(len(orig)))
        else:
            parent = a.find("{*}sheets") if child == "sheets" else a
            for i, t in zip(ids, tables):
                el = copy.deepcopy(parent[-1])
                rel = f"SelectionSheet{i}"
                if child == "sheets":
                    el.set("sheetId", str(i))
                    el.set("name", "09 " + t["name"])
                    el.set("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id", rel)
                elif name.endswith(".rels"):
                    el.set("Target", f"/xl/worksheets/sheet{i}.xml")
                    el.set("Id", rel)
                else:
                    el.set("PartName", f"/xl/worksheets/sheet{i}.xml")
                parent.append(el)
        added[name] = ET.tostring(a, encoding="utf-8")
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as out:
        for name in old.namelist():
            out.writestr(name, added.get(name, old.read(name)))
        for i, t in zip(ids, tables):
            name = f"xl/worksheets/sheet{i}.xml"
            root = ET.fromstring(new.read(f"xl/worksheets/sheet{i-110}.xml"))
            sd = root.find("{*}sheetData")
            for node in root.iter():
                field = "style" if node.tag.endswith("}col") else "s"
                if field in node.attrib:
                    node.set(field, str(int(node.get(field)) + offsets["cellXfs"]))
            filt = ET.Element(
                root.tag.split("}")[0] + "}autoFilter",
                ref="A3:" + get_column_letter(len(t["headers"])) + str(len(t["rows"]) + 3),
            )
            root.insert(list(root).index(sd) + 1, filt)
            out.writestr(name, ET.tostring(root, encoding="utf-8"))
    with zipfile.ZipFile(dest) as z:
        assert all(z.read(p) == old.read(p) for p in old.namelist() if p.startswith("xl/worksheets/"))
    a = openpyxl.load_workbook(os.environ["MR13_HISTORY"], read_only=True)
    b = openpyxl.load_workbook(dest, read_only=True)
    assert b.sheetnames[:110] == a.sheetnames and len(b.sheetnames) == 110 + len(tables)
    count = 0
    for t, sh in zip(tables, b.worksheets[110:]):
        rows = list(sh.values)
        assert len(rows) == len(t["rows"]) + 3 and sh.title == "09 " + t["name"]
        for x, y in zip(t["rows"], rows[3:]):
            for j, v in enumerate(x):
                actual = y[j] if j < len(y) else None
                if hasattr(actual, "isoformat"):
                    actual = actual.isoformat() + ("Z" if "T" in str(v) else "")
                assert v == actual or isinstance(v, float) and math.isclose(v, actual, abs_tol=1e-12), (
                    sh.title,
                    j,
                    v,
                    actual,
                )
                count += 1
    with final.open("xb") as f:
        f.write(dest.read_bytes())
    print(len(b.sheetnames), count, "new data cells checked")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        prepare()
    else:
        preserve(sys.argv[1])
