"""Generate data-bound SVG exhibits and PNG fallbacks from repository records."""

from pathlib import Path
import csv, json, hashlib
from html import escape
from decimal import Decimal, ROUND_HALF_UP

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs/showcase"
A = ROOT / "assets/showcase"
B = ROOT / "docs/benchmarks"
F = B / "final_selection_20261213"
P = ROOT / "docs/report_preparation"
M = B / "mr28_multiview_multimodal_20261213"
DARK = "#102C3C"
BLUE = "#2265B5"
ORANGE = "#BC5018"
TEAL = "#007762"
PURPLE = "#6B4EAC"
GREY = "#496174"
LIGHT = "#EFF4F6"


def read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def keyed(p, k="id"):
    return {x[k]: x for x in read(p)}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pct(v):
    return str((Decimal(v) * 100).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))


def dec(v):
    return str(Decimal(v).quantize(Decimal(".001"), rounding=ROUND_HALF_UP))


def save(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data if isinstance(data, bytes) else data.encode())


def svg(w, h, body, bg="white"):
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}"><rect width="100%" height="100%" fill="{bg}"/><g font-family="Arial, Helvetica, sans-serif">{body}</g></svg>'


def txt(x, y, s, size=22, color=DARK, weight=400, anchor="start"):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(str(s))}</text>'


def rect(x, y, w, h, fill, r=0):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>'


def png(s):
    import resvg_py

    return resvg_py.svg_to_bytes(svg_string=s, zoom=1.5, font_family="Arial")


def output(name, s):
    save(A / (name + ".svg"), s + "\n")
    save(A / (name + ".png"), png(s))


names = {
    "rgb": "YOLO11s",
    "rgb_frozen": "Frozen FCOS",
    "rgb_lora": "LoRA FCOS",
    "selective": "Selective fusion",
    "thermal": "LoRA FCOS · 3000",
    "thermal_quiet": "Frozen FCOS · 3000",
    "thermal_yolo": "YOLO11s · 1000",
    "box": "Box mask · 400",
    "pseudo": "Pseudo mask · 400",
    "single": "Single thermal",
    "geometry": "Thermal consensus",
    "rescue": "RGB rescue",
    "weighted": "Weighted fusion",
    "localize": "Refine first",
    "sequential": "Sequential thermal",
    "sync": "Sync thermal",
    "sync_weighted": "Sync WBF",
    "sync_localize": "Sync refinement",
}
sets = [
    "rgb rgb_frozen rgb_lora selective",
    "thermal thermal_quiet thermal_yolo box pseudo",
    "single geometry rescue weighted localize",
    "sequential sync sync_weighted sync_localize",
]


def models():
    final = keyed(F / "final_model_selection.csv")
    ready = keyed(P / "report_ready_metrics.csv", "result_id")
    normalized = keyed(
        B / "mr13_consolidation_20261213/mr13_normalized_benchmark.csv", "result_id"
    )
    for k in names:
        r = final[k]
        if k == "selective":
            continue
        key = r["result_id"]
        a = ready[key]
        b = normalized[key]
        p = ROOT / a["source"]
        assert sha(p) == a["sha256"]
        raw = read(p)[int(a["row"]) - 2]
        for metric in "R25 R50 AP50 AP75 FP25 FP50 FROC25 FROC50".split():
            if not r[metric]:
                continue
            if k in sets[3].split():
                if metric not in ["R25", "FP25", "AP50", "R50", "FROC25"]:
                    continue
                field = "moving_" + metric
            elif metric.startswith("FROC"):
                field = metric + "_0425"
            elif k in sets[2].split() and metric.startswith(("R", "FP")):
                field = "LOSO_" + metric
            else:
                field = metric + "_img" if metric.startswith("FP") else metric
            assert raw[field] == a[field] and Decimal(raw[field]) == Decimal(
                r[metric]
            ), (k, metric)
            norm = field.replace("_img", "")
            if b.get(norm):
                assert Decimal(b[norm]) == Decimal(raw[field])
    geo = []
    for i in [18, 12, 14, 16]:
        v = read(M / "mr28_unimodal_baselines.csv")[i - 2]
        assert v["representation"] == "D_multiview_thermal_MR25"
        assert (
            v["FROC25_0425"]
            == normalized[f"mr28_unimodal_baselines#{i}"]["FROC25_0425"]
        )
        geo.append(v["FROC25_0425"])
    return final, geo


def table(label, fields, rows):
    def line(cells):
        return "| " + " | ".join(cells) + " |"

    return "\n".join(
        [line([label] + fields), line(["---"] + ["---:"] * len(fields))]
        + [line(row) for row in rows]
    )


def tables():
    final, geo = models()
    out = []
    for series, fields in zip(
        sets,
        [
            "R50 AP50 AP75 FP50",
            "R25 R50 AP50 AP75 FP25 FP50",
            "R25 AP50 FROC25 FP25",
            "R25 AP50 FP25",
        ],
    ):
        rows = []
        for k in series.split():
            rows.append(
                [names[k]]
                + [
                    dec(final[k][f]) if f.startswith("FP") else pct(final[k][f]) + "%"
                    for f in fields.split()
                ]
            )
        out.append(table("Method", fields.split(), rows))
    out.insert(
        2,
        table(
            "Thermal model",
            ["FROC25 at 0.425"],
            [
                [n, pct(v) + "%"]
                for n, v in zip(
                    [
                        "Dino U-Net pseudo mask",
                        "YOLO11s",
                        "Frozen Full-MVR FCOS",
                        "LoRA Full-MVR FCOS",
                    ],
                    geo,
                )
            ],
        ),
    )
    return out


def chart(path, title, subtitle, labels, cols, colors, counts=False):
    n = len(labels)
    w = 1100
    h = 172 + 63 * n
    gap = 768 / len(cols)
    s = txt(35, 47, title, 32, DARK, 700) + txt(35, 82, subtitle, 21, GREY)
    for i, label in enumerate(labels):
        y = 136 + 63 * i
        if i % 2 == 0:
            s += rect(22, y, 1056, 57, LIGHT, 6)
        s += txt(35, y + 36, label, 22, DARK, 600)
    for j, (key, vals) in enumerate(cols):
        x = 296 + j * gap
        bar = gap - 107
        fp = key.startswith("FP")
        scale = max(0.55, max(map(float, vals)) * 1.12) if fp or counts else 1
        s += txt(x, 119, key, 20, GREY, 700)
        for i, val in enumerate(vals):
            y = 136 + 63 * i
            col = colors[i] if isinstance(colors, list) else colors
            value = dec(val) if fp else str(val) if counts else pct(val) + "%"
            s += (
                rect(x, y + 21, bar, 15, "#DCE5EB", 4)
                + rect(x, y + 21, bar * float(val) / scale, 15, col, 4)
                + txt(x + gap - 23, y + 36, value, 21, DARK, 600, "end")
            )
        if fp:
            xx = x + bar * 0.425 / scale
            s += f'<path d="M{xx} 134v{63*n}" stroke="#8F233F" stroke-width="2.6" stroke-dasharray="6 4"/>'
    return path, svg(w, h, s)


def charts():
    m, g = models()

    def group(idx, title, sub, fields, colors, name, exclude=()):
        ks = [k for k in sets[idx].split() if k not in exclude]
        return chart(
            name,
            title,
            sub,
            [names[k] for k in ks],
            [(f, [m[k][f] for k in ks]) for f in fields.split()],
            colors,
        )

    yield group(
        0,
        "RGB detection under canopy",
        "ForestPersons   /   1,200 holdout images   •   AP and recall at fixed overlap criteria",
        "R50 AP50 AP75",
        BLUE,
        "rgb/detectors",
        ["selective"],
    )
    yield group(
        1,
        "Thermal detection and mask supervision",
        "ForestPersonsIR   /   600 validation images   •   Training counts vary   •   Dashed line at 0.425 FP/image",
        "R50 AP75 FP50",
        ORANGE,
        "thermal/detectors",
    )
    yield chart(
        "aos/geometry",
        "Thermal models with identical geometry",
        "AOS   /   16 views per reference   •   Pooled ranked recall at 0.425 FP/image",
        ["Pseudo mask", "YOLO11s", "Frozen FCOS", "LoRA FCOS"],
        [("FROC25", g)],
        ORANGE,
    )
    yield group(
        2,
        "Where fusion changes the result",
        "AOS   /   Scene-mean R25 and FP25   •   Pooled AP50   •   Dashed line at 0.425 FP/image",
        "R25 AP50 FP25",
        [ORANGE] * 2 + [TEAL] * 3,
        "fusion/tradeoffs",
    )
    yield group(
        3,
        "Moving targets in simulation",
        "Six simulated worlds   /   18 targets at 1.2 m/s   •   Dashed line at 0.425 FP/image",
        "R25 AP50 FP25",
        PURPLE,
        "simulation/synchronization",
    )
    data = json.loads((B / "phase11_pose_season_visibility_20261119.json").read_text())[
        "rgb_holdout1200"
    ]
    for mode in ["pose", "visibility"]:
        d = data["recall_by_" + mode]
        yield chart(
            "rgb/" + mode,
            "Recall by " + mode,
            "ForestPersons   /   Holdout1200   •   Ground-truth counts in parentheses   •   IoU 0.50",
            [
                k.title()
                + ("%" if mode == "visibility" else "")
                + " ("
                + str(v["gt"])
                + ")"
                for k, v in d.items()
            ],
            [
                (label, [str(v[k]) for v in d.values()])
                for label, k in [
                    ("YOLO11s", "yolo11s"),
                    ("Frozen FCOS", "frozen_mvr"),
                    ("LoRA FCOS", "lora_mvr"),
                ]
            ],
            BLUE,
        )
    d = json.loads(
        (B / "phase10b_forestbelongings_evaluation_20261118.json").read_text()
    )["evaluation"]["models"]
    yield chart(
        "benchmarks/belongings",
        "Which objects trigger a person alert?",
        "ForestBelongings   /   YOLO11s   •   Review candidates at item IoU ≥ 0.30   •   No confirmed FP labels",
        ["Clothes", "Bags", "Hats", "Shoes", "Gloves", "Other"],
        [
            (
                "Overlapping predictions",
                [
                    d["yolo11s"]["candidate_overlaps_by_class"][k]
                    for k in ["clothes", "bag", "hat", "shoes", "gloves", "etc"]
                ],
            )
        ],
        BLUE,
        True,
    )
    for name, file, ns, labels, title, caption, col in [
        (
            "benchmarks/depth",
            "mr27b_altitude_depth_robustness",
            [4, 12],
            ["Nominal depth", "Depth −10%"],
            "Sensitivity to the reference plane",
            "O6   /   Five validation references   •   22 annotations   •   Dashed line at 0.425 FP/image",
            ORANGE,
        ),
        (
            "simulation/tiles",
            "mr29_sahi_high_altitude",
            [20, 21, 22, 23],
            ["Thermal", "Thermal · 2 × 2", "Rescue", "Rescue · 2 × 2"],
            "Slicing at small target scales",
            "Simulation   /   Nine high-altitude or wide-field scenes   •   Dashed line at 0.425 FP/image",
            PURPLE,
        ),
    ]:
        rows = read(next(B.glob("*/" + file + ".csv")))
        yield chart(
            name,
            title,
            caption,
            labels,
            [(k, [rows[i - 2][k] for i in ns]) for k in ["R25", "FP25"]],
            col,
        )
    yield chart(
        "thermal/overlap",
        "One validation split, two overlap tests",
        "ForestPersonsIR   /   Locked thresholds   •   Training image counts follow each model",
        [names[k] for k in sets[1].split()],
        [(f, [m[k][f] for k in sets[1].split()]) for f in ["R25", "R50"]],
        ORANGE,
    )


def diagrams():
    rows = [
        (
            "Inputs",
            "RGB camera · thermal infrared camera|Timestamps + camera metadata",
            "Single view or multiple views|Sequential or synchronized capture",
        ),
        (
            "Prepare",
            "Normalize RGB · preprocess thermal|Resize + transform coordinates",
            "DINOv3 patch grid · calibrate cameras|Optional SAHI for small targets",
        ),
        (
            "RGB",
            "Standalone   /   YOLO11s|Optional   /   selective YOLO + LoRA",
            "DINOv3 Full-MVR FCOS|LoRA for fusion · frozen comparator",
        ),
        (
            "Thermal",
            "DINOv3 Full-MVR FCOS|LoRA default · frozen for fewer alerts",
            "Dino U-Net   /   pseudo or box mask|Diagnostic   /   continuous RX SAAI",
        ),
        (
            "Geometry",
            "Intrinsics + extrinsics · sparse COLMAP|Estimate plane · register modalities",
            "Select views for baseline diversity|Project boxes to the reference plane",
        ),
        (
            "Recall",
            "Geometric multi-view box consensus|Thermal alone if RGB is unreliable",
            "Then rescue with RGB for recall|Alternative   /   alignment-tolerant WBF",
        ),
        (
            "Localization",
            "Refine thermal boxes with RGB per view|Then form geometric consensus",
            "Maximum localization exceeds budget|Review false alarms before use",
        ),
        (
            "Motion",
            "Prefer synchronized observations|Fallback   /   short sequential window",
            "Optional tracking   /   Kalman centers|or ByteTrack-inspired association",
        ),
        (
            "Outputs",
            "People · boxes · confidence scores|Optional masks and observed tracks",
            "Visibility and occlusion diagnostics|Coverage and geometric uncertainty",
        ),
        (
            "Interpret",
            "1    Detected person|2    Observed without detection",
            "3    Unobserved or physically occluded|4    Geometrically unreliable",
        ),
    ]

    def draw(title, subtitle, items):
        s = txt(30, 53, title, 35, DARK, 700) + txt(30, 91, subtitle, 22, GREY)
        for i, (tag, a, b) in enumerate(items):
            y = 120 + 106 * i
            col = {
                "RGB": BLUE,
                "Thermal": ORANGE,
                "Motion": PURPLE,
                "Recall": TEAL,
                "Localization": TEAL,
            }.get(tag, DARK)
            s += (
                rect(22, y, 1156, 98, LIGHT, 10)
                + rect(22, y, 191, 98, col, 9)
                + txt(117, y + 57, tag, 23, "white", 700, "middle")
            )
            for x, t in [(237, a), (720, b)]:
                for j, line in enumerate(t.split("|")):
                    s += txt(
                        x,
                        y + 39 + j * 33,
                        line,
                        23,
                        DARK if not j else GREY,
                        600 if not j else 400,
                    )
            s += rect(695, y + 18, 2, 60, "#CAD9DF")
        return svg(1200, y + 121, s)

    yield "architecture/system", draw(
        "Choose a path by sensor, geometry and motion",
        "Read across each row. Standalone detectors can exit directly to outputs. Fusion and tracking are conditional.",
        rows,
    )
    for key, title, hint, indices, extra in [
        (
            "rgb",
            "RGB  /  ForestPersons",
            "Choose one detector or combine predictions with the archived selective rule.",
            [1, 2],
            (
                "Rule B",
                "Start with YOLO11s boxes|Accept selected LoRA additions",
                "Higher recall at the locked point|Lower ranked AP and AR",
            ),
        ),
        (
            "thermal",
            "Infrared  /  ForestPersonsIR",
            "Select a direct detector for standalone work or retain the dense map for geometry.",
            [1, 3],
            (
                "Masks",
                "DINOv3 features → Dino U-Net|Box supervision or pseudo labels",
                "FP32 probabilities → components|Score and transform boxes",
            ),
        ),
        (
            "recall",
            "Maximum recall  /  AOS",
            "Thermal evidence comes first. The rescue step needs a registered RGB stream.",
            [3, 4, 5],
            (
                "Audit",
                "Score the held-out scene|Check empty regions separately",
                "Six historical cutoffs unavailable|Preserve archived results",
            ),
        ),
        (
            "localization",
            "Maximum localization  /  AOS",
            "Only use with dependable cross-modal registration.",
            [2, 3, 4, 6],
            (
                "Review",
                "Inspect localization with AP50|Check the locked operating point",
                "0.467 FP25 per reference|Budget 0.425",
            ),
        ),
        (
            "moving",
            "Moving people  /  simulation",
            "Compare observations of the same world at a shared instant before linking tracks.",
            [0, 7],
            (
                "Fallback",
                "Four-frame prefix if asynchronous|Avoid a long sweep for moving people",
                "Keep observations separate from|predicted positions between frames",
            ),
        ),
        (
            "routing",
            "Decision guide  /  conditional branches",
            "Each row is a separate decision. See the routing matrix for prerequisites and exceptions.",
            [2, 3, 5, 6, 7],
            (
                "Confidence",
                "No reliable geometry → single view|No direct evidence → mark unknown",
                "Coverage does not establish absence|Record the observation state",
            ),
        ),
    ]:
        yield "architecture/" + key, draw(
            title, hint, [rows[i] for i in indices] + [extra]
        )


if __name__ == "__main__":
    for pair in [*charts(), *diagrams()]:
        output(*pair)
