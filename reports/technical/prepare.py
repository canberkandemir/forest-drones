"""Generate the private build inputs from tracked measurements and reviewed illustrations."""

from pathlib import Path
import csv, hashlib, json, re, shutil, sys
from decimal import Decimal, ROUND_HALF_UP


root = Path(__file__).resolve().parents[2]
w = Path(sys.argv[1]).resolve()
external = Path(sys.argv[2]).resolve()
if w.is_relative_to(root):
    raise ValueError("The internal build must be outside the repository")
(w / "figures").mkdir(parents=True, exist_ok=True)
p = root / "docs/report_preparation"
b = root / "docs/benchmarks"
f = b / "final_selection_20261213"
a = root / "assets/showcase"


def rows(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def rd(name):
    return rows(p / (name + ".csv"))


def write(file, s):
    path = w / file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(s.strip() + "\n")


def esc(s):
    s = (
        str(s)
        .replace("->", " to ")
        .replace("_", " ")
        .replace(";", ",")
        .replace("→", " to ")
        .replace("−", "–")
    )
    for x in "&%#$":
        s = s.replace(x, "\\" + x)
    return (
        s.replace("≥", r"$\geq$")
        .replace("≤", r"$\leq$")
        .replace("×", r"$\times$")
        .replace("≈", r"$\simeq$")
        .replace("²", r"$^2$")
    )


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def emit(file, records):
    with (w / file).open("w", newline="") as stream:
        wr = csv.DictWriter(stream, fieldnames=records[0])
        wr.writeheader()
        wr.writerows(records)


assets = []


def register(tag, kind, cap, source):
    assets.append(dict(label=tag, kind=kind, caption=cap, source=str(source)))


def fig(tag, path, cap, width="1"):
    source = a / path if isinstance(path, str) else path
    name = tag + source.suffix
    shutil.copyfile(source, w / "figures" / name)
    register(
        tag,
        "figure",
        cap,
        str(
            source.relative_to(root)
            if source.is_relative_to(root)
            else source.relative_to(external)
        )
        + " "
        + sha(source),
    )
    write(
        "figures/" + tag + ".tex",
        r"\begin{figure}[htbp]\centering\includegraphics[width="
        + width
        + r"\linewidth,height=.53\textheight,keepaspectratio]{figures/"
        + name
        + r"}\caption["
        + esc(
            cap.split(". ")[0] if ". " in cap and len(cap.split(". ")[0]) > 26 else cap
        )
        + "]{"
        + esc(cap)
        + r"}\label{fig:"
        + tag
        + r"}\end{figure}",
    )


shutil.copyfile(a / "hero/canopy.jpg", w / "figures/hero.jpg")
register(
    "cover",
    "cover",
    "Separate O3, O2 and O3 observations",
    "assets/showcase/hero/canopy.jpg",
)
for entry in [
    (
        "rgb",
        "architecture/rgb.png",
        "RGB alternatives. The optional selective rule operates on predictions from two trained detectors.",
    ),
    (
        "thermal",
        "architecture/thermal.png",
        "Thermal readout. Dense probabilities and direct regression have distinct output contracts.",
    ),
    (
        "visibility",
        "rgb/visibility.png",
        "ForestPersons RGB holdout. Recall at IoU 0.50 by annotated visibility, with person counts.",
    ),
    (
        "pose",
        "rgb/pose.png",
        "ForestPersons RGB holdout. The pooled result gives most weight to seated people.",
    ),
    (
        "items",
        "benchmarks/belongings.png",
        "ForestBelongings. YOLO candidate overlaps by object class, before review of person identity.",
    ),
    (
        "ir",
        "thermal/overlap.png",
        "Thermal validation. Changing the overlap requirement changes which errors count as misses.",
    ),
    (
        "aos",
        "aos/observations.jpg",
        "Real O3. Registered RGB, thermal reference, a 3.5 m radius reconstruction and independent 5.5 m box consensus. Green marks annotations.",
    ),
    (
        "boxes",
        "fusion/boxes.jpg",
        "Real O3. Cyan shows RGB detections. Red shows thermal consensus and gold the subsequent coordinate adjustment.",
    ),
    (
        "fusion",
        "fusion/tradeoffs.png",
        "Real AOS. Scene means for recall and alarms alongside pooled AP. The dashed line marks the budget.",
    ),
    (
        "ghosts",
        "simulation/ghosts.jpg",
        "One simulated moving scene. Dashed detections span different positions during a sweep. Green rectangles mark reference targets.",
    ),
    (
        "tiles",
        "simulation/tiles.png",
        "Simulated small targets. Dashed line at the common false-positive allowance.",
    ),
    (
        "system",
        "architecture/system.png",
        "Input-dependent architecture. A row describes a choice or transformation. Standalone branches can terminate before registration.",
    ),
    (
        "recall",
        "architecture/recall.png",
        "Recall route for calibrated static pairs. Thermal consensus anchors the decision.",
    ),
    (
        "local",
        "architecture/localization.png",
        "Localization route. Registration affects each box before support is counted.",
    ),
    (
        "motion",
        "architecture/moving.png",
        "Temporal branches. A predicted state in a gap has a different evidential status from a measurement.",
    ),
    (
        "routing",
        "architecture/routing.png",
        "Fallback decisions. Discarding invalid geometry changes the admissible output.",
    ),
]:
    fig(*entry)
for tag, glob, caption in [
    (
        "forest",
        "mr29*/visualizations/01*png",
        "Synthetic paired views across increasing nominal occlusion. Boxes mark simulated people. Intensities represent a rendering model.",
    ),
    (
        "blind",
        "mr29*/visualizations/08*png",
        "Simulated dense canopy. From left, projected support, unobstructed rays, blind cells and image-derived risk. A projected footprint can contain no clear ray.",
    ),
    (
        "formation",
        "mr30*/visualizations/01*png",
        "Simulated camera centers and reference origin for five spatial layouts. Each point denotes a viewpoint.",
    ),
    (
        "tracks",
        "mr30*/visualizations/03*png",
        "Synthetic tracks. Straight and turning trajectories at left and observed association measures at right.",
    ),
]:
    fig(tag, next((external / "outputs").glob(glob)), caption)


def row(v):
    return " & ".join(map(esc, v)) + r"\\" + "\n"


def table(tag, caption, headers, data, src, spec=None):
    register(tag, "table", caption, src)
    write(
        "tables/" + tag + ".tex",
        r"\begin{table}[htbp]\small\centering\caption{"
        + esc(caption)
        + r"}\label{tab:"
        + tag
        + r"}\setlength{\tabcolsep}{4pt}\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}"
        + (spec or "l" + "r" * (len(headers) - 1))
        + r"@{}}\toprule "
        + row(headers)
        + r"\midrule "
        + "".join(map(row, data))
        + r"\bottomrule\end{tabular*}\end{table}",
    )


def long(tag, cap, spec, headers, data, src):
    register(tag, "table", cap, src)
    h = r"\toprule " + row(headers) + r"\midrule "
    write(
        "tables/" + tag + ".tex",
        r"{\small\setlength{\tabcolsep}{4pt}\begin{longtable}{@{}"
        + spec
        + r"@{}}\caption["
        + esc(
            cap.split(". ")[0] if ". " in cap and len(cap.split(". ")[0]) > 26 else cap
        )
        + "]{"
        + esc(cap)
        + r"}\label{tab:"
        + tag
        + r"}\\"
        + h
        + r"\endfirsthead "
        + h
        + r"\endhead\bottomrule\endfoot "
        + "".join(map(row, data))
        + r"\end{longtable}}",
    )


def num(v):
    return (
        str(Decimal(v).quantize(Decimal(".0001"), rounding=ROUND_HALF_UP)) if v else "—"
    )


metrics = rd("report_ready_metrics")
assert len(metrics) == 49
for m in metrics:
    source = root / m["source"]
    assert sha(source) == m["sha256"]
    orig = rows(source)[int(m["row"]) - 2]
    for field in list(m)[19:]:
        if m[field]:
            assert Decimal(
                {k.lower(): v for k, v in orig.items()}[field.lower()]
            ) == Decimal(m[field]), (m["result_id"], field)
sel = {r["id"]: r for r in rows(f / "final_model_selection.csv")}


def selected(tag, cap, keys, names, fields):
    fields = fields.split()
    table(
        tag,
        cap,
        ["Model"] + fields,
        [
            [label] + [num(sel[key][v]) for v in fields]
            for key, label in zip(keys.split(), names)
        ],
        "final_model_selection.csv " + keys,
    )


selected(
    "rgb",
    "ForestPersons holdout1200. The last line uses the archived independent1200 selective evaluation. FP50 is per image.",
    "rgb rgb_frozen rgb_lora selective",
    ["YOLO11s", "Frozen Full-MVR", "LoRA Full-MVR", "Selective rule B"],
    "R50 AP50 AP75 FP50",
)
selected(
    "ir",
    "ForestPersonsIR validation, 600 images. Training size follows the method. Alarms use the matching criterion in the column heading.",
    "thermal_compact thermal_lora1000 thermal_yolo thermal_quiet thermal box pseudo",
    [
        "Frozen 1000",
        "LoRA 1000",
        "YOLO 1000",
        "Frozen 3000",
        "LoRA 3000",
        "Box mask 400",
        "Pseudo mask 400",
    ],
    "R25 R50 AP50 AP75 FP25 FP50",
)
selected(
    "fusion",
    "Real AOS. R25, R50 and FP25 are scene means. AP and FROC use pooled rankings. FROC is sampled at 0.425 FP per reference.",
    "single geometry rescue weighted localize",
    ["Single thermal", "Consensus", "RGB rescue", "Tolerant WBF", "Refine first"],
    "R25 R50 AP50 FROC25 FROC50 FP25",
)
selected(
    "swarm",
    "Synthetic motion, six matched worlds and 18 targets. The synchronized alternatives use the same observation budget.",
    "sequential sync sync_rescue sync_weighted sync_localize",
    [
        "Sequential thermal",
        "Synchronized thermal",
        "Synchronized rescue",
        "Synchronized WBF",
        "Synchronized refinement",
    ],
    "R25 R50 AP50 FP25",
)
g = next(b.glob("mr28*/mr28_unimodal_baselines.csv"))
table(
    "geometry",
    "Real AOS, fixed 16-view geometry. Ranked recall at IoU 0.25 and 0.425 FP per reference.",
    ["Thermal source", "FROC25"],
    [
        [s, num(rows(g)[k - 2]["FROC25_0425"])]
        for s, k in zip(
            ["YOLO11s", "Frozen Full-MVR", "LoRA Full-MVR", "Dino U-Net pseudo mask"],
            [12, 14, 16, 18],
        )
    ],
    g.name + " rows 12,14,16,18",
)


def subset(tag, cap, idx, names, fields, heads):
    table(
        tag,
        cap,
        ["Method"] + heads.split(),
        [
            [name] + [num(metrics[i - 1][x]) for x in fields.split()]
            for i, name in zip(idx, names)
        ],
        " ".join(metrics[i - 1]["result_id"] for i in idx),
    )


subset(
    "track",
    "Two synthetic ten-frame episodes. Means refer to observed outputs. HOTA uses one matching threshold.",
    range(36, 41),
    [
        "Sequential control",
        "Synchronized control",
        "Thermal + Kalman",
        "Rescue + association",
        "Single thermal + association",
    ],
    "obs_MOTA obs_IDF1 obs_HOTA obs_IDSW obs_FP_frame",
    "MOTA IDF1 HOTA Switches FP/frame",
)
subset(
    "raw",
    "Real AOS, paired raw branch. Single-view comparison with its own preprocessing and scoring. Ranked FROC uses the common budget.",
    range(18, 22),
    ["Thermal", "Strict agreement", "RGB primary", "Thermal primary"],
    "LOSO_R25 AP50 FROC25_0425",
    "R25 AP50 FROC25",
)
subset(
    "depth",
    "Real O6 perturbation, five references with 22 labels. Nominal and biased depths are paired.",
    range(41, 44),
    ["Thermal, nominal", "Thermal, depth reduced 10%", "Refine first, nominal"],
    "R25 AP50 FP25",
    "R25 AP50 FP25",
)
subset(
    "transfer",
    "Independent transfer pilots. Compare models within each pair only. Recall and alarms use source decision settings.",
    range(44, 48),
    ["Mountain / YOLO", "Mountain / LoRA", "Integral / YOLO", "Integral / LoRA"],
    "AP50 AP75 recall false_positives_per_image",
    "AP50 AP75 Recall FP/image",
)


def extra(tag, pattern, cap, keys, limit):
    path = next(b.glob(pattern))
    data = rows(path)[:limit]
    table(
        tag,
        cap,
        ["Training set"] + keys.split(),
        [
            [r.get("training_images", r.get("model", ""))]
            + [num(r[k]) for k in keys.split()]
            for r in data
        ],
        path.name,
    )


extra(
    "scale",
    "phase13_few*.csv",
    "Frozen RGB Full-MVR, historical single-seed label-budget sweep. Training size counts images.",
    "AP AP50 AP75 recall",
    5,
)
extra(
    "shift",
    "phase6_ther*.csv",
    "Historical locked thermal sequence evaluation, 1,376 frames and 1,577 labels. No tuning on this set.",
    "AP50 AP75 recall fp_per_image",
    2,
)


def col(cm):
    return r">{\raggedright\arraybackslash}p{" + str(cm) + "cm}"


def fields(rs, keys):
    return [[r[k] for k in keys.split()] for r in rs]


def catalog(tag, caption, widths, headers, name, keys, data=None):
    rs = rows(f / (name + ".csv")) if name.startswith("final_") else rd(name)
    long(
        tag,
        caption,
        "".join(map(col, widths)),
        headers.split(),
        fields(rs, keys) if data is None else data,
        name + ".csv",
    )


catalog(
    "terms",
    "Technical abbreviations and metric symbols.",
    [3, 12],
    "Symbol Meaning",
    "terminology_dictionary",
    "term meaning",
)
catalog(
    "objectives",
    "Original objectives and scope. Evaluated means investigated, regardless of outcome.",
    [1, 6, 3, 5],
    "ID Objective Status Boundary",
    "research_objective_fulfillment",
    "id objective status limit",
)
catalog(
    "profiles",
    "Spaces in keys correspond to underscores in profile filenames.",
    [3.4, 6.6, 2.7, 2.2],
    "Key Implementation Role Weights",
    "final_pipeline_profiles",
    "id method status checkpoint_keys",
)
catalog(
    "routes",
    "Input conditions and alternatives. A fallback still requires valid inputs.",
    [4, 3, 5, 2.8],
    "Condition Route Prerequisite Alternative",
    "final_pipeline_routing",
    "condition profile prerequisite alternative",
)
catalog(
    "weights",
    "Verified local checkpoints. Check full hashes before loading.",
    [1.3, 6.4, 4.1, 3],
    "Key Artifact Source SHA-256",
    "final_checkpoint_manifest",
    "",
    [
        [r["key"], r["identifier"], r["training_set"], r["sha256"][:12]]
        for r in rows(f / "final_checkpoint_manifest.csv")
    ],
)
history = rd("complete_research_history")


def clean(s):
    return (
        re.sub(r"\b20\d\d[-_]\d\d[-_]\d\d\b", "", s)
        .replace("/", " / ")
        .replace("+", " + ")
        .replace(chr(96), "")
        .replace("~", "about ")
        .replace("^", " to power ")
    )


catalog(
    "history",
    "Historical activity index. E keys resolve to registry rows. Status describes the recorded activity, including preparation and audits.",
    [1.25, 1, 9.1, 3.5],
    "Key Ch. Activity Status",
    "complete_research_history",
    "",
    [
        [
            r["id"],
            r["chapter"] if r["chapter"] != "29" else "App.",
            clean(r["activity"]),
            clean(r["status"]),
        ]
        for r in sorted(history, key=lambda r: int(r["chapter"]))
    ],
)
negative = rd("negative_results_evidence_mapping")
catalog(
    "neg",
    "Negative results and restrictions. Several records concern the same investigation. Cross-reference the E key before inferring an experimental failure.",
    [1.2, 8.7, 3.4, 1.5],
    "Key Investigation Classification Record",
    "negative_results_evidence_mapping",
    "",
    [
        [
            r["id"],
            clean(r["method"]),
            r["classification"],
            r["evidence"] if r["evidence"].startswith("E") else "N file",
        ]
        for r in negative
    ],
)
catalog(
    "gaps",
    "Open questions and limits on inference. The first eleven entries concern source identity or attribution.",
    [1.3, 5.3, 8.3],
    "Key Area Gap",
    "missing_evidence_register",
    "id affected gap",
)
catalog(
    "groups",
    "Comparison boundaries. IDs identify evidence groups in the companion data.",
    [1.2, 5.3, 8.5],
    "ID Comparison Restriction",
    "report_comparability_groups",
    "id title restriction",
)
catalog(
    "claims",
    "Admissible conclusions, linked to the source rows in the companion manifest.",
    [1.3, 9.2, 4.3],
    "ID Observation Confidence",
    "scientific_claims_ledger",
    "",
    fields(rd("scientific_claims_ledger")[:25], "id wording confidence"),
)
# Each sequence expands the corresponding reviewed specification in algorithm_inventory.csv.
steps = [
    "Decode the input as RGB|Record the resize and padding transform for the checkpoint|Apply the matching channel normalization|Evaluate the selected backbone and head|Decode scored boxes and suppress duplicates|Invert the transform and clip to the original frame",
    "For raw AOS, clip to the recorded scene percentiles|Normalize and resize under the thermal checkpoint contract|Replicate channels for the selected network|For direct FCOS, decode the regression outputs|For the decoder, retain the FP32 sigmoid field in source coordinates",
    "For each clipped training box, extract its thermal crop|Compare central intensity with the border to select polarity|Apply the crop threshold when size and contrast permit|Use an ellipse for degenerate crops or inadmissible fill|Combine all foreground regions by pixelwise union",
    "Apply the profile cutoff to the probability field|Label connected foreground regions|Discard regions failing the configured area gate|For each surviving component, compute extent and aggregate score|Invert the spatial transform",
    "Filter each source list at its configured score floor|Project eligible boxes to the reference under the fitted plane|Group boxes using the spatial association gates|Count distinct contributing views in each cluster|Discard unsupported clusters unless the rescue condition holds|Aggregate coordinates and scores using the selected weights",
    "Associate eligible RGB boxes with thermal consensus detections|For matches, update position and increase the score within its headroom|Keep unmatched thermal detections|Admit eligible unmatched RGB candidates at reduced confidence|Suppress duplicates in the reference frame",
    "Gate candidate pairs by overlap or center separation|Combine each matched coordinate using reliability weights|Enforce the weighted confidence floor on matched detections|Scale the scores of eligible unmatched boxes|Apply nonmaximum suppression",
    "Filter thermal and RGB predictions separately in each view|For each admissible pair, interpolate box coordinates|Retain the original thermal score for the refined location|Project per-view outputs and apply geometric consensus",
    "Select the externally specified grid and overlap|Record the origin of each crop and compute its predictions|For dense outputs, normalize the weighted sum by window coverage|For boxes, undo tile offsets and merge duplicates|Pass the restored full-frame result to the selected fusion branch",
    "Compute each candidate footprint in reference coordinates|Evaluate eligible coverage and baseline diversity under the policy|Select poses within the prescribed budget|Only after selection, evaluate the clear-ray oracle in simulation",
    "Assign each camera position a drone and acquisition round|Apply the specified clock perturbation and clip negative times|Evaluate each trajectory at the resulting exposure time|Render paired observations of the shared world|Retain reference-time labels separately for scoring",
    "Predict active states at the incoming timestamp|Form feasible assignment costs within the spatial gate|Associate measurements and update matched states|For the two-pass variant, consider eligible low-score matches|Expire stale tracks and mark extrapolated positions separately",
    "Compute one-sided thermal departures in each view|Normalize responses by the configured upper quantile|Warp the score and validity field into the reference|Divide accumulated evidence by valid support|Extract components at the calibrated operating point",
    "Reject automatic output if measurement or calibration is invalid|Filter the route matrix by sensor and geometry prerequisites|Select the motion and objective branch among eligible profiles|If a prerequisite fails, check the fallback independently|Preserve observation status and require independent validation",
    "Select the scheduled views and reference time|For refine-first, adjust matched coordinates in each view|Project thermal candidates and aggregate geometric support|For downstream fusion, combine with the registered RGB product|Match at the reference instant and classify residuals separately",
]
for i, r in enumerate(rd("algorithm_inventory"), 1):
    assert r["id"] == f"A{i:02d}"
    lines = r"\State \textbf{Input} " + esc(r["inputs"]) + "\n"
    for s in steps[i - 1].split("|"):
        lines += r"\State " + esc(s[0].upper() + s[1:]) + "\n"
    lines += r"\State \Return " + esc(r["outputs"])
    write(
        "alg%d.tex" % i,
        r"\begin{algorithm}[htbp]\small\caption{"
        + esc(r["method"])
        + r"}\label{alg:"
        + str(i)
        + r"}\begin{algorithmic}[1]"
        + lines
        + r"\end{algorithmic}\textit{Settings.} "
        + esc(r["parameters"])
        + r".\quad \textit{Failure mode.} "
        + esc(r["failure"])
        + r".\end{algorithm}",
    )
equations = r"""
z_i=x_i E+p_i
A=\operatorname{softmax}(QK^\top/\sqrt d)V
F_\ell=\operatorname{reshape}(\mathrm{tokens}_\ell,H,W,C)
N=\operatorname{concat}_\ell P_\ell(F_\ell),\quad Y=\operatorname{norm}(F_{\rm last}+g(N,f(N),c(N)))
y=W_0 x+b+(\alpha/r)BA\operatorname{dropout}(x)
s=\sqrt{\sigma(a)\sigma(c)}
B=(x-l,y-t,x+r,y+b)
c^*=\sqrt{\frac{\min(l,r)\min(t,b)}{\max(l,r)\max(t,b)}}
L_{\rm cls}=\operatorname{mean}\left[\alpha_t(1-p_t)^\gamma\operatorname{BCE}(a,y)\right]
L=L_{\rm cls}+\lambda\operatorname{mean}_{+}[-\log \operatorname{IoU}]+\operatorname{BCE}_{\rm ctr}
\operatorname{IoU}(A,B)=|A\cap B|/|A\cup B|
\operatorname{keep}(j)\iff \forall i\in S,\quad\operatorname{IoU}(B_i,B_j)\leq\tau
D_\ell=\operatorname{decode}_\ell(\operatorname{up}(D_{\rm next}),F_\ell)
M(u)=\max_i \mathbf{1}[u\in B_i]
M_B(u)=\mathbf{1}[s(I(u)-\tau)\geq0]
p(u)=\sigma(z(u))
L_{\rm seg}=a\operatorname{BCE}+b\operatorname{mean}\left[1-\frac{2\sum pM+\epsilon}{\sum p+\sum M+\epsilon}\right]
L=L_{\rm det}+\lambda L_{\rm seg}
B=\operatorname{extent}(C),\qquad s=\operatorname{aggregate}_{u\in C}p(u)
d=(x-\mu)^\top\Sigma_{\rm reg}^{-1}(x-\mu)
a(x)=1-\max_{b\in\mathcal B} x^\top b
d=\frac{\max(I-\mu,0)^2}{\max(v+\epsilon,10^{-12})}
A=\frac{\sum_i m_i W_i(d_i)}{\max(1,\sum_i m_i)}
u\sim K(RX+t),\qquad K=\begin{pmatrix}f_x&0&c_x\\0&f_y&c_y\\0&0&1\end{pmatrix}
C=-R^\top t
R=R_sR_r^\top,\qquad t=t_s-Rt_r
q=K^{-1}u,\qquad X=\frac{d_0q}{n^\top q}
H=K\left(R+\frac{tn^\top}{d_0}\right)K^{-1}
e=fB\left|1/Z-1/Z_0\right|
B=\frac{\sum_i w_i B_i}{\max(\sum_i w_i,10^{-8})}
u'\sim Hu
q=\sigma(\operatorname{clip}(a\operatorname{logit}(p)+b,-30,30))
s=p+(1-w)(1-p)r,\qquad s_{\rm RGB}=(1-w/2)r
B=(aT+bR)/(a+b)
B=\lambda T+(1-\lambda)R
P(\rho,\theta)=\iint I(x,y)\delta(\rho-x\cos\theta-y\sin\theta)\,dx\,dy
\Delta X=v\Delta t
t=\max(0,t_0+\epsilon)
x^-=Fx,\qquad x^+=x^-+K(z-Hx^-)
c=d/\max(g,1),\qquad d\leq g
P=\frac{TP}{TP+FP},\qquad R=\frac{TP}{TP+FN}
\operatorname{AP}_t=\frac{1}{101}\sum_{j=0}^{100}\max_{r\geq j/100}P_t(r)
f=FP/N,\qquad\operatorname{FROC}_t(b)=\max_{f\leq b}R_t
\bar R=\frac1S\sum_{s=1}^S R_s(\tau_{-s})
A=\operatorname{trapz}(\mathrm{TPR},\mathrm{FPR})
\operatorname{IDF1}=2I/(2I+J+K)
\operatorname{HOTA}=\sqrt{\operatorname{DetA}\operatorname{AssA}}
\Delta^*=\operatorname{mean}_i\delta_{s_i},\qquad CI=[Q_{2.5}(\Delta^*),Q_{97.5}(\Delta^*)]
""".strip().splitlines()
assert len(equations) == len(rd("mathematical_formulation_inventory")) == 48
for i, s in enumerate(equations, 1):
    write(
        "eq%d.tex" % i,
        r"\begin{equation}\label{eq:" + str(i) + "}" + s + r"\end{equation}",
    )
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.labelcolor": "#133447",
    }
)


def plot(tag, cap, src):
    plt.tight_layout()
    path = w / "figures" / (tag + ".pdf")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    write(
        "figures/" + tag + ".tex",
        r"\begin{figure}[htbp]\centering\includegraphics[width=.98\linewidth]{figures/"
        + tag
        + r".pdf}\caption["
        + esc(
            cap.split(". ")[0] if ". " in cap and len(cap.split(". ")[0]) > 26 else cap
        )
        + "]{"
        + esc(cap)
        + r"}\label{fig:"
        + tag
        + r"}\end{figure}",
    )
    register(tag, "figure", cap, src)


def series(pattern, test, x, xlab, pairs, tag, cap):
    path = next(b.glob(pattern))
    sub = [r for r in rows(path) if test(r)]
    plt.figure(figsize=(7, 2.85))
    for (y, lab), color, m in zip(
        pairs, ["#007969", "#C55114", "#275197"], ["o", "s", "^"]
    ):
        plt.plot(
            [float(r[x]) for r in sub],
            [float(r[y]) for r in sub],
            marker=m,
            color=color,
            label=lab,
        )
    plt.ylim(-0.03, 1.05)
    plt.xlabel(xlab)
    plt.grid(axis="y", alpha=0.25)
    plt.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3, frameon=False)
    plot(tag, cap, path.name)


series(
    "mr28*/mr28_view_count*.csv",
    lambda r: r["pipeline"] == "D_exact_mr25_thermal",
    "k_views",
    "Selected camera positions",
    [("LOSO_R25", "Scene recall"), ("FROC25_0425", "FROC25"), ("AP50", "AP50")],
    "views",
    "Real AOS, baseline-diverse thermal subsets. The one-view subset has its own selection rule. Lines connect measured settings.",
)
series(
    "mr29*/mr29_occlusion*.csv",
    lambda r: r["system"] == "F_mv_mm_max_recall",
    "occ_nominal",
    "Nominal occlusion fraction",
    [
        ("target_ray_occ", "Blocked target rays"),
        ("R25", "Rescue R25"),
        ("AP50", "AP50"),
    ],
    "occ",
    "Simulated occlusion, three scenes per setting. Ray blockage depends on target location within the canopy.",
)
plt.figure(figsize=(7, 3.2))
for k, label, offset in [
    ("single", "Single", (6, 0)),
    ("geometry", "Consensus", (-74, -8)),
    ("rescue", "Rescue", (-55, 1)),
    ("weighted", "WBF", (-15, 6)),
    ("localize", "Refine first", (5, -4)),
]:
    xy = float(sel[k]["FP25"]), float(sel[k]["R25"])
    plt.scatter(
        *xy, color="#C55114" if k in ["single", "geometry"] else "#007969", s=45
    )
    plt.annotate(label, xy, xytext=offset, textcoords="offset points")
plt.xlim(0.275, 0.54)
plt.ylim(0.80, 1.01)
plt.axvline(0.425, ls="--", color="#743B67")
plt.xlabel("Mean false positives per positive reference at IoU 0.25")
plt.ylabel("Mean scene recall")
plt.grid(alpha=0.22)
plot(
    "frontier",
    "Real AOS, six positive folds. Each point is a frozen decision rule. The dashed line marks 0.425 FP per reference.",
    "final_model_selection.csv single geometry rescue weighted localize",
)
table(
    "samples",
    "Analysis units for the principal evaluations. A repeated person may generate several labels.",
    ["Collection", "Evaluation unit", "Qualification"],
    [
        ["ForestPersons", "1,200 images", "1,461 boxes"],
        ["ForestPersonsIR", "600 frames", "600 boxes"],
        ["ForestBelongings", "4,486 frames", "Sparse person labels"],
        ["Raw AOS", "30 positive references", "192 repeated labels"],
        ["Empty AOS", "10 references", "Two forest scenes"],
        ["Moving simulation", "6 paired worlds", "18 target instances"],
    ],
    "report_ready_metrics.csv + phase10b_forestbelongings_evaluation_20261118.json",
)
table(
    "pairs",
    "ForestPersons holdout. Paired AP50 differences in percentage points with historical 95% bootstrap intervals over 50 folders.",
    ["Contrast", "Difference", "Lower", "Upper"],
    [
        ["YOLO minus frozen", "8.941", "4.511", "13.347"],
        ["YOLO minus LoRA", "8.283", "3.703", "13.181"],
        ["LoRA minus frozen", "0.658", "–0.500", "1.717"],
    ],
    "scientific_claims_ledger.csv C01 C02 uncertainty",
)
table(
    "errors",
    "ForestPersons RGB validation. Matched head and loss studies, each relative to the shared reference within its own study.",
    ["Variant", "AP"],
    [
        ["Shared", "0.3427"],
        ["Decoupled", "0.3535"],
        ["Generalized IoU", "0.3487"],
        ["Complete IoU", "0.3365"],
        ["Central four locations", "0.3223"],
        ["Predicted overlap target", "0.3613"],
    ],
    "negative_results_evidence_mapping.csv shared/decoupled, SmoothL1, central-top4 and predicted-IoU",
)
table(
    "scenes",
    "Real AOS. Scene-level counterexamples using the same reference images. Values are recalls at the indicated IoU.",
    ["Scene", "Metric", "Thermal", "Variant", "With RGB"],
    [
        [
            sc,
            key,
            num(
                next(
                    r[key]
                    for r in rows(g.parent / "mr28_scene_breakdown.csv")
                    if r["scene"] == sc and r["pipeline_id"] == "D_exact_mr25"
                )
            ),
            name,
            num(
                next(
                    r[key]
                    for r in rows(g.parent / "mr28_scene_breakdown.csv")
                    if r["scene"] == sc and r["pipeline_id"] == k
                )
            ),
        ]
        for sc, key, k, name in [
            ("O5", "R25", "F_P2b_wbf_align_tol", "WBF"),
            ("O3", "R50", "F_P1_mm_then_mv_loc", "Refine first"),
            ("O3", "R50", "F_P2b_loc_refine", "Refine last"),
            ("O2", "R25", "F_P1_mm_then_mv_loc", "Refine first"),
        ]
    ],
    "mr28_scene_breakdown.csv",
)
table(
    "alarm",
    "Real AOS. Fold-averaged false positives per empty reference, reported separately from the positive scenes.",
    ["Method", "Empty FP"],
    [
        [label, num(r["empty_FP_at_sel_thr"])]
        for label, r in zip(
            ["Thermal frame", "Consensus", "Rescue", "WBF", "Refine first"],
            metrics[12:17],
        )
    ],
    "mr28_pipeline_comparison.csv empty_FP_at_sel_thr",
)
subset(
    "tile",
    "Simulated wide-field or high-altitude scenes, 27 targets in nine worlds.",
    range(22, 26),
    ["Full rescue", "Tiled rescue", "Full thermal", "Tiled thermal"],
    "R25 AP50 FP25",
    "R25 AP50 FP25",
)
# The five exported budgets are measured samples, not an interpolated curve.
pr = next(b.glob("mr24_sar_all_families*.csv"))
fig0, axs = plt.subplots(1, 2, figsize=(7.1, 3.3), sharey=True)
for ax, t in zip(axs, [25, 50]):
    for r, lab, colr, style in zip(
        rows(pr)[:3],
        ["YOLO", "Frozen", "LoRA"],
        ["#1265AC", "#AA5319", "#007969"],
        ["o", "s", "^"],
    ):
        ax.scatter(
            [0.15, 0.25, 0.3, 0.35, 0.425],
            [float(r[f"FROC{t}_0{v}"]) for v in ["15", "25", "30", "35", "425"]],
            label=lab,
            color=colr,
            marker=style,
        )
    ax.set_title("IoU %.2f" % (t / 100))
    ax.set_xlabel("FP allowance per image")
    ax.grid(alpha=0.22)
    ax.set_ylim(0.6, 0.98)
axs[0].set_ylabel("Ranked recall")
axs[0].legend(frameon=False, fontsize=8)
plot(
    "froc",
    "ForestPersons RGB holdout, sampled ranked recall. Only the five archived budgets are plotted. The two panels share a vertical scale.",
    pr.name + " rows 2–4",
)
plt.figure(figsize=(7, 3.3))
for j, x in enumerate([1, 4, 7]):
    plt.scatter(x, 3.65, marker="v", color="#173C57", s=90)
    plt.text(x, 4.0, "View " + str(j + 1), ha="center")
    plt.plot(
        [x, 4],
        [3.55, 0.55],
        lw=2,
        c=("#07836A" if j != 1 else "#AD4529"),
        ls="-" if j != 1 else "--",
    )
plt.fill_between([3.5, 4.5], 1.9, 2.4, color="#B1C99D")
plt.text(4.65, 2.15, "Opaque branch", va="center")
plt.scatter(4, 0.55, color="#076957", s=60)
plt.axhline(0.55, color="#245174", lw=1)
plt.text(0.1, 0.75, "Focus plane")
plt.text(4, 0.06, "Target", ha="center")
plt.xlim(0, 8)
plt.ylim(-0.2, 4.5)
plt.axis("off")
plot(
    "rays",
    "Geometric illustration in a vertical section. The middle ray is blocked. The outer rays can sample the target. Positions are schematic.",
    "Original diagram from plane intersection, M27",
)
table(
    "budget",
    "Partition-clean RGB comparison at 400 images. The interrupted arm has no final evaluation.",
    ["Arm", "Epochs", "Exposures", "AP", "AP50", "R50"],
    [
        [
            k,
            r["epochs"],
            r["image_exposures"],
            num(r["AP"]),
            num(r["AP50"]),
            num(r["recall"]),
        ]
        for k, r in zip(
            ["Frozen", "YOLO11s", "LoRA"], rows(next(b.glob("phase16a16*.csv")))[:3]
        )
    ],
    "phase16a16_few_shot_completion_20261208.csv rows 2–4",
)
from collections import Counter

for name, source, key, head in [
    (
        "plan",
        "research_objective_fulfillment",
        "status",
        "Coverage of the original work plan. The unit is a decomposed objective.",
    ),
    (
        "decisions",
        "negative_results_evidence_mapping",
        "classification",
        "Reasons for retaining a caution in the historical record. A single study may contribute more than one caution.",
    ),
]:
    table(
        name,
        head,
        ["Classification", "Records"],
        list(Counter(r[key] for r in rd(source)).items()),
        source + ".csv",
    )
cal = rows(f / "final_calibration_manifest.csv")
table(
    "sourcecut",
    "Source decision thresholds. These numbers apply to the conventional standalone evaluations only.",
    ["Profile", "Calibration images", "Matching IoU", "Score cutoff"],
    [
        [r["id"], 200 if i < 3 else 100, "0.50", r["threshold"]]
        for i, r in enumerate(cal[:11])
        if r["id"] != "selective"
    ],
    "final_calibration_manifest.csv threshold rows 2–12 except selective",
)
access = {r["key"]: r["access"] for r in rd("literature_to_evidence_mapping")}
table(
    "access",
    "Source inspection status recorded during the literature audit. Counts refer to unique keys.",
    ["Scope", "Records"],
    list(Counter(access.values()).items()),
    "literature_to_evidence_mapping.csv access by key",
)
series(
    "mr30*/mr30_synchronization_sensitivity.csv",
    lambda r: r["system"] == "thermal_mv",
    "sync_jitter_ms",
    "Timing jitter bound (ms)",
    [("FROC25_0425", "FROC25"), ("AP50", "AP50"), ("R25", "R25")],
    "jitter",
    "Simulated straight trajectories, thermal fusion. Each jitter bound changes exposure times without changing the nominal camera locations.",
)
motionfile = next(b.glob("mr30*/mr30_moving_person_analysis.csv"))
plt.figure(figsize=(7, 2.95))
for arm, label, color, marker in [
    ("seq_thermal_mv", "Sequential", "#BC5018", "s"),
    ("sync_thermal_swarm", "Synchronized", "#007762", "o"),
    ("motion_comp_dep_m1", "Estimated motion", "#254683", "^"),
]:
    data = [
        z for z in rows(motionfile) if z["trajectory"] == "straight" and z["arm"] == arm
    ]
    plt.plot(
        [float(z["speed_mps"]) for z in data],
        [float(z["FROC25_0425"]) for z in data],
        marker=marker,
        label=label,
        color=color,
    )
plt.xlabel("Target speed (m/s)")
plt.ylabel("FROC25 at 0.425 FP/image")
plt.ylim(-0.03, 1.05)
plt.grid(alpha=0.22)
plt.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3, frameon=False)
plot(
    "speed",
    "Simulated straight paths. The compensated arm uses estimated motion. Lines connect sampled speeds only.",
    motionfile.name,
)
emit("exhibits.csv", assets)
# Keep the evidence catalogue local. Raw images and model parameters are never copied.
claims = rd("scientific_claims_ledger")[:25]
for r in claims:
    m = [
        x
        for x in metrics
        if x["source"] == r["canonical"] and x["row"] in r["rows"].split()
    ]
    assert len(m) == len(r["rows"].split())
    r["protocol_rows"] = json.dumps(
        [
            {
                k: x[k]
                for k in (
                    "result_id",
                    "domain",
                    "sample",
                    "training",
                    "conditions",
                    "threshold",
                    "calibration",
                    "values",
                    "sha256",
                )
            }
            for x in m
        ],
        ensure_ascii=False,
    )
emit("claim_provenance.csv", claims)
for name in [
    "report_ready_metrics",
    "report_comparability_groups",
    "negative_results_evidence_mapping",
    "complete_research_history",
    "research_objective_fulfillment",
    "missing_evidence_register",
    "literature_to_evidence_mapping",
    "algorithm_inventory",
    "mathematical_formulation_inventory",
    "final_architecture_evidence_mapping",
]:
    shutil.copyfile(p / (name + ".csv"), w / (name + ".csv"))
for name in [
    "final_calibration_manifest",
    "final_checkpoint_manifest",
    "final_pipeline_routing",
    "final_pipeline_profiles",
    "final_reproducibility_manifest",
    "final_model_selection",
]:
    shutil.copyfile(f / (name + ".csv"), w / (name + ".csv"))
shutil.copyfile(
    root / "docs/showcase/asset_manifest.csv", w / "showcase_asset_manifest.csv"
)
# Additional numerical comparisons have distinct populations and calibration histories.
supplement = []


def evidence(ch, ds, sample, design, limits, pattern, locator):
    matches = sorted((root / "docs").glob(pattern))
    assert len(matches) == 1, pattern
    file = matches[0]
    supplement.append(
        dict(
            chapter=ch,
            dataset=ds,
            sample=sample,
            protocol_and_calibration=design,
            scope=limits,
            artifact=str(file.relative_to(root)),
            field_or_row=locator,
            sha256=sha(file),
        )
    )


evidence(
    4,
    "ForestPersonsIR",
    "400 / 100 / 600",
    "sequence split, calibration 056",
    "no scene independence beyond sequence IDs",
    "reports/forestpersons_ir_thermal_baseline*md",
    "Dataset preparation and validation rows 54–58, R50 and FP50",
)
evidence(
    7,
    "ForestPersons",
    "1461 labels",
    "holdout1200, calibration200, locked IoU50",
    "marginal slices",
    "benchmarks/phase11_pose*json",
    "rgb_holdout1200.recall_by_visibility and recall_by_pose",
)
evidence(
    7,
    "ForestPersons",
    "1461 labels",
    "paired holdout IoU50",
    "frozen complement only",
    "reports/phase16a17*md",
    "YOLO and frozen hit intersection",
)
evidence(
    7,
    "ForestBelongings",
    "4486 frames",
    "person IoU50 then item IoU30, fixed scores",
    "review candidates only",
    "benchmarks/phase10b*json",
    "evaluation.models, candidate_overlaps_by_class",
)
evidence(
    7,
    "ForestPersons",
    "1200 images",
    "calibration200, rule B, frozen",
    "external summary, no full ranked file",
    "benchmarks/final_selection*/final_model_selection.csv",
    "selective, see final_reproducibility_manifest.csv for external digest",
)
evidence(
    8,
    "ForestPersonsIR",
    "1577 labels",
    "independent sequences, 0.61 and 0.58",
    "historical locked readout only",
    "benchmarks/phase6_thermal*.csv",
    "rows 2–3 AP50 AP75 recall fp_per_image",
)
evidence(
    8,
    "ForestPersonsIR",
    "600 labels",
    "calibration100, IoU50",
    "training sizes differ",
    "benchmarks/phase5_thermal*.csv",
    "train_images=3000 false_negatives and threshold",
)
evidence(
    9,
    "ForestPersons",
    "nested budgets",
    "single seed, calibration200",
    "partial matrix",
    "benchmarks/phase13_few*.csv",
    "training_images and model_family, AP AP50 AP75 recall",
)
evidence(
    9,
    "ForestPersons",
    "400 training images",
    "partition-clean, calibration selected",
    "incomplete LoRA",
    "benchmarks/phase16a16*.csv",
    "clean_b400 rows 2–4",
)
evidence(
    9,
    "ForestPersons",
    "216 fresh images",
    "three seeds, calibration200",
    "paired interval includes zero",
    "reports/*vegetation_augmentation_confirmation*md",
    "mean vegetation minus control",
)
evidence(
    10,
    "ForestPersons",
    "749 annotations",
    "historical validation, calibration200",
    "assignment, quality and losses change individually",
    "report_preparation/negative_results_evidence_mapping.csv",
    "N043–N049 result and benchmark",
)
evidence(
    10,
    "ForestPersonsIR",
    "600 labels",
    "frozen 1000, source threshold 0.61",
    "candidate counts before and after suppression",
    "benchmarks/phase7_thermal*.csv",
    "row 2 raw_iou75 and post_nms_iou75",
)
evidence(
    12,
    "ForestBelongings",
    "214 images",
    "RX cutoff 0.50",
    "diagnostic only",
    "reports/mr13_final*md",
    "continuous hot thermal RX paragraph",
)
evidence(
    14,
    "AOS",
    "30 positive references",
    "common R=5.5 and 16 cameras, FROC25",
    "ranked only",
    "benchmarks/mr28*/mr28_unimodal_baselines.csv",
    "rows 12,14,16,18 FROC25_0425",
)
evidence(
    14,
    "AOS",
    "six folds",
    "baseline-diverse subsets, LOSO",
    "one view differs from reference",
    "benchmarks/mr28*/mr28_view_count_analysis.csv",
    "D_exact_mr25_thermal by k_views",
)
evidence(
    15,
    "WiSARD",
    "264 sample pairs",
    "lag and box audit",
    "sample only",
    "reports/mr03*md",
    "synchronization indexing",
)
evidence(
    15,
    "AOS raw",
    "30 positive references",
    "pair-specific gates, LOSO",
    "different preprocessing",
    "reports/mr07*md",
    "alignment-tolerant WBF and negative fusion results",
)
evidence(
    16,
    "AOS",
    "six folds",
    "LOSO with rounded fold values",
    "no rescue fold cutoffs",
    "benchmarks/mr28*/mr28_scene_breakdown.csv",
    "O2 O3 O5, D_exact_mr25 vs P1, P2b",
)
evidence(
    18,
    "POP",
    "542 development labels",
    "missing activation below 0.10",
    "development only",
    "reports/mr26b*md",
    "3x3 Hann stitching",
)
evidence(
    19,
    "synthetic forest",
    "102 worlds",
    "12 calibration / 90 evaluation",
    "simulator only",
    "reports/mr29*md",
    "geometry, environment, occlusion and sampling design",
)
evidence(
    20,
    "synthetic swarm",
    "6 moving worlds, 3 straight",
    "12 calibration worlds, locked synthetic profiles",
    "straight paths separate from all moving",
    "reports/mr30*md",
    "count and time, compensation, jitter, visibility, uncertainty, ghosts and paired interval",
)
evidence(
    21,
    "O6",
    "5 references, 22 labels",
    "fixed geometry stress, no retuning",
    "software proxy only",
    "reports/mr27b*md",
    "depth sweep, pose and intrinsics, registration, frame rate and image stress",
)
evidence(
    22,
    "Weitefeld",
    "200 frames",
    "source-locked zero-shot",
    "anomaly labels",
    "reports/weitefeld_cross*md",
    "full-frame rows",
)
evidence(
    22,
    "AOS integral and AIResQ",
    "Slice A and 2643 AIResQ labels",
    "source-locked transfer",
    "different datasets",
    "reports/mr13_final*md",
    "integral Slice A paragraph",
)
emit("supplementary_provenance.csv", supplement)
