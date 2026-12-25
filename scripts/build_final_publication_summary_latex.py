#!/usr/bin/env python3
"""Build & validate the minimalist 4-page monochrome LaTeX PDF: Benchmark Tables & Black-Box Architectures.

Reads every metric programmatically from verified repository CSV/JSON exports (Stages 11.1-11.12I,
anchor commit 33ddd6f, plus Stage 9 / MR-28 baselines).
  - Page 1: Single-model & distillation benchmark tables (RGB, IR, AOS Thermal MV).
  - Page 2: Fusion & ensemble benchmark tables + 6 selected operating profiles.
  - Page 3: Architecture diagrams 1-6 (sequential black-box flowcharts).
  - Page 4: Architecture diagrams 7-12 (sequential black-box flowcharts).
Zero references, zero citations, zero prose fluff, zero personal names.
Zero new training, zero new inference, zero protected TEST access, zero W&B runs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT_ROOT = Path("/Users/canberk/Desktop/LogXY")
DEFAULT_OUT_DIR = DEFAULT_ARTIFACT_ROOT / "outputs/final_publication_summary"
REPO_DOC_DIR = REPO_ROOT / "docs/publication/final_summary"

WORKBOOK_REL_MAP: dict[str, str] = {
    "116-sheet": "outputs/final_selection/LogXY_Benchmark_20261213_selection.xlsx",
    "Stage 11.2": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_2.xlsx",
    "Stage 11.3": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_3.xlsx",
    "Stage 11.4": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_4.xlsx",
    "Stage 11.5": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_5.xlsx",
    "Stage 11.6": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_6.xlsx",
    "Stage 11.7": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_7.xlsx",
    "Stage 11.8": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_8.xlsx",
    "Stage 11.9": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_9.xlsx",
    "Stage 11.10": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_10.xlsx",
    "Stage 11.12A": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12A.xlsx",
    "Stage 11.12B": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12B.xlsx",
    "Stage 11.12C": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12C.xlsx",
    "Stage 11.12D": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12D.xlsx",
    "Stage 11.12E": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12E.xlsx",
    "Stage 11.12F": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12F.xlsx",
    "Stage 11.12G": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12G.xlsx",
    "Stage 11.12H": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12H.xlsx",
    "Stage 11.12I": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12I.xlsx",
}

ANCHOR_SPECS = [
    ("Original ViT-S + Dino U-Net + consensus", "98.44", "55.13", "31.43", "0.3333"),
    ("SAT-distilled ViT-S + consensus", "93.75", "71.87", "61.11", "0.3333"),
    ("Original + distilled dual-decoder refinement", "98.44", "75.22", "57.73", "0.3333"),
    ("Original thermal + RGB LoRA FCOS WBF", "98.96", "73.31", "58.47", "0.4000"),
    ("Tri-branch thermal--RGB fusion", "98.44", "85.54", "71.26", "0.3667"),
    ("Distilled thermal + RGB pre-consensus fusion", "94.79", "87.34", "86.30", "0.4000"),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rcsv(rel: str) -> list[dict[str, str]]:
    with (REPO_ROOT / rel).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _idx(rel: str, key: str) -> dict[str, dict[str, str]]:
    return {r[key]: r for r in _rcsv(rel)}


def _pct(val: Any) -> str:
    if val is None or str(val).strip() in ("", "N/A", "nan", "None"):
        return "--"
    return f"{float(val) * 100:.2f}"


def _f4(val: Any) -> str:
    if val is None or str(val).strip() in ("", "N/A", "nan", "None"):
        return "--"
    return f"{float(val):.4f}"


def _f2(val: Any) -> str:
    if val is None or str(val).strip() in ("", "N/A", "nan", "None"):
        return "--"
    return f"{float(val):.2f}"


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.replace("\r\n", "\n"), encoding="utf-8")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})


def _verify_preservation(art_root: Path) -> dict[str, Any]:
    s12i = json.loads((REPO_ROOT / "docs/publication/stage_11_12i/stage_11_12i_summary.json").read_text(encoding="utf-8"))
    if not art_root.is_dir():
        return {"skipped": True, "reason": "artifact_root_absent"}
    wb_checked: dict[str, str] = {}
    for label, rel in WORKBOOK_REL_MAP.items():
        p = art_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing preserved workbook: {p}")
        dig = _sha256(p)
        exp = s12i["workbook_out_sha256"] if label == "Stage 11.12I" else s12i["preserved_workbooks_sha256"][label]
        if dig != exp:
            raise AssertionError(f"Workbook SHA mismatch for {label}: {dig} != {exp}")
        wb_checked[label] = dig
    bib_ir = len(re.findall(r"^@\w+\{[^,\s]+,", (REPO_ROOT / "docs/literature/references.bib").read_text(encoding="utf-8"), re.M))
    bib_pub = len(re.findall(r"^@\w+\{[^,\s]+,", (REPO_ROOT / "docs/publication/references.bib").read_text(encoding="utf-8"), re.M))
    assert bib_ir == 225 and bib_pub == 237, (bib_ir, bib_pub)
    return {
        "skipped": False,
        "workbooks_verified": len(wb_checked),
        "stage_11_12i_wb_sha256": wb_checked["Stage 11.12I"],
        "bib_counts": {"internship": bib_ir, "publication": bib_pub},
    }


def _load_all_sources() -> dict[str, Any]:
    s9 = _idx("docs/benchmarks/final_selection_20261213/final_model_selection.csv", "id")
    mr28_u = {(r["representation"], r["model"]): r for r in _rcsv("docs/benchmarks/mr28_multiview_multimodal_20261213/mr28_unimodal_baselines.csv")}
    s11_4_rgb = _idx("docs/publication/stage_11_4/rgb_4arm_results.csv", "arm_id")
    s11_4_ir = {(r["arm_id"], r["regime"]): r for r in _rcsv("docs/publication/stage_11_4/ir_4arm_results.csv")}
    s11_10_mat = _idx("docs/publication/stage_11_10/final_benchmark_matrix.csv", "model_id")
    s11_12a = _idx("docs/publication/stage_11_12a/main_systems_A_to_I.csv", "system_id")
    s11_12b_ir = _idx("docs/publication/stage_11_12b/ir_val600_experiments_1_to_10.csv", "exp_id")
    s11_12b_aos = _idx("docs/publication/stage_11_12b/aos_40vp_experiments_1_to_10.csv", "exp_id")
    s11_12b_vis = {(r["exp_id"], r["breakdown_type"]): r for r in _rcsv("docs/publication/stage_11_12b/ir_val600_visibility_and_sequence.csv")}
    s11_12c_ir = _idx("docs/publication/stage_11_12c/ir_val600_experiments_1_to_10.csv", "exp_id")
    s11_12c_aos = _idx("docs/publication/stage_11_12c/aos_40vp_experiments_1_to_10.csv", "exp_id")
    s11_12c_vis = {(r["exp_id"], r["breakdown_type"]): r for r in _rcsv("docs/publication/stage_11_12c/ir_val600_visibility_and_sequence.csv")}
    s11_12d_ir = _idx("docs/publication/stage_11_12d/ir_val600_distillation_arms.csv", "arm_id")
    s11_12d_aos = _idx("docs/publication/stage_11_12d/aos_40vp_strict_oof_loso.csv", "arm_id")
    s11_12f_ir = _idx("docs/publication/stage_11_12f/ir_val600_experiments_e1_to_e12.csv", "exp_id")
    s11_12f_aos = _idx("docs/publication/stage_11_12f/aos_40vp_experiments_e1_to_e12.csv", "exp_id")
    s11_12g_aos = _idx("docs/publication/stage_11_12g/aos_40vp_experiments_e1_to_e11.csv", "system_id")
    s11_12g_dsa = _idx("docs/publication/stage_11_12g/dataset_a_6382373_slice_a_results.csv", "system_id")
    s11_12h_ir = _idx("docs/publication/stage_11_12h/ir_val600_experiments_e1_to_e10.csv", "exp_id")
    s11_12h_aos = _idx("docs/publication/stage_11_12h/aos_40vp_experiments_e1_to_e12.csv", "exp_id")
    s11_12h_pop = _rcsv("docs/publication/stage_11_12h/pop_dev200_zs_and_recal.csv")
    s11_12h_pop_zs = {r["exp_id"]: r for r in s11_12h_pop if r["dataset"] == "POP_dev200_ZS_a64"}
    s11_12h_pop_rc = {r["exp_id"]: r for r in s11_12h_pop if r["dataset"] == "POP_dev200_Recal_cal200"}
    return locals()


def _verify_anchors(src: dict[str, Any]) -> list[dict[str, str]]:
    checks = [
        (ANCHOR_SPECS[0][0], src["s11_12f_aos"]["E1_orig_vits"], "docs/publication/stage_11_12f/aos_40vp_experiments_e1_to_e12.csv", "E1_orig_vits"),
        (ANCHOR_SPECS[1][0], src["s11_12f_aos"]["E2_sat_dist_arm3"], "docs/publication/stage_11_12f/aos_40vp_experiments_e1_to_e12.csv", "E2_sat_dist_arm3"),
        (ANCHOR_SPECS[2][0], src["s11_12f_aos"]["E12a_postmv_nested"], "docs/publication/stage_11_12f/aos_40vp_experiments_e1_to_e12.csv", "E12a_postmv_nested"),
        (ANCHOR_SPECS[3][0], src["s11_12a"]["B_lora_fcos_p2b_wbf"], "docs/publication/stage_11_12a/main_systems_A_to_I.csv", "B_lora_fcos_p2b_wbf"),
        (ANCHOR_SPECS[4][0], src["s11_12g_aos"]["E11a_e12a_lora_rescue"], "docs/publication/stage_11_12g/aos_40vp_experiments_e1_to_e11.csv", "E11a_e12a_lora_rescue"),
        (ANCHOR_SPECS[5][0], src["s11_12g_aos"]["E9a_p1_arm3_lora_rescue"], "docs/publication/stage_11_12g/aos_40vp_experiments_e1_to_e11.csv", "E9a_p1_arm3_lora_rescue"),
    ]
    out: list[dict[str, str]] = []
    for (name, r25e, r50e, ap50e, fp25e), (_, row, rel, rid) in zip(ANCHOR_SPECS, checks):
        got = (_pct(row["LOSO_R25_micro"]), _pct(row["LOSO_R50"]), _pct(row["AP50"]), _f4(row["LOSO_FP25"]))
        exp = (r25e, r50e, ap50e, fp25e)
        if got != exp:
            raise AssertionError(f"Anchor mismatch for {name}: got {got}, expected {exp}")
        out.append({
            "architecture": name,
            "source_csv": rel,
            "row_id": rid,
            "R25_micro_pct": got[0],
            "R50_pct": got[1],
            "AP50_pct": got[2],
            "FP25_img": got[3],
            "empty_FP": _f4(row["empty_FP"]),
            "source_sha256": _sha256(REPO_ROOT / rel),
        })
    return out


def _generate_tex_project(proj_dir: Path, src: dict[str, Any], anchors: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    for sub in ("diagrams", "tables", "pages"):
        (proj_dir / sub).mkdir(parents=True, exist_ok=True)

    prov_rows: list[dict[str, str]] = []

    def _log_prov(table_id: str, label: str, rel: str, row_id: str, key_metrics: str) -> None:
        prov_rows.append({
            "exhibit_id": table_id,
            "architecture_label": label,
            "source_csv": rel,
            "row_id": row_id,
            "key_metrics": key_metrics,
            "source_sha256": _sha256(REPO_ROOT / rel),
        })

    # ---------- PREAMBLE ----------
    _write_text(
        proj_dir / "preamble.tex",
        r"""\usepackage[a4paper,top=10.5mm,bottom=11mm,left=11mm,right=11mm,headsep=3.5mm,footskip=5.5mm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{tgpagella}
\usepackage[scale=0.88]{tgheros}
\usepackage[scale=0.86]{tgcursor}
\usepackage{microtype}
\usepackage{graphicx}
\usepackage{float}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{array}
\usepackage{caption}
\captionsetup{font=scriptsize,labelfont=bf,skip=2.5pt,aboveskip=3pt,belowskip=2pt}
\usepackage{fancyhdr}
\usepackage{titlesec}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning}

\pagestyle{fancy}
\fancyhf{}
\renewcommand{\headrulewidth}{0.35pt}
\renewcommand{\footrulewidth}{0.25pt}
\fancyhead[L]{\scriptsize\textsf{LogXY Benchmark \& Architecture Summary}}
\fancyhead[R]{\scriptsize\textsf{Commit \texttt{33ddd6f}}}
\fancyfoot[L]{\scriptsize\textsf{Budget: $\le$0.425 FP/image --- Primary Reference: Original ViT-S/16 + Dino U-Net (a64)}}
\fancyfoot[R]{\scriptsize\textsf{Page \thepage\ / 4}}

\titleformat{\section}{\sffamily\normalsize\bfseries}{}{0pt}{}[\vspace{-1pt}\titlerule]
\titlespacing*{\section}{0pt}{2pt}{3pt}
\setlength{\parindent}{0pt}
\setlength{\parskip}{1.5pt}
\setlength{\floatsep}{4pt}
\setlength{\intextsep}{4pt}
\emergencystretch=2em
\tolerance=1000

\tikzset{
  bb/.style={draw=black, line width=0.65pt, fill=white, rounded corners=1.4pt, align=center, font=\sffamily\fontsize{6.6}{7.8}\selectfont, inner sep=3.2pt, minimum height=0.88cm},
  bbg/.style={bb, fill=black!7},
  bbb/.style={bb, line width=1.05pt, fill=black!12},
  bbd/.style={bb, dashed, fill=black!3},
  aw/.style={-{Stealth[length=4pt,width=3.2pt]}, line width=0.65pt, draw=black},
  awd/.style={aw, dashed},
  albl/.style={font=\sffamily\bfseries\fontsize{7.2}{8.2}\selectfont, text=black, anchor=west},
}
""",
    )

    # ---------- PAGE 1 TABLES: SINGLE-MODEL & DISTILLATION BENCHMARKS ----------
    # Table 1: ForestPersons RGB
    t1 = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{ForestPersons RGB (single-frame). Panels A and B use different splits and training budgets.}",
        r"\label{tab:rgb}",
        r"\scriptsize\setlength{\tabcolsep}{4.0pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Model / Protocol} & \textbf{R25} & \textbf{R50} & \textbf{R75} & \textbf{AP} & \textbf{AP50} & \textbf{AP75} & \textbf{FROC25} & \textbf{FP25} & \textbf{FP50} \\",
        r"\midrule",
        r"\multicolumn{10}{@{}l}{\textit{Panel A: train5000, holdout1200 (1,200 images, 1,461 GT; cal200)}} \\",
    ]
    for rid, disp in [
        ("rgb", "YOLO11s"),
        ("rgb_frozen", "DINOv3 ViT-S/16 + Frozen Full-MVR FCOS"),
        ("rgb_lora", "DINOv3 ViT-S/16 + LoRA Full-MVR FCOS"),
        ("selective", "YOLO11s + LoRA FCOS Rule B (indep.1200)"),
    ]:
        r = src["s9"][rid]
        t1.append(f"{disp} & {_pct(r['R25'])} & {_pct(r['R50'])} & {_pct(r['R75'])} & {_pct(r['COCO_AP'])} & {_pct(r['AP50'])} & {_pct(r['AP75'])} & {_pct(r['FROC25'])} & {_f4(r['FP25'])} & {_f4(r['FP50'])} \\\\")
        _log_prov("tab:rgb", disp, "docs/benchmarks/final_selection_20261213/final_model_selection.csv", rid, f"R50={_pct(r['R50'])},AP50={_pct(r['AP50'])},FP50={_f4(r['FP50'])}")
    t1.append(r"\midrule")
    t1.append(r"\multicolumn{10}{@{}l}{\textit{Panel B: protocol\_v8, eval200 (matched ViT-B/16 control)}} \\")
    for aid, disp in [
        ("vitb_web_base", "ViT-B/16 Web + Dino U-Net"),
        ("vitb_web_attn", "ViT-B/16 Web + SpatialQuery Attn"),
        ("dinovtree_qt_base", "DINOvTree-B QT + Dino U-Net"),
    ]:
        r = src["s11_4_rgb"][aid]
        t1.append(f"{disp} & {_pct(r['R25'])} & {_pct(r['R50'])} & {_pct(r['R75'])} & {_pct(r['AP'])} & {_pct(r['AP50'])} & {_pct(r['AP75'])} & {_pct(r['FROC25_0425'])} & -- & {_f4(r['FP50_img'])} \\\\")
        _log_prov("tab:rgb", disp, "docs/publication/stage_11_4/rgb_4arm_results.csv", aid, f"R50={_pct(r['R50'])},AP50={_pct(r['AP50'])},FP50={_f4(r['FP50_img'])}")
    t1.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    _write_text(proj_dir / "tables/tab01_rgb.tex", "\n".join(t1) + "\n")

    # Table 2: ForestPersonsIR Single Models & Distillation
    t2 = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{ForestPersonsIR \texttt{val600} thermal single models and distillation (600 images; \% except FP50 and ms). Bold FP50 $>$ 0.425.}",
        r"\label{tab:ir-single}",
        r"\scriptsize\setlength{\tabcolsep}{3.5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{R25} & \textbf{R50} & \textbf{R75} & \textbf{AP} & \textbf{AP50} & \textbf{AP75} & \textbf{F1@50} & \textbf{FROC50} & \textbf{FP50} & \textbf{R20} & \textbf{ms} \\",
        r"\midrule",
        r"\multicolumn{12}{@{}l}{\textit{Panel A: train1000 / train3000 baselines}} \\",
    ]
    for rid, disp in [
        ("thermal_yolo", "Thermal YOLO11s (train1000)"),
        ("thermal_compact", "ViT-S/16 Frozen Full-MVR FCOS (train1000)"),
        ("thermal_lora1000", "ViT-S/16 LoRA Full-MVR FCOS (train1000)"),
        ("thermal_quiet", "ViT-S/16 Frozen Full-MVR FCOS (train3000)"),
        ("thermal", "ViT-S/16 LoRA Full-MVR FCOS (train3000)"),
    ]:
        r = src["s9"][rid]
        fp_s = f"\\textbf{{{_f4(r['FP50'])}}}" if float(r["FP50"]) > 0.425 else _f4(r["FP50"])
        t2.append(f"{disp} & {_pct(r['R25'])} & {_pct(r['R50'])} & {_pct(r['R75'])} & {_pct(r['COCO_AP'])} & {_pct(r['AP50'])} & {_pct(r['AP75'])} & -- & {_pct(r['FROC50'])} & {fp_s} & -- & -- \\\\")
        _log_prov("tab:ir-single", disp, "docs/benchmarks/final_selection_20261213/final_model_selection.csv", rid, f"R50={_pct(r['R50'])},AP75={_pct(r['AP75'])},FP50={_f4(r['FP50'])}")
    t2.append(r"\midrule")
    t2.append(r"\multicolumn{12}{@{}l}{\textit{Panel B: Matched train400 Dino U-Net (mask=0.30, area=64, p90, thr=0.99)}} \\")

    def _ir_line(rows: list[str], tid: str, disp: str, r: Mapping[str, str], rel: str, rid: str, r20: str = "--", ms: str = "--") -> None:
        fpv = float(r["FP50_img"])
        fp_s = f"\\textbf{{{fpv:.4f}}}" if fpv > 0.425 else f"{fpv:.4f}"
        rows.append(f"{disp} & {_pct(r.get('R25'))} & {_pct(r['R50'])} & {_pct(r.get('R75'))} & {_pct(r['AP'])} & {_pct(r['AP50'])} & {_pct(r['AP75'])} & {_pct(r['F1_50'])} & {_pct(r['FROC50_0425'])} & {fp_s} & {r20} & {ms} \\\\")
        _log_prov(tid, disp, rel, rid, f"R50={_pct(r['R50'])},AP75={_pct(r['AP75'])},FP50={fpv:.4f}")

    _ir_line(t2, "tab:ir-single", r"\textbf{Original ViT-S/16 Web + Dino U-Net (Ref.)}", src["s11_12c_ir"]["E1_vits_only"], "docs/publication/stage_11_12c/ir_val600_experiments_1_to_10.csv", "E1_vits_only", _pct(src["s11_12c_vis"][("E1_vits_only", "visibility")]["R20"]), "22.4")
    _ir_line(t2, "tab:ir-single", "ViT-L/16 Web + Dino U-Net (ctrl)", src["s11_12c_ir"]["E1_vitl_web_only"], "docs/publication/stage_11_12c/ir_val600_experiments_1_to_10.csv", "E1_vitl_web_only", _pct(src["s11_12c_vis"][("E1_vitl_web_only", "visibility")]["R20"]), "207.5")
    _ir_line(t2, "tab:ir-single", "ViT-L/16 SAT-493M + Dino U-Net", src["s11_12c_ir"]["E1_vitl_sat_only"], "docs/publication/stage_11_12c/ir_val600_experiments_1_to_10.csv", "E1_vitl_sat_only", _pct(src["s11_12c_vis"][("E1_vitl_sat_only", "visibility")]["R20"]), "122.7")
    _ir_line(t2, "tab:ir-single", "DINOvTree-B QT + Dino U-Net", src["s11_4_ir"][("dinovtree_qt_base", "matched_area64_p90_thr99")], "docs/publication/stage_11_4/ir_4arm_results.csv", "dinovtree_qt_base", _pct(src["s11_4_ir"][("dinovtree_qt_base", "matched_area64_p90_thr99")]["R20"]), "--")
    _ir_line(t2, "tab:ir-single", "ConvNeXt-Tiny Web + Dino U-Net", src["s11_12b_ir"]["E1_convnext_only"], "docs/publication/stage_11_12b/ir_val600_experiments_1_to_10.csv", "E1_convnext_only", _pct(src["s11_12b_vis"][("E1_convnext_only", "visibility")]["R20"]), "20.1")
    _ir_line(t2, "tab:ir-single", "No-KD ViT-S Control (Arm 0)", src["s11_12d_ir"]["arm0_nodistill"], "docs/publication/stage_11_12d/ir_val600_distillation_arms.csv", "arm0_nodistill", "--", "22.4")
    _ir_line(t2, "tab:ir-single", r"Feature KD ViT-S $\rightarrow$ ViT-S (Arm 1)", src["s11_12d_ir"]["arm1_feat_kd"], "docs/publication/stage_11_12d/ir_val600_distillation_arms.csv", "arm1_feat_kd", "--", "22.4")
    _ir_line(t2, "tab:ir-single", r"Contrastive KD ViT-S $\rightarrow$ ViT-S (Arm 2)", src["s11_12d_ir"]["arm2_ctr_kd"], "docs/publication/stage_11_12d/ir_val600_distillation_arms.csv", "arm2_ctr_kd", "--", "22.4")
    _ir_line(t2, "tab:ir-single", "SAT-Distilled ViT-S FG Feat+Sem (Arm 3)", src["s11_12d_ir"]["arm3_sat_feat_kd"], "docs/publication/stage_11_12d/ir_val600_distillation_arms.csv", "arm3_sat_feat_kd", "--", "22.4")
    _ir_line(t2, "tab:ir-single", "Web-Distilled ViT-S Control (Arm 6)", src["s11_12d_ir"]["arm6_web_feat_ctrl"], "docs/publication/stage_11_12d/ir_val600_distillation_arms.csv", "arm6_web_feat_ctrl", "--", "22.4")
    t2.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    _write_text(proj_dir / "tables/tab02_ir_single.tex", "\n".join(t2) + "\n")

    # Table 3: AOS Thermal Multi-View Single Models & Distillation
    t3 = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Real AOS Zenodo 4024677 thermal multi-view single models and distillation (40 non-TEST views, 6 scenes, 192 repeated GTs, 16-view consensus). Bold FP25 $>$ 0.425.}",
        r"\label{tab:aos-single}",
        r"\scriptsize\setlength{\tabcolsep}{3.3pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{R25m} & \textbf{R25M} & \textbf{R50} & \textbf{AP} & \textbf{AP50} & \textbf{AP75} & \textbf{FROC25} & \textbf{FROC50} & \textbf{FP25} & \textbf{Emp.} & \textbf{ms/vp} \\",
        r"\midrule",
    ]

    def _aos_line(rows: list[str], tid: str, disp: str, r: Mapping[str, str], rel: str, rid: str, ms: str = "--", is_mr28: bool = False) -> None:
        r25m = _pct(r.get("LOSO_R25_micro") if not is_mr28 else "")
        r25M = _pct(r.get("LOSO_R25_macro") if not is_mr28 else r.get("LOSO_R25"))
        r50 = _pct(r.get("LOSO_R50"))
        ap = _pct(r.get("AP"))
        ap50 = _pct(r.get("AP50"))
        ap75 = _pct(r.get("AP75"))
        f25 = _pct(r.get("FROC25_0425"))
        f50 = _pct(r.get("FROC50_0425"))
        fpv = float(r["LOSO_FP25"])
        fp_s = f"\\textbf{{{fpv:.4f}}}" if fpv > 0.425 else f"{fpv:.4f}"
        emp = _f4(r.get("empty_FP_at_sel_thr") if is_mr28 else r.get("empty_FP"))
        rows.append(f"{disp} & {r25m} & {r25M} & {r50} & {ap} & {ap50} & {ap75} & {f25} & {f50} & {fp_s} & {emp} & {ms} \\\\")
        _log_prov(tid, disp, rel, rid, f"R25m={r25m},R50={r50},AP50={ap50},FP25={fpv:.4f},emp={emp}")

    _aos_line(t3, "tab:aos-single", "Thermal YOLO11s", src["mr28_u"][("D_multiview_thermal_MR25", "thermal_yolo11s")], "docs/benchmarks/mr28_multiview_multimodal_20261213/mr28_unimodal_baselines.csv", "thermal_yolo11s", "--", True)
    _aos_line(t3, "tab:aos-single", "ViT-S/16 Frozen Full-MVR FCOS", src["mr28_u"][("D_multiview_thermal_MR25", "thermal_frozen_full_mvr")], "docs/benchmarks/mr28_multiview_multimodal_20261213/mr28_unimodal_baselines.csv", "thermal_frozen_full_mvr", "--", True)
    _aos_line(t3, "tab:aos-single", "ViT-S/16 LoRA Full-MVR FCOS", src["mr28_u"][("D_multiview_thermal_MR25", "thermal_lora_full_mvr")], "docs/benchmarks/mr28_multiview_multimodal_20261213/mr28_unimodal_baselines.csv", "thermal_lora_full_mvr", "--", True)
    _aos_line(t3, "tab:aos-single", "ViT-S/16 + Dino U-Net (Box-Mask)", src["mr28_u"][("D_multiview_thermal_MR25", "dino_unet_box_16c7")], "docs/benchmarks/mr28_multiview_multimodal_20261213/mr28_unimodal_baselines.csv", "dino_unet_box_16c7", "22.4", True)
    _aos_line(t3, "tab:aos-single", "Single-View ViT-S Pseudo-Mask (no MV)", src["mr28_u"][("B_single_view_thermal", "dino_unet_pseudo_16c7")], "docs/benchmarks/mr28_multiview_multimodal_20261213/mr28_unimodal_baselines.csv", "dino_unet_pseudo_16c7_single", "25.8", True)
    t3.append(r"\midrule")
    _aos_line(t3, "tab:aos-single", r"\textbf{Original ViT-S/16 + Dino U-Net (Ref.)}", src["s11_12f_aos"]["E1_orig_vits"], "docs/publication/stage_11_12f/aos_40vp_experiments_e1_to_e12.csv", "E1_orig_vits", "22.4")
    _aos_line(t3, "tab:aos-single", "ViT-L/16 Web + Dino U-Net (ctrl)", src["s11_12c_aos"]["E1_vitl_web_only"], "docs/publication/stage_11_12c/aos_40vp_experiments_1_to_10.csv", "E1_vitl_web_only", "207.5")
    _aos_line(t3, "tab:aos-single", "ViT-L/16 SAT-493M + Dino U-Net", src["s11_12c_aos"]["E1_vitl_sat_only"], "docs/publication/stage_11_12c/aos_40vp_experiments_1_to_10.csv", "E1_vitl_sat_only", "122.7")
    dt10 = src["s11_10_mat"]["dinovtree_qt_11_4"]
    t3.append(f"DINOvTree-B QT + Dino U-Net & {_pct(dt10['aos_R25'])} & -- & -- & -- & -- & -- & 93.75 & -- & \\textbf{{{_f4(dt10['aos_FP25'])}}} & {_f4(dt10['aos_empty_FP'])} & -- \\\\")
    _log_prov("tab:aos-single", "DINOvTree-B QT + Dino U-Net", "docs/publication/stage_11_10/final_benchmark_matrix.csv", "dinovtree_qt_11_4", f"R25={_pct(dt10['aos_R25'])},FP25={_f4(dt10['aos_FP25'])},emp={_f4(dt10['aos_empty_FP'])}")
    _aos_line(t3, "tab:aos-single", "ConvNeXt-Tiny Web + Dino U-Net", src["s11_12b_aos"]["E1_convnext_only"], "docs/publication/stage_11_12b/aos_40vp_experiments_1_to_10.csv", "E1_convnext_only", "20.1")
    t3.append(r"\midrule")
    _aos_line(t3, "tab:aos-single", "No-KD ViT-S Control (Arm 0)", src["s11_12d_aos"]["arm0_nodistill"], "docs/publication/stage_11_12d/aos_40vp_strict_oof_loso.csv", "arm0_nodistill", "22.4")
    _aos_line(t3, "tab:aos-single", r"Feature KD ViT-S $\rightarrow$ ViT-S (Arm 1)", src["s11_12d_aos"]["arm1_feat_kd"], "docs/publication/stage_11_12d/aos_40vp_strict_oof_loso.csv", "arm1_feat_kd", "22.4")
    _aos_line(t3, "tab:aos-single", r"Contrastive KD ViT-S $\rightarrow$ ViT-S (Arm 2)", src["s11_12d_aos"]["arm2_ctr_kd"], "docs/publication/stage_11_12d/aos_40vp_strict_oof_loso.csv", "arm2_ctr_kd", "22.4")
    _aos_line(t3, "tab:aos-single", r"\textbf{SAT-Distilled ViT-S FG Feat+Sem (Arm 3)}", src["s11_12f_aos"]["E2_sat_dist_arm3"], "docs/publication/stage_11_12f/aos_40vp_experiments_e1_to_e12.csv", "E2_sat_dist_arm3", "22.4")
    _aos_line(t3, "tab:aos-single", "SAT-Distilled ViT-S Contrastive (Arm 4)", src["s11_12d_aos"]["arm4_sat_ctr_kd"], "docs/publication/stage_11_12d/aos_40vp_strict_oof_loso.csv", "arm4_sat_ctr_kd", "22.4")
    _aos_line(t3, "tab:aos-single", "SAT-Distilled ViT-S Combined (Arm 5)", src["s11_12d_aos"]["arm5_sat_combined_kd"], "docs/publication/stage_11_12d/aos_40vp_strict_oof_loso.csv", "arm5_sat_combined_kd", "22.4")
    _aos_line(t3, "tab:aos-single", "Web-Distilled ViT-S Control (Arm 6)", src["s11_12d_aos"]["arm6_web_feat_ctrl"], "docs/publication/stage_11_12d/aos_40vp_strict_oof_loso.csv", "arm6_web_feat_ctrl", "22.4")
    t3.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    _write_text(proj_dir / "tables/tab03_aos_single.tex", "\n".join(t3) + "\n")

    # ---------- PAGE 2 TABLES: FUSION, ENSEMBLES & SELECTED PROFILES ----------
    # Table 4: IR Thermal Ensembles
    t4 = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{ForestPersonsIR \texttt{val600} thermal ensembles and complementary fusions (matched \texttt{train400, a64, thr=0.99}).}",
        r"\label{tab:ir-fusion}",
        r"\scriptsize\setlength{\tabcolsep}{3.6pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Fusion / Ensemble} & \textbf{R25} & \textbf{R50} & \textbf{R75} & \textbf{AP} & \textbf{AP50} & \textbf{AP75} & \textbf{F1@50} & \textbf{FROC50} & \textbf{FP50} & \textbf{R20} & \textbf{ms} \\",
        r"\midrule",
    ]
    _ir_line(t4, "tab:ir-fusion", "Original ViT-S/16 (ref.)", src["s11_12c_ir"]["E1_vits_only"], "docs/publication/stage_11_12c/ir_val600_experiments_1_to_10.csv", "E1_vits_only", _pct(src["s11_12c_vis"][("E1_vits_only", "visibility")]["R20"]), "22.4")
    _ir_line(t4, "tab:ir-fusion", "Orig ViT-S + ConvNeXt-T 50/50 Blend", src["s11_12b_ir"]["E6b_prob_equal50"], "docs/publication/stage_11_12b/ir_val600_experiments_1_to_10.csv", "E6b_prob_equal50", _pct(src["s11_12b_vis"][("E6b_prob_equal50", "visibility")]["R20"]), "53.5")
    _ir_line(t4, "tab:ir-fusion", "Orig ViT-S + ConvNeXt-T Prob Max", src["s11_12b_ir"]["E6d_prob_max"], "docs/publication/stage_11_12b/ir_val600_experiments_1_to_10.csv", "E6d_prob_max", _pct(src["s11_12b_vis"][("E6d_prob_max", "visibility")]["R20"]), "53.5")
    _ir_line(t4, "tab:ir-fusion", r"Orig ViT-S $\wedge$ ConvNeXt-T Agree (ctrl)", src["s11_12b_ir"]["E10_CTRL_agree_only"], "docs/publication/stage_11_12b/ir_val600_experiments_1_to_10.csv", "E10_CTRL_agree_only", _pct(src["s11_12b_vis"][("E10_CTRL_agree_only", "visibility")]["R20"]), "53.5")
    _ir_line(t4, "tab:ir-fusion", "Orig ViT-S + ViT-L SAT WBF", src["s11_12c_ir"]["E4a_wbf_vits_sat"], "docs/publication/stage_11_12c/ir_val600_experiments_1_to_10.csv", "E4a_wbf_vits_sat", _pct(src["s11_12c_vis"][("E4a_wbf_vits_sat", "visibility")]["R20"]), "156.4")
    _ir_line(t4, "tab:ir-fusion", "Orig ViT-S + ViT-L SAT Prob Max", src["s11_12c_ir"]["E7c_prob_max_sat"], "docs/publication/stage_11_12c/ir_val600_experiments_1_to_10.csv", "E7c_prob_max_sat", _pct(src["s11_12c_vis"][("E7c_prob_max_sat", "visibility")]["R20"]), "156.4")
    _ir_line(t4, "tab:ir-fusion", "Orig + SAT-Distilled ViT-S RecPres", src["s11_12f_ir"]["E12_recall_pres_locref"], "docs/publication/stage_11_12f/ir_val600_experiments_e1_to_e12.csv", "E12_recall_pres_locref", "--", "31.5")
    _ir_line(t4, "tab:ir-fusion", "SAT-Distilled + ConvNeXt-T 50/50 Blend", src["s11_12h_ir"]["E3_arm3_cnx_prob50"], "docs/publication/stage_11_12h/ir_val600_experiments_e1_to_e10.csv", "E3_arm3_cnx_prob50", "--", "42.7")
    _ir_line(t4, "tab:ir-fusion", "SAT-Distilled + ConvNeXt-T Weighted (0.80)", src["s11_12h_ir"]["E4_arm3_cnx_prob_w"], "docs/publication/stage_11_12h/ir_val600_experiments_e1_to_e10.csv", "E4_arm3_cnx_prob_w", "--", "42.7")
    _ir_line(t4, "tab:ir-fusion", r"SAT-Distilled $\wedge$ ConvNeXt-T Agree (ctrl)", src["s11_12h_ir"]["E9_CTRL_agree_arm3_cnx"], "docs/publication/stage_11_12h/ir_val600_experiments_e1_to_e10.csv", "E9_CTRL_agree_arm3_cnx", "--", "42.7")
    t4.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    _write_text(proj_dir / "tables/tab04_ir_fusion.tex", "\n".join(t4) + "\n")

    # Table 5: AOS Thermal Multi-View Ensembles & Dual-Decoder Fusion
    t5 = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Real AOS thermal multi-view ensembles and dual-decoder fusion (40 views, 6 scenes, strict OOF Arm 3 checkpoints). Bold FP25 $>$ 0.425.}",
        r"\label{tab:aos-th-fusion}",
        r"\scriptsize\setlength{\tabcolsep}{3.3pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Thermal Fusion / Ensemble (Order)} & \textbf{R25m} & \textbf{R25M} & \textbf{R50} & \textbf{AP} & \textbf{AP50} & \textbf{AP75} & \textbf{FROC25} & \textbf{FROC50} & \textbf{FP25} & \textbf{Emp.} & \textbf{ms/vp} \\",
        r"\midrule",
    ]
    _aos_line(t5, "tab:aos-th-fusion", "Original ViT-S/16 (ref.)", src["s11_12f_aos"]["E1_orig_vits"], "docs/publication/stage_11_12f/aos_40vp_experiments_e1_to_e12.csv", "E1_orig_vits", "22.4")
    _aos_line(t5, "tab:aos-th-fusion", "SAT-Distilled ViT-S (ref.)", src["s11_12f_aos"]["E2_sat_dist_arm3"], "docs/publication/stage_11_12f/aos_40vp_experiments_e1_to_e12.csv", "E2_sat_dist_arm3", "22.4")
    _aos_line(t5, "tab:aos-th-fusion", "Orig ViT-S + ConvNeXt-T PV 50/50", src["s11_12b_aos"]["E9b_perview_prob50_then_mv"], "docs/publication/stage_11_12b/aos_40vp_experiments_1_to_10.csv", "E9b_perview_prob50_then_mv", "53.5")
    _aos_line(t5, "tab:aos-th-fusion", r"Orig ViT-S + ViT-L SAT WBF [MV$\rightarrow$F]", src["s11_12c_aos"]["E9c_mv_wbf_sat"], "docs/publication/stage_11_12c/aos_40vp_experiments_1_to_10.csv", "E9c_mv_wbf_sat", "156.4")
    _aos_line(t5, "tab:aos-th-fusion", r"Orig ViT-S + ViT-L SAT ProbMax [F$\rightarrow$MV]", src["s11_12c_aos"]["E8c_pv_prob_max_sat_mv"], "docs/publication/stage_11_12c/aos_40vp_experiments_1_to_10.csv", "E8c_pv_prob_max_sat_mv", "156.4")
    _aos_line(t5, "tab:aos-th-fusion", r"Orig ViT-S $\rightarrow$ SAT SelAct (45.5\% act.)", src["s11_12c_aos"]["E10a_aos_sel_act_sat"], "docs/publication/stage_11_12c/aos_40vp_experiments_1_to_10.csv", "E10a_aos_sel_act_sat", "89.5")
    _aos_line(t5, "tab:aos-th-fusion", r"Dual-Decoder NMS [MV$\rightarrow$F]", src["s11_12f_aos"]["E10a_mv_nms"], "docs/publication/stage_11_12f/aos_40vp_experiments_e1_to_e12.csv", "E10a_mv_nms", "31.5")
    _aos_line(t5, "tab:aos-th-fusion", r"\textbf{Dual-Decoder Refinement [MV$\rightarrow$Ref]}", src["s11_12f_aos"]["E12a_postmv_nested"], "docs/publication/stage_11_12f/aos_40vp_experiments_e1_to_e12.csv", "E12a_postmv_nested", "31.5")
    _aos_line(t5, "tab:aos-th-fusion", r"Dual-Decoder ProbMax [F$\rightarrow$MV]", src["s11_12f_aos"]["E9b_pv_prob_max"], "docs/publication/stage_11_12f/aos_40vp_experiments_e1_to_e12.csv", "E9b_pv_prob_max", "31.5")
    _aos_line(t5, "tab:aos-th-fusion", r"Dual-Decoder Pre-Consensus [PV$\rightarrow$MV, $-$5 TP]", src["s11_12f_aos"]["E12b_perview_nested"], "docs/publication/stage_11_12f/aos_40vp_experiments_e1_to_e12.csv", "E12b_perview_nested", "31.5")
    _aos_line(t5, "tab:aos-th-fusion", "SAT-Distilled + ConvNeXt-T PV 50/50", src["s11_12h_aos"]["E11a_pv_prob50_mv"], "docs/publication/stage_11_12h/aos_40vp_experiments_e1_to_e12.csv", "E11a_pv_prob50_mv", "42.7")
    _aos_line(t5, "tab:aos-th-fusion", "SAT-Distilled + ConvNeXt-T ProbMax", src["s11_12h_aos"]["E11c_pv_prob_max_mv"], "docs/publication/stage_11_12h/aos_40vp_experiments_e1_to_e12.csv", "E11c_pv_prob_max_mv", "42.7")
    _aos_line(t5, "tab:aos-th-fusion", r"SAT-Distilled $\rightarrow$ CNX SelAct (53.5\% act.)", src["s11_12h_aos"]["E11g_pv_sel_act_mv"], "docs/publication/stage_11_12h/aos_40vp_experiments_e1_to_e12.csv", "E11g_pv_sel_act_mv", "33.7")
    t5.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    _write_text(proj_dir / "tables/tab05_aos_th_fusion.tex", "\n".join(t5) + "\n")

    # Table 6: AOS RGB-Thermal Multi-View Fusion
    t6 = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Real AOS RGB--thermal multi-view fusion (40 views, 6 scenes). Bold FP25 $>$ 0.425.}",
        r"\label{tab:aos-mm-fusion}",
        r"\scriptsize\setlength{\tabcolsep}{3.3pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{RGB--Thermal Fusion (Order)} & \textbf{R25m} & \textbf{R25M} & \textbf{R50} & \textbf{AP} & \textbf{AP50} & \textbf{AP75} & \textbf{FROC25} & \textbf{FROC50} & \textbf{FP25} & \textbf{Emp.} & \textbf{ms/vp} \\",
        r"\midrule",
    ]
    _aos_line(t6, "tab:aos-mm-fusion", "Orig Th + RGB LoRA Rescue [P2b]", src["s11_12a"]["B_lora_fcos_p2b_rescue"], "docs/publication/stage_11_12a/main_systems_A_to_I.csv", "B_lora_fcos_p2b_rescue", "24.6")
    _aos_line(t6, "tab:aos-mm-fusion", "Orig Th + RGB LoRA WBF [P2b]", src["s11_12a"]["B_lora_fcos_p2b_wbf"], "docs/publication/stage_11_12a/main_systems_A_to_I.csv", "B_lora_fcos_p2b_wbf", "24.6")
    _aos_line(t6, "tab:aos-mm-fusion", "Orig Th + RGB LoRA Pre-MV [P1a, diag.]", src["s11_12a"]["B_lora_fcos_pre_mv_loc"], "docs/publication/stage_11_12a/main_systems_A_to_I.csv", "B_lora_fcos_pre_mv_loc", "57.4")
    _aos_line(t6, "tab:aos-mm-fusion", "Orig Th + DINOvTree-B QT Rescue [P2b]", src["s11_12a"]["E_dinovtree_p2b_rescue_matched"], "docs/publication/stage_11_12a/main_systems_A_to_I.csv", "E_dinovtree_p2b_rescue_matched", "45.9+")
    _aos_line(t6, "tab:aos-mm-fusion", r"Strict AND (DINOvTree $\wedge$ Orig Th, fail)", src["s11_12a"]["CTRL_strict_and_agree_dinovtree"], "docs/publication/stage_11_12a/main_systems_A_to_I.csv", "CTRL_strict_and_agree_dinovtree", "--")
    t6.append(r"\midrule")
    _aos_line(t6, "tab:aos-mm-fusion", "SAT-Distilled + RGB LoRA Rescue [P2b]", src["s11_12g_aos"]["E5_arm3_lora_rescue"], "docs/publication/stage_11_12g/aos_40vp_experiments_e1_to_e11.csv", "E5_arm3_lora_rescue", "24.6")
    _aos_line(t6, "tab:aos-mm-fusion", "SAT-Distilled + RGB LoRA WBF [P2b]", src["s11_12g_aos"]["E6_arm3_lora_wbf"], "docs/publication/stage_11_12g/aos_40vp_experiments_e1_to_e11.csv", "E6_arm3_lora_wbf", "24.6")
    _aos_line(t6, "tab:aos-mm-fusion", "SAT-Distilled + RGB Frozen FCOS [P2b]", src["s11_12g_aos"]["E8a_arm3_frozen_rescue"], "docs/publication/stage_11_12g/aos_40vp_experiments_e1_to_e11.csv", "E8a_arm3_frozen_rescue", "24.6")
    _aos_line(t6, "tab:aos-mm-fusion", r"\textbf{Tri-Branch Fusion (Dual Th + RGB LoRA)}", src["s11_12g_aos"]["E11a_e12a_lora_rescue"], "docs/publication/stage_11_12g/aos_40vp_experiments_e1_to_e11.csv", "E11a_e12a_lora_rescue", "33.6")
    _aos_line(t6, "tab:aos-mm-fusion", r"\textbf{SAT-Distilled + RGB LoRA Pre-MV [P1]}", src["s11_12g_aos"]["E9a_p1_arm3_lora_rescue"], "docs/publication/stage_11_12g/aos_40vp_experiments_e1_to_e11.csv", "E9a_p1_arm3_lora_rescue", "57.4")
    _aos_line(t6, "tab:aos-mm-fusion", "SAT-Distilled + RGB LoRA WBF [P1, fail]", src["s11_12g_aos"]["E9b_p1_arm3_lora_wbf"], "docs/publication/stage_11_12g/aos_40vp_experiments_e1_to_e11.csv", "E9b_p1_arm3_lora_wbf", "57.4")
    _aos_line(t6, "tab:aos-mm-fusion", r"Strict AND (SAT-Dist.\ $\wedge$ LoRA, fail)", src["s11_12g_aos"]["CTRL_strict_and_arm3_lora"], "docs/publication/stage_11_12g/aos_40vp_experiments_e1_to_e11.csv", "CTRL_strict_and_arm3_lora", "24.6")
    ds_e1 = src["s11_12g_dsa"]["dsA_E1_orig"]
    ds_e5 = src["s11_12g_dsa"]["dsA_E5_arm3_lora_r"]
    ds_e11 = src["s11_12g_dsa"]["dsA_E11a_e12a_lora_r"]
    pop_e3 = src["s11_12h_pop_zs"]["E3_arm3_cnx_prob50"]
    pop_cnx_rc = src["s11_12h_pop_rc"]["E1c_convnext"]
    t6.extend([
        r"\bottomrule",
        f"\\multicolumn{{12}}{{@{{}}l}}{{\\fontsize{{5.4}}{{6.2}}\\selectfont Single integrals (432 pairs): Orig AP50={_pct(ds_e1['AP50'])}\\%, SAT+LoRA={_pct(ds_e5['AP50'])}\\%, Tri-Branch={_pct(ds_e11['AP50'])}\\% (emp=0.64--0.83). Cross-dataset POP ZS: best F1 E3 ({_pct(pop_e3['R50'])}\\%/{_f2(pop_e3['FP50_img'])} FP); recal CNX={_f4(pop_cnx_rc['FP50_img'])}. AIResQ $\\le$2.88\\%.}}",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ])
    _write_text(proj_dir / "tables/tab06_aos_mm_fusion.tex", "\n".join(t6) + "\n")

    # Table 7: 6 Selected Anchor Profiles
    t7 = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Six selected AOS operating profiles (all $\le$0.425 FP25/view and 0.0000 empty-forest FP).}",
        r"\label{tab:selected}",
        r"\scriptsize\setlength{\tabcolsep}{4.0pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrrrl@{}}",
        r"\toprule",
        r"\textbf{Selected Architecture} & \textbf{R25 micro} & \textbf{R50} & \textbf{AP50} & \textbf{FP25/img} & \textbf{Emp.\ FP} & \textbf{ms/view} & \textbf{Role} \\",
        r"\midrule",
    ]
    roles = [
        ("22.39", r"\textbf{Frozen primary reference}"),
        ("22.39", "0-cost localization specialist"),
        ("31.45*", "Thermal recall + localization"),
        ("24.57", "Max recall RGB--T"),
        ("33.64*", "Balanced RGB--T profile"),
        ("57.39", "Max budget-OK localization"),
    ]
    for anc, (ms, role) in zip(anchors, roles):
        t7.append(f"{anc['architecture']} & {anc['R25_micro_pct']}\\% & {anc['R50_pct']}\\% & {anc['AP50_pct']}\\% & {anc['FP25_img']} & {anc['empty_FP']} & {ms} & {role} \\\\")
    t7.extend([
        r"\bottomrule",
        r"\multicolumn{8}{@{}l}{\fontsize{5.4}{6.2}\selectfont *Shared-backbone thermal latency (independent 2-model = 44.87\,ms).}",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ])
    _write_text(proj_dir / "tables/tab07_selected.tex", "\n".join(t7) + "\n")

    # ---------- PAGE 3: BLACK-BOX ARCHITECTURE DIAGRAMS 1-6 ----------
    _write_text(
        proj_dir / "diagrams/fig01_arch_single.tex",
        r"""\begin{figure}[H]
\centering
\resizebox{\textwidth}{!}{%
\begin{tikzpicture}[x=1cm,y=1cm]
% 1. YOLO11s
\draw[black!35, line width=0.4pt] (0,19.1) rectangle (18.6,22.0);
\node[albl] at (0.3,21.55) {1.\ YOLO11s (RGB / Thermal Baseline)};
\node[bb, minimum width=2.4cm]  (a1) at (1.7,20.3) {Input Image\\(RGB or IR)};
\node[bbg, minimum width=3.1cm] (a2) at (5.3,20.3) {CSPDarknet / C3k2\\Backbone};
\node[bb, minimum width=2.9cm]  (a3) at (9.1,20.3) {PAN-FPN Neck\\(P3, P4, P5)};
\node[bb, minimum width=2.7cm]  (a4) at (12.8,20.3) {Anchor-Free Head\\+ NMS};
\node[bbb, minimum width=2.3cm] (a5) at (16.4,20.3) {Person Boxes\\+ Scores};
\draw[aw] (a1)--(a2); \draw[aw] (a2)--(a3); \draw[aw] (a3)--(a4); \draw[aw] (a4)--(a5);

% 2. DINOv3 Full-MVR FCOS (Frozen / LoRA)
\draw[black!35, line width=0.4pt] (0,15.3) rectangle (18.6,18.7);
\node[albl] at (0.3,18.25) {2.\ DINOv3 ViT-S/16 + Full-MVR FCOS (Frozen or LoRA r=4)};
\node[bb, minimum width=2.3cm]  (b1) at (1.6,16.85) {Input Image\\(RGB or IR)};
\node[bbg, minimum width=3.4cm] (b2) at (5.3,16.85) {ViT-S/16 (Blocks 3,6,9,12)\\Frozen or + LoRA (q,v)};
\node[bb, minimum width=3.0cm]  (b3) at (9.3,16.85) {Full-MVR Readout\\(3 scales: s=8,16,32)};
\node[bb, minimum width=2.6cm]  (b4) at (13.0,16.85) {FCOS Head\\+ Cal.\ NMS};
\node[bbb, minimum width=2.2cm] (b5) at (16.4,16.85) {Person Boxes\\+ Scores};
\draw[aw] (b1)--(b2); \draw[aw] (b2)--(b3); \draw[aw] (b3)--(b4); \draw[aw] (b4)--(b5);
\node[font=\sffamily\fontsize{5.6}{6.6}\selectfont, anchor=west] at (0.3,15.65) {Full-MVR = intermediate transformer layers (3, 6, 9, 12), not multi-view images.};

% 3. DINOv3 ViT-S/16 + Dino U-Net (Primary Reference)
\draw[black!35, line width=0.4pt] (0,11.2) rectangle (18.6,14.9);
\node[albl] at (0.3,14.45) {3.\ DINOv3 ViT-S/16 + Dino U-Net (Primary Reference)};
\node[bb, minimum width=2.2cm]  (c1) at (1.5,13.25) {Thermal Input\\256$\times$320};
\node[bbg, minimum width=3.2cm] (c2) at (5.0,13.25) {Frozen ViT-S/16\\(B3,6,9,12 | 21.6M)};
\node[bb, minimum width=3.0cm]  (c3) at (8.9,13.25) {Dino U-Net Decoder\\(CAF / FAPM | 2.92M)};
\node[bb, minimum width=2.5cm]  (c4) at (12.5,13.25) {FP32 Prob.\ Map\\+ CC (a$\ge$64, p90)};
\node[bbb, minimum width=2.2cm] (c5) at (16.4,13.25) {Person Boxes\\+ Scores};
\node[bbg, minimum width=3.2cm, minimum height=0.66cm] (csp) at (5.0,11.95) {SpatialPriorPyramid\\(strides 4,8,16,32)};
\node[bbd, minimum width=3.4cm, minimum height=0.66cm] (cot) at (12.5,11.95) {Otsu Pseudo-Mask Loss\\{[Training-Only]}};
\draw[aw] (c1)--(c2); \draw[aw] (c2)--(c3); \draw[aw] (c3)--(c4); \draw[aw] (c4)--(c5);
\draw[aw] (c1.south) |- (csp.west); \draw[aw] (csp.east) -| (c3.south);
\draw[awd] (cot.north) -- (c4.south);

% 4. Dino U-Net Backbone Variants
\draw[black!35, line width=0.4pt] (0,7.5) rectangle (18.6,10.8);
\node[albl] at (0.3,10.35) {4.\ Dino U-Net Backbone Variants (Drop-In Encoder Swap)};
\node[bb, minimum width=2.2cm]  (d1) at (1.5,8.95) {Input Image\\256$\times$320};
\node[bbg, minimum width=4.6cm, minimum height=1.55cm] (d2) at (5.9,8.95) {\textbf{One Selected Frozen Backbone:}\\ViT-L/16 SAT-493M (303M, SAT norm)\\ViT-L/16 Web Ctrl (303M, ImgNet norm)\\DINOvTree-B QT (86M, fine-tuned)\\ConvNeXt-Tiny Web (27.8M, CNN)};
\node[bb, minimum width=2.9cm]  (d3) at (10.7,8.95) {Dino U-Net Decoder\\(2.91--3.25M)};
\node[bb, minimum width=2.3cm]  (d4) at (14.1,8.95) {FP32 Prob.\ Map\\+ CC (a$\ge$64)};
\node[bbb, minimum width=1.9cm] (d5) at (17.0,8.95) {Boxes};
\draw[aw] (d1)--(d2); \draw[aw] (d2)--(d3); \draw[aw] (d3)--(d4); \draw[aw] (d4)--(d5);

% 5. Thermal -> AOS Knowledge Distillation
\draw[black!35, line width=0.4pt] (0,3.6) rectangle (18.6,7.1);
\node[albl] at (0.3,6.65) {5.\ Thermal $\rightarrow$ AOS Knowledge Distillation (0 Extra Inference Cost)};
\node[bbd, minimum width=3.1cm] (e1t) at (2.2,5.75) {Sharp Thermal View\\Frozen Teacher (ViT-S/L)};
\node[bbd, minimum width=3.4cm] (e2t) at (6.7,5.75) {Feature / InfoNCE /\\620k Bridge Loss [Train-Only]};
\node[bb, minimum width=3.1cm]  (e1s) at (2.2,4.40) {AOS Thermal View\\256$\times$320};
\node[bbg, minimum width=3.4cm] (e2s) at (6.7,4.40) {Frozen ViT-S/16\\Student Encoder};
\node[bb, minimum width=3.2cm]  (e3s) at (11.3,4.40) {Distilled Dino U-Net\\Decoder (2.92M)};
\node[bbb, minimum width=2.8cm] (e4s) at (15.8,4.40) {Person Boxes\\(22.4\,ms/view)};
\draw[awd] (e1t)--(e2t); \draw[awd] (e2t.south)--(e2s.north); \draw[awd] (e2t.east) -| (e3s.north);
\draw[aw] (e1s)--(e2s); \draw[aw] (e2s)--(e3s); \draw[aw] (e3s)--(e4s);

% 6. Canonical 16-View Thermal Geometric Consensus
\draw[black!35, line width=0.4pt] (0,0.0) rectangle (18.6,3.2);
\node[albl] at (0.3,2.75) {6.\ Canonical 16-View Thermal Geometric Consensus (AOS)};
\node[bb, minimum width=2.8cm]  (f1) at (1.9,1.35) {16 Calibrated Views\\5.5\,m Aperture};
\node[bbg, minimum width=3.0cm] (f2) at (5.7,1.35) {Per-View Detector\\(shared weights)};
\node[bb, minimum width=3.0cm]  (f3) at (9.6,1.35) {COLMAP Ground-Plane\\Projection to Ref.\ View};
\node[bb, minimum width=2.5cm]  (f4) at (13.2,1.35) {Multi-View Clustering\\+ Score Calibration};
\node[bbb, minimum width=2.1cm] (f5) at (16.5,1.35) {Consensus\\Boxes};
\draw[aw] (f1)--(f2); \draw[aw] (f2)--(f3); \draw[aw] (f3)--(f4); \draw[aw] (f4)--(f5);
\end{tikzpicture}%
}
\caption{Single-model, backbone-variant, distillation, and multi-view consensus architectures (1--6). Dashed boxes/arrows are training-only.}
\label{fig:arch-single}
\end{figure}
""",
    )

    # ---------- PAGE 4: BLACK-BOX ARCHITECTURE DIAGRAMS 7-12 ----------
    _write_text(
        proj_dir / "diagrams/fig02_arch_fusion.tex",
        r"""\begin{figure}[H]
\centering
\resizebox{\textwidth}{!}{%
\begin{tikzpicture}[x=1cm,y=1cm]
% 7. Thermal Ensembles
\draw[black!35, line width=0.4pt] (0,19.1) rectangle (18.6,22.0);
\node[albl] at (0.3,21.55) {7.\ Complementary Thermal Ensembles (ConvNeXt-Tiny or ViT-L SAT + ViT-S)};
\node[bb, minimum width=2.1cm]  (g1) at (1.5,20.3) {Thermal\\Input};
\node[bbg, minimum width=3.0cm, minimum height=0.62cm] (g2a) at (5.1,20.80) {Model A: ViT-S (Orig / SAT-Dist.)};
\node[bbg, minimum width=3.0cm, minimum height=0.62cm] (g2b) at (5.1,19.80) {Model B: ConvNeXt-T or ViT-L SAT};
\node[bb, minimum width=3.6cm]  (g3) at (9.6,20.3) {Prob.\ Blend / Max / WBF\\or Selective Activation};
\node[bb, minimum width=2.4cm]  (g4) at (13.6,20.3) {Threshold /\\Consensus};
\node[bbb, minimum width=2.0cm] (g5) at (16.7,20.3) {Boxes};
\draw[aw] (g1.east) -- ++(0.35,0) |- (g2a.west); \draw[aw] (g1.east) -- ++(0.35,0) |- (g2b.west);
\draw[aw] (g2a.east) -- ++(0.55,0) |- ([yshift=0.20cm]g3.west); \draw[aw] (g2b.east) -- ++(0.55,0) |- ([yshift=-0.20cm]g3.west);
\draw[aw] (g3)--(g4); \draw[aw] (g4)--(g5);

% 8. Dual-Decoder Thermal Fusion (Original + SAT-Distilled)
\draw[black!35, line width=0.4pt] (0,15.3) rectangle (18.6,18.7);
\node[albl] at (0.3,18.25) {8.\ Dual-Decoder Thermal Fusion (Shared ViT-S/16: Original + SAT-Distilled)};
\node[bb, minimum width=2.0cm]  (h1) at (1.4,16.85) {16 Thermal\\Views};
\node[bbg, minimum width=2.4cm] (h2) at (4.2,16.85) {Shared Frozen\\ViT-S/16};
\node[bb, minimum width=2.7cm, minimum height=0.62cm] (h3a) at (7.5,17.42) {Orig.\ Decoder (Recall)};
\node[bb, minimum width=2.7cm, minimum height=0.62cm] (h3b) at (7.5,16.28) {SAT-Dist.\ Decoder (Loc.)};
\node[bb, minimum width=2.2cm, minimum height=0.62cm] (h4a) at (10.7,17.42) {16-View Cons.};
\node[bb, minimum width=2.2cm, minimum height=0.62cm] (h4b) at (10.7,16.28) {16-View Cons.};
\node[bb, minimum width=2.6cm, minimum height=1.20cm]  (h5) at (13.8,16.85) {Recall-Preserving\\Box Refinement};
\node[bbb, minimum width=2.0cm] (h6) at (16.8,16.85) {Boxes\\(0 TP lost)};
\draw[aw] (h1)--(h2);
\draw[aw] (h2.east) -- ++(0.35,0) |- (h3a.west); \draw[aw] (h2.east) -- ++(0.35,0) |- (h3b.west);
\draw[aw] (h3a)--(h4a); \draw[aw] (h3b)--(h4b);
\draw[aw] (h4a.east) -- ++(0.30,0) |- ([yshift=0.28cm]h5.west); \draw[aw] (h4b.east) -- ++(0.30,0) |- ([yshift=-0.28cm]h5.west);
\draw[aw] (h5)--(h6);

% 9. Original RGB-Thermal Fusion
\draw[black!35, line width=0.4pt] (0,11.5) rectangle (18.6,14.9);
\node[albl] at (0.3,14.45) {9.\ Original RGB--Thermal Fusion (Post-Consensus Rescue or WBF)};
\node[bbg, minimum width=4.6cm, minimum height=0.66cm] (i1a) at (2.8,13.60) {16 Thermal Views $\rightarrow$ Dino U-Net $\rightarrow$ Cons.};
\node[bb,  minimum width=4.6cm, minimum height=0.66cm] (i1b) at (2.8,12.40) {RGB Integral $\rightarrow$ LoRA FCOS / DINOvTree};
\node[bb, minimum width=3.6cm, minimum height=1.20cm]  (i2) at (8.4,13.00) {Alignment-Tolerant Match\\(Rescue or WBF)};
\node[bb, minimum width=2.6cm]  (i3) at (12.6,13.00) {Platt Score\\Calibration};
\node[bbb, minimum width=2.2cm] (i4) at (16.2,13.00) {RGB--T\\Boxes};
\draw[aw] (i1a.east) -- ++(0.75,0) |- ([yshift=0.28cm]i2.west); \draw[aw] (i1b.east) -- ++(0.75,0) |- ([yshift=-0.28cm]i2.west);
\draw[aw] (i2)--(i3); \draw[aw] (i3)--(i4);

% 10. Tri-Branch Thermal-RGB Fusion
\draw[black!35, line width=0.4pt] (0,7.2) rectangle (18.6,11.1);
\node[albl] at (0.3,10.65) {10.\ Tri-Branch Thermal--RGB Fusion (Balanced: 98.44\% R25m, 71.26\% AP50, 33.6\,ms/view)};
\node[bb, minimum width=1.9cm]  (j1) at (1.3,9.30) {16 Thermal\\Views};
\node[bbg, minimum width=2.2cm] (j2) at (3.9,9.30) {Shared\\ViT-S/16};
\node[bb, minimum width=2.3cm, minimum height=0.60cm] (j3a) at (6.7,9.86) {Orig.\ Decoder};
\node[bb, minimum width=2.3cm, minimum height=0.60cm] (j3b) at (6.7,8.74) {SAT-Dist.\ Dec.};
\node[bb, minimum width=2.0cm, minimum height=0.60cm] (j4a) at (9.4,9.86) {Consensus};
\node[bb, minimum width=2.0cm, minimum height=0.60cm] (j4b) at (9.4,8.74) {Consensus};
\node[bb, minimum width=2.2cm, minimum height=1.20cm]  (j5) at (12.0,9.30) {Box\\Refinement};
\node[bb, minimum width=5.9cm, minimum height=0.62cm] (jrgb) at (6.9,7.72) {Calibrated RGB Integral $\rightarrow$ DINOv3 LoRA Full-MVR FCOS};
\node[bbb, minimum width=2.1cm, minimum height=1.05cm] (j6) at (14.7,9.30) {Thermal-Primary\\RGB Rescue};
\node[bbb, minimum width=1.7cm] (j7) at (17.2,9.30) {Final\\Boxes};
\draw[aw] (j1)--(j2);
\draw[aw] (j2.east) -- ++(0.25,0) |- (j3a.west); \draw[aw] (j2.east) -- ++(0.25,0) |- (j3b.west);
\draw[aw] (j3a)--(j4a); \draw[aw] (j3b)--(j4b);
\draw[aw] (j4a.east) -- ++(0.22,0) |- ([yshift=0.28cm]j5.west); \draw[aw] (j4b.east) -- ++(0.22,0) |- ([yshift=-0.28cm]j5.west);
\draw[aw] (j5)--(j6);
\draw[aw] (jrgb.east) -| (j6.south);
\draw[aw] (j6)--(j7);

% 11. Distilled Thermal + RGB Pre-Consensus Fusion
\draw[black!35, line width=0.4pt] (0,3.5) rectangle (18.6,6.8);
\node[albl] at (0.3,6.35) {11.\ Distilled Thermal + RGB Pre-Consensus Fusion (Max Loc.: 86.30\% AP50, 94.79\% R25m, 57.4\,ms/view)};
\node[bbg, minimum width=4.6cm, minimum height=0.64cm] (k1a) at (2.8,5.50) {16 Thermal Views $\rightarrow$ SAT-Dist.\ ViT-S};
\node[bb,  minimum width=4.6cm, minimum height=0.64cm] (k1b) at (2.8,4.35) {16 RGB Views $\rightarrow$ LoRA Full-MVR FCOS};
\node[bb, minimum width=3.3cm, minimum height=1.20cm]  (k2) at (8.1,4.92) {Per-View Pre-Consensus\\RGB Rescue};
\node[bb, minimum width=3.1cm]  (k3) at (12.2,4.92) {16-View Geometric\\Consensus (COLMAP)};
\node[bbb, minimum width=2.3cm] (k4) at (16.3,4.92) {Final\\Boxes};
\draw[aw] (k1a.east) -- ++(0.65,0) |- ([yshift=0.28cm]k2.west); \draw[aw] (k1b.east) -- ++(0.65,0) |- ([yshift=-0.28cm]k2.west);
\draw[aw] (k2)--(k3); \draw[aw] (k3)--(k4);

% 12. Strict Cross-Modal AND (Negative Control)
\draw[black!35, line width=0.4pt] (0,0.0) rectangle (18.6,3.1);
\node[albl] at (0.3,2.65) {12.\ Strict Cross-Modal AND (Negative Control --- Fails Under Occlusion: 13--16\% R25)};
\node[bbg, minimum width=4.4cm, minimum height=0.62cm] (l1a) at (2.8,1.78) {Thermal: Occluded Person Detected};
\node[bb,  minimum width=4.4cm, minimum height=0.62cm] (l1b) at (2.8,0.82) {RGB: Blocked by Leaves (No Box)};
\node[bbd, minimum width=3.6cm, minimum height=1.18cm] (l2) at (8.4,1.30) {Require Thermal $\wedge$ RGB\\(Strict AND Gate)};
\node[bbd, minimum width=3.6cm] (l3) at (14.2,1.30) {True Person Deleted\\(Recall Collapses)};
\draw[aw] (l1a.east) -- ++(0.80,0) |- ([yshift=0.25cm]l2.west); \draw[aw] (l1b.east) -- ++(0.80,0) |- ([yshift=-0.25cm]l2.west);
\draw[awd] (l2)--(l3);
\end{tikzpicture}%
}
\caption{Ensemble, dual-decoder, and RGB--thermal fusion architectures (7--12). Solid boxes = inference path; dashed boxes = negative control.}
\label{fig:arch-fusion}
\end{figure}
""",
    )

    # ---------- 4 CLEAN PAGES ----------
    _write_text(
        proj_dir / "pages/01_single_models.tex",
        r"""\begin{center}
{\sffamily\bfseries\large LogXY --- Benchmark Tables \& Architecture Diagrams}\\[-1pt]
{\sffamily\scriptsize R25/R50 = Recall@IoU 0.25/0.50 $|$ AP50/AP75 = Avg.\ Precision $|$ FROC25 = Recall at $\le$0.425 FP/img $|$ Bold FP $>$ 0.425}
\end{center}
\section{1.\ Single-Model \& Distillation Experiments}
\input{tables/tab01_rgb}
\vspace{2pt}
\input{tables/tab02_ir_single}
\vspace{2pt}
\input{tables/tab03_aos_single}
""",
    )

    _write_text(
        proj_dir / "pages/02_fusions.tex",
        r"""\section{2.\ Fusion, Ensemble \& Selected Operating Profiles}
\input{tables/tab04_ir_fusion}
\vspace{2pt}
\input{tables/tab05_aos_th_fusion}
\vspace{2pt}
\input{tables/tab06_aos_mm_fusion}
\vspace{2pt}
\input{tables/tab07_selected}
""",
    )

    _write_text(
        proj_dir / "pages/03_arch_single.tex",
        r"""\section{3.\ Architecture Diagrams (1--6): Single Models, Backbones \& Distillation}
\input{diagrams/fig01_arch_single}
""",
    )

    _write_text(
        proj_dir / "pages/04_arch_fusion.tex",
        r"""\section{4.\ Architecture Diagrams (7--12): Ensembles \& RGB--Thermal Fusion}
\input{diagrams/fig02_arch_fusion}
\vspace{3pt}
{\sffamily\scriptsize\textbf{Notes:} 6 positive AOS scenes (192 repeated GTs; min exact sign-flip $p=0.03125$). Protected \texttt{TEST} splits remain locked. Zero real pixel-level human silhouettes exist locally. Cross-dataset shift (\texttt{POP}/\texttt{AIResQ}) remains unresolved. Frozen primary reference unchanged.}
""",
    )

    _write_text(
        proj_dir / "main.tex",
        r"""\RequirePackage{fix-cm}
\documentclass[10pt,a4paper]{article}
\input{preamble}
\begin{document}
\fontsize{8.5}{10.2}\selectfont
\input{pages/01_single_models}
\clearpage
\input{pages/02_fusions}
\clearpage
\input{pages/03_arch_single}
\clearpage
\input{pages/04_arch_fusion}
\end{document}
""",
    )

    _write_text(
        proj_dir / "README.md",
        """# LogXY Benchmark Tables & Architecture Diagrams (Editable LaTeX)

Minimalist 4-page A4 monochrome summary (commit `33ddd6f`). No references or prose fluff:
- Page 1: Single-model & distillation benchmark tables (RGB, IR, AOS Thermal MV).
- Page 2: Fusion & ensemble benchmark tables + 6 selected operating profiles.
- Pages 3--4: Sequential black-box TikZ architecture diagrams (1--12).

## Reproduce PDF

```bash
tectonic --keep-logs --keep-intermediates main.tex
tectonic --keep-logs --keep-intermediates main.tex
```
""",
    )

    fig_rows = [
        {"exhibit_id": "fig:arch-single", "type": "Figure", "tex_path": "diagrams/fig01_arch_single.tex", "caption": "Black-box architecture diagrams 1-6 (single models, backbones, distillation, consensus)"},
        {"exhibit_id": "fig:arch-fusion", "type": "Figure", "tex_path": "diagrams/fig02_arch_fusion.tex", "caption": "Black-box architecture diagrams 7-12 (ensembles, dual-decoder, RGB-thermal fusion, strict AND)"},
        {"exhibit_id": "tab:rgb", "type": "Table", "tex_path": "tables/tab01_rgb.tex", "caption": "ForestPersons RGB single-frame benchmarks"},
        {"exhibit_id": "tab:ir-single", "type": "Table", "tex_path": "tables/tab02_ir_single.tex", "caption": "ForestPersonsIR val600 single models and distillation"},
        {"exhibit_id": "tab:aos-single", "type": "Table", "tex_path": "tables/tab03_aos_single.tex", "caption": "Real AOS thermal multi-view single models and distillation"},
        {"exhibit_id": "tab:ir-fusion", "type": "Table", "tex_path": "tables/tab04_ir_fusion.tex", "caption": "ForestPersonsIR val600 thermal ensembles and fusions"},
        {"exhibit_id": "tab:aos-th-fusion", "type": "Table", "tex_path": "tables/tab05_aos_th_fusion.tex", "caption": "Real AOS thermal multi-view ensembles and dual-decoder fusion"},
        {"exhibit_id": "tab:aos-mm-fusion", "type": "Table", "tex_path": "tables/tab06_aos_mm_fusion.tex", "caption": "Real AOS RGB-thermal multi-view fusion"},
        {"exhibit_id": "tab:selected", "type": "Table", "tex_path": "tables/tab07_selected.tex", "caption": "Six selected AOS operating profiles"},
    ]
    return prov_rows, fig_rows


def _find_bin(name: str) -> str:
    env_path = f"/opt/homebrew/bin:/usr/local/bin:{os.environ.get('PATH', '')}"
    p = shutil.which(name, path=env_path)
    if not p:
        raise FileNotFoundError(f"Required binary not found: {name}")
    return p


def _compile_twice(work_dir: Path, tectonic: str) -> tuple[str, str]:
    logs = []
    for pass_idx in (1, 2):
        res = subprocess.run(
            [tectonic, "--keep-logs", "--keep-intermediates", "main.tex"],
            cwd=work_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        logs.append(f"=== PASS {pass_idx} (rc={res.returncode}) ===\n{res.stdout}\n{res.stderr}")
        if res.returncode != 0:
            raise RuntimeError(f"Tectonic pass {pass_idx} failed:\n" + "\n".join(logs))
    main_log = (work_dir / "main.log").read_text(encoding="utf-8", errors="replace")
    return "\n".join(logs), main_log


def _make_clean_zip(proj_dir: Path, zip_path: Path) -> tuple[int, str]:
    keep_exts = {".tex", ".md"}
    count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(proj_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in keep_exts:
                arc = f"Editable_LaTeX/{p.relative_to(proj_dir).as_posix()}"
                zf.write(p, arcname=arc)
                count += 1
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert zf.testzip() is None, "Corrupt ZIP"
    return count, _sha256(zip_path)


def _validate_pdf_and_rebuild(
    proj_dir: Path,
    pdf_path: Path,
    zip_path: Path,
    main_log: str,
    anchors: list[dict[str, str]],
) -> dict[str, Any]:
    tectonic = _find_bin("tectonic")
    pdfinfo = _find_bin("pdfinfo")
    pdftotext = _find_bin("pdftotext")

    bad_hits = [
        line for line in main_log.splitlines()
        if re.search(r"^(?:!|Overfull|Underfull|Missing character)|LaTeX Warning:|Package .* Warning:|Reference .* undefined|Citation .* undefined", line)
    ]

    info = subprocess.check_output([pdfinfo, str(pdf_path)], text=True)
    m_pg = re.search(r"^Pages:\s+(\d+)", info, re.M)
    m_sz = re.search(r"^Page size:\s+([\d.]+)\s+x\s+([\d.]+)\s+pts", info, re.M)
    pages = int(m_pg.group(1)) if m_pg else -1
    w_pt, h_pt = (float(m_sz.group(1)), float(m_sz.group(2))) if m_sz else (0.0, 0.0)
    assert pages == 4, f"Expected exactly 4 A4 pages, got {pages}"
    assert abs(w_pt - 595.28) < 1.5 and abs(h_pt - 841.89) < 1.5, f"Not A4: {w_pt}x{h_pt}"

    txt = subprocess.check_output([pdftotext, str(pdf_path), "-"], text=True)
    for bad_tok in ("??", "\ufffd", "/Users/", "/home/", "TODO", "TBD", "WANDB_API_KEY"):
        assert bad_tok not in txt, f"Forbidden token in PDF text: {bad_tok}"
    for bad_ci in ("davide", "supervisor"):
        assert bad_ci not in txt.lower(), f"Forbidden wording in PDF text: {bad_ci}"
    for anc in anchors:
        for tok in (anc["R25_micro_pct"], anc["R50_pct"], anc["AP50_pct"], anc["FP25_img"]):
            assert tok in txt, f"Anchor value {tok} missing for {anc['architecture']}"

    with tempfile.TemporaryDirectory(prefix="logxy_indep_latex_") as td:
        tmp = Path(td)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp)
        indep_dir = tmp / "Editable_LaTeX"
        _compile_twice(indep_dir, tectonic)
        indep_pdf = indep_dir / "main.pdf"
        indep_info = subprocess.check_output([pdfinfo, str(indep_pdf)], text=True)
        indep_pages = int(re.search(r"^Pages:\s+(\d+)", indep_info, re.M).group(1))
        indep_txt = subprocess.check_output([pdftotext, str(indep_pdf), "-"], text=True)
        assert indep_pages == pages, f"Rebuild pages mismatch: {indep_pages} vs {pages}"
        assert indep_txt == txt, "Independent ZIP rebuild text differs from primary PDF!"

    tectonic_ver = subprocess.check_output([tectonic, "--version"], text=True).strip()
    return {
        "compiler": tectonic_ver,
        "pages": pages,
        "page_size_pts": f"{w_pt:.2f} x {h_pt:.2f}",
        "pdf_sha256": _sha256(pdf_path),
        "pdf_bytes": pdf_path.stat().st_size,
        "warning_lines": bad_hits,
        "independent_zip_rebuild_pages": indep_pages,
        "independent_zip_rebuild_text_identical": True,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--skip-compile", action="store_true", help="Generate editable LaTeX and provenance only (CI dry-run)")
    p.add_argument("--sync-repo-docs", action="store_true", help="Copy sanitized provenance/manifests/validation report into docs/publication/final_summary/")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    proj_dir = out_dir / "Editable_LaTeX"
    if proj_dir.exists():
        shutil.rmtree(proj_dir)
    proj_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading verified CSV/JSON sources & checking 6 anchor profiles...", flush=True)
    src = _load_all_sources()
    anchors = _verify_anchors(src)
    pres = _verify_preservation(Path(args.artifact_root))

    print("[2/5] Generating minimalist 4-page LaTeX project (tables + black-box diagrams)...", flush=True)
    prov_rows, fig_rows = _generate_tex_project(proj_dir, src, anchors)
    _write_csv(out_dir / "benchmark_source_provenance.csv", prov_rows)
    _write_csv(out_dir / "figure_manifest.csv", fig_rows)

    zip_path = out_dir / "Editable_LaTeX.zip"
    zip_count, zip_sha = _make_clean_zip(proj_dir, zip_path)

    if not args.skip_compile:
        print("[3/5] Compiling PDF (2 Tectonic passes)...", flush=True)
        tectonic = _find_bin("tectonic")
        comp_log, main_log = _compile_twice(proj_dir, tectonic)
        _write_text(out_dir / "compilation.log", comp_log)
        pdf_path = out_dir / "LogXY_Final_Publication_Benchmark_and_Architectures.pdf"
        shutil.copy2(proj_dir / "main.pdf", pdf_path)

        print("[4/5] Validating 4 A4 pages, zero warnings, anchors & independent ZIP rebuild...", flush=True)
        val = _validate_pdf_and_rebuild(proj_dir, pdf_path, zip_path, main_log, anchors)
        if val["warning_lines"]:
            print("WARNING LINES DETECTED:\n" + "\n".join(val["warning_lines"][:30]), file=sys.stderr, flush=True)
            sys.exit(2)
        report_md = f"""# Compilation & Validation Report — Minimalist 4-Page Benchmark & Architecture Summary

Anchor commit: `33ddd6f` (Stages `11.1–11.12I`; **zero** references, **zero** new training, inference, W&B runs, or protected `TEST` access).

## Build & Reproduction Summary

| Check | Result |
|---|---|
| Compiler | `{val['compiler']}` |
| Pages / Geometry | `{val['pages']}` A4 pages (`{val['page_size_pts']}` pts) |
| Primary PDF | `LogXY_Final_Publication_Benchmark_and_Architectures.pdf` (`{val['pdf_bytes']}` bytes, SHA-256 `{val['pdf_sha256']}`) |
| Clean Editable ZIP | `Editable_LaTeX.zip` (`{zip_count}` source files, SHA-256 `{zip_sha}`) |
| Independent ZIP Rebuild | `{val['independent_zip_rebuild_pages']}` pages, extracted text **100% identical** |
| LaTeX Warnings / Overfull / Underfull | **`0`** |
| References / Citations | **`0`** (omitted by request) |
| Exhibits | `2` black-box diagram sheets (`12` architectures) + `7` `booktabs` tables (`9` total) |
| All 6 Anchor Profiles Verified | **6/6 exact match** against source CSVs |
| Preserved Workbooks Verified | `{pres.get('workbooks_verified', 'skipped')}` (`Stage 11.12I` 165-sheet SHA-256 `{pres.get('stage_11_12i_wb_sha256', 'N/A')}`) |
| Bibliographies Preserved | `225` internship / `237` publication (unchanged) |
| Frozen Winner Status | `frozen_winner_changed = false` (`vits16_pseudo_16c7, min_area=64`) |
| Protected `TEST` Accessed | `false` (all 5 locks intact) |
| Stage `11.13` Started | `false` |

## Anchor Profile Verification

| Selected Architecture | R25 micro | R50 | AP50 | FP25/img | Empty FP | Source CSV |
|---|---:|---:|---:|---:|---:|---|
""" + "\n".join(
            f"| {a['architecture']} | {a['R25_micro_pct']}% | {a['R50_pct']}% | {a['AP50_pct']}% | {a['FP25_img']} | {a['empty_FP']} | `{a['source_csv']}` |"
            for a in anchors
        ) + "\n"
        _write_text(out_dir / "compilation_validation_report.md", report_md)
        if args.sync_repo_docs:
            REPO_DOC_DIR.mkdir(parents=True, exist_ok=True)
            for fn in ("benchmark_source_provenance.csv", "figure_manifest.csv", "compilation_validation_report.md"):
                shutil.copy2(out_dir / fn, REPO_DOC_DIR / fn)
        print(f"[5/5] SUCCESS | pages={val['pages']} | warnings=0 | pdf_sha={val['pdf_sha256'][:12]} | zip_sha={zip_sha[:12]}", flush=True)
    else:
        print(f"[3/5] --skip-compile set | editable project + {zip_count}-file ZIP generated | anchors=6/6 verified", flush=True)


if __name__ == "__main__":
    main()
