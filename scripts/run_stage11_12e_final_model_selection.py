#!/usr/bin/env python3
"""Stage 11.12E: Combined Architecture Benchmark & Final Publication Model Selection.

Pure CPU-only consolidation uniting Stages 11.1-11.12D plus archived MR-25/MR-28/Stage 9
benchmarks. ZERO retraining, ZERO inference, ZERO architecture search, ZERO protected TEST
split access, and ZERO fabricated metrics.

Outputs:
  - docs/publication/stage_11_12e/ (8 structured CSVs + stage_11_12e_summary.json)
  - outputs/stage11_12e_final_model_selection/figures/ (6 publication-grade PNGs)
  - outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12E.xlsx (129 sheets)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_SRC_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from forestpersons.experiment_tracking import (
    ExperimentTracker,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.paths import ProjectPaths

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
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r:
            if k not in seen:
                cols.append(k)
                seen.add(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})


def _flt(val: Any, nd: int = 4) -> str:
    if val is None or str(val).strip() in ("", "N/A", "nan", "None"):
        return "N/A"
    return f"{float(val):.{nd}f}"


def _fval(val: Any) -> float | None:
    if val is None or str(val).strip() in ("", "N/A", "nan", "None"):
        return None
    return float(val)


def _index_by(rows: Sequence[dict[str, str]], key: str) -> dict[str, dict[str, str]]:
    return {r[key]: r for r in rows}


def _count_bib(path: Path) -> int:
    return len(re.findall(r"^@\w+\{[^,\s]+,", path.read_text(encoding="utf-8"), re.M))


def _pareto_mask_max_min(points: Sequence[tuple[float, float]]) -> list[bool]:
    """Return True if point (maximize x, minimize y) is non-dominated."""
    n = len(points)
    out = [True] * n
    for i in range(n):
        xi, yi = points[i]
        for j in range(n):
            if i == j:
                continue
            xj, yj = points[j]
            if (xj >= xi and yj <= yi) and (xj > xi or yj < yi):
                out[i] = False
                break
    return out


def _pareto_mask_max_max(points: Sequence[tuple[float, float]]) -> list[bool]:
    """Return True if point (maximize x, maximize y) is non-dominated."""
    n = len(points)
    out = [True] * n
    for i in range(n):
        xi, yi = points[i]
        for j in range(n):
            if i == j:
                continue
            xj, yj = points[j]
            if (xj >= xi and yj >= yi) and (xj > xi or yj > yi):
                out[i] = False
                break
    return out


def _build_cumulative_workbook(
    wb_in: Path,
    wb_out: Path,
    sheets: Sequence[tuple[str, Sequence[Mapping[str, Any]]]],
) -> tuple[int, str]:
    from openpyxl import load_workbook
    from openpyxl.styles import Font, PatternFill

    wb_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(wb_in, wb_out)
    wb = load_workbook(wb_out)
    hdr_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
    hdr_font = Font(color="FFFFFF", bold=True)
    for title, rows in sheets:
        safe = title[:31]
        if safe in wb.sheetnames:
            del wb[safe]
        ws = wb.create_sheet(title=safe)
        if not rows:
            ws.append(["(empty)"])
            continue
        cols: list[str] = []
        seen: set[str] = set()
        for r in rows:
            for k in r:
                if k not in seen:
                    cols.append(k)
                    seen.add(k)
        ws.append(cols)
        for ci in range(1, len(cols) + 1):
            ws.cell(row=1, column=ci).fill = hdr_fill
            ws.cell(row=1, column=ci).font = hdr_font
        for r in rows:
            ws.append([r.get(c, "") for c in cols])
    wb.save(wb_out)
    n = len(wb.sheetnames)
    wb.close()
    return n, _sha256(wb_out)


def _generate_figures(
    fig_dir: Path,
    art_root: Path,
    *,
    unified_rows: Sequence[dict[str, Any]],
    cat_rows: Sequence[dict[str, Any]],
    ir_b_map: Mapping[str, dict[str, str]],
    ir_c_map: Mapping[str, dict[str, str]],
    ir_d_map: Mapping[str, dict[str, str]],
    aos_a_map: Mapping[str, dict[str, str]],
    aos_b_map: Mapping[str, dict[str, str]],
    aos_c_map: Mapping[str, dict[str, str]],
    aos_d_map: Mapping[str, dict[str, str]],
    pop_b_zs: Mapping[str, dict[str, str]],
    pop_b_rc: Mapping[str, dict[str, str]],
    pop_c_zs: Mapping[str, dict[str, str]],
    pop_c_rc: Mapping[str, dict[str, str]],
    pop_d_map: Mapping[str, dict[str, str]],
    rgb_fs_map: Mapping[str, dict[str, str]],
    rgb_114_map: Mapping[str, dict[str, str]],
) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    from PIL import Image

    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # ---- Fig 01: Final Unified Architecture Diagram ----
    fig, ax = plt.subplots(figsize=(15.4, 7.6), dpi=160)
    ax.set_xlim(0, 15.4)
    ax.set_ylim(0, 7.6)
    ax.axis("off")

    def _box(x: float, y: float, w: float, h: float, title: str, sub: str, fc: str, ec: str, lw: float = 1.9, fs: float = 8.4) -> None:
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.09,rounding_size=0.14", fc=fc, ec=ec, lw=lw))
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center", fontsize=fs, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + h * 0.29, sub, ha="center", va="center", fontsize=7.0, color="#334155")

    def _arr(x1: float, y1: float, x2: float, y2: float, col: str = "#334155") -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.6, color=col))

    # Header
    ax.text(7.7, 7.18, "Stage 11.12E — LogXY Final Unified Architecture & Routing Map", ha="center", fontsize=13.4, fontweight="bold", color="#0F172A")
    ax.text(7.7, 6.84, "Stages 11.1–11.12E Consolidation · Exact FP32 Thermal ProbMaps · Zero Protected TEST Access · Frozen Winner Unchanged", ha="center", fontsize=8.5, color="#475569")

    # Left column: Input Modalities
    _box(0.3, 4.95, 2.35, 1.30, "UAV Thermal LWIR", "ForestPersonsIR (400/100/600)\nAOS 4024677 (O1–O6, F8/F10)\nPOP dev200 (ZS & cal200)", "#FEE2E2", "#DC2626")
    _box(0.3, 2.85, 2.35, 1.30, "Calibrated RGB Views", "ForestPersons (holdout1200)\nRGB eval200 (219 GT)\nAOS H-Warped (564 views)", "#DBEAFE", "#2563EB")
    _box(0.3, 0.85, 2.35, 1.25, "Multi-View Geometry", "COLMAP Poses (N=16, R=5.5 m)\nGLV Focus + Canonical MR-25\n(Exact plane back-projection)", "#FEF3C7", "#D97706")

    # Middle-Left: Backbone Families
    _box(3.3, 5.15, 3.05, 1.15, "Frozen Winner: ViT-S/16 Web", "Dino U-Net Pseudo-Mask (16C.7, a64)\n2.92M params · 23.6/33.6 ms · empty=0.0", "#D1FAE5", "#059669", lw=2.6)
    _box(3.3, 3.75, 3.05, 1.05, "Thermal Specialists (11.12B/C)", "ConvNeXt-T (11.5, 1.70× faster, AP75=0.827)\nViT-L SAT-493M (11.2, IR R50=0.973)", "#E0F2FE", "#0284C7")
    _box(3.3, 2.35, 3.05, 1.05, "SAT→ViT-S KD Bridge (11.12D)", "620k Training-Only Params (0 Infer Cost!)\nArm 3: AOS AP50=0.611 · IR R50=0.962", "#EDE9FE", "#7C3AED")
    _box(3.3, 0.85, 3.05, 1.15, "RGB Detector Branches", "YOLO11s (holdout1200 R50=0.906)\nLoRA FCOS (MR-28) | DINOvTree-B QT (11.4)", "#DBEAFE", "#1D4ED8")

    # Middle-Right: Fusion / Consensus Engines
    _box(7.05, 4.95, 3.25, 1.35, "Canonical MR-25 Consensus", "Unimodal AOS Thermal Winner\nFROC25=0.9948 · R25m=0.9844 · FP25=0.333\nEmpty-Forest FP=0.0000 (Locked)", "#D1FAE5", "#059669", lw=2.4)
    _box(7.05, 3.15, 3.25, 1.35, "Thermal–Thermal Fusion", "11.12B E6a/b: IR FP50 0.220 · AP75 0.834\n11.12C E4a WBF: IR R50 0.973 · FP50 0.288\n11.12C E10a SelAct: 1.75× AOS Speedup", "#E0F2FE", "#0284C7")
    _box(7.05, 1.25, 3.25, 1.45, "RGB–Thermal Multi-View", "MR-28 B P2b Rescue: R25m=0.9896, AP50=0.556\nMR-28 B P1a Loc: AP50=0.908 (FP=0.467!)\n11.12A E DINOvTree: NS vs A (p_holm=1.0)", "#F1F5F9", "#475569")

    # Right column: 8-Profile Decision Outputs
    _box(11.0, 4.10, 4.05, 2.25, "Primary Frozen Deployment", "AOS Thermal MV: ViT-S 16C.7 + MR-25\nStandalone Thermal (IR 3k): LoRA/Frozen MVR\nStandalone RGB: YOLO11s (train5000)\nFP Budget ≤0.425 · Zero Empty-Forest FP", "#DCFCE7", "#15803D", lw=2.4)
    _box(11.0, 1.15, 4.05, 2.55, "Specialized Optional Profiles\n(Awaiting Author Sign-Off)", "Max Recall (RGB+T): MR-28 B P2b (0.9896)\nMax Loc (0-Overhead): 11.12D Arm 3 (0.611)\nMax Loc (RGB+T, >budget): P1a (0.908)\nIR FP Cut: 11.12B E6a/b (0.220) / E10 CTRL\nCross-Dataset Shift: UNSOLVED (POP/AIResQ)", "#F8FAFC", "#334155")

    # Connectors
    _arr(2.70, 5.70, 3.25, 5.72, "#DC2626")
    _arr(2.70, 5.45, 3.25, 4.30, "#DC2626")
    _arr(2.70, 5.20, 3.25, 2.95, "#7C3AED")
    _arr(2.70, 3.40, 3.25, 1.60, "#2563EB")
    _arr(2.70, 1.45, 7.00, 5.15, "#D97706")
    _arr(6.40, 5.72, 7.00, 5.65, "#059669")
    _arr(6.40, 4.28, 7.00, 3.90, "#0284C7")
    _arr(6.40, 2.88, 7.00, 5.30, "#7C3AED")
    _arr(6.40, 1.45, 7.00, 1.95, "#1D4ED8")
    _arr(10.35, 5.60, 10.95, 5.35, "#15803D")
    _arr(10.35, 3.82, 10.95, 2.80, "#0284C7")
    _arr(10.35, 1.98, 10.95, 2.15, "#475569")

    # Footer bar
    ax.add_patch(patches.FancyBboxPatch((0.3, 0.16), 14.75, 0.45, boxstyle="round,pad=0.05,rounding_size=0.08", fc="#FEF2F2", ec="#DC2626", lw=1.2))
    ax.text(7.675, 0.385, "Key Guardrails: TEST Splits Strictly Locked (IR test1376, RGB test, AOS F0–F7/F9/F11, POP test900, AIResQ) · 0 Real Pixel Masks (Tier 2 Synthetic Only) · 14 Workbooks Preserved", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#991B1B")

    fn = "01_final_unified_architecture_diagram.png"
    fig.savefig(fig_dir / fn, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    saved.append(fn)

    # ---- Fig 02: AOS 40-vp Unified Pareto Frontier ----
    pts = [
        ("ViT-S 16C.7 (Frozen)", float(aos_a_map["A_thermal_only_mr25"]["LOSO_R25_micro"]), float(aos_a_map["A_thermal_only_mr25"]["LOSO_FP25"]), float(aos_a_map["A_thermal_only_mr25"]["AP50"]), "#059669", "s", 160),
        ("MR-28 B P2b Rescue", float(aos_a_map["B_lora_fcos_p2b_rescue"]["LOSO_R25_micro"]), float(aos_a_map["B_lora_fcos_p2b_rescue"]["LOSO_FP25"]), float(aos_a_map["B_lora_fcos_p2b_rescue"]["AP50"]), "#2563EB", "^", 140),
        ("MR-28 B P1a Loc (>b)", float(aos_a_map["B_lora_fcos_pre_mv_loc"]["LOSO_R25_micro"]), float(aos_a_map["B_lora_fcos_pre_mv_loc"]["LOSO_FP25"]), float(aos_a_map["B_lora_fcos_pre_mv_loc"]["AP50"]), "#1D4ED8", "v", 130),
        ("11.12A E DINOvTree P2b", float(aos_a_map["E_dinovtree_p2b_rescue_matched"]["LOSO_R25_micro"]), float(aos_a_map["E_dinovtree_p2b_rescue_matched"]["LOSO_FP25"]), float(aos_a_map["E_dinovtree_p2b_rescue_matched"]["AP50"]), "#9333EA", "o", 105),
        ("11.12B CNX E9b (50/50)", float(aos_b_map["E9b_perview_prob50_then_mv"]["LOSO_R25_micro"]), float(aos_b_map["E9b_perview_prob50_then_mv"]["LOSO_FP25"]), float(aos_b_map["E9b_perview_prob50_then_mv"]["AP50"]), "#0284C7", "o", 100),
        ("11.12B CNX E9b2 (Geom)", float(aos_b_map["E9b2_perview_geom_then_mv"]["LOSO_R25_micro"]), float(aos_b_map["E9b2_perview_geom_then_mv"]["LOSO_FP25"]), float(aos_b_map["E9b2_perview_geom_then_mv"]["AP50"]), "#0EA5E9", "x", 110),
        ("11.12C SAT E8c (Max)", float(aos_c_map["E8c_pv_prob_max_sat_mv"]["LOSO_R25_micro"]), float(aos_c_map["E8c_pv_prob_max_sat_mv"]["LOSO_FP25"]), float(aos_c_map["E8c_pv_prob_max_sat_mv"]["AP50"]), "#EA580C", "D", 115),
        ("11.12C SelAct SAT (1.75×)", float(aos_c_map["E10a_aos_sel_act_sat"]["LOSO_R25_micro"]), float(aos_c_map["E10a_aos_sel_act_sat"]["LOSO_FP25"]), float(aos_c_map["E10a_aos_sel_act_sat"]["AP50"]), "#F59E0B", "P", 125),
        ("11.12D Arm 0 (NoKD)", float(aos_d_map["arm0_nodistill"]["LOSO_R25_micro"]), float(aos_d_map["arm0_nodistill"]["LOSO_FP25"]), float(aos_d_map["arm0_nodistill"]["AP50"]), "#64748B", "o", 95),
        ("11.12D Arm 3 (SAT KD)", float(aos_d_map["arm3_sat_feat_kd"]["LOSO_R25_micro"]), float(aos_d_map["arm3_sat_feat_kd"]["LOSO_FP25"]), float(aos_d_map["arm3_sat_feat_kd"]["AP50"]), "#7C3AED", "*", 220),
        ("11.12D Arm 6 (Web Ctrl)", float(aos_d_map["arm6_web_feat_ctrl"]["LOSO_R25_micro"]), float(aos_d_map["arm6_web_feat_ctrl"]["LOSO_FP25"]), float(aos_d_map["arm6_web_feat_ctrl"]["AP50"]), "#94A3B8", "d", 90),
        ("11.12A CTRL Strict-AND", float(aos_a_map["CTRL_strict_and_agree_dinovtree"]["LOSO_R25_micro"]), float(aos_a_map["CTRL_strict_and_agree_dinovtree"]["LOSO_FP25"]), float(aos_a_map["CTRL_strict_and_agree_dinovtree"]["AP50"]), "#DC2626", "X", 110),
    ]
    offsets_l = {
        "ViT-S 16C.7 (Frozen)": (-105, -13), "MR-28 B P2b Rescue": (-90, 9), "MR-28 B P1a Loc (>b)": (-55, -16),
        "11.12A E DINOvTree P2b": (-58, 12), "11.12B CNX E9b (50/50)": (8, -4), "11.12B CNX E9b2 (Geom)": (9, 6),
        "11.12C SAT E8c (Max)": (9, -8), "11.12C SelAct SAT (1.75×)": (9, -10), "11.12D Arm 0 (NoKD)": (-60, -13),
        "11.12D Arm 3 (SAT KD)": (10, -2), "11.12D Arm 6 (Web Ctrl)": (-60, 9), "11.12A CTRL Strict-AND": (8, 4),
    }
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 6.4))
    for nm, r25, fp25, ap50, col, mk, sz in pts:
        ec_kw = {} if mk in ("x", "X") else {"edgecolors": "#0F172A", "linewidths": 0.9}
        if r25 > 0.5:
            axes[0].scatter(fp25, r25, c=col, marker=mk, s=sz, zorder=4, **ec_kw)
            dx, dy = offsets_l.get(nm, (6, 4))
            axes[0].annotate(nm, (fp25, r25), xytext=(dx, dy), textcoords="offset points", fontsize=7.0, color="#0F172A")
        axes[1].scatter(r25, ap50, c=col, marker=mk, s=sz, zorder=4, label=nm, **ec_kw)
        if nm in ("ViT-S 16C.7 (Frozen)", "MR-28 B P2b Rescue", "MR-28 B P1a Loc (>b)", "11.12C SAT E8c (Max)", "11.12D Arm 3 (SAT KD)", "11.12D Arm 6 (Web Ctrl)", "11.12D Arm 0 (NoKD)", "11.12A CTRL Strict-AND"):
            dx, dy = {"ViT-S 16C.7 (Frozen)": (-120, -12), "MR-28 B P2b Rescue": (-110, 6), "MR-28 B P1a Loc (>b)": (-120, -10), "11.12C SAT E8c (Max)": (-105, -14), "11.12D Arm 3 (SAT KD)": (-95, 10), "11.12D Arm 6 (Web Ctrl)": (-110, -12), "11.12D Arm 0 (NoKD)": (-90, -16), "11.12A CTRL Strict-AND": (8, 4)}[nm]
            axes[1].annotate(nm, (r25, ap50), xytext=(dx, dy), textcoords="offset points", fontsize=7.2, color="#0F172A")
    axes[0].axvline(0.425, color="#DC2626", ls="--", lw=1.7, label="0.425 FP budget")
    axes[0].axvspan(0.425, 0.52, color="#FEE2E2", alpha=0.35, label="Over budget")
    axes[0].set_xlim(0.22, 0.51); axes[0].set_ylim(0.86, 1.008)
    axes[0].set_xlabel("LOSO FP25 / image (lower is better)", fontweight="bold"); axes[0].set_ylabel("LOSO Recall25 micro (higher is better)", fontweight="bold")
    axes[0].set_title("AOS 40-vp: Recall25 vs FP25 (Strict-AND at 0.162 omitted)", fontweight="bold"); axes[0].grid(alpha=0.3); axes[0].legend(loc="lower left", fontsize=7.8)
    axes[1].set_xlim(0.10, 1.03); axes[1].set_ylim(-0.02, 0.99)
    axes[1].set_xlabel("LOSO Recall25 micro", fontweight="bold"); axes[1].set_ylabel("Strict AP50 (higher is better)", fontweight="bold")
    axes[1].set_title("AOS 40-vp: Strict AP50 vs Recall25 Across All Families", fontweight="bold"); axes[1].grid(alpha=0.3)
    fig.suptitle("Stage 11.12E — Unified AOS Zenodo 4024677 Pareto Landscape (Stages 11.1–11.12D)", fontsize=12.6, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fn = "02_aos_40vp_unified_pareto_all_families.png"
    fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # ---- Fig 03: IR val600 & Standalone RGB Unified Comparison ----
    ir_items = [
        ("ViT-S 16C.7 (Frozen)", ir_b_map["E1_vits_only"]),
        ("ConvNeXt-T (11.5)", ir_b_map["E1_convnext_only"]),
        ("ViT-L SAT-493M (11.2)", ir_c_map["E1_vitl_sat_only"]),
        ("ViT-L Web Ctrl (11.3)", ir_c_map["E1_vitl_web_only"]),
        ("11.12B E6a/b Blend 50/50", ir_b_map["E6a_prob_weighted"]),
        ("11.12B E6d Prob Max", ir_b_map["E6d_prob_max"]),
        ("11.12B E10 CTRL Agree", ir_b_map["E10_CTRL_agree_only"]),
        ("11.12C E4a WBF ViT-S+SAT", ir_c_map["E4a_wbf_vits_sat"]),
        ("11.12C E7c ProbMax SAT", ir_c_map["E7c_prob_max_sat"]),
        ("11.12D Arm 3 SAT→ViT-S KD", ir_d_map["arm3_sat_feat_kd"]),
        ("11.12D Arm 6 Web→ViT-S Ctrl", ir_d_map["arm6_web_feat_ctrl"]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 6.4), gridspec_kw={"width_ratios": [1.35, 1.0]})
    yy = np.arange(len(ir_items))
    axes[0].barh(yy - 0.25, [float(d["R50"]) for _, d in ir_items], 0.23, label="Recall50", color="#2563EB")
    axes[0].barh(yy, [float(d["AP75"]) for _, d in ir_items], 0.23, label="AP75", color="#059669")
    axes[0].barh(yy + 0.25, [float(d["FP50_img"]) for _, d in ir_items], 0.23, label="FP50/img", color="#EA580C")
    axes[0].axvline(0.425, color="#DC2626", ls="--", lw=1.4, label="0.425 FP budget")
    axes[0].set_yticks(yy); axes[0].set_yticklabels([n for n, _ in ir_items], fontsize=8.0); axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.08); axes[0].grid(axis="x", alpha=0.3); axes[0].set_title("IR val600 (Matched a64 Across All Families)", fontweight="bold")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=4, fontsize=7.9)

    rgb_items = [
        ("YOLO11s [holdout1200]", float(rgb_fs_map["rgb"]["R50"]), float(rgb_fs_map["rgb"]["AP50"]), float(rgb_fs_map["rgb"]["FP50"])),
        ("Frozen MVR [holdout1200]", float(rgb_fs_map["rgb_frozen"]["R50"]), float(rgb_fs_map["rgb_frozen"]["AP50"]), float(rgb_fs_map["rgb_frozen"]["FP50"])),
        ("LoRA MVR [holdout1200]", float(rgb_fs_map["rgb_lora"]["R50"]), float(rgb_fs_map["rgb_lora"]["AP50"]), float(rgb_fs_map["rgb_lora"]["FP50"])),
        ("ViT-B Web U-Net [eval200]", float(rgb_114_map["vitb_web_base"]["R50"]), float(rgb_114_map["vitb_web_base"]["AP50"]), float(rgb_114_map["vitb_web_base"]["FP50_img"])),
        ("DINOvTree-B QT [eval200]", float(rgb_114_map["dinovtree_qt_base"]["R50"]), float(rgb_114_map["dinovtree_qt_base"]["AP50"]), float(rgb_114_map["dinovtree_qt_base"]["FP50_img"])),
    ]
    ry = np.arange(len(rgb_items))
    axes[1].barh(ry - 0.25, [x[1] for x in rgb_items], 0.23, label="Recall50", color="#2563EB")
    axes[1].barh(ry, [x[2] for x in rgb_items], 0.23, label="AP50", color="#7C3AED")
    axes[1].barh(ry + 0.25, [x[3] for x in rgb_items], 0.23, label="FP50/img", color="#EA580C")
    axes[1].axvline(0.425, color="#DC2626", ls="--", lw=1.4)
    axes[1].axhline(2.5, color="#64748B", ls=":", lw=1.2)
    axes[1].set_yticks(ry); axes[1].set_yticklabels([x[0] for x in rgb_items], fontsize=8.0); axes[1].invert_yaxis()
    axes[1].set_xlim(0, 1.08); axes[1].grid(axis="x", alpha=0.3); axes[1].set_title("Standalone RGB (Separate Splits — Do Not Pool!)", fontweight="bold")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, fontsize=7.9)
    fig.suptitle("Stage 11.12E — Unified Standalone Thermal (IR val600) & Standalone RGB Benchmarks", fontsize=12.4, fontweight="bold")
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fn = "03_ir_val600_and_rgb_unified_comparison.png"
    fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # ---- Fig 04: Cross-Dataset POP dev200 & Locked AIResQ Reference ----
    pop_items = [
        ("ViT-S 16C.7", pop_b_zs["E1_vits_only"], pop_b_rc["E1_vits_only"]),
        ("ConvNeXt-T (11.5)", pop_b_zs["E1_convnext_only"], pop_b_rc["E1_convnext_only"]),
        ("ViT-L SAT (11.2)", pop_c_zs["E1_vitl_sat_only"], pop_c_rc["E1_vitl_sat_only"]),
        ("11.12B E6a/b Blend", pop_b_zs["E6a_prob_weighted"], pop_b_rc["E6a_prob_weighted"]),
        ("11.12C E4a WBF SAT", pop_c_zs["E4a_wbf_vits_sat"], pop_c_rc["E4a_wbf_vits_sat"]),
        ("11.12C E7d Web 50/50", pop_c_zs["E7d_prob_equal50_web"], pop_c_rc["E7d_prob_equal50_web"]),
        ("11.12D Arm 0 (NoKD)", pop_d_map["arm0_nodistill"], None),
        ("11.12D Arm 3 (SAT KD)", pop_d_map["arm3_sat_feat_kd"], None),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8), sharey=True)
    py = np.arange(len(pop_items))
    axes[0].barh(py - 0.17, [float(z["R50"]) for _, z, _ in pop_items], 0.31, label="ZS R50 (a64)", color="#0EA5E9")
    axes[0].barh(py + 0.17, [float(rc["R50"]) if rc else 0.0 for _, _, rc in pop_items], 0.31, label="cal200 Recal R50", color="#1D4ED8")
    axes[0].set_yticks(py); axes[0].set_yticklabels([n for n, _, _ in pop_items], fontsize=8.3); axes[0].invert_yaxis()
    axes[0].set_xlim(0, 0.34); axes[0].grid(axis="x", alpha=0.3); axes[0].set_title("POP dev200: Recall50 (Severe Flight Shift)", fontweight="bold")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8.2)
    axes[1].barh(py - 0.17, [float(z["FP50_img"]) for _, z, _ in pop_items], 0.31, label="ZS FP50/img", color="#EA580C")
    axes[1].barh(py + 0.17, [float(rc["FP50_img"]) if rc else 0.0 for _, _, rc in pop_items], 0.31, label="cal200 Recal FP50/img", color="#DC2626")
    axes[1].axvline(0.425, color="#0F172A", ls="--", lw=1.7, label="0.425 FP budget")
    axes[1].set_xlim(0, 3.6); axes[1].grid(axis="x", alpha=0.3); axes[1].set_title("POP dev200: FP50/img (Only CNX Recal ≤0.425!)", fontweight="bold")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8.0)
    fig.text(0.5, 0.005, "Historical Locked AIResQ (Zenodo 17405074, ZIP NOT reopened): YOLO11s R50=0.0288 (FP=1.91), Frozen/LoRA MVR R50=0.0076 (FP=1.36/1.49) — Cross-dataset shift remains UNSOLVED.", ha="center", fontsize=8.0, color="#991B1B", fontweight="bold")
    fig.suptitle("Stage 11.12E — Cross-Dataset Generalization (POP dev200 Zero-Shot & Recalibrated vs 0.425 Budget)", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    fn = "04_cross_dataset_pop_and_fp_control.png"
    fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # ---- Fig 05: 8 Operational Category Winners Table Graphic ----
    import textwrap
    fig, ax = plt.subplots(figsize=(16.2, 8.2), dpi=160)
    ax.axis("off")
    col_labels = ["Category Profile", "Recommended Winner", "Key Metrics", "FP Budget", "Key Caveat / Alternative"]
    widths_ch = [22, 30, 36, 15, 36]
    table_data = [
        [
            textwrap.fill(r["category"], widths_ch[0]),
            textwrap.fill(r["primary_winner"], widths_ch[1]),
            textwrap.fill(r["headline_metrics"], widths_ch[2]),
            textwrap.fill(r["budget_status"], widths_ch[3]),
            textwrap.fill(r["caveat_short"], widths_ch[4]),
        ]
        for r in cat_rows
    ]
    tbl = ax.table(cellText=table_data, colLabels=col_labels, loc="center", cellLoc="left", colWidths=[0.15, 0.21, 0.26, 0.11, 0.27])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.0)
    tbl.scale(1.0, 2.95)
    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor("#0F172A")
            cell.set_text_props(color="white", fontweight="bold", fontsize=8.5)
        else:
            cell.set_facecolor("#F8FAFC" if row % 2 == 0 else "#FFFFFF")
            if col == 3 and "PASS" in cell.get_text().get_text():
                cell.set_facecolor("#DCFCE7")
                cell.set_text_props(color="#166534", fontweight="bold")
            elif col == 3 and "FAIL" in cell.get_text().get_text():
                cell.set_facecolor("#FEE2E2")
                cell.set_text_props(color="#991B1B", fontweight="bold")
        cell.set_edgecolor("#CBD5E1")
    ax.set_title("Stage 11.12E — Final Recommended Configuration Across All 8 Operational Profiles\n(Frozen Primary Winner Unchanged: DINOv3 ViT-S/16 Web + Dino U-Net, 16C.7, min_area=64)", fontsize=12.4, fontweight="bold", pad=12)
    fn = "05_category_winners_8_profiles_summary.png"
    fig.savefig(fig_dir / fn, dpi=160, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # ---- Fig 06: 2x2 Consolidated Qualitative Gallery Panel (Archived PNGs, Zero New Inference!) ----
    panels = [
        ("Stage 11.12A — DINOvTree RGB–Thermal AOS", art_root / "outputs/stage11_12a_dinovtree_multiview_fusion/figures/07_rgb_thermal_fused_prediction_gallery.png"),
        ("Stage 11.12B — ConvNeXt-T + ViT-S IR/AOS", art_root / "outputs/stage11_12b_convnext_vits_fusion/figures/07_ir_val600_probmap_and_box_gallery.png"),
        ("Stage 11.12C — ViT-L SAT + ViT-S Ensemble", art_root / "outputs/stage11_12c_vitl_sat_vits_ensemble/figures/08_aos_probmap_and_ensemble_gallery.png"),
        ("Stage 11.12D — SAT→ViT-S KD OOF (O1/O5/O6/F8)", art_root / "outputs/stage11_12d_sat_cross_modal_distill/figures/08_aos_oof_distillation_gallery.png"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 11.4), dpi=130)
    for ax_p, (ttl, p) in zip(axes.flat, panels):
        if p.is_file():
            with Image.open(p) as im:
                ax_p.imshow(im.convert("RGB"))
        else:
            ax_p.text(0.5, 0.5, f"Missing: {p.name}", ha="center", va="center")
        ax_p.set_title(ttl, fontsize=10.2, fontweight="bold", pad=6)
        ax_p.axis("off")
    fig.suptitle("Stage 11.12E — Consolidated Qualitative Galleries (Archived Verified Runs, Zero New Inference)", fontsize=13.0, fontweight="bold", y=0.992)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fn = "06_consolidated_qualitative_prediction_panel.png"
    fig.savefig(fig_dir / fn, dpi=130, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)
    return saved


def parse_args() -> argparse.Namespace:
    defaults = ProjectPaths.from_environment()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=_REPO_ROOT / "configs/publication/stage_11_12e_final_model_selection.json")
    p.add_argument("--artifact-root", type=Path, default=defaults.data.parent)
    p.add_argument("--repo-root", type=Path, default=_REPO_ROOT)
    add_wandb_arguments(p)
    return p.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    art_root = args.artifact_root
    repo = args.repo_root
    doc_dir = repo / "docs/publication/stage_11_12e"
    fig_dir = art_root / "outputs/stage11_12e_final_model_selection/figures"
    doc_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Verifying 14 preserved workbooks, 9 fixed checkpoints, and bibs (225/237)...", flush=True)
    ver_rows: list[dict[str, Any]] = []
    wb_shas: dict[str, str] = {}
    for lbl, exp in cfg["preserved_workbooks_sha256"].items():
        p = art_root / WORKBOOK_REL_MAP[lbl]
        if not p.is_file():
            raise FileNotFoundError(f"Missing preserved workbook {lbl}: {p}")
        got = _sha256(p)
        if got != exp:
            raise RuntimeError(f"SHA mismatch for workbook {lbl}: {got} != {exp}")
        wb_shas[lbl] = got
        ver_rows.append({"kind": "workbook", "id": lbl, "rel_path": WORKBOOK_REL_MAP[lbl], "sha256": got, "expected_sha256": exp, "verified": True})

    ckpt_shas: dict[str, str] = {}
    for cid, cmeta in cfg["fixed_checkpoints_sha256"].items():
        p = art_root / cmeta["rel_path"]
        if not p.is_file():
            raise FileNotFoundError(f"Missing fixed checkpoint {cid}: {p}")
        got = _sha256(p)
        if got != cmeta["sha256"]:
            raise RuntimeError(f"SHA mismatch for checkpoint {cid}: {got} != {cmeta['sha256']}")
        ckpt_shas[cid] = got
        ver_rows.append({"kind": "checkpoint", "id": cid, "rel_path": cmeta["rel_path"], "sha256": got, "expected_sha256": cmeta["sha256"], "verified": True})

    bib_ir = _count_bib(repo / "docs/literature/references.bib")
    bib_pub = _count_bib(repo / "docs/publication/references.bib")
    assert (bib_ir, bib_pub) == (225, 237), (bib_ir, bib_pub)
    ver_rows.append({"kind": "bibliography", "id": "internship_bib", "rel_path": "docs/literature/references.bib", "sha256": _sha256(repo / "docs/literature/references.bib"), "expected_sha256": "count=225", "verified": True})
    ver_rows.append({"kind": "bibliography", "id": "publication_bib", "rel_path": "docs/publication/references.bib", "sha256": _sha256(repo / "docs/publication/references.bib"), "expected_sha256": "count=237", "verified": True})

    print("[2/6] Reading verified archived CSVs across Stages 11.4, 11.9, 11.10, 11.12A–11.12D & MR-28...", flush=True)
    rgb_fs_map = _index_by(_read_csv(repo / "docs/benchmarks/final_selection_20261213/final_model_selection.csv"), "id")
    rgb_114_map = _index_by(_read_csv(repo / "docs/publication/stage_11_4/rgb_4arm_results.csv"), "arm_id")
    ext_prov = _read_csv(repo / "docs/publication/stage_11_9/external_benchmark_provenance.csv")
    s10_mat = _index_by(_read_csv(repo / "docs/publication/stage_11_10/final_benchmark_matrix.csv"), "model_id")

    aos_a_map = _index_by(_read_csv(repo / "docs/publication/stage_11_12a/main_systems_A_to_I.csv"), "system_id")
    uni_a_map = _index_by(_read_csv(repo / "docs/publication/stage_11_12a/unimodal_baselines.csv"), "baseline_id")

    ir_b_map = _index_by(_read_csv(repo / "docs/publication/stage_11_12b/ir_val600_experiments_1_to_10.csv"), "exp_id")
    aos_b_map = _index_by(_read_csv(repo / "docs/publication/stage_11_12b/aos_40vp_experiments_1_to_10.csv"), "exp_id")
    pop_b_all = _read_csv(repo / "docs/publication/stage_11_12b/pop_dev200_experiments_1_to_10.csv")
    pop_b_zs = _index_by([r for r in pop_b_all if r["dataset"] == "POP_dev200_ZS_a64"], "exp_id")
    pop_b_rc = _index_by([r for r in pop_b_all if r["dataset"] == "POP_dev200_Recal_cal200"], "exp_id")

    ir_c_map = _index_by(_read_csv(repo / "docs/publication/stage_11_12c/ir_val600_experiments_1_to_10.csv"), "exp_id")
    aos_c_map = _index_by(_read_csv(repo / "docs/publication/stage_11_12c/aos_40vp_experiments_1_to_10.csv"), "exp_id")
    pop_c_all = _read_csv(repo / "docs/publication/stage_11_12c/pop_dev200_experiments_1_to_10.csv")
    pop_c_zs = _index_by([r for r in pop_c_all if r["dataset"] == "POP_dev200_ZS_a64"], "exp_id")
    pop_c_rc = _index_by([r for r in pop_c_all if r["dataset"] == "POP_dev200_Recal_cal200"], "exp_id")
    sel_c_map = _index_by([r for r in _read_csv(repo / "docs/publication/stage_11_12c/selective_activation_efficiency.csv") if r["dataset"] == "AOS_40vp_src_views"], "exp_id")

    ir_d_map = _index_by(_read_csv(repo / "docs/publication/stage_11_12d/ir_val600_distillation_arms.csv"), "arm_id")
    frag_d_map = _index_by(_read_csv(repo / "docs/publication/stage_11_12d/ir_body_fragmentation_and_fp_taxonomy.csv"), "arm_id")
    aos_d_map = _index_by(_read_csv(repo / "docs/publication/stage_11_12d/aos_40vp_strict_oof_loso.csv"), "arm_id")
    pop_d_map = _index_by(_read_csv(repo / "docs/publication/stage_11_12d/pop_dev200_zeroshot_transfer.csv"), "arm_id")
    syn_d_map = _index_by(_read_csv(repo / "docs/publication/stage_11_12d/tier2_synthetic_boundary_evaluation.csv"), "arm_id")
    ms_d_all = _read_csv(repo / "docs/publication/stage_11_12d/multiseed_stability_fold_o6.csv")

    print("[3/6] Building unified comparison, 8-profile winners, Pareto, Holm, negative-results & decision tables...", flush=True)

    def _u_row(family: str, system_id: str, display: str, stage_src: str, role: str,
               ir_r: Mapping[str, str] | None, aos_r: Mapping[str, str] | None,
               pop_zs_r: Mapping[str, str] | None, syn_biou: str,
               lat_aos: str, notes: str) -> dict[str, Any]:
        ir_ok = ir_r["fp_budget_ok"] if ir_r and "fp_budget_ok" in ir_r else ("N/A" if not ir_r else str(float(ir_r.get("FP50_img", 99)) <= 0.425))
        aos_ok = aos_r.get("fp_budget_ok", "N/A") if aos_r else "N/A"
        return {
            "family": family, "system_id": system_id, "display": display, "source_stage": stage_src, "role": role,
            "IR_R50": _flt(ir_r["R50"]) if ir_r else "N/A",
            "IR_P50": _flt(ir_r["P50"]) if ir_r else "N/A",
            "IR_F1_50": _flt(ir_r["F1_50"]) if ir_r else "N/A",
            "IR_FP50": _flt(ir_r["FP50_img"]) if ir_r else "N/A",
            "IR_AP": _flt(ir_r["AP"]) if ir_r else "N/A",
            "IR_AP25": _flt(ir_r["AP25"]) if ir_r else "N/A",
            "IR_AP50": _flt(ir_r["AP50"]) if ir_r else "N/A",
            "IR_AP75": _flt(ir_r["AP75"]) if ir_r else "N/A",
            "IR_FROC25": _flt(ir_r.get("FROC25_0425")) if ir_r else "N/A",
            "IR_FROC50": _flt(ir_r.get("FROC50_0425")) if ir_r else "N/A",
            "IR_fp_ok": ir_ok,
            "AOS_R25_micro": _flt(aos_r["LOSO_R25_micro"]) if aos_r else "N/A",
            "AOS_R25_macro": _flt(aos_r["LOSO_R25_macro"]) if aos_r else "N/A",
            "AOS_R50": _flt(aos_r["LOSO_R50"]) if aos_r else "N/A",
            "AOS_P25_micro": _flt(aos_r["LOSO_P25_micro"]) if aos_r else "N/A",
            "AOS_F1_25": _flt(aos_r["LOSO_F1_25"]) if aos_r else "N/A",
            "AOS_FP25": _flt(aos_r["LOSO_FP25"]) if aos_r else "N/A",
            "AOS_empty_FP": _flt(aos_r["empty_FP"]) if aos_r else "N/A",
            "AOS_FROC25": _flt(aos_r["FROC25_0425"]) if aos_r else "N/A",
            "AOS_FROC50": _flt(aos_r["FROC50_0425"]) if aos_r else "N/A",
            "AOS_AP": _flt(aos_r["AP"]) if aos_r else "N/A",
            "AOS_AP25": _flt(aos_r["AP25"]) if aos_r else "N/A",
            "AOS_AP50": _flt(aos_r["AP50"]) if aos_r else "N/A",
            "AOS_AP75": _flt(aos_r["AP75"]) if aos_r else "N/A",
            "AOS_fp_ok": aos_ok,
            "POP_ZS_R50": _flt(pop_zs_r["R50"]) if pop_zs_r else "N/A",
            "POP_ZS_FP50": _flt(pop_zs_r["FP50_img"]) if pop_zs_r else "N/A",
            "Syn_vis_BIoU": syn_biou,
            "AOS_latency_ms": lat_aos,
            "notes": notes,
        }

    unified_rows: list[dict[str, Any]] = [
        _u_row("1_Orig_ViTS_DinoUNet", "vits16_pseudo_16c7", "ViT-S/16 Web + Dino U-Net (16C.7, a64)", "16C.7 / 11.10", "frozen_primary_winner", ir_b_map["E1_vits_only"], aos_a_map["A_thermal_only_mr25"], pop_b_zs["E1_vits_only"], _flt(syn_d_map["vits16_16c7_ref"]["vis_biou"]), "33.64", "Unmodified frozen primary winner across all 7 families (empty_FP=0.0, FROC25=0.9948)."),
        _u_row("2_Geom_MV_SingleRef", "U_th_single", "Single-View ViT-S 16C.7 (No MR-25)", "11.12A", "ablation_no_mv", ir_b_map["E1_vits_only"], {"LOSO_R25_micro": uni_a_map["U_th_single"]["LOSO_R25_micro"], "LOSO_R25_macro": uni_a_map["U_th_single"]["LOSO_R25_macro"], "LOSO_R50": uni_a_map["U_th_single"]["LOSO_R50"], "LOSO_P25_micro": uni_a_map["U_th_single"]["LOSO_P25_micro"], "LOSO_F1_25": uni_a_map["U_th_single"]["LOSO_F1_25"], "LOSO_FP25": uni_a_map["U_th_single"]["LOSO_FP25"], "empty_FP": uni_a_map["U_th_single"]["empty_FP"], "FROC25_0425": uni_a_map["U_th_single"]["FROC25_0425"], "FROC50_0425": uni_a_map["U_th_single"]["FROC50_0425"], "AP": uni_a_map["U_th_single"]["AP"], "AP25": uni_a_map["U_th_single"]["AP25"], "AP50": uni_a_map["U_th_single"]["AP50"], "AP75": uni_a_map["U_th_single"]["AP75"], "fp_budget_ok": "True"}, None, "N/A", "25.77", "Shows MR-25 gain: R25 0.8229->0.9844, empty_FP 0.4833->0.0000."),
        _u_row("3_Existing_RGBT_MR28", "B_lora_fcos_p2b_rescue", "MR-28 B: LoRA FCOS + Th [P2b Rescue]", "MR-28 / 11.12A", "multimodal_max_recall", None, aos_a_map["B_lora_fcos_p2b_rescue"], None, "N/A", "N/A", "Best within-budget RGB-T max recall (+1 TP vs A, AP50=0.5558, empty_FP=0.0)."),
        _u_row("3_Existing_RGBT_MR28", "B_lora_fcos_p2b_wbf", "MR-28 B: LoRA FCOS + Th [P2b WBF]", "MR-28 / 11.12A", "multimodal_alt", None, aos_a_map["B_lora_fcos_p2b_wbf"], None, "N/A", "N/A", "Ties R25m=0.9896, higher AP50=0.5847, tighter FP25 margin (0.4000)."),
        _u_row("3_Existing_RGBT_MR28", "B_lora_fcos_pre_mv_loc", "MR-28 B: LoRA FCOS + Th [P1 Pre-MV Loc]", "MR-28 / 11.12A", "diagnostic_over_budget", None, aos_a_map["B_lora_fcos_pre_mv_loc"], None, "N/A", "N/A", "Highest AOS AP50=0.9080 / FROC50=0.8542, BUT FP25=0.4667 OVER 0.425 budget."),
        _u_row("4_DINOvTree_RGBT_11_12A", "E_dinovtree_p2b_rescue_matched", "11.12A E: DINOvTree-B QT [P2b Rescue]", "11.12A", "evaluated_no_gain", None, aos_a_map["E_dinovtree_p2b_rescue_matched"], None, "N/A", "45.91+", "NS vs A (p_holm=1.0), trails LoRA FCOS AP50 (0.3492 vs 0.5558, p_holm=0.0008)."),
        _u_row("4_DINOvTree_RGBT_11_12A", "CTRL_strict_and_agree_dinovtree", "11.12A CTRL: Strict Cross-Modal AND", "11.12A", "negative_control", None, aos_a_map["CTRL_strict_and_agree_dinovtree"], None, "N/A", "N/A", "NEGATIVE: RGB absence != thermal FP; collapses R25 0.9844->0.1615 (p_holm=0.0028)."),
        _u_row("5_ConvNeXt_ViTS_11_12B", "E1_convnext_only", "ConvNeXt-Tiny Web (11.5 Standalone)", "11.5 / 11.12B", "fast_cnn_partner", ir_b_map["E1_convnext_only"], aos_b_map["E1_convnext_only"], pop_b_zs["E1_convnext_only"], _flt(s10_mat["convnext_tiny_11_5"]["syn_vis_biou"]), "19.83", "1.70x faster AOS; IR AP75=0.8265; caveat: AOS AP50=0.1141 & empty_FP=0.0833."),
        _u_row("5_ConvNeXt_ViTS_11_12B", "E6a_prob_weighted", "11.12B E6a/b: ViT-S+CNX Prob Blend 50/50", "11.12B", "ir_fp_and_ap75_specialist", ir_b_map["E6a_prob_weighted"], aos_b_map["E9b_perview_prob50_then_mv"], pop_b_zs["E6a_prob_weighted"], "N/A", "53.46", "IR FP50 0.3067->0.2200 (p_holm=0.0032), AP75=0.8344, POP ZS FP50 2.90->1.51."),
        _u_row("5_ConvNeXt_ViTS_11_12B", "E6d_prob_max", "11.12B E6d: ViT-S+CNX Prob Max", "11.12B", "ir_recall_alt", ir_b_map["E6d_prob_max"], aos_b_map["E9b3_perview_max_then_mv"], pop_b_zs["E6d_prob_max"], "N/A", "53.46", "IR R50=0.9633, AP75=0.8459, FP50=0.3933 (within budget)."),
        _u_row("5_ConvNeXt_ViTS_11_12B", "E10_CTRL_agree_only", "11.12B E10 CTRL: Same-Modality Agree", "11.12B", "ir_fp_reduction_ctrl", ir_b_map["E10_CTRL_agree_only"], aos_b_map["E10_CTRL_agree_only"], pop_b_zs["E10_CTRL_agree_only"], "N/A", "53.46", "Lowest IR FP50=0.1550 (R50=0.9567, F1=0.9061); AOS E10 violates budget (0.4333)."),
        _u_row("6_ViTL_SAT_ViTS_11_12C", "E1_vitl_sat_only", "ViT-L SAT-493M (11.2 Standalone, a64)", "11.2 / 11.12C", "ir_recall_specialist", ir_c_map["E1_vitl_sat_only"], aos_c_map["E1_vitl_sat_only"], pop_c_zs["E1_vitl_sat_only"], _flt(s10_mat["vitl16_sat_11_2"]["syn_vis_biou"]), "122.73", "Standalone IR R50=0.9733 (R20=1.000); beats Web Ctrl (+4.33 pp, p_holm=0.0096)."),
        _u_row("6_ViTL_SAT_ViTS_11_12C", "E1_vitl_web_only", "ViT-L Web Ctrl (11.3 Standalone, a64)", "11.3 / 11.12C", "negative_control", ir_c_map["E1_vitl_web_only"], aos_c_map["E1_vitl_web_only"], pop_c_zs["E1_vitl_web_only"], "N/A", "207.51", "Capacity confound control: collapses on AOS (AP50=0.0568, FP25=0.6333)."),
        _u_row("6_ViTL_SAT_ViTS_11_12C", "E4a_wbf_vits_sat", "11.12C E4a: WBF ViT-S+SAT (w=0.40)", "11.12C", "ir_recall_fp_specialist", ir_c_map["E4a_wbf_vits_sat"], aos_c_map["E8d_pv_wbf_sat_mv"], pop_c_zs["E4a_wbf_vits_sat"], "N/A", "156.37", "Beats ViT-S & Web Ctrl on IR R50 (0.9733) & FP50 (0.2883, p_holm=0.0048-0.0312)."),
        _u_row("6_ViTL_SAT_ViTS_11_12C", "E7c_prob_max_sat", "11.12C E7c/E8c: ProbMax ViT-S+SAT", "11.12C", "ir_max_recall_aos_ap50", ir_c_map["E7c_prob_max_sat"], aos_c_map["E8c_pv_prob_max_sat_mv"], pop_c_zs["E7c_prob_max_sat"], "N/A", "156.37", "Highest IR R50=0.9817/AP75=0.8556; AOS AP50=0.5007 (empty=0.0, R25m=0.9531)."),
        _u_row("6_ViTL_SAT_ViTS_11_12C", "E10a_sel_act_sat", "11.12C E10a: SelAct ViT-S->SAT (45.5%)", "11.12C", "compute_pareto_opt", ir_c_map["E10a_sel_act_sat"], aos_c_map["E10a_aos_sel_act_sat"], pop_c_zs["E10a_sel_act_sat"], "N/A", sel_c_map["E10a_aos_sel_act_sat"]["effective_ms"], "1.75x AOS speedup (89.5 vs 156.4 ms), R25m=0.9844, empty_FP=0.0, FP25=0.4000."),
        _u_row("7_SAT_Distill_11_12D", "arm0_nodistill", "11.12D Arm 0: No-KD ViT-S (11.6)", "11.6 / 11.12D", "kd_control", ir_d_map["arm0_nodistill"], aos_d_map["arm0_nodistill"], pop_d_map["arm0_nodistill"], _flt(syn_d_map["arm0_nodistill"]["vis_biou"]), "33.64", "Non-distilled student control (0 inference overhead)."),
        _u_row("7_SAT_Distill_11_12D", "arm1_feat_kd", "11.12D Arm 1: ViT-S->ViT-S Feat KD", "11.6 / 11.12D", "kd_reference", ir_d_map["arm1_feat_kd"], aos_d_map["arm1_feat_kd"], pop_d_map["arm1_feat_kd"], _flt(syn_d_map["arm1_feat_kd"]["vis_biou"]), "33.64", "High syn BIoU=0.2316, BUT IR R50 drops 0.9233 (frag=17) & AOS AP50=0.1235."),
        _u_row("7_SAT_Distill_11_12D", "arm2_ctr_kd", "11.12D Arm 2: ViT-S->ViT-S Ctr KD", "11.7 / 11.12D", "kd_reference", ir_d_map["arm2_ctr_kd"], aos_d_map["arm2_ctr_kd"], pop_d_map["arm2_ctr_kd"], _flt(syn_d_map["arm2_ctr_kd"]["vis_biou"]), "33.64", "Highest syn BIoU=0.2479, BUT worst IR fragmentation (26 GTs) & R50=0.9133."),
        _u_row("7_SAT_Distill_11_12D", "arm3_sat_feat_kd", "11.12D Arm 3: SAT->ViT-S Feat+Sem (FG)", "11.12D", "zero_overhead_loc_breakthrough", ir_d_map["arm3_sat_feat_kd"], aos_d_map["arm3_sat_feat_kd"], pop_d_map["arm3_sat_feat_kd"], _flt(syn_d_map["arm3_sat_feat_kd"]["vis_biou"]), "33.64", "620k train-only bridge (0 infer cost): AOS AP50=0.6111 (6/6, p_holm=0.0012-0.0016), empty=0.0, IR R50=0.9617/frag=8; trades R25m=0.9375."),
        _u_row("7_SAT_Distill_11_12D", "arm4_sat_ctr_kd", "11.12D Arm 4: SAT->ViT-S Ctr (FG)", "11.12D", "kd_ablation", ir_d_map["arm4_sat_ctr_kd"], aos_d_map["arm4_sat_ctr_kd"], pop_d_map["arm4_sat_ctr_kd"], _flt(syn_d_map["arm4_sat_ctr_kd"]["vis_biou"]), "33.64", "AOS FP25=0.4667 (>budget); O6 AP50 3-seed=0.3173+-0.2271 (high variance)."),
        _u_row("7_SAT_Distill_11_12D", "arm5_sat_combined_kd", "11.12D Arm 5: SAT->ViT-S Comb (FG)", "11.12D", "kd_ablation", ir_d_map["arm5_sat_combined_kd"], aos_d_map["arm5_sat_combined_kd"], pop_d_map["arm5_sat_combined_kd"], _flt(syn_d_map["arm5_sat_combined_kd"]["vis_biou"]), "33.64", "AOS AP50=0.5760, FROC50=0.3906, IR F1=0.8460, BUT R25m=0.8802 & empty_FP=0.2167."),
        _u_row("7_SAT_Distill_11_12D", "arm6_web_feat_ctrl", "11.12D Arm 6: Web->ViT-S Ctrl (FG)", "11.12D", "kd_pretraining_control", ir_d_map["arm6_web_feat_ctrl"], aos_d_map["arm6_web_feat_ctrl"], pop_d_map["arm6_web_feat_ctrl"], _flt(syn_d_map["arm6_web_feat_ctrl"]["vis_biou"]), "33.64", "Mandatory control: violates IR FP budget (0.4983) & lags AOS AP50 (0.2757)."),
    ]

    # Exact 8 required category winners
    cat_rows: list[dict[str, Any]] = [
        {
            "category": "Standalone RGB",
            "primary_winner": "YOLO11s train5000 (holdout1200)",
            "protocol": "ForestPersons RGB holdout1200 (cal200) | separate: eval200 (DINOvTree-B QT)",
            "headline_metrics": f"R50={_flt(rgb_fs_map['rgb']['R50'])}, AP50={_flt(rgb_fs_map['rgb']['AP50'])}, AP75={_flt(rgb_fs_map['rgb']['AP75'])}, FP50={_flt(rgb_fs_map['rgb']['FP50'])}",
            "budget_status": "PASS (<=0.425)",
            "complementary_or_alt": f"DINOvTree-B QT eval200: FP50={_flt(rgb_114_map['dinovtree_qt_base']['FP50_img'])}, AP50={_flt(rgb_114_map['dinovtree_qt_base']['AP50'])} (-0.1200 FP vs ViT-B)",
            "caveat_short": "Exposed image-disjoint folders; poor zero-shot aerial transfer",
        },
        {
            "category": "Standalone Thermal",
            "primary_winner": "LoRA Full-MVR FCOS 3000 (hist) | 11.12C E4a WBF (a64)",
            "protocol": "ForestPersonsIR val600 (cal100, test1376 locked)",
            "headline_metrics": f"3k: R50={_flt(rgb_fs_map['thermal']['R50'])}, FP50={_flt(rgb_fs_map['thermal']['FP50'])} | 400-img E4a: R50={_flt(ir_c_map['E4a_wbf_vits_sat']['R50'])}, FP50={_flt(ir_c_map['E4a_wbf_vits_sat']['FP50_img'])}, AP75={_flt(ir_c_map['E4a_wbf_vits_sat']['AP75'])}",
            "budget_status": "PASS (<=0.425)",
            "complementary_or_alt": f"Frozen MVR 3k (FP50={_flt(rgb_fs_map['thermal_quiet']['FP50'])}); 11.12C E7c Max (R50={_flt(ir_c_map['E7c_prob_max_sat']['R50'])}, AP75={_flt(ir_c_map['E7c_prob_max_sat']['AP75'])})",
            "caveat_short": "3k FCOS weak on AOS transfer; Dino U-Net transfers sharply",
        },
        {
            "category": "AOS Thermal Multi-View",
            "primary_winner": "ViT-S/16 Web + Dino U-Net (16C.7, a64) + MR-25 [FROZEN]",
            "protocol": "Zenodo 4024677 40 non-TEST vps, 6-fold LOSO",
            "headline_metrics": f"FROC25={_flt(aos_a_map['A_thermal_only_mr25']['FROC25_0425'])}, R25m={_flt(aos_a_map['A_thermal_only_mr25']['LOSO_R25_micro'])}, FP25={_flt(aos_a_map['A_thermal_only_mr25']['LOSO_FP25'])}, emp=0.0000",
            "budget_status": "PASS (<=0.425)",
            "complementary_or_alt": f"11.12C E10a SelAct (1.75x faster, 89.5 ms, R25m=0.9844); 11.12D Arm 3 (AP50={_flt(aos_d_map['arm3_sat_feat_kd']['AP50'])}, R25m=0.9375)",
            "caveat_short": "Unreplaced primary winner; AP50=0.3143 moderate without RGB/KD",
        },
        {
            "category": "AOS RGB-Thermal Multi-View",
            "primary_winner": "MR-28 B: LoRA FCOS + Th [P2b Rescue]",
            "protocol": "Zenodo 4024677 40 non-TEST vps (564 H-warped RGB + Th)",
            "headline_metrics": f"FROC25={_flt(aos_a_map['B_lora_fcos_p2b_rescue']['FROC25_0425'])}, R25m={_flt(aos_a_map['B_lora_fcos_p2b_rescue']['LOSO_R25_micro'])}, AP50={_flt(aos_a_map['B_lora_fcos_p2b_rescue']['AP50'])}, FP25={_flt(aos_a_map['B_lora_fcos_p2b_rescue']['LOSO_FP25'])}",
            "budget_status": "PASS (<=0.425)",
            "complementary_or_alt": f"P2b WBF (AP50={_flt(aos_a_map['B_lora_fcos_p2b_wbf']['AP50'])}, FP25=0.4000); 11.12A E DINOvTree (AP50=0.3492)",
            "caveat_short": "Requires paired calibrated RGB; only +1 TP vs thermal A (NS)",
        },
        {
            "category": "Maximum Recall",
            "primary_winner": "MR-28 B P2b (AOS) | 11.12C E7c ProbMax SAT (IR)",
            "protocol": "Common <=0.425 FP/image budget",
            "headline_metrics": f"AOS R25m={_flt(aos_a_map['B_lora_fcos_p2b_rescue']['LOSO_R25_micro'])} (R25M={_flt(aos_a_map['B_lora_fcos_p2b_rescue']['LOSO_R25_macro'])}) | IR R50={_flt(ir_c_map['E7c_prob_max_sat']['R50'])} (R25={_flt(ir_c_map['E7c_prob_max_sat']['R25'])})",
            "budget_status": "PASS (<=0.425)",
            "complementary_or_alt": "Thermal-only AOS: ViT-S 16C.7 (0.9844 micro / 0.9750 macro, emp=0.0)",
            "caveat_short": "E7c IR needs 2 models (ViT-S+SAT); P2b requires paired RGB",
        },
        {
            "category": "Maximum Localization",
            "primary_winner": "11.12D Arm 3 (0-overhead AOS) | 11.12C E7c (IR AP75)",
            "protocol": "Within <=0.425 FP/image budget (diagnostic P1a flagged)",
            "headline_metrics": f"AOS AP50={_flt(aos_d_map['arm3_sat_feat_kd']['AP50'])}, R50={_flt(aos_d_map['arm3_sat_feat_kd']['LOSO_R50'])}, FP25={_flt(aos_d_map['arm3_sat_feat_kd']['LOSO_FP25'])} | IR AP75={_flt(ir_c_map['E7c_prob_max_sat']['AP75'])}",
            "budget_status": "PASS (<=0.425)",
            "complementary_or_alt": f"Over-budget ceiling: MR-28 B P1a (AP50={_flt(aos_a_map['B_lora_fcos_pre_mv_loc']['AP50'])}, FP25=0.4667 FAIL)",
            "caveat_short": "Arm 3 trades AOS R25 (0.9375 vs 0.9844); P1a exceeds FP cap",
        },
        {
            "category": "False-Positive Reduction",
            "primary_winner": "11.12B E6a/b Blend (IR) | ViT-S 16C.7 (AOS empty=0.0)",
            "protocol": "IR val600 a64 | AOS 40-vp empty F8/F10 | RGB eval200",
            "headline_metrics": f"IR FP50={_flt(ir_b_map['E6a_prob_weighted']['FP50_img'])} (vs 0.3067, p_holm=0.0032) | E10 CTRL FP50={_flt(ir_b_map['E10_CTRL_agree_only']['FP50_img'])}",
            "budget_status": "PASS (<=0.425)",
            "complementary_or_alt": "RGB DINOvTree-B QT: FP50 0.345->0.225; AOS emp=0.0 in 16C.7/Arm 0/Arm 3",
            "caveat_short": "Cross-modal strict-AND collapses AOS recall (0.9844->0.1615)",
        },
        {
            "category": "Cross-Dataset Generalization",
            "primary_winner": "NO UNIVERSAL WINNER (Shift Unsolved)",
            "protocol": "POP dev200 (ZS a64 & cal200 recal) | locked AIResQ ref",
            "headline_metrics": f"POP ZS best F1: 11.12D Arm 0={_flt(pop_d_map['arm0_nodistill']['F1_50'])} (FP50=2.09) | Recal <=0.425: CNX only (R50={_flt(pop_b_rc['E1_convnext_only']['R50'])}, FP50={_flt(pop_b_rc['E1_convnext_only']['FP50_img'])})",
            "budget_status": "FAIL (ZS all >0.425)",
            "complementary_or_alt": "11.12B E6b cuts POP ZS FP50 2.90->1.51; AIResQ hist R50<=0.0288",
            "caveat_short": "Severe flight/sensor domain shift; target-domain recal required",
        },
    ]

    # Consolidated Holm-Bonferroni Statistical Evidence Table (key cross-stage contrasts)
    s9_holm = _read_csv(repo / "docs/publication/stage_11_9/paired_bootstrap_holm_ci.csv")
    sa_holm = _read_csv(repo / "docs/publication/stage_11_12a/paired_bootstrap_holm_ci.csv")
    sb_holm = _read_csv(repo / "docs/publication/stage_11_12b/paired_bootstrap_holm_ci.csv")
    sc_holm = _read_csv(repo / "docs/publication/stage_11_12c/paired_bootstrap_holm_ci.csv")
    sd_holm = _read_csv(repo / "docs/publication/stage_11_12d/paired_bootstrap_holm_ci.csv")

    stat_summary: list[dict[str, Any]] = []
    for stage, src, rows, key_filter in [
        ("11.9", "stage_11_9/paired_bootstrap_holm_ci.csv", s9_holm, lambda r: r["comparison"] in ("Pseudo−Box", "ViT-L SAT−ViT-L Web", "DINOvTree−ViT-B", "Arm 1−Arm 0", "Arm 2−Arm 0") and r["family"] in ("aos_mr25_n6_scenes", "ir_val600_matched_a64", "tier2_synthetic_vis_biou")),
        ("11.12A", "stage_11_12a/paired_bootstrap_holm_ci.csv", sa_holm, lambda r: r["contrast"] in ("E_dinovtree_p2b_rescue - A_thermal", "E_dinovtree_p2b_rescue - B_lora_fcos_p2b", "CTRL_strict_and - A_thermal") and r["level"] == "scene_n6"),
        ("11.12B", "stage_11_12b/paired_bootstrap_holm_ci.csv", sb_holm, lambda r: r["contrast"] in ("E6a/b Blend50 - ViT-S", "E10 CTRL - ViT-S", "E9b Blend50 - ViT-S", "E9b2 GeomMean - ViT-S") and r["level"] in ("image_n600", "image_n200", "scene_n6")),
        ("11.12C", "stage_11_12c/paired_bootstrap_holm_ci.csv", sc_holm, lambda r: ("E4a" in r["contrast"] or "E8c" in r["contrast"] or "E8b" in r["contrast"] or "E8d" in r["contrast"]) and r["level"] in ("image_n600", "scene_n6")),
        ("11.12D", "stage_11_12d/paired_bootstrap_holm_ci.csv", sd_holm, lambda r: r["contrast"] in ("Arm3 - Arm0", "Arm3 - Arm1", "Arm3 - Arm6 (Web)", "Arm3 - 16C.7", "Arm3(FG) - Arm3u(Unif)") and r["level"] in ("image_n600", "scene_n6", "syn_n15")),
    ]:
        for r in rows:
            if key_filter(r):
                stat_summary.append({
                    "stage": stage, "source_csv": src,
                    "family": r.get("family", ""),
                    "level_or_unit": r.get("level", r.get("unit", "")),
                    "contrast": r.get("contrast", r.get("comparison", "")),
                    "metric": r.get("metric", ""),
                    "n_units": r.get("n_units", ""),
                    "diff": r.get("diff", ""),
                    "ci_low": r.get("ci_low", ""),
                    "ci_high": r.get("ci_high", ""),
                    "p_raw": r.get("p_raw", ""),
                    "p_exact_signflip": r.get("p_exact_signflip", ""),
                    "p_holm": r.get("p_holm", ""),
                    "sig_holm_05": r.get("sig_holm_05", ""),
                })

    # Pareto Frontier Analysis (AOS 40-vp within budget: R25m vs AP50; IR val600 within budget: R50 vs -FP50)
    aos_pf_cands = [r for r in unified_rows if r["AOS_fp_ok"] == "True" and _fval(r["AOS_R25_micro"]) is not None and _fval(r["AOS_AP50"]) is not None]
    aos_mask = _pareto_mask_max_max([(_fval(r["AOS_R25_micro"]) or 0.0, _fval(r["AOS_AP50"]) or 0.0) for r in aos_pf_cands])
    ir_pf_cands = [r for r in unified_rows if r["IR_fp_ok"] == "True" and _fval(r["IR_R50"]) is not None and _fval(r["IR_FP50"]) is not None]
    ir_mask = _pareto_mask_max_min([(_fval(r["IR_R50"]) or 0.0, _fval(r["IR_FP50"]) or 1.0) for r in ir_pf_cands])
    pareto_rows: list[dict[str, Any]] = []
    for r, is_nd in zip(aos_pf_cands, aos_mask):
        pareto_rows.append({"domain": "AOS_40vp_within_0425", "system_id": r["system_id"], "display": r["display"], "obj_x": "AOS_R25_micro (max)", "val_x": r["AOS_R25_micro"], "obj_y": "AOS_AP50 (max)", "val_y": r["AOS_AP50"], "aux_fp": r["AOS_FP25"], "latency_ms": r["AOS_latency_ms"], "pareto_optimal": is_nd})
    for r, is_nd in zip(ir_pf_cands, ir_mask):
        pareto_rows.append({"domain": "IR_val600_within_0425", "system_id": r["system_id"], "display": r["display"], "obj_x": "IR_R50 (max)", "val_x": r["IR_R50"], "obj_y": "IR_FP50 (min)", "val_y": r["IR_FP50"], "aux_fp": r["IR_FP50"], "latency_ms": r["AOS_latency_ms"], "pareto_optimal": is_nd})

    # Complete Negative Results & Trade-offs Catalog
    neg_rows: list[dict[str, Any]] = [
        {"id": "NEG-01", "stage": "11.3", "finding": "ViT-L/16 Web scale confound hurts IR & AOS vs ViT-S/16", "evidence": "IR R50 0.9550->0.9300; AOS AP50 0.3143->0.0568, FP25=0.6333 (over budget)", "implication": "Raw backbone scaling without satellite pretraining degrades thermal detection."},
        {"id": "NEG-02", "stage": "11.4", "finding": "DINOvTree-B QT null on IR & worsens AOS empty FP", "evidence": "IR dR50=0.000 (p_holm=1.0); AOS FP25=0.5000, empty_FP=0.2167", "implication": "Retain DINOvTree-B strictly for RGB forest FP reduction (eval200 FP50 0.345->0.225)."},
        {"id": "NEG-03", "stage": "11.5/11.12B", "finding": "ConvNeXt-Tiny & CNX+ViT-S fusion hurt AOS AP50; E9b2 spikes empty FP", "evidence": "CNX AOS AP50=0.1141; E9b2 empty_FP=0.2500 (F10=1.0); no AOS R25/FP25 gain vs ViT-S", "implication": "Use CNX+ViT-S E6a/E6b on IR val600 only, not as AOS replacement."},
        {"id": "NEG-04", "stage": "11.6/11.7", "finding": "ViT-S->ViT-S KD fragments real IR human bodies & drops POP ZS", "evidence": "Arm 1/2 IR R50 0.9467->0.9233/0.9133, frag 8->17/26; POP ZS R50 drops -7.3/-6.8 pp", "implication": "Synthetic boundary gains (BIoU=0.232/0.248) do not transfer to IR recall."},
        {"id": "NEG-05", "stage": "11.8", "finding": "Zero real-world pixel-level human silhouettes available locally", "evidence": "Tier 1 audit: 0 real human masks in IR val600, RGB val, or AOS 4024677", "implication": "All boundary claims strictly scoped to Tier 2 synthetic MR-29 silhouettes."},
        {"id": "NEG-06", "stage": "11.9", "finding": "Severe cal100 HPO instability & POP/AIResQ cross-dataset shift", "evidence": "P(min_area<64)=59-68% (Arm0/SAT/CNX); POP ZS FP50=0.61-4.57; locked AIResQ R50<=0.0288", "implication": "Target-domain recalibration mandatory; drop generalized OOD robustness claim."},
        {"id": "NEG-07", "stage": "11.12A", "finding": "DINOvTree RGB fusion adds no AOS recall/FP gain & strict-AND collapses recall", "evidence": "E-A NS (+1 TP/+1 FP, p_holm=1.0), E-B AP50 -0.203 (p_holm=0.0008); CTRL R25 0.9844->0.1615", "implication": "RGB absence under dense canopy != thermal false positive; never enforce strict AND."},
        {"id": "NEG-08", "stage": "11.12C", "finding": "ViT-L SAT+ViT-S ensembles do not surpass frozen ViT-S on AOS R25/FP25", "evidence": "All AOS R25/FP25 deltas vs ViT-S NS (p_exact=0.25-1.0); E8c trades R25m 0.9844->0.9531", "implication": "Use SAT ensemble for IR val600 (E4a/E7c) or AOS SelAct latency (1.75x), not AOS R25."},
        {"id": "NEG-09", "stage": "11.12D", "finding": "SAT->ViT-S KD Arm 3 trades AOS R25 & Tier 2 syn BIoU; Arm 4 has O6 seed variance", "evidence": "Arm 3 AOS R25m 0.9375 vs 0.9844 (vp p_holm=0.0016), syn BIoU 0.1462 vs 0.1975; Arm 4 O6 AP50 0.317+-0.227", "implication": "Retain 16C.7 for max thermal SAR R25; record Arm 3 as optional 0-overhead loc specialist."},
        {"id": "NEG-10", "stage": "MR-28", "finding": "MR-28 B P1a Pre-MV localization exceeds the 0.425 FP/image budget", "evidence": "AP50=0.9080, FROC50=0.8542, BUT LOSO FP25=0.4667 (>0.425)", "implication": "Cite strictly as diagnostic ceiling, not primary budget-compliant deployment."},
    ]

    # Updated Final Manuscript Artifact Index (Plan B EAAI Primary + Plan A GRSL Secondary)
    base_idx = _read_csv(repo / "docs/publication/stage_11_11/eaai_grsl_artifact_index.csv")
    final_idx: list[dict[str, Any]] = list(base_idx) + [
        {"venue": "Plan B (Elsevier EAAI)", "item_type": "Table", "item_id": "Table 7", "title": "Stage 11.12E 8-Profile Combined Architecture Winners", "repo_csv_path": "docs/publication/stage_11_12e/category_winners_8_profiles.csv", "local_figure_path": "", "workbook_sheet": "S11_12E_8Profile_Winners", "page_budget": "0.55", "track_priority": "primary"},
        {"venue": "Plan B (Elsevier EAAI)", "item_type": "Table", "item_id": "Table 8", "title": "Complete Negative Results & Trade-offs Catalog", "repo_csv_path": "docs/publication/stage_11_12e/negative_results_and_tradeoffs.csv", "local_figure_path": "", "workbook_sheet": "S11_12E_Negative_Results", "page_budget": "0.50", "track_priority": "primary"},
        {"venue": "Plan B (Elsevier EAAI)", "item_type": "Figure", "item_id": "Fig. 9", "title": "Final Unified Architecture & Routing Diagram", "repo_csv_path": "docs/publication/stage_11_12e/unified_architecture_comparison.csv", "local_figure_path": "outputs/stage11_12e_final_model_selection/figures/01_final_unified_architecture_diagram.png", "workbook_sheet": "S11_12E_Unified_Matrix", "page_budget": "0.55", "track_priority": "primary"},
        {"venue": "Plan B (Elsevier EAAI)", "item_type": "Figure", "item_id": "Fig. 10", "title": "Unified AOS 40-vp Pareto Landscape (All 7 Families)", "repo_csv_path": "docs/publication/stage_11_12e/pareto_frontier_analysis.csv", "local_figure_path": "outputs/stage11_12e_final_model_selection/figures/02_aos_40vp_unified_pareto_all_families.png", "workbook_sheet": "S11_12E_Pareto_Frontier", "page_budget": "0.50", "track_priority": "primary"},
        {"venue": "Plan A (IEEE GRSL)", "item_type": "Figure", "item_id": "Fig. 4 (updated option)", "title": "Unified AOS Pareto incl. 11.12D Arm 3 (0-Overhead AP50=0.611)", "repo_csv_path": "docs/publication/stage_11_12e/pareto_frontier_analysis.csv", "local_figure_path": "outputs/stage11_12e_final_model_selection/figures/02_aos_40vp_unified_pareto_all_families.png", "workbook_sheet": "S11_12E_Pareto_Frontier", "page_budget": "0.35", "track_priority": "secondary"},
    ]

    # Explicit Frozen-Winner Retention & Optional Promotion Decision Matrix
    decision_rows: list[dict[str, Any]] = [
        {"system_id": "vits16_pseudo_16c7", "decision": "RETAIN_FROZEN_PRIMARY_WINNER", "frozen_winner_changed": False, "requires_approval": False, "rationale": "Highest thermal-only AOS recall (R25m=0.9844, FROC25=0.9948), FP25=0.3333 (<=0.425), empty_FP=0.0000, fast single-model inference (33.6 ms)."},
        {"system_id": "11_12d_arm3_sat_feat_kd", "decision": "OPTIONAL_PROMOTION_CANDIDATE_LOCALIZATION", "frozen_winner_changed": False, "requires_approval": True, "rationale": "Zero inference overhead (620k train-only bridge): doubles AOS AP50 (0.3143->0.6111, 6/6 p_exact=0.03125, p_holm=0.0012-0.0016), empty_FP=0.0, restores IR R50=0.9617/frag=8. Trades -4.69 pp AOS R25m vs 16C.7."},
        {"system_id": "11_12c_e4a_wbf_sat", "decision": "OPTIONAL_IR_PRIMARY_CANDIDATE", "frozen_winner_changed": False, "requires_approval": True, "rationale": "Beats both ViT-S and matched Web Ctrl on IR val600 (R50=0.9733, FP50=0.2883, AP50=0.9566, p_holm=0.0048-0.0312). Requires 2-model inference."},
        {"system_id": "11_12b_e6a_prob_blend50", "decision": "OPTIONAL_IR_FP_REDUCTION_CANDIDATE", "frozen_winner_changed": False, "requires_approval": True, "rationale": "Cuts IR FP50 0.3067->0.2200 (p_holm=0.0032), lifts IR AP75 0.7938->0.8344 & F1=0.8790, cuts POP ZS FP50 2.90->1.51. Requires 2-model inference."},
        {"system_id": "mr28_b_lora_fcos_p2b", "decision": "OPTIONAL_MULTIMODAL_MAX_RECALL", "frozen_winner_changed": False, "requires_approval": True, "rationale": "Best within-budget RGB-T AOS recall (R25m=0.9896, AP50=0.5558, FP25=0.3333, empty_FP=0.0) when calibrated RGB is available."},
        {"system_id": "11_12c_e10a_sel_act_sat", "decision": "OPTIONAL_COMPUTE_SAVING_ENSEMBLE", "frozen_winner_changed": False, "requires_approval": True, "rationale": "1.75x AOS speedup vs always-on ViT-S+SAT (89.5 vs 156.4 ms), R25m=0.9844, empty_FP=0.0, FP25=0.4000."},
        {"system_id": "11_12a_e_dinovtree_p2b", "decision": "NOT_PROMOTED_KEEP_RGB_ONLY", "frozen_winner_changed": False, "requires_approval": False, "rationale": "NS vs thermal A (p_holm=1.0) & trails LoRA FCOS AP50 (p_holm=0.0008). Retain DINOvTree-B solely for standalone RGB FP reduction."},
    ]

    print("[4/6] Exporting 8 CSVs, 6 publication-grade PNG figures, and 129-sheet cumulative workbook...", flush=True)
    _write_csv(doc_dir / "checkpoint_and_workbook_verification.csv", ver_rows)
    _write_csv(doc_dir / "unified_architecture_comparison.csv", unified_rows)
    _write_csv(doc_dir / "category_winners_8_profiles.csv", cat_rows)
    _write_csv(doc_dir / "consolidated_holm_statistical_evidence.csv", stat_summary)
    _write_csv(doc_dir / "pareto_frontier_analysis.csv", pareto_rows)
    _write_csv(doc_dir / "negative_results_and_tradeoffs.csv", neg_rows)
    _write_csv(doc_dir / "final_manuscript_artifact_index.csv", final_idx)
    _write_csv(doc_dir / "stage_11_12e_decision_matrix.csv", decision_rows)

    fig_names = _generate_figures(
        fig_dir, art_root,
        unified_rows=unified_rows, cat_rows=cat_rows,
        ir_b_map=ir_b_map, ir_c_map=ir_c_map, ir_d_map=ir_d_map,
        aos_a_map=aos_a_map, aos_b_map=aos_b_map, aos_c_map=aos_c_map, aos_d_map=aos_d_map,
        pop_b_zs=pop_b_zs, pop_b_rc=pop_b_rc, pop_c_zs=pop_c_zs, pop_c_rc=pop_c_rc, pop_d_map=pop_d_map,
        rgb_fs_map=rgb_fs_map, rgb_114_map=rgb_114_map,
    )

    wb_in = art_root / WORKBOOK_REL_MAP["Stage 11.12D"]
    wb_out = art_root / "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12E.xlsx"
    n_sheets, wb_sha = _build_cumulative_workbook(
        wb_in, wb_out,
        [
            ("S11_12E_Verification", ver_rows),
            ("S11_12E_Unified_Matrix", unified_rows),
            ("S11_12E_8Profile_Winners", cat_rows),
            ("S11_12E_Holm_Evidence", stat_summary),
            ("S11_12E_Pareto_Frontier", pareto_rows),
            ("S11_12E_Negative_Results", neg_rows),
            ("S11_12E_Artifact_Index", final_idx),
            ("S11_12E_Decision_Matrix", decision_rows),
        ],
    )
    # Re-verify all 14 prior workbooks remained byte-identical
    for lbl, exp in cfg["preserved_workbooks_sha256"].items():
        assert _sha256(art_root / WORKBOOK_REL_MAP[lbl]) == exp, lbl

    print("[5/6] Logging online W&B summary run...", flush=True)
    wandb_info: dict[str, Any] = {
        "run_id": None, "url": None,
        "project": cfg["runtime"]["wandb_project"],
        "group": cfg["runtime"]["wandb_group"],
        "status": "skipped",
    }
    try:
        tracker = ExperimentTracker.start(
            replace(
                wandb_config_from_args(args),
                run_name="publication_stage_11_12e_final_model_selection",
                group=cfg["runtime"]["wandb_group"],
                phase="publication_stage_11_12e",
                tags=("publication", "stage-11-12e", "consolidation", "model-selection", "pareto", "zero-retrain"),
            ),
            config={
                "stage": "11.12E", "new_training_executed": False, "new_inference_executed": False,
                "frozen_winner_changed": False, "protected_test_accessed": False,
                "n_preserved_workbooks": len(wb_shas), "n_fixed_checkpoints": len(ckpt_shas),
            },
            job_type="consolidation_and_freeze",
        )
        try:
            wandb_info["run_id"] = tracker.run_id
            wandb_info["url"] = tracker.run_url
            agg = {
                "stage11_12e/workbook_sheets": n_sheets,
                "stage11_12e/n_unified_systems": len(unified_rows),
                "stage11_12e/n_categories": len(cat_rows),
                "stage11_12e/n_holm_contrasts": len(stat_summary),
                "stage11_12e/n_negative_results": len(neg_rows),
                "stage11_12e/frozen_winner_aos_R25m": float(aos_a_map["A_thermal_only_mr25"]["LOSO_R25_micro"]),
                "stage11_12e/frozen_winner_aos_FP25": float(aos_a_map["A_thermal_only_mr25"]["LOSO_FP25"]),
                "stage11_12e/arm3_aos_AP50": float(aos_d_map["arm3_sat_feat_kd"]["AP50"]),
                "stage11_12e/arm3_ir_R50": float(ir_d_map["arm3_sat_feat_kd"]["R50"]),
                "stage11_12e/e4a_ir_R50": float(ir_c_map["E4a_wbf_vits_sat"]["R50"]),
                "stage11_12e/e6a_ir_FP50": float(ir_b_map["E6a_prob_weighted"]["FP50_img"]),
                "stage11_12e/frozen_winner_changed": 0,
            }
            tracker.log(agg)
            tracker.update_summary(agg)
            tracker.log_table("stage11_12e_8profile_winners", columns=list(cat_rows[0].keys()), rows=[[r[k] for k in cat_rows[0].keys()] for r in cat_rows])
            tracker.log_table("stage11_12e_negative_results", columns=list(neg_rows[0].keys()), rows=[[r[k] for k in neg_rows[0].keys()] for r in neg_rows])
            if tracker._wandb is not None and tracker._run is not None:
                tbl = tracker._wandb.Table(
                    columns=["System", "AOS_R25m", "AOS_AP50"],
                    data=[[r["display"], _fval(r["AOS_R25_micro"]), _fval(r["AOS_AP50"])] for r in unified_rows if _fval(r["AOS_R25_micro"]) is not None],
                )
                tracker._run.log({
                    "stage11_12e/bar_AOS_AP50": tracker._wandb.plot.bar(tbl, "System", "AOS_AP50", title="Stage 11.12E: Unified AOS Strict AP50"),
                })
            wandb_info["status"] = "online_ok"
        finally:
            try:
                tracker.finish()
            except Exception as exc_f:
                wandb_info["status"] = f"online_partial_finish_error: {type(exc_f).__name__}"
    except Exception as exc:
        wandb_info["status"] = f"offline_or_api_error: {type(exc).__name__}: {exc}"
        print(f"  [warn] W&B online warning: {wandb_info['status']}", flush=True)

    print("[6/6] Writing stage_11_12e_summary.json...", flush=True)
    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "stage": "11.12E",
        "experiment_id": cfg["experiment_id"],
        "status": "completed_awaiting_approval",
        "elapsed_seconds": elapsed,
        "new_training_executed": False,
        "new_inference_executed": False,
        "frozen_winner": cfg["frozen_winner"],
        "frozen_winner_changed": False,
        "protected_test_accessed": False,
        "airesq_zip_reopened": False,
        "n_unified_systems": len(unified_rows),
        "n_categories": len(cat_rows),
        "n_holm_contrasts_consolidated": len(stat_summary),
        "n_pareto_aos_within_budget": sum(1 for r in pareto_rows if r["domain"] == "AOS_40vp_within_0425" and r["pareto_optimal"]),
        "n_pareto_ir_within_budget": sum(1 for r in pareto_rows if r["domain"] == "IR_val600_within_0425" and r["pareto_optimal"]),
        "n_negative_results_cataloged": len(neg_rows),
        "n_multiseed_o6_rows": len(ms_d_all),
        "n_external_prov_rows": len(ext_prov),
        "checkpoints_sha256": ckpt_shas,
        "workbook_out_name": wb_out.name,
        "workbook_out_sheets": n_sheets,
        "workbook_out_sha256": wb_sha,
        "preserved_workbooks_sha256": wb_shas,
        "bibliography_counts": {"internship": bib_ir, "publication": bib_pub},
        "figures": fig_names,
        "wandb": wandb_info,
        "next_stages_started": False,
    }
    (doc_dir / "stage_11_12e_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Stage 11.12E complete in {elapsed:.1f}s | wb={wb_out.name} ({n_sheets} sheets, sha={wb_sha[:12]}) | W&B={wandb_info['url']} ({wandb_info['status']})", flush=True)


if __name__ == "__main__":
    main()
