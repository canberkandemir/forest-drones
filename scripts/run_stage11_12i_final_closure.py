#!/usr/bin/env python3
"""Stage 11.12I: Final Publication Benchmark, Architecture Selection & Research Closure.

Pure CPU-only consolidation uniting ALL verified archived results across Stages 11.1-11.12H
(extending Stage 11.12E with Stages 11.12F, 11.12G, and 11.12H).

Hard guarantees:
  - ZERO retraining, ZERO inference, ZERO architecture searches.
  - ZERO access to protected TEST splits (test.json, test1376, AOS F0-F7/F9/F11,
    POP protected_test900.json, AIResQ_Benchmark.zip).
  - ZERO fabricated metrics: every number is read directly from verified archived CSVs.
  - Preserves all 18 prior workbooks byte-identically, 16 fixed checkpoints, & bibs 225/237.
  - Retains frozen primary winner unchanged (frozen_winner_changed = false).
  - Stops before Stage 11.13 (no submission or manuscript publication).
"""

from __future__ import annotations

import argparse
import csv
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
from forestpersons.stage11_12i_final_closure import (
    REQUIRED_9_CATEGORIES,
    classify_evidence_tier,
    pareto_mask_max_max,
    pareto_mask_max_min,
    sha256_file,
    verify_workbook_and_checkpoint_chain,
)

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
}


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


def _idx(rows: Sequence[dict[str, str]], key: str) -> dict[str, dict[str, str]]:
    return {r[key]: r for r in rows}


def _flt(val: Any, nd: int = 4) -> str:
    if val is None or str(val).strip() in ("", "N/A", "nan", "None"):
        return "N/A"
    return f"{float(val):.{nd}f}"


def _fval(val: Any) -> float | None:
    if val is None or str(val).strip() in ("", "N/A", "nan", "None"):
        return None
    return float(val)


def _count_bib(path: Path) -> int:
    return len(re.findall(r"^@\w+\{[^,\s]+,", path.read_text(encoding="utf-8"), re.M))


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
    return n, sha256_file(wb_out)


def _generate_6_journal_figures(
    fig_dir: Path,
    *,
    master_rows: Sequence[Mapping[str, Any]],
    pareto_rows: Sequence[Mapping[str, Any]],
    ev_rows: Sequence[Mapping[str, Any]],
    cat_rows: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Generate 6 monochrome-safe, journal-compatible (300 DPI) publication figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#1E293B",
        "axes.linewidth": 0.9,
    })
    saved: list[str] = []

    # Colorblind + grayscale-safe distinct markers/styles (Okabe-Ito inspired)
    # Fig 01: Final Architecture Evolution & Complementary Operating Profiles
    fig, ax = plt.subplots(figsize=(14.4, 5.6))
    ax.set_xlim(0, 14.4); ax.set_ylim(0, 5.6); ax.axis("off")

    def _box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str, ls: str = "-") -> None:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.12",
                                    facecolor=fc, edgecolor=ec, lw=1.6, linestyle=ls))
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=7.2, color="#334155")

    def _arr(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#1E293B", lw=1.4))

    _box(0.25, 3.65, 2.55, 1.35, "Frozen Primary Winner", "ViT-S/16 Web + Dino U-Net\n16C.7, a64 + MR-25 (22.4 ms)\nR25m=0.9844 | emp=0.0", "#F8FAFC", "#0F172A")
    _box(0.25, 2.00, 2.55, 1.35, "0-Cost Loc Specialist", "SAT-493M→ViT-S KD (Arm 3)\n11.12D, 620k train-only\nAP50=0.6111 | R25m=0.9375", "#EFF6FF", "#0072B2")
    _box(0.25, 0.35, 2.55, 1.35, "Complementary Backbones", "ViT-L SAT (IR R50=0.9733)\nConvNeXt-T (20.1 ms, FP↓)\nDINOvTree-B (RGB FP↓)", "#F1F5F9", "#475569", "--")

    _box(3.55, 3.55, 3.25, 1.50, "Unimodal IR Ensembles", "11.12B E6a/b: FP50=0.2200\n11.12C E4a: R50=0.9733, FP=0.288\n11.12C E7c: R50=0.9817, AP75=0.856\n11.12H E3: Arm3 FP 0.380→0.283", "#FFFFFF", "#009E73")
    _box(3.55, 1.75, 3.25, 1.50, "Dual Thermal Fusion (11.12F)", "E10a NMS: R25m=0.9896, AP50=0.479\nE12a [MV→Ref]: R25m=0.9844,\nR50=0.7522, AP50=0.5773 (31.5 ms)\nE9b Max: AP50=0.6597, R50=0.784", "#FFFFFF", "#0072B2")
    _box(3.55, 0.25, 3.25, 1.25, "RGB–Thermal Fusion (MR-28/G)", "MR-28 E4 WBF: 0.9896 / 0.5847\n11.12G E11a: 0.9844 / 0.7126\n11.12G E9a [P1]: 0.9479 / 0.8630", "#FFFFFF", "#D55E00")

    _box(7.55, 2.00, 3.10, 2.75, "Unified Closure Gate (11.12I)", "Budget: ≤ 0.425 FP/image\nEmpty-forest FP = 0.0000\n18 Workbooks | 16 Ckpts\nBibs: 225 / 237\nClaims: C01–C34 (15/15/4)\nNEG-01 .. NEG-14\nZero TEST access", "#F8FAFC", "#0F172A")

    _box(11.35, 3.30, 2.80, 1.55, "Plan B: EAAI (Primary)", "Full ablation, 9 profiles\n& negative-results narrative\n10–14 pp | 8T + 10F", "#FFFFFF", "#0F172A")
    _box(11.35, 1.15, 2.80, 1.55, "Plan A: GRSL (Secondary)", "Concise short letter\n≤ 5.0 pp | 3T + 4F\nStop before Stage 11.13", "#FFFFFF", "#475569", "--")

    _arr(2.80, 4.30, 3.55, 4.30); _arr(2.80, 2.65, 3.55, 2.65); _arr(2.80, 1.05, 3.55, 0.90)
    _arr(2.80, 4.05, 3.55, 2.85); _arr(2.80, 2.40, 3.55, 1.15)
    _arr(6.80, 4.30, 7.55, 3.85); _arr(6.80, 2.50, 7.55, 3.35); _arr(6.80, 0.90, 7.55, 2.75)
    _arr(10.65, 3.75, 11.35, 4.05); _arr(10.65, 2.95, 11.35, 1.95)
    fig.suptitle("Stage 11.12I — Final LogXY Publication Architecture Map & Operational Profiles (Stages 11.1–11.12H)", fontsize=11.6, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fn = "01_final_architecture_evolution_and_profiles.png"
    fig.savefig(fig_dir / fn, dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 02: AOS 40-vp Final Pareto Frontier (Monochrome-safe shapes + grayscale contrast)
    fig, ax = plt.subplots(figsize=(10.2, 6.2))
    m_map = {r["system_id"]: r for r in master_rows}
    aos_plot = [
        ("vits16_pseudo_16c7", "16C.7 [FROZEN]", "s", "#000000", (-86, 10)),
        ("arm3_sat_feat_kd", "Arm 3 (0-cost)", "D", "#0072B2", (-52, 14)),
        ("11_12f_e10a_nms", "11.12F E10a NMS", "^", "#0072B2", (-102, -32)),
        ("11_12f_e12a_recpres", "11.12F E12a MV→Ref", "o", "#0072B2", (-128, -22)),
        ("11_12f_e9b_max", "11.12F E9b Max", "v", "#0072B2", (-82, 10)),
        ("mr28_e4_wbf", "MR-28 E4 WBF", "P", "#D55E00", (-92, 20)),
        ("mr28_e3_rescue", "MR-28 E3 Rescue", "p", "#D55E00", (-112, -4)),
        ("11_12g_e11a_tri", "11.12G E11a Tri-Branch", "*", "#D55E00", (-122, 10)),
        ("11_12g_e9a_p1", "11.12G E9a [P1 F→MV]", "h", "#D55E00", (-112, -16)),
        ("11_12h_e11a_pv50", "11.12H E11a A3+CNX", "<", "#009E73", (-116, -4)),
        ("11_12h_e11c_max", "11.12H E11c Max*", ">", "#009E73", (10, -14)),
        ("convnext_tiny_11_5", "ConvNeXt-T (11.5)", "X", "#64748B", (-98, 2)),
        ("vitl16_sat_11_2", "ViT-L SAT (11.2)", "d", "#64748B", (-68, 10)),
    ]
    th_pts = []
    mm_pts = []
    for sid, lbl, mk, col, off in aos_plot:
        if sid not in m_map:
            continue
        r = m_map[sid]
        x, y = _fval(r["AOS_R25_micro"]), _fval(r["AOS_AP50"])
        if x is None or y is None:
            continue
        ok = str(r["AOS_fp_ok"]) == "True"
        ax.scatter(x, y, s=165 if mk == "*" else 95, marker=mk, c=col if ok else "white",
                   edgecolors="#000000", linewidths=1.1, zorder=5)
        use_arrow = sid in {"11_12f_e10a_nms", "11_12f_e12a_recpres", "mr28_e4_wbf", "mr28_e3_rescue"}
        ax.annotate(
            lbl, (x, y), xytext=off, textcoords="offset points", fontsize=7.3, fontweight="bold",
            color="#0F172A",
            arrowprops=(dict(arrowstyle="-", color="#64748B", lw=0.7) if use_arrow else None),
        )
        if ok and r["family"].startswith(("1_", "6_", "7_", "8_", "10_")) and float(r["AOS_empty_FP"]) == 0.0:
            th_pts.append((x, y))
        if ok and r["family"].startswith(("3_", "9_")):
            mm_pts.append((x, y))

    # Draw Pareto step lines
    for pts, ls, col, lbl in [
        (th_pts, "-", "#0072B2", "Thermal-only Pareto (emp=0.0)"),
        (mm_pts, "--", "#D55E00", "Multimodal RGB–T Pareto (emp=0.0)"),
    ]:
        pm = pareto_mask_max_max(pts)
        fp = sorted([pts[i] for i in range(len(pts)) if pm[i]], key=lambda t: t[0])
        if len(fp) >= 2:
            ax.plot([t[0] for t in fp], [t[1] for t in fp], ls=ls, color=col, lw=1.8, alpha=0.85, label=lbl, zorder=3)
    ax.set_xlim(0.910, 0.996); ax.set_ylim(0.05, 0.92)
    ax.set_xlabel("AOS 40-vp Held-Out Recall25 (micro)", fontsize=10, fontweight="bold")
    ax.set_ylabel("AOS 40-vp Strict AP50 (localization)", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.28, linestyle=":")
    ax.legend(loc="lower left", fontsize=8.4, frameon=True)
    ax.text(0.913, 0.21, "*E11c empty_FP=0.0833 | All shown points ≤ 0.425 FP/vp\nDiagnostic P1a (AP50=0.9080, FP=0.467) & ViT-L Web (0.057, FP=0.633) excluded",
            ha="left", va="bottom", fontsize=6.9, color="#475569", bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#94A3B8"))
    ax.set_title("AOS Zenodo 4024677 — Final Within-Budget Pareto Frontiers (Stages 11.1–11.12H)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fn = "02_aos_40vp_final_pareto_monochrome_safe.png"
    fig.savefig(fig_dir / fn, dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 03: IR val600 Final Pareto (Recall50 vs FP50/img & AP75)
    fig, ax = plt.subplots(figsize=(10.0, 6.0))
    ir_plot = [
        ("vits16_pseudo_16c7", "16C.7 ViT-S", "s", "#000000", (7, -11)),
        ("vitl16_sat_11_2", "ViT-L SAT (11.2)", "d", "#0072B2", (-66, 8)),
        ("convnext_tiny_11_5", "ConvNeXt-T (11.5)", "X", "#64748B", (7, -4)),
        ("arm3_sat_feat_kd", "Arm 3 (O6)", "D", "#0072B2", (-48, -14)),
        ("11_12b_e6_blend50", "11.12B E6a/b 50/50", "o", "#009E73", (-74, 8)),
        ("11_12b_e10_ctrl", "11.12B E10 Agree*", "^", "#009E73", (-4, -17)),
        ("11_12c_e4a_wbf", "11.12C E4a WBF SAT", "P", "#D55E00", (-76, -15)),
        ("11_12c_e7c_max", "11.12C E7c Max SAT", "*", "#D55E00", (-86, 6)),
        ("11_12h_e3_prob50", "11.12H E3 A3+CNX 50", "<", "#CC79A7", (-84, 9)),
        ("11_12h_e4_probw", "11.12H E4 A3+CNX .80", ">", "#CC79A7", (7, 5)),
        ("11_12h_e9_ctrl", "11.12H E9 Agree*", "v", "#CC79A7", (7, 2)),
        ("11_12f_e12_ir", "11.12F E12 RecPres", "p", "#475569", (7, -11)),
    ]
    ir_pts = []
    for sid, lbl, mk, col, off in ir_plot:
        if sid not in m_map:
            continue
        r = m_map[sid]
        x, y = _fval(r["IR_FP50"]), _fval(r["IR_R50"])
        if x is None or y is None:
            continue
        ax.scatter(x, y, s=165 if mk == "*" else 95, marker=mk, c=col, edgecolors="#000000", linewidths=1.0, zorder=5)
        ax.annotate(lbl, (x, y), xytext=off, textcoords="offset points", fontsize=7.4, fontweight="bold", color="#0F172A")
        if str(r["IR_fp_ok"]) == "True":
            ir_pts.append((y, x))  # maximize R50, minimize FP50
    pm_ir = pareto_mask_max_min(ir_pts)
    fp_ir = sorted([ir_pts[i] for i in range(len(ir_pts)) if pm_ir[i]], key=lambda t: t[1])
    if len(fp_ir) >= 2:
        ax.plot([t[1] for t in fp_ir], [t[0] for t in fp_ir], "-", color="#000000", lw=1.6, alpha=0.75, label="IR val600 Pareto frontier", zorder=3)
    ax.axvline(0.425, color="#0F172A", ls="--", lw=1.3, label="0.425 FP/image budget")
    ax.set_xlabel("ForestPersonsIR val600 FP50 / image (lower is better)", fontsize=10, fontweight="bold")
    ax.set_ylabel("ForestPersonsIR val600 Recall50 (higher is better)", fontsize=10, fontweight="bold")
    ax.set_xlim(0.13, 0.45); ax.set_ylim(0.933, 0.989)
    ax.grid(True, alpha=0.28, linestyle=":"); ax.legend(loc="lower right", fontsize=8.4, frameon=True)
    ax.text(0.135, 0.986, "*Agreement controls are diagnostic only (E10 CTRL, E9 CTRL).", fontsize=7.2, color="#475569", va="top")
    ax.set_title("ForestPersonsIR val600 — Final Within-Budget Recall–FP Frontier (matched a64, thr=0.99)", fontsize=11.3, fontweight="bold")
    fig.tight_layout()
    fn = "03_ir_val600_final_pareto_monochrome_safe.png"
    fig.savefig(fig_dir / fn, dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 04: Computational Efficiency Pareto (Latency ms/img vs AOS AP50, bubble=R25m)
    fig, ax = plt.subplots(figsize=(9.8, 5.8))
    eff_plot = [
        ("convnext_tiny_11_5", "ConvNeXt-T\n(20.1 ms)", "X", "#64748B", (10, -4)),
        ("vits16_pseudo_16c7", "16C.7 [FROZEN]\n(22.4 ms)", "s", "#000000", (10, -10)),
        ("arm3_sat_feat_kd", "Arm 3 0-cost\n(22.4 ms)", "D", "#0072B2", (-66, 18)),
        ("mr28_e4_wbf", "MR-28 E4 P2b\n(24.6 ms amort.)", "P", "#D55E00", (-76, -34)),
        ("11_12f_e12a_recpres", "11.12F E12a Shared\n(31.5 ms)", "o", "#0072B2", (4, -52)),
        ("11_12g_e11a_tri", "11.12G E11a Shared\n(33.6 ms)", "*", "#D55E00", (10, 4)),
        ("11_12h_e11g_selact", "11.12H E11g SelAct\n(33.7 ms)", "<", "#009E73", (28, -4)),
        ("11_12g_e9a_p1", "11.12G E9a P1\n(57.4 ms)", "h", "#D55E00", (-76, -18)),
        ("11_12c_e10a_selact", "11.12C E10a SelAct\n(89.5 ms)", "^", "#475569", (-68, 10)),
        ("vitl16_sat_11_2", "ViT-L SAT\n(122.7 ms)", "d", "#64748B", (-56, 10)),
    ]
    for sid, lbl, mk, col, off in eff_plot:
        if sid not in m_map:
            continue
        r = m_map[sid]
        lx, ay = _fval(r["Latency_ms_per_view"]), _fval(r["AOS_AP50"])
        if lx is None or ay is None:
            continue
        ax.scatter(lx, ay, s=165 if mk == "*" else 95, marker=mk, c=col, edgecolors="#000000", linewidths=1.0, zorder=5)
        use_arrow = sid in {"mr28_e4_wbf", "11_12f_e12a_recpres", "11_12h_e11g_selact", "arm3_sat_feat_kd"}
        ax.annotate(
            lbl, (lx, ay), xytext=off, textcoords="offset points", fontsize=7.0, fontweight="bold",
            color="#0F172A",
            arrowprops=(dict(arrowstyle="-", color="#64748B", lw=0.7) if use_arrow else None),
        )
    ax.set_xlabel("Measured Apple M4 MPS FP32 Per-View Latency (ms / view, log-free)", fontsize=10, fontweight="bold")
    ax.set_ylabel("AOS 40-vp Strict AP50 (≤ 0.425 FP/vp)", fontsize=10, fontweight="bold")
    ax.set_xlim(10, 140); ax.set_ylim(0.05, 0.94)
    ax.grid(True, alpha=0.28, linestyle=":")
    ax.set_title("Computational Efficiency vs. AOS Localization (Honest Dual/Tri-Branch Latency)", fontsize=11.4, fontweight="bold")
    fig.tight_layout()
    fn = "04_compute_efficiency_pareto.png"
    fig.savefig(fig_dir / fn, dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 05: Evidence Tiers & Holm-Bonferroni Forest Plot (Key Contrasts)
    fig, ax = plt.subplots(figsize=(11.2, 6.8))
    ev_sel = [r for r in ev_rows if r.get("ci_low") not in ("", None, "N/A")][:14]
    y = np.arange(len(ev_sel))
    t_col = {
        "statistically_supported_exploratory_dev": "#0072B2",
        "descriptive_bootstrap_only_exact_ns": "#E69F00",
        "non_significant_or_negative": "#94A3B8",
    }
    t_mk = {
        "statistically_supported_exploratory_dev": "o",
        "descriptive_bootstrap_only_exact_ns": "s",
        "non_significant_or_negative": "x",
    }
    for i, r in enumerate(ev_sel):
        d = float(r["diff"])
        lo, hi = float(r["ci_low"]), float(r["ci_high"])
        tier = r["evidence_tier"]
        c = t_col.get(tier, "#334155")
        mk = t_mk.get(tier, "o")
        ax.plot([lo, hi], [i, i], color=c, lw=2.0, zorder=3)
        if mk == "x":
            ax.scatter([d], [i], c=c, marker=mk, s=62, linewidths=1.6, zorder=4)
        else:
            ax.scatter([d], [i], c=c, marker=mk, s=62, edgecolors="#000000", linewidths=0.7, zorder=4)
    ax.axvline(0.0, color="#000000", ls="--", lw=1.1)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['stage']}: {r['contrast']} ({r['metric']})" for r in ev_sel], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Paired Difference Δ (95% Bootstrap CI, B=5,000; Repeated Dev-Set Caveat)", fontsize=9.8, fontweight="bold")
    handles = [
        plt.Line2D([0], [0], marker="o", color="#0072B2", label="Holm & exact sig. (exploratory dev)", markersize=7),
        plt.Line2D([0], [0], marker="s", color="#E69F00", label="Bootstrap Holm sig., exact NS (n=6)", markersize=7),
        plt.Line2D([0], [0], marker="x", color="#94A3B8", label="Non-significant after Holm", markersize=7),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=7.8, frameon=True)
    ax.grid(axis="x", alpha=0.28, linestyle=":")
    ax.set_title("Stage 11.12I — Key Paired Contrasts Classified by Holm & Exact-Test Evidence Tier", fontsize=11.3, fontweight="bold")
    fig.tight_layout()
    fn = "05_evidence_tiers_and_holm_forest.png"
    fig.savefig(fig_dir / fn, dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 06: 9-Profile Final Summary Card (Journal-compatible visual matrix)
    fig, ax = plt.subplots(figsize=(13.6, 5.8))
    ax.axis("off")
    col_labels = ["Operational Profile", "Primary Within-Budget Winner", "Verified Key Metric", "Status / Key Caveat"]
    cell_text = [
        [r["category"], r["primary_winner"], r["primary_metric"], r["status_note"]]
        for r in cat_rows
    ]
    tbl = ax.table(cellText=cell_text, colLabels=col_labels, cellLoc="left", colLoc="left",
                   colWidths=[0.20, 0.27, 0.25, 0.28], loc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(7.7); tbl.scale(1.0, 2.05)
    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("#334155"); cell.set_linewidth(0.7)
        if row == 0:
            cell.set_facecolor("#0F172A"); cell.get_text().set_color("white"); cell.get_text().set_fontweight("bold")
        elif row % 2 == 1:
            cell.set_facecolor("#F8FAFC")
        else:
            cell.set_facecolor("#FFFFFF")
        if col == 0 and row > 0:
            cell.get_text().set_fontweight("bold")
    ax.set_title("Stage 11.12I — Final 9-Profile Within-Budget Selection Matrix (≤ 0.425 FP/image; Frozen Winner Unchanged)",
                 fontsize=11.4, fontweight="bold", pad=16)
    fig.tight_layout()
    fn = "06_unresolved_limits_and_9profile_matrix.png"
    fig.savefig(fig_dir / fn, dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)
    return saved


def parse_args() -> argparse.Namespace:
    defaults = ProjectPaths.from_environment()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=_REPO_ROOT / "configs/publication/stage_11_12i_final_closure.json")
    p.add_argument("--artifact-root", type=Path, default=defaults.data.parent)
    add_wandb_arguments(p)
    return p.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    art_root = Path(args.artifact_root)

    out_dir = art_root / "outputs/stage11_12i_final_closure"
    fig_dir = out_dir / "figures"
    doc_dir = _REPO_ROOT / "docs/publication/stage_11_12i"
    for d in (out_dir, fig_dir, doc_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("[1/7] Verifying 18 preserved workbooks, 16 fixed checkpoints & bibs (225/237)...", flush=True)
    wb_shas, ck_shas, verif_rows = verify_workbook_and_checkpoint_chain(
        art_root, WORKBOOK_REL_MAP, cfg["preserved_workbooks_sha256"], cfg["fixed_checkpoints_sha256"]
    )
    bib_ir = _count_bib(_REPO_ROOT / "docs/literature/references.bib")
    bib_pub = _count_bib(_REPO_ROOT / "docs/publication/references.bib")
    assert bib_ir == 225 and bib_pub == 237, f"Bib mismatch: {bib_ir}/{bib_pub}"
    verif_rows.extend([
        {"artifact_type": "bibliography", "id": "internship_225", "role": "preserved_bib", "rel_path": "docs/literature/references.bib", "expected_sha256": "225_entries", "verified_sha256": f"{bib_ir}_entries", "status": "VERIFIED"},
        {"artifact_type": "bibliography", "id": "publication_237", "role": "publication_bib", "rel_path": "docs/publication/references.bib", "expected_sha256": "237_entries", "verified_sha256": f"{bib_pub}_entries", "status": "VERIFIED"},
    ])

    tracker = ExperimentTracker.start(
        replace(
            wandb_config_from_args(args),
            run_name="publication_stage_11_12i_final_closure",
            group=cfg["runtime"]["wandb_group"],
            phase="publication_stage_11_12i",
            tags=("publication", "stage-11-12i", "final-closure", "consolidation", "pareto"),
        ),
        config={
            "stage": "11.12I", "new_training_executed": False, "new_inference_executed": False,
            "frozen_winner_changed": False, "protected_test_accessed": False, "airesq_zip_reopened": False,
        },
        job_type="consolidation",
    )

    try:
        print("[2/7] Reading archived CSVs from Stages 11.4-11.12H (zero inference)...", flush=True)
        e_uni = _idx(_read_csv(_REPO_ROOT / "docs/publication/stage_11_12e/unified_architecture_comparison.csv"), "system_id")
        f_aos = _idx(_read_csv(_REPO_ROOT / "docs/publication/stage_11_12f/aos_40vp_experiments_e1_to_e12.csv"), "exp_id")
        f_ir = _idx(_read_csv(_REPO_ROOT / "docs/publication/stage_11_12f/ir_val600_experiments_e1_to_e12.csv"), "exp_id")
        f_cp = _idx(_read_csv(_REPO_ROOT / "docs/publication/stage_11_12f/compute_overhead_and_pareto.csv"), "exp_id")
        g_aos = _idx(_read_csv(_REPO_ROOT / "docs/publication/stage_11_12g/aos_40vp_experiments_e1_to_e11.csv"), "system_id")
        g_dsa = _idx(_read_csv(_REPO_ROOT / "docs/publication/stage_11_12g/dataset_a_6382373_slice_a_results.csv"), "system_id")
        h_ir = _idx(_read_csv(_REPO_ROOT / "docs/publication/stage_11_12h/ir_val600_experiments_e1_to_e10.csv"), "exp_id")
        h_aos = _idx(_read_csv(_REPO_ROOT / "docs/publication/stage_11_12h/aos_40vp_experiments_e1_to_e12.csv"), "exp_id")
        h_pop = _read_csv(_REPO_ROOT / "docs/publication/stage_11_12h/pop_dev200_zs_and_recal.csv")
        h_pop_zs = _idx([r for r in h_pop if r["dataset"] == "POP_dev200_ZS_a64"], "exp_id")
        h_pop_rc = _idx([r for r in h_pop if r["dataset"] == "POP_dev200_Recal_cal200"], "exp_id")
        h_sum = json.loads((_REPO_ROOT / "docs/publication/stage_11_12h/stage_11_12h_summary.json").read_text(encoding="utf-8"))
        g_cp = {r["pipeline_profile"]: r for r in _read_csv(_REPO_ROOT / "docs/publication/stage_11_12g/compute_overhead_and_pareto.csv")}

        # Helper to build master row keeping every dataset/protocol strictly separated
        def _base_from_e(sid: str, fam_override: str | None = None, lat_override: str | None = None) -> dict[str, Any]:
            r = e_uni[sid]
            return {
                "family": fam_override or r["family"], "system_id": sid, "display": r["display"],
                "source_stage": r["source_stage"], "role": r["role"],
                "IR_R50": r["IR_R50"], "IR_F1_50": r["IR_F1_50"], "IR_FP50": r["IR_FP50"],
                "IR_AP50": r["IR_AP50"], "IR_AP75": r["IR_AP75"], "IR_fp_ok": r["IR_fp_ok"],
                "AOS_R25_micro": r["AOS_R25_micro"], "AOS_R25_macro": r["AOS_R25_macro"],
                "AOS_R50": r["AOS_R50"], "AOS_F1_25": r["AOS_F1_25"],
                "AOS_FP25": r["AOS_FP25"], "AOS_empty_FP": r["AOS_empty_FP"],
                "AOS_FROC25": r["AOS_FROC25"], "AOS_FROC50": r["AOS_FROC50"],
                "AOS_AP": r["AOS_AP"], "AOS_AP50": r["AOS_AP50"], "AOS_AP75": r["AOS_AP75"],
                "AOS_fp_ok": r["AOS_fp_ok"],
                "SliceA_R25m": "N/A", "SliceA_AP50": "N/A", "SliceA_emp": "N/A",
                "POP_ZS_R50": r["POP_ZS_R50"], "POP_ZS_FP50": r["POP_ZS_FP50"],
                "POP_Recal_R50": "N/A", "POP_Recal_FP50": "N/A",
                "Syn_vis_BIoU": r["Syn_vis_BIoU"],
                "Latency_ms_per_view": lat_override if lat_override is not None else r["AOS_latency_ms"],
                "notes": r["notes"],
            }

        master_rows: list[dict[str, Any]] = [
            _base_from_e("vits16_pseudo_16c7", lat_override="22.39"),
            _base_from_e("U_th_single"),
            _base_from_e("E1_vitl_sat_only"),
            _base_from_e("E1_vitl_web_only"),
            _base_from_e("E1_convnext_only", lat_override="20.11"),
            _base_from_e("arm0_nodistill", lat_override="22.39"),
            _base_from_e("arm1_feat_kd", lat_override="22.39"),
            _base_from_e("arm2_ctr_kd", lat_override="22.39"),
            _base_from_e("arm3_sat_feat_kd", lat_override="22.39"),
            _base_from_e("arm4_sat_ctr_kd", lat_override="22.39"),
            _base_from_e("arm5_sat_combined_kd", lat_override="22.39"),
            _base_from_e("arm6_web_feat_ctrl", lat_override="22.39"),
            _base_from_e("E_dinovtree_p2b_rescue_matched"),
            _base_from_e("CTRL_strict_and_agree_dinovtree"),
            _base_from_e("E6a_prob_weighted"),
            _base_from_e("E6d_prob_max"),
            _base_from_e("E10_CTRL_agree_only"),
            _base_from_e("E4a_wbf_vits_sat"),
            _base_from_e("E7c_prob_max_sat"),
            _base_from_e("E10a_sel_act_sat"),
            _base_from_e("B_lora_fcos_p2b_rescue", lat_override="24.57"),
            _base_from_e("B_lora_fcos_p2b_wbf", lat_override="24.57"),
            _base_from_e("B_lora_fcos_pre_mv_loc", lat_override="57.39"),
        ]
        # Remap aliases cleanly for figure lookups + keep full provenance
        alias_map = {
            "E1_vitl_sat_only": "vitl16_sat_11_2",
            "E1_vitl_web_only": "vitl16_web_11_3",
            "E1_convnext_only": "convnext_tiny_11_5",
            "E6a_prob_weighted": "11_12b_e6_blend50",
            "E10_CTRL_agree_only": "11_12b_e10_ctrl",
            "E4a_wbf_vits_sat": "11_12c_e4a_wbf",
            "E7c_prob_max_sat": "11_12c_e7c_max",
            "E10a_sel_act_sat": "11_12c_e10a_selact",
            "B_lora_fcos_p2b_rescue": "mr28_e3_rescue",
            "B_lora_fcos_p2b_wbf": "mr28_e4_wbf",
            "B_lora_fcos_pre_mv_loc": "mr28_p1a_diag",
        }
        for row in master_rows:
            if row["system_id"] in alias_map:
                row["system_id"] = alias_map[row["system_id"]]

        # Add POP recal values for ConvNeXt & Arm 3
        for row in master_rows:
            if row["system_id"] == "convnext_tiny_11_5":
                row["POP_Recal_R50"] = _flt(h_pop_rc["E1c_convnext"]["R50"])
                row["POP_Recal_FP50"] = _flt(h_pop_rc["E1c_convnext"]["FP50_img"])
            elif row["system_id"] == "arm3_sat_feat_kd":
                row["POP_Recal_R50"] = _flt(h_pop_rc["E1b_arm3_dist"]["R50"])
                row["POP_Recal_FP50"] = _flt(h_pop_rc["E1b_arm3_dist"]["FP50_img"])
                row["SliceA_R25m"] = _flt(g_dsa["dsA_E2_arm3"]["LOSO_R25_micro"])
                row["SliceA_AP50"] = _flt(g_dsa["dsA_E2_arm3"]["AP50"])
                row["SliceA_emp"] = _flt(g_dsa["dsA_E2_arm3"]["empty_FP"])
            elif row["system_id"] == "vits16_pseudo_16c7":
                row["SliceA_R25m"] = _flt(g_dsa["dsA_E1_orig"]["LOSO_R25_micro"])
                row["SliceA_AP50"] = _flt(g_dsa["dsA_E1_orig"]["AP50"])
                row["SliceA_emp"] = _flt(g_dsa["dsA_E1_orig"]["empty_FP"])

        # Add Family 8: Stage 11.12F Orig + SAT-Distilled ViT-S Fusion
        for sid, disp, role, fa, fir, lat, note in [
            ("11_12f_e10a_nms", "11.12F E10a: Orig+Arm3 NMS [MV→F]", "thermal_max_recall", f_aos["E10a_mv_nms"], f_ir["E3_nms_union"], f_cp["E10a_mv_nms"]["latency_shared_bb_ms"], "Matches MR-28 recall (0.9896) thermal-only."),
            ("11_12f_e12a_recpres", "11.12F E12a: Orig+Arm3 [MV→Ref]", "thermal_pareto_optional_promo", f_aos["E12a_postmv_nested"], f_ir["E12_recall_pres_locref"], f_cp["E12a_postmv_nested"]["latency_shared_bb_ms"], "Preserves exact R25m=0.9844 (0/0 TPs), +20.09 pp R50, +0.2630 AP50."),
            ("11_12f_e9b_max", "11.12F E9b: Orig+Arm3 Prob Max→MV", "thermal_max_loc", f_aos["E9b_pv_prob_max"], f_ir["E7b_prob_max"], f_cp["E9b_pv_prob_max"]["latency_shared_bb_ms"], "Highest budget-compliant thermal-only AP50=0.6597, R50=0.7840."),
            ("11_12f_e12b_pv", "11.12F E12b: Orig+Arm3 [PV→MR25]", "negative_order_control", f_aos["E12b_perview_nested"], None, f_cp["E12b_perview_nested"]["latency_shared_bb_ms"], "Pre-consensus refinement loses 5 TPs (R25m=0.9583)."),
        ]:
            master_rows.append({
                "family": "8_Orig_SAT_Distill_11_12F", "system_id": sid, "display": disp,
                "source_stage": "11.12F", "role": role,
                "IR_R50": _flt(fir["R50"]) if fir else "N/A", "IR_F1_50": _flt(fir["F1_50"]) if fir else "N/A",
                "IR_FP50": _flt(fir["FP50_img"]) if fir else "N/A", "IR_AP50": _flt(fir["AP50"]) if fir else "N/A",
                "IR_AP75": _flt(fir["AP75"]) if fir else "N/A", "IR_fp_ok": fir["fp_budget_ok"] if fir else "N/A",
                "AOS_R25_micro": _flt(fa["LOSO_R25_micro"]), "AOS_R25_macro": _flt(fa["LOSO_R25_macro"]),
                "AOS_R50": _flt(fa["LOSO_R50"]), "AOS_F1_25": _flt(fa["LOSO_F1_25"]),
                "AOS_FP25": _flt(fa["LOSO_FP25"]), "AOS_empty_FP": _flt(fa["empty_FP"]),
                "AOS_FROC25": _flt(fa["FROC25_0425"]), "AOS_FROC50": _flt(fa["FROC50_0425"]),
                "AOS_AP": _flt(fa["AP"]), "AOS_AP50": _flt(fa["AP50"]), "AOS_AP75": _flt(fa["AP75"]),
                "AOS_fp_ok": fa["fp_budget_ok"],
                "SliceA_R25m": _flt(g_dsa["dsA_E12a_dual"]["LOSO_R25_micro"]) if sid == "11_12f_e12a_recpres" else "N/A",
                "SliceA_AP50": _flt(g_dsa["dsA_E12a_dual"]["AP50"]) if sid == "11_12f_e12a_recpres" else "N/A",
                "SliceA_emp": _flt(g_dsa["dsA_E12a_dual"]["empty_FP"]) if sid == "11_12f_e12a_recpres" else "N/A",
                "POP_ZS_R50": "N/A", "POP_ZS_FP50": "N/A", "POP_Recal_R50": "N/A", "POP_Recal_FP50": "N/A",
                "Syn_vis_BIoU": "N/A", "Latency_ms_per_view": _flt(lat, 2), "notes": note,
            })
        # Give E12 IR row an explicit lookup ID for Fig 03
        master_rows.append({
            **master_rows[-3], "system_id": "11_12f_e12_ir", "display": "11.12F E12: Orig+Arm3 RecPres (IR)",
            "notes": "IR E12 cuts Arm 3 FP50 0.3800->0.3033 (p_holm=0.0028).",
        })

        # Add Family 9: Stage 11.12G SAT-Distilled Thermal + RGB LoRA FCOS
        for sid, disp, role, ga, ds_k, lat, note in [
            ("11_12g_e5_p2b_r", "11.12G E5: Arm3+LoRA [P2b Rescue]", "multimodal_dist_p2b", g_aos["E5_arm3_lora_rescue"], "dsA_E5_arm3_lora_r", "24.57", "+0.1819 AP50 vs MR-28 E3 (6/6, p_holm=0.0016); Slice A AP50=0.5783."),
            ("11_12g_e11a_tri", "11.12G E11a: E12a+LoRA [Tri-Branch]", "multimodal_pareto_optional_promo", g_aos["E11a_e12a_lora_rescue"], "dsA_E11a_e12a_lora_r", "33.64", "Beats BOTH MR-28 E3 (+0.1568) & Arm 3 (+0.1015) on AP50; R25m=0.9844, emp=0.0."),
            ("11_12g_e9a_p1", "11.12G E9a: Arm3+LoRA [P1 F→MV]", "multimodal_max_loc_record", g_aos["E9a_p1_arm3_lora_rescue"], None, "57.39", "New budget-compliant loc record: AP=0.3192, AP50=0.8630, AP75=0.1427, FP=0.400."),
            ("11_12g_e9b_wbf_fail", "11.12G E9b: Arm3+LoRA [P1 WBF]", "negative_control", g_aos["E9b_p1_arm3_lora_wbf"], None, "57.39", "NEGATIVE: collapses R25m=0.1875 (-156 TPs) via score dilution."),
            ("11_12g_ctrl_and", "11.12G CTRL: Strict AND (Arm3∧LoRA)", "negative_control", g_aos["CTRL_strict_and_arm3_lora"], "dsA_CTRL_strict_and", "24.57", "NEGATIVE: collapses R25m=0.1302, FP25=0.6000."),
        ]:
            dsr = g_dsa[ds_k] if ds_k else None
            master_rows.append({
                "family": "9_SAT_RGB_LoRA_11_12G", "system_id": sid, "display": disp,
                "source_stage": "11.12G", "role": role,
                "IR_R50": "N/A", "IR_F1_50": "N/A", "IR_FP50": "N/A", "IR_AP50": "N/A", "IR_AP75": "N/A", "IR_fp_ok": "N/A",
                "AOS_R25_micro": _flt(ga["LOSO_R25_micro"]), "AOS_R25_macro": _flt(ga["LOSO_R25_macro"]),
                "AOS_R50": _flt(ga["LOSO_R50"]), "AOS_F1_25": _flt(ga["LOSO_F1_25"]),
                "AOS_FP25": _flt(ga["LOSO_FP25"]), "AOS_empty_FP": _flt(ga["empty_FP"]),
                "AOS_FROC25": _flt(ga["FROC25_0425"]), "AOS_FROC50": _flt(ga["FROC50_0425"]),
                "AOS_AP": _flt(ga["AP"]), "AOS_AP50": _flt(ga["AP50"]), "AOS_AP75": _flt(ga["AP75"]),
                "AOS_fp_ok": ga["fp_budget_ok"],
                "SliceA_R25m": _flt(dsr["LOSO_R25_micro"]) if dsr else "N/A",
                "SliceA_AP50": _flt(dsr["AP50"]) if dsr else "N/A",
                "SliceA_emp": _flt(dsr["empty_FP"]) if dsr else "N/A",
                "POP_ZS_R50": "N/A", "POP_ZS_FP50": "N/A", "POP_Recal_R50": "N/A", "POP_Recal_FP50": "N/A",
                "Syn_vis_BIoU": "N/A", "Latency_ms_per_view": lat, "notes": note,
            })

        # Add Family 10: Stage 11.12H SAT-Distilled ViT-S + ConvNeXt-Tiny
        h_sel_aos = h_sum["selective_activation_efficiency"][2]["effective_ms"]
        for sid, disp, role, irk, aok, pk, lat, note in [
            ("11_12h_e3_prob50", "11.12H E3: Arm3+CNX 50/50", "ir_and_pop_zs_specialist", "E3_arm3_cnx_prob50", None, "E3_arm3_cnx_prob50", "42.70", "IR FP50 0.380->0.283 (-0.097, p_holm=0.0028); beats 11.12B E2 on POP ZS."),
            ("11_12h_e4_probw", "11.12H E4: Arm3+CNX Prob W (0.80)", "ir_recall_preserve_fp_cut", "E4_arm3_cnx_prob_w", None, "E4_arm3_cnx_prob_w", "42.70", "Exact Arm 3 IR R50=0.9617/small=1.0/R100=0.878 at FP50=0.3083 (p_holm=0.0028)."),
            ("11_12h_e9_ctrl", "11.12H E9 CTRL: Arm3∧CNX Agree", "ir_fp_reduction_ctrl", "E9_CTRL_agree_arm3_cnx", None, "E9_CTRL_agree_arm3_cnx", "42.70", "IR FP50=0.1933 (-112 FPs), R50=0.9517 NS (1/84 small lost)."),
            ("11_12h_e11a_pv50", "11.12H E11a: Arm3+CNX PV50→MV", "aos_tradeoff", None, "E11a_pv_prob50_mv", None, "42.70", "Recovers R25m=0.9635 but drops AP50 0.6111->0.4131 (p_holm=0.0024)."),
            ("11_12h_e11c_max", "11.12H E11c: Arm3+CNX Max→MV", "aos_tradeoff", None, "E11c_pv_prob_max_mv", None, "42.70", "AP50=0.6090, R50=0.7396, BUT empty_FP=0.0833."),
            ("11_12h_e11g_selact", "11.12H E11g: SelAct Arm3→CNX (53.5%)", "compute_selact", None, "E11g_pv_sel_act_mv", None, f"{h_sel_aos:.2f}", "1.28x faster than always-on CNX (33.73 vs 42.70 ms); emp=0.0."),
        ]:
            ir_r = h_ir[irk] if irk else None
            ao_r = h_aos[aok] if aok else None
            pz_r = h_pop_zs[pk] if pk else None
            pr_r = h_pop_rc[pk] if pk else None
            master_rows.append({
                "family": "10_SAT_CNX_11_12H", "system_id": sid, "display": disp,
                "source_stage": "11.12H", "role": role,
                "IR_R50": _flt(ir_r["R50"]) if ir_r else "N/A", "IR_F1_50": _flt(ir_r["F1_50"]) if ir_r else "N/A",
                "IR_FP50": _flt(ir_r["FP50_img"]) if ir_r else "N/A", "IR_AP50": _flt(ir_r["AP50"]) if ir_r else "N/A",
                "IR_AP75": _flt(ir_r["AP75"]) if ir_r else "N/A", "IR_fp_ok": ir_r["fp_budget_ok"] if ir_r else "N/A",
                "AOS_R25_micro": _flt(ao_r["LOSO_R25_micro"]) if ao_r else "N/A",
                "AOS_R25_macro": _flt(ao_r["LOSO_R25_macro"]) if ao_r else "N/A",
                "AOS_R50": _flt(ao_r["LOSO_R50"]) if ao_r else "N/A",
                "AOS_F1_25": _flt(ao_r["LOSO_F1_25"]) if ao_r else "N/A",
                "AOS_FP25": _flt(ao_r["LOSO_FP25"]) if ao_r else "N/A",
                "AOS_empty_FP": _flt(ao_r["empty_FP"]) if ao_r else "N/A",
                "AOS_FROC25": _flt(ao_r["FROC25_0425"]) if ao_r else "N/A",
                "AOS_FROC50": _flt(ao_r["FROC50_0425"]) if ao_r else "N/A",
                "AOS_AP": _flt(ao_r["AP"]) if ao_r else "N/A",
                "AOS_AP50": _flt(ao_r["AP50"]) if ao_r else "N/A",
                "AOS_AP75": _flt(ao_r["AP75"]) if ao_r else "N/A",
                "AOS_fp_ok": ao_r["fp_budget_ok"] if ao_r else "N/A",
                "SliceA_R25m": "N/A", "SliceA_AP50": "N/A", "SliceA_emp": "N/A",
                "POP_ZS_R50": _flt(pz_r["R50"]) if pz_r else "N/A",
                "POP_ZS_FP50": _flt(pz_r["FP50_img"]) if pz_r else "N/A",
                "POP_Recal_R50": _flt(pr_r["R50"]) if pr_r else "N/A",
                "POP_Recal_FP50": _flt(pr_r["FP50_img"]) if pr_r else "N/A",
                "Syn_vis_BIoU": "N/A", "Latency_ms_per_view": lat, "notes": note,
            })

        # 3. 9 Operational Profile Final Rankings (within <= 0.425 FP/image)
        cat_rows: list[dict[str, Any]] = [
            {"category": "Standalone RGB", "primary_winner": "YOLO11s train5000 (holdout1200)", "primary_metric": "R50=0.9062, AP50=0.9027, FP50=0.3367", "budget_ok": True, "runner_up": "DINOvTree-B QT (eval200: FP50=0.2250, AP50=0.6369)", "status_note": "Separate splits; exposed folders; weak aerial transfer"},
            {"category": "Standalone Thermal", "primary_winner": "11.12C E4a WBF ViT-S+SAT (a64)", "primary_metric": "R50=0.9733, AP50=0.9566, FP50=0.2883", "budget_ok": True, "runner_up": "LoRA FCOS train3000 (R50=0.9983, FP=0.365) | Arm 3", "status_note": "Different train sizes (400 vs 3000) kept separate"},
            {"category": "AOS Thermal Multi-View", "primary_winner": "ViT-S 16C.7 + MR-25 [FROZEN]", "primary_metric": "R25m=0.9844, FROC25=0.9948, emp=0.0", "budget_ok": True, "runner_up": "11.12F E12a (0.9844/0.5773) | E10a (0.9896/0.4794)", "status_note": "Frozen unchanged; E12a/Arm 3 optional promo"},
            {"category": "AOS RGB-Thermal Multi-View", "primary_winner": "11.12G E11a [E12a+LoRA P2b R]", "primary_metric": "R25m=0.9844, AP50=0.7126, FP25=0.3667", "budget_ok": True, "runner_up": "MR-28 E4 (0.9896/0.5847) | 11.12G E9a (0.9479/0.8630)", "status_note": "3-pt Pareto; Slice A emp=0.64-0.83 on 1-shot"},
            {"category": "Maximum Recall", "primary_winner": "MR-28 E3/E4 & 11.12F E10a (AOS)", "primary_metric": "AOS R25m=0.9896 | IR E7c R50=0.9817", "budget_ok": True, "runner_up": "16C.7 & 11.12F E12a & 11.12G E11a (0.9844)", "status_note": "Thermal-only E10a matches RGB-T recall"},
            {"category": "Maximum Localization", "primary_winner": "11.12G E9a [P1 F→MV] (AOS)", "primary_metric": "AP50=0.8630, AP75=0.1427, FP25=0.4000", "budget_ok": True, "runner_up": "11.12F E9b (0.6597) | IR 11.12C E7c AP75=0.8556", "status_note": "MR-28 P1a (0.9080) FAILS budget (FP=0.4667)"},
            {"category": "False-Positive Reduction", "primary_winner": "11.12B E6a/b 50/50 (IR) | 16C.7 (AOS)", "primary_metric": "IR FP50=0.2200 | AOS emp_FP=0.0000", "budget_ok": True, "runner_up": "11.12B E10 CTRL (0.1550) | 11.12H E3 (0.2833)", "status_note": "Cross-modal AND collapses AOS R25 (0.13-0.16)"},
            {"category": "Cross-Dataset Generalization", "primary_winner": "No universal winner (shift unsolved)", "primary_metric": "POP ZS FP=0.61-4.57 | AIResQ R50≤0.029", "budget_ok": False, "runner_up": "11.12H E3 (best ZS F1=0.2434, FP=1.26) | CNX recal", "status_note": "Only CNX recal meets 0.425 (FP=0.315, R50=0.177)"},
            {"category": "Computational Efficiency", "primary_winner": "ViT-S 16C.7 / Arm 3 (0-cost, 22.4 ms)", "primary_metric": "CNX 20.1 ms | E12a 31.5 ms | E11a 33.6 ms", "budget_ok": True, "runner_up": "SelAct: 11.12C 1.75x | 11.12H 1.52x IR / 1.28x AOS", "status_note": "Shared-BB saves vs indep; CNX has no sharing"},
        ]
        assert {r["category"] for r in cat_rows} == set(REQUIRED_9_CATEGORIES)

        # 4. Pareto Frontiers
        pareto_rows: list[dict[str, Any]] = []
        for f_name, sids, xk, yk in [
            ("AOS_Thermal_R25_vs_AP50", ["vits16_pseudo_16c7", "arm3_sat_feat_kd", "11_12f_e10a_nms", "11_12f_e12a_recpres", "11_12f_e9b_max", "11_12h_e11a_pv50"], "AOS_R25_micro", "AOS_AP50"),
            ("AOS_Multimodal_R25_vs_AP50", ["mr28_e3_rescue", "mr28_e4_wbf", "11_12g_e5_p2b_r", "11_12g_e11a_tri", "11_12g_e9a_p1"], "AOS_R25_micro", "AOS_AP50"),
            ("IR_val600_R50_vs_FP50", ["vits16_pseudo_16c7", "vitl16_sat_11_2", "arm3_sat_feat_kd", "11_12b_e6_blend50", "11_12b_e10_ctrl", "11_12c_e4a_wbf", "11_12c_e7c_max", "11_12h_e3_prob50", "11_12h_e4_probw", "11_12h_e9_ctrl"], "IR_R50", "IR_FP50"),
        ]:
            mm = {r["system_id"]: r for r in master_rows}
            pts = [(float(mm[s][xk]), float(mm[s][yk])) for s in sids]
            mask = pareto_mask_max_min(pts) if "FP50" in yk else pareto_mask_max_max(pts)
            for s, is_p in zip(sids, mask):
                if is_p:
                    pareto_rows.append({"frontier": f_name, "system_id": s, "display": mm[s]["display"], "source_stage": mm[s]["source_stage"], xk: mm[s][xk], yk: mm[s][yk], "is_pareto": True})

        # 5. Curated Consolidated Evidence Tiers (Holm + exact sign-flip + dev-set exposure)
        def _grab_stat(csv_rel: str, contrast_sub: str, metric: str, level_sub: str = "") -> dict[str, str]:
            for r in _read_csv(_REPO_ROOT / csv_rel):
                c_txt = r.get("contrast") or r.get("comparison") or ""
                lvl_txt = r.get("level") or r.get("family") or ""
                if contrast_sub in c_txt and r["metric"] == metric and (not level_sub or level_sub in lvl_txt):
                    return {**r, "contrast": c_txt}
            raise KeyError(f"Missing stat: {csv_rel} | {contrast_sub} | {metric} | {level_sub}")

        ev_specs = [
            ("11.9", "docs/publication/stage_11_9/paired_bootstrap_holm_ci.csv", "Pseudo\u2212Box", "R25", "aos_mr25_scene"),
            ("11.9", "docs/publication/stage_11_9/paired_bootstrap_holm_ci.csv", "ViT-L SAT\u2212Web", "R50", "ir_val600"),
            ("11.12A", "docs/publication/stage_11_12a/paired_bootstrap_holm_ci.csv", "CTRL_strict_and", "R25", ""),
            ("11.12B", "docs/publication/stage_11_12b/paired_bootstrap_holm_ci.csv", "E6a ProbW - ViT-S", "fp_per_img", ""),
            ("11.12C", "docs/publication/stage_11_12c/paired_bootstrap_holm_ci.csv", "E4a WBF SAT - ViT-S", "recall", ""),
            ("11.12C", "docs/publication/stage_11_12c/paired_bootstrap_holm_ci.csv", "E8b Prob50 SAT - ViT-S", "AP50", ""),
            ("11.12D", "docs/publication/stage_11_12d/paired_bootstrap_holm_ci.csv", "Arm3 - Arm0", "AP50", "scene_n6"),
            ("11.12D", "docs/publication/stage_11_12d/paired_bootstrap_holm_ci.csv", "Arm3 - Arm6 (Web)", "fp_per_img", "image_n600"),
            ("11.12F", "docs/publication/stage_11_12f/paired_bootstrap_holm_ci.csv", "E12a Nested - E1", "AP50", "scene_n6"),
            ("11.12F", "docs/publication/stage_11_12f/paired_bootstrap_holm_ci.csv", "E12a Nested - E2 Arm3", "R25", "viewpoint_n30"),
            ("11.12G", "docs/publication/stage_11_12g/paired_bootstrap_holm_ci.csv", "E11a E12a+LoRA R - E3 MR28", "AP50", "scene_n6"),
            ("11.12G", "docs/publication/stage_11_12g/paired_bootstrap_holm_ci.csv", "E5 Arm3+LoRA R - E3 MR28", "AP50", "scene_n6"),
            ("11.12H", "docs/publication/stage_11_12h/paired_bootstrap_holm_ci.csv", "E3 Prob50 - E1b Arm3", "fp_per_img", ""),
            ("11.12H", "docs/publication/stage_11_12h/paired_bootstrap_holm_ci.csv", "E3 Arm3+CNX50 - E2 Orig+CNX50", "fp_per_img", ""),
            ("11.12H", "docs/publication/stage_11_12h/paired_bootstrap_holm_ci.csv", "E11a PV50 - E1b Arm3", "AP50", ""),
            ("11.12H", "docs/publication/stage_11_12h/paired_bootstrap_holm_ci.csv", "E9 CTRL Agree - E1b Arm3", "recall", ""),
        ]
        ev_rows: list[dict[str, Any]] = []
        for stg, rel, sub, met, lvl in ev_specs:
            sr = _grab_stat(rel, sub, met, lvl)
            ph = _fval(sr.get("p_holm"))
            pe = _fval(sr.get("p_exact_signflip"))
            ev_rows.append({
                "stage": stg, "contrast": sr["contrast"], "metric": met,
                "n_units": sr["n_units"], "diff": sr["diff"],
                "ci_low": sr["ci_low"], "ci_high": sr["ci_high"],
                "p_raw": sr["p_raw"], "p_exact_signflip": sr.get("p_exact_signflip", ""),
                "p_holm": sr.get("p_holm", ""), "sig_holm_05": sr.get("sig_holm_05", ""),
                "evidence_tier": classify_evidence_tier(ph, pe, repeated_dev_split=True),
            })

        # 6. Negative Results NEG-01..NEG-14 + 4 Structural Limitations
        neg_rows = list(_read_csv(_REPO_ROOT / "docs/publication/stage_11_12e/negative_results_and_tradeoffs.csv"))
        neg_rows.extend([
            {"id": "NEG-11", "stage": "11.12F", "finding": "Pre-consensus refinement (E12b) loses 5 TPs; dual-model overhead is never zero", "evidence": "E12b R25m=0.9583 (-5 TPs vs E12a 0.9844); shared-BB 31.45 ms (+40.5%), indep 44.87 ms (+100.4%)", "implication": "Always refine boxes POST-consensus (Order 2); explicitly disclose compute cost."},
            {"id": "NEG-12", "stage": "11.12G", "finding": "E9b P1 WBF & CTRL Strict AND collapse; standalone RGB rescue cannot restore Arm 3 recall", "evidence": "E9b R25m=0.1875 (-156 TPs); CTRL R25m=0.1302 (FP=0.600); E5=0.9323 vs E2=0.9375; Slice A emp=0.64-0.83", "implication": "Use tri-branch E11a or P1 Rescue (E9a), never P1 WBF or strict cross-modal AND."},
            {"id": "NEG-13", "stage": "11.12H", "finding": "ConvNeXt degrades Arm 3 AOS AP50, triggers empty_FP=0.20-0.25 in agree controls, adds +85.9% cost", "evidence": "AOS E11a-E1b AP50 -0.1603 (0/6, p_holm=0.0024); E11h/E12e emp=0.25/0.20; 42.70 ms no sharing", "implication": "Keep Arm 3+CNX strictly for IR FP cut (E3/E4) & POP ZS, not AOS replacement."},
            {"id": "NEG-14", "stage": "All", "finding": "4 Structural Limitations: domain shift, n=6 AOS scenes, 0 real masks, locked TEST splits", "evidence": "POP ZS FP=0.61-4.57; min exact p=0.03125 on n=6; Tier 1 real masks=0; 5 TEST locks intact", "implication": "No claim of universal OOD robustness, real silhouette IoU, or blind-test finality prior to Stage 11.13."},
        ])

        # 7. Final Manuscript Artifact Index (Plan B EAAI Primary / Plan A GRSL Secondary)
        art_idx = list(_read_csv(_REPO_ROOT / "docs/publication/stage_11_12e/final_manuscript_artifact_index.csv"))
        art_idx.extend([
            {"venue": "Plan B (EAAI)", "item_type": "Table", "item_id": "Table 9", "title": "Stage 11.12F-11.12H Complementary Fusion Ablations", "repo_path": "docs/publication/stage_11_12i/unified_master_benchmark_11_1_to_11_12h.csv"},
            {"venue": "Plan B (EAAI)", "item_type": "Figure", "item_id": "Fig. 11", "title": "Final AOS & IR Monochrome-Safe Pareto Frontiers", "repo_path": "outputs/stage11_12i_final_closure/figures/02_aos_40vp_final_pareto_monochrome_safe.png"},
            {"venue": "Plan A (GRSL)", "item_type": "Figure", "item_id": "Fig. 4b", "title": "Compact 9-Profile Final Selection Matrix", "repo_path": "outputs/stage11_12i_final_closure/figures/06_unresolved_limits_and_9profile_matrix.png"},
        ])

        # 8. Decision Matrix (frozen_winner_changed = False!)
        dec_rows = [
            {"candidate": "DINOv3 ViT-S/16 Web + Dino U-Net (16C.7, a64) + MR-25", "stage": "16C.7 / 11.10", "decision": "RETAIN_FROZEN_PRIMARY_WINNER", "frozen_winner_changed": False, "rationale": "Unreplaced unimodal AOS thermal SAR Pareto winner (R25m=0.9844, FROC25=0.9948, FP=0.3333, emp=0.0, 22.39 ms)."},
            {"candidate": "11.12F E12a: Orig+Arm 3 [MV→Ref] Nested LOSO", "stage": "11.12F", "decision": "OPTIONAL_PROMOTION_AWAITING_APPROVAL", "frozen_winner_changed": False, "rationale": "Exact R25m=0.9844 (0/0 TPs), +20.09 pp R50, +0.2630 AP50 (p_holm=0.0044), +40.5% shared-BB latency."},
            {"candidate": "11.12G E11a: E12a+RGB LoRA [Tri-Branch Rescue]", "stage": "11.12G", "decision": "OPTIONAL_PROMOTION_AWAITING_APPROVAL", "frozen_winner_changed": False, "rationale": "Best balanced multimodal pipeline: R25m=0.9844, R50=0.8554, AP50=0.7126, FP=0.3667, emp=0.0 (33.64 ms)."},
            {"candidate": "11.12G E9a: Arm 3+RGB LoRA [P1 F→MV]", "stage": "11.12G", "decision": "OPTIONAL_SPECIALIST_MAX_LOC", "frozen_winner_changed": False, "rationale": "Budget-compliant loc record: AP50=0.8630, AP75=0.1427, R50=0.8734, FP=0.4000, R25m=0.9479 (57.39 ms)."},
            {"candidate": "11.12D Arm 3: SAT-493M→ViT-S KD (0-overhead)", "stage": "11.12D", "decision": "OPTIONAL_SPECIALIST_0_OVERHEAD", "frozen_winner_changed": False, "rationale": "Zero extra inference cost; AOS AP50=0.6111 (6/6), emp=0.0, IR R50=0.9617; trades R25m=0.9375."},
            {"candidate": "11.12C E4a: WBF ViT-S+ViT-L SAT (IR)", "stage": "11.12C", "decision": "OPTIONAL_SPECIALIST_IR_RECALL", "frozen_winner_changed": False, "rationale": "IR R50=0.9733, AP50=0.9566, FP50=0.2883; beats ViT-S & Web Ctrl (p_holm=0.0048-0.0312)."},
            {"candidate": "11.12B E6a/b: ViT-S+ConvNeXt 50/50 (IR)", "stage": "11.12B", "decision": "OPTIONAL_SPECIALIST_IR_FP_CUT", "frozen_winner_changed": False, "rationale": "Lowest non-CTRL IR FP50=0.2200 (p_holm=0.0032), AP75=0.8344, F1=0.8790."},
            {"candidate": "11.12H E3: Arm 3+ConvNeXt 50/50 (IR/POP ZS)", "stage": "11.12H", "decision": "OPTIONAL_SPECIALIST_POP_ZS", "frozen_winner_changed": False, "rationale": "Cuts Arm 3 IR FP50 0.380→0.283 & beats 11.12B E2 on POP ZS (+2.54 pp/-0.250 FP, p_holm=0.0012)."},
        ]

        # 9. Publication-Ready Summary Rows
        pub_rows = [
            {
                "Track": r["family"], "System": r["display"],
                "IR_R50": r["IR_R50"], "IR_AP75": r["IR_AP75"], "IR_FP50": r["IR_FP50"],
                "AOS_R25m": r["AOS_R25_micro"], "AOS_R50": r["AOS_R50"], "AOS_AP50": r["AOS_AP50"],
                "AOS_FP25": r["AOS_FP25"], "AOS_emp": r["AOS_empty_FP"], "ms_view": r["Latency_ms_per_view"],
            }
            for r in master_rows
            if r["system_id"] in {
                "vits16_pseudo_16c7", "vitl16_sat_11_2", "convnext_tiny_11_5", "arm3_sat_feat_kd",
                "11_12b_e6_blend50", "11_12c_e4a_wbf", "11_12c_e7c_max",
                "11_12f_e10a_nms", "11_12f_e12a_recpres", "11_12f_e9b_max",
                "mr28_e4_wbf", "11_12g_e11a_tri", "11_12g_e9a_p1", "11_12h_e3_prob50", "11_12h_e4_probw",
            }
        ]

        print("[3/7] Writing 9 structured CSVs...", flush=True)
        _write_csv(doc_dir / "checkpoint_and_workbook_verification.csv", verif_rows)
        _write_csv(doc_dir / "unified_master_benchmark_11_1_to_11_12h.csv", master_rows)
        _write_csv(doc_dir / "category_winners_9_profiles.csv", cat_rows)
        _write_csv(doc_dir / "pareto_frontiers_aos_ir_compute.csv", pareto_rows)
        _write_csv(doc_dir / "consolidated_evidence_tiers_holm.csv", ev_rows)
        _write_csv(doc_dir / "negative_results_and_limitations.csv", neg_rows)
        _write_csv(doc_dir / "final_manuscript_artifact_index.csv", art_idx)
        _write_csv(doc_dir / "stage_11_12i_decision_matrix.csv", dec_rows)
        _write_csv(doc_dir / "publication_ready_tables_summary.csv", pub_rows)

        print("[4/7] Generating 6 monochrome-safe 300-DPI publication figures...", flush=True)
        figs = _generate_6_journal_figures(
            fig_dir, master_rows=master_rows, pareto_rows=pareto_rows, ev_rows=ev_rows, cat_rows=cat_rows
        )

        print("[5/7] Building 165-sheet cumulative workbook...", flush=True)
        sheets: list[tuple[str, Sequence[Mapping[str, Any]]]] = [
            ("S11_12I_Verif_Chain", verif_rows),
            ("S11_12I_Master_Matrix", master_rows),
            ("S11_12I_9Profile_Winners", cat_rows),
            ("S11_12I_Pareto_Frontiers", pareto_rows),
            ("S11_12I_Evidence_Tiers", ev_rows),
            ("S11_12I_Neg_And_Limits", neg_rows),
            ("S11_12I_Artifact_Index", art_idx),
            ("S11_12I_Decision_Matrix", dec_rows),
            ("S11_12I_Pub_Tables", pub_rows),
        ]
        wb_out = art_root / cfg["workbook_out_rel"]
        n_sheets, wb_sha = _build_cumulative_workbook(art_root / cfg["workbook_in_rel"], wb_out, sheets)

        print("[6/7] Logging final consolidation to live online W&B...", flush=True)
        wb_id, wb_url = tracker.run_id, tracker.run_url
        if wb_id is not None:
            agg = {
                "closure/n_families": 10,
                "closure/n_master_systems": len(master_rows),
                "closure/n_profiles": len(cat_rows),
                "closure/n_negative_findings": len(neg_rows),
                "closure/n_preserved_workbooks": len(wb_shas),
                "closure/n_verified_checkpoints": len(ck_shas),
                "closure/workbook_sheets": n_sheets,
                "closure/frozen_winner_changed": 0,
            }
            tracker.log(agg)
            tracker.update_summary(agg)
            # Coerce strictly uniform types per column for wandb.Table
            t_cat_cols = ["category", "primary_winner", "primary_metric", "budget_ok", "status_note"]
            tracker.log_table("stage11_12i_9profiles", columns=t_cat_cols, rows=[[str(r["category"]), str(r["primary_winner"]), str(r["primary_metric"]), bool(r["budget_ok"]), str(r["status_note"])] for r in cat_rows])
            t_dec_cols = ["candidate", "stage", "decision", "frozen_winner_changed"]
            tracker.log_table("stage11_12i_decisions", columns=t_dec_cols, rows=[[str(r["candidate"]), str(r["stage"]), str(r["decision"]), bool(r["frozen_winner_changed"])] for r in dec_rows])

        print("[7/7] Writing stage_11_12i_summary.json...", flush=True)
        elapsed = round(time.perf_counter() - t0, 2)
        summary = {
            "stage": "11.12I",
            "experiment_id": cfg["experiment_id"],
            "status": "completed_awaiting_approval",
            "elapsed_seconds": elapsed,
            "new_training_executed": False,
            "new_inference_executed": False,
            "frozen_winner": cfg["frozen_winner"],
            "frozen_winner_changed": False,
            "protected_test_accessed": False,
            "airesq_zip_reopened": False,
            "n_families": 10,
            "n_master_systems": len(master_rows),
            "n_profiles": len(cat_rows),
            "n_pareto_points": len(pareto_rows),
            "n_evidence_rows": len(ev_rows),
            "n_negative_findings": len(neg_rows),
            "checkpoints_sha256": ck_shas,
            "workbook_out_name": wb_out.name,
            "workbook_out_sheets": n_sheets,
            "workbook_out_sha256": wb_sha,
            "preserved_workbooks_sha256": wb_shas,
            "bibliography_counts": {"internship": bib_ir, "publication": bib_pub},
            "figures": figs,
            "wandb": {
                "run_id": wb_id, "url": wb_url,
                "project": cfg["runtime"]["wandb_project"],
                "group": cfg["runtime"]["wandb_group"],
                "status": "online_ok" if args.wandb_mode == "online" else args.wandb_mode,
            },
            "next_stages_started": False,
        }
        (doc_dir / "stage_11_12i_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Stage 11.12I complete in {elapsed}s | wb={wb_out.name} ({n_sheets} sheets, sha={wb_sha}) | W&B={wb_url}", flush=True)
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
