"""Offline CPU-safe regression tests for Stage 11.12 (Davide Action-Item Closure)."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S1112 = ROOT / "docs/publication/stage_11_12"
S1111 = ROOT / "docs/publication/stage_11_11"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _load_gate_module():
    spec = importlib.util.spec_from_file_location(
        "run_stage11_12_layer_up_gate",
        ROOT / "scripts/run_stage11_12_layer_up_gate.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_stage_11_12_hygiene_and_locks() -> None:
    for p in list(S1112.glob("*.csv")) + list(S1112.glob("*.json")):
        raw = p.read_bytes()
        assert b"\r\n" not in raw, p.name
        assert "/Users/" not in raw.decode("utf-8"), p.name

    s = json.loads((S1112 / "stage_11_12_closure_summary.json").read_text(encoding="utf-8"))
    assert s["stage"] == "11.12"
    assert s["primary_venue"] == "Plan B (Elsevier EAAI)"
    assert s["secondary_venue"] == "Plan A (IEEE GRSL, punumber=8859)"
    assert s["frozen_winner_changed"] is False
    assert s["protected_test_accessed"] is False
    assert s["airesq_zip_reopened"] is False
    assert s["bibliography_counts"] == {"internship": 225, "publication": 237}
    assert len(s["preserved_workbooks_sha256"]) == 10


def test_meta_sat_weight_audit_and_dinovtree_parity() -> None:
    wa = _read_csv(S1112 / "meta_sat_weight_audit.csv")
    by_id = {r["canonical_hf_id"]: r for r in wa}
    assert by_id["facebook/dinov3-vitl16-pretrain-sat493m"]["sha256"].startswith("4e6356d9")
    assert by_id["facebook/dinov3-vitl16-pretrain-sat493m"]["status"] == "verified"
    assert by_id["facebook/dinov3-vit7b16-pretrain-sat493m"]["status"] == "pending_gpu_check"
    assert by_id["NONE (does_not_exist)"]["status"] == "dropped"

    pv = {r["model_id"]: r for r in _read_csv(S1112 / "dinovtree_vit_convnext_parity.csv")}
    mat = {r["model_id"]: r for r in _read_csv(ROOT / "docs/publication/stage_11_10/final_benchmark_matrix.csv")}
    assert pv["dinovtree_qt_11_4"]["checkpoint_sha256"].startswith("3ca1cae2")
    for mid, row in pv.items():
        assert row["ir_val600_R50"] == mat[mid]["ir_R50"], mid
        assert row["aos_R25_a64"] == mat[mid]["aos_R25"], mid
        assert row["local_mps_status"] == "verified"


def test_layer_up_gate_and_venue_priority() -> None:
    gate_cfg = json.loads((S1112 / "distillation_layer_up_gate.json").read_text(encoding="utf-8"))
    assert gate_cfg["protected_test_accessed"] is False
    mod = _load_gate_module()

    # Rejects candidate that touches locked TEST split
    bad_split = mod.evaluate_layer_up_candidate(
        {
            "candidate_id": "bad_leak",
            "splits_used": ["ForestPersonsIR test1376"],
            "aos_fp25_a64": 0.25,
            "aos_empty_fp": 0.0,
            "aos_r25_a64": 0.999,
            "p_holm_vs_winner": 0.001,
            "n_seeds": 3,
            "ir_r50_a64": 0.96,
        },
        gate_cfg,
    )
    assert bad_split["promoted_over_frozen_winner"] is False
    assert bad_split["checks"]["no_forbidden_splits"] is False

    # Accepts candidate that satisfies every criterion strictly
    good = mod.evaluate_layer_up_candidate(
        {
            "candidate_id": "davide_layer_up_v1",
            "splits_used": ["ForestPersonsIR val600", "AOS Zenodo 4024677 O1-O6 + F8/F10"],
            "aos_fp25_a64": 0.30,
            "aos_empty_fp": 0.0,
            "aos_r25_a64": 0.995,
            "p_holm_vs_winner": 0.01,
            "n_seeds": 3,
            "ir_r50_a64": 0.950,
        },
        gate_cfg,
    )
    assert good["promoted_over_frozen_winner"] is True

    # Rejects locked AOS flight F1 while allowing empty flight F10
    bad_f1 = mod.evaluate_layer_up_candidate(
        {
            "candidate_id": "bad_f1",
            "splits_used": ["AOS F1"],
            "aos_fp25_a64": 0.30,
            "aos_empty_fp": 0.0,
            "aos_r25_a64": 0.995,
            "p_holm_vs_winner": 0.01,
            "n_seeds": 3,
            "ir_r50_a64": 0.950,
        },
        gate_cfg,
    )
    assert bad_f1["checks"]["no_forbidden_splits"] is False

    # Venue priority: Plan B (EAAI) = primary, Plan A (GRSL) = secondary
    idx = _read_csv(S1111 / "eaai_grsl_artifact_index.csv")
    assert all(r["track_priority"] == "primary" for r in idx if r["venue"].startswith("Plan B"))
    assert all(r["track_priority"] == "secondary" for r in idx if r["venue"].startswith("Plan A"))

    brief = (S1111 / "davide_results_brief.md").read_text(encoding="utf-8")
    assert "## 5. Stage 11.12 Closure Status" in brief
    assert "pending_gpu_check" in brief
