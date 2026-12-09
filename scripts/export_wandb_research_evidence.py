#!/usr/bin/env python3
"""Recover W&B provenance and publish aggregate retrospective research tables.

The command performs no model training or inference. It exports historical run
metadata locally, normalizes verified benchmark CSV files, compares W&B summary
metrics with local benchmark rows when run IDs are available, and optionally
creates one clearly labelled retrospective W&B reporting run. Only aggregate
scalar tables are uploaded by the reporting run.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from forestpersons.experiment_tracking import (
    DEFAULT_LOCAL_TRACKING_ROOT,
    ExperimentTracker,
    WandbConfig,
    atomic_write_csv,
    atomic_write_json,
    redact_sensitive,
)


ENTITY = os.environ.get("WANDB_ENTITY")
PROJECT = os.environ.get("WANDB_PROJECT", "logxy")
EXPECTED_BASE_URL = os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai")
METRIC_ALIASES = {
    "AP": ("AP", "ap"),
    "AP50": ("AP50", "ap50"),
    "AP75": ("AP75", "ap75"),
    "AR100": ("AR100", "AR@100", "ar100"),
    "precision": ("precision",),
    "recall": ("recall",),
    "R20": ("R20", "r20"),
    "R40": ("R40", "r40"),
    "R70": ("R70", "r70"),
    "R100": ("R100", "r100"),
    "FP_per_image": (
        "FP_per_image",
        "FP/image",
        "fp_per_image",
        "false_positives_per_image",
        "FP_per_frame",
        "fp_per_frame",
    ),
    "threshold": ("threshold", "confidence_threshold", "calibration_threshold"),
    "latency_ms": ("latency_ms", "median_latency_ms", "inference_latency_ms"),
    "feature_mse": ("feature_mse",),
    "feature_cosine_similarity": ("feature_cosine_similarity",),
    "spatial_cosine_std": ("spatial_cosine_std",),
}
NORMALIZED_COLUMNS = (
    "source_file",
    "source_row",
    "phase",
    "status",
    "dataset",
    "split",
    "model",
    "configuration",
    "training_images",
    "AP",
    "AP50",
    "AP75",
    "AR100",
    "precision",
    "recall",
    "R20",
    "R40",
    "R70",
    "R100",
    "FP_per_image",
    "threshold",
    "latency_ms",
    "feature_mse",
    "feature_cosine_similarity",
    "spatial_cosine_std",
    "run_id",
    "protocol_notes",
)
RUN_COLUMNS = (
    "run_id",
    "name",
    "group",
    "state",
    "phase",
    "accepted_primary",
    "created_at",
    "updated_at",
    "runtime_seconds",
    "url",
    "history_rows_exported",
    "history_available",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-root", type=Path, default=DEFAULT_LOCAL_TRACKING_ROOT)
    parser.add_argument("--entity", default=ENTITY)
    parser.add_argument("--project", default=PROJECT)
    parser.add_argument("--history", choices=("accepted", "all", "none"), default="accepted")
    parser.add_argument("--publish-retrospective", action="store_true")
    parser.add_argument("--existing-retrospective-run-id", default="")
    parser.add_argument("--existing-retrospective-run-url", default="")
    parser.add_argument("--wandb-mode", choices=("online", "offline"), default="online")
    return parser.parse_args()


def now_version() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def first(row: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        value = row.get(key)
        if value not in (None, "", "unavailable", "null", "None"):
            return value
    return ""


def number(value: Any) -> float | int | str:
    if value in (None, "", "unavailable", "null", "None"):
        return ""
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return str(value)
    return int(parsed) if parsed.is_integer() else parsed


def phase_from_filename(path: Path) -> str:
    match = re.match(r"(phase\d+[a-z0-9_]*)", path.stem, re.IGNORECASE)
    return match.group(1) if match else "phase1_legacy"


def normalize_benchmarks(benchmark_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(benchmark_dir.glob("*.csv")):
        if "inventory" in path.name or "diagnostics" in path.name:
            continue
        for index, source in enumerate(read_csv(path), start=2):
            model = first(source, "model", "arm", "family", "model_family")
            if not model:
                model = first(source, "experiment", "configuration")
            normalized: dict[str, Any] = {
                "source_file": str(path.relative_to(benchmark_dir.parent.parent)),
                "source_row": index,
                "phase": phase_from_filename(path),
                "status": first(source, "status", "comparison_status") or "completed",
                "dataset": first(source, "dataset", "evaluation_dataset", "domain"),
                "split": first(source, "split", "evaluation_split", "protocol_role"),
                "model": model,
                "configuration": first(
                    source,
                    "configuration",
                    "method",
                    "fusion_method",
                    "adaptation_strategy",
                ),
                "training_images": number(
                    first(source, "training_images", "train_images", "target_training_images")
                ),
                "run_id": first(source, "wandb_run_id", "wandb_run", "run_id"),
                "protocol_notes": first(
                    source,
                    "protocol_notes",
                    "comparability_note",
                    "comparison_role",
                    "threshold_protocol",
                    "reason",
                ),
            }
            for metric, aliases in METRIC_ALIASES.items():
                normalized[metric] = number(first(source, *aliases))
            rows.append(normalized)
    return rows


def accepted_run_map(registry_path: Path) -> tuple[set[str], dict[str, str]]:
    accepted: set[str] = set()
    phase_by_run: dict[str, str] = {}
    for row in read_csv(registry_path):
        phase = row.get("phase", "unclassified")
        status = row.get("status", "")
        text = " ".join(str(value) for value in row.values())
        candidates = re.findall(r"(?<![A-Za-z0-9])[a-z0-9]{8}(?![A-Za-z0-9])", text)
        for run_id in (
            candidate
            for candidate in candidates
            if any(ch.isdigit() for ch in candidate)
            and not re.fullmatch(r"20\d{6}", candidate)
        ):
            phase_by_run.setdefault(run_id, phase)
            if status.startswith("completed") and "smoke" not in text.lower():
                accepted.add(run_id)
    return accepted, phase_by_run


def scalar_mapping(value: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, item in value.items():
        if isinstance(item, bool):
            result[str(key)] = int(item)
        elif isinstance(item, (int, float, str)) or item is None:
            result[str(key)] = item
    return result


def export_history(run: Any, path: Path) -> int:
    rows: list[dict[str, Any]] = []
    columns: list[str] = []
    for source in run.scan_history():
        row = scalar_mapping(source)
        if not row:
            continue
        rows.append(row)
        for key in row:
            if key not in columns:
                columns.append(key)
    if columns:
        atomic_write_csv(path, columns, rows)
    return len(rows)


def safe_summary(run: Any) -> dict[str, Any]:
    try:
        return scalar_mapping(dict(run.summary))
    except Exception:
        return {}


def safe_config(run: Any) -> dict[str, Any]:
    try:
        return redact_sensitive(dict(run.config))
    except Exception:
        return {}


def export_runs(
    *,
    api: Any,
    path: str,
    accepted: set[str],
    phase_by_run: Mapping[str, str],
    output_root: Path,
    history_mode: str,
    recovery_version: str,
) -> list[dict[str, Any]]:
    catalog: list[dict[str, Any]] = []
    for run in api.runs(path, per_page=100):
        normalized_name = str(run.name or "").lower()
        is_primary = (
            run.id in accepted
            and run.state == "finished"
            and "smoke" not in normalized_name
            and "write-check" not in normalized_name
        )
        phase = phase_by_run.get(run.id, "unmapped")
        run_dir = (
            output_root
            / "runs"
            / phase
            / run.id
            / "historical_recovery"
            / recovery_version
        )
        run_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(run_dir / "config.json", safe_config(run))
        summary = safe_summary(run)
        atomic_write_json(run_dir / "summary.json", summary)
        should_export_history = history_mode == "all" or (
            history_mode == "accepted" and is_primary
        )
        history_rows = 0
        history_error = None
        if should_export_history:
            try:
                history_rows = export_history(run, run_dir / "history.csv")
            except Exception as exc:  # preserve metadata and report the API failure
                history_error = f"{type(exc).__name__}: {exc}"
        metadata = {
            "run_id": run.id,
            "name": run.name,
            "group": run.group,
            "state": run.state,
            "phase": phase,
            "accepted_primary": is_primary,
            "created_at": str(run.created_at),
            "updated_at": str(getattr(run, "updated_at", "")),
            "runtime_seconds": summary.get("_runtime", ""),
            "url": run.url,
            "history_rows_exported": history_rows,
            "history_available": should_export_history,
            "history_export_error": history_error,
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
        }
        atomic_write_json(run_dir / "run_metadata.json", metadata)
        atomic_write_csv(
            run_dir / "metrics.csv",
            ("metric", "value"),
            ({"metric": key, "value": value} for key, value in sorted(summary.items())),
        )
        catalog.append(metadata)
    return catalog


def summary_metric(summary: Mapping[str, Any], metric: str) -> Any:
    candidates = (
        metric,
        metric.lower(),
        f"evaluation/{metric}",
        f"evaluation/{metric.lower()}",
        f"metrics/{metric}",
        f"val/{metric}",
        f"val/{metric.lower()}",
    )
    return first(summary, *candidates)


def discrepancy_rows(
    normalized: Iterable[Mapping[str, Any]], run_summaries: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in normalized:
        run_id = str(row.get("run_id") or "")
        if not run_id or run_id not in run_summaries:
            continue
        summary = run_summaries[run_id]
        for metric in ("AP", "AP50", "AP75", "AR100", "recall", "R20", "R40", "FP_per_image"):
            local_value = row.get(metric)
            online_value = summary_metric(summary, metric)
            if local_value in ("", None) or online_value in ("", None):
                continue
            try:
                difference = float(online_value) - float(local_value)
            except (TypeError, ValueError):
                continue
            if abs(difference) > 1e-6:
                rows.append(
                    {
                        "run_id": run_id,
                        "source_file": row["source_file"],
                        "source_row": row["source_row"],
                        "metric": metric,
                        "local_value": local_value,
                        "wandb_value": online_value,
                        "difference": difference,
                        "interpretation": "review metric naming/protocol before use",
                    }
                )
    return rows


def retrospective_tables(normalized: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    tables: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in normalized:
        source = row["source_file"]
        if "phase16b_dino_wm" in source:
            tables["dino_wm_temporal"].append(row)
        elif "phase16a17_" in source:
            tables["error_decomposition"].append(row)
        elif "phase16a16_" in source:
            tables["few_shot_completion"].append(row)
        elif "phase13_" in source:
            tables["few_shot"].append(row)
        elif "phase16a15_" in source:
            tables["scene_disjoint_evaluation"].append(row)
        elif "phase16a14_" in source:
            tables["uncertainty_estimation"].append(row)
        elif "phase16a1_" in source and "phase16a2_" not in source:
            tables["rgb_tta"].append(row)
        elif "phase16a2_" in source:
            tables["thermal_tta"].append(row)
        elif "phase16a5_1_" in source:
            tables["mixed_domain_replay"].append(row)
        elif "phase16a5" in source:
            tables["domain_adaptation"].append(row)
        elif "phase16a6_" in source:
            tables["thermal_yolo"].append(row)
        elif "phase16a7_" in source:
            tables["occlusion_training"].append(row)
        elif "phase16a8_" in source:
            tables["visibility_training"].append(row)
        elif "phase16a9_" in source:
            tables["scale_training"].append(row)
        elif "phase16a13_" in source:
            tables["feature_representation"].append(row)
        elif "phase16a4_" in source:
            tables["hard_negative_training"].append(row)
        elif "phase16a3_" in source or "phase15_" in source:
            tables["cross_dataset_generalization"].append(row)
        elif "phase16a_multiview" in source:
            tables["multiview_temporal"].append(row)
        elif "phase14_" in source:
            tables["alternative_detectors_anomaly"].append(row)
        elif "phase9_" in source:
            tables["rgb_thermal_fusion"].append(row)
        elif any(tag in source for tag in ("phase5_", "phase6_", "phase7_", "phase8_")):
            tables["thermal_detection"].append(row)
        elif "phase1_verified" in source:
            tables["rgb_detection"].append(row)
    return dict(tables)


def supplemental_json_tables(repo_root: Path) -> dict[str, list[dict[str, Any]]]:
    """Expose verified JSON-only phases as native scalar W&B tables.

    These phases have no normalized benchmark CSV.  Flattening their existing
    version-controlled JSON preserves exact provenance without inventing a
    cross-protocol schema or pretending that every scalar is directly
    comparable.
    """

    benchmark_dir = repo_root / "docs" / "benchmarks"
    selected = {
        "phase2_original_unet": "phase2_original_unet_results_20261116.json",
        "phase2_thermal_nnunet": "phase2_thermal_nnunet_results_20261116.json",
        "phase3b_original_unet_segmentation": "phase3b_isic2016_original_unet_20261116.json",
        "phase3c_dino_unet_segmentation": "phase3c_isic2016_dino_unet_inspired_20261116.json",
        "phase10e_silver_hard_negatives": "phase10e_forestbelongings_silver_filter_20261119.json",
        "phase11_robustness": "phase11_pose_season_visibility_20261119.json",
        "phase12_pretraining": "phase12_satellite_vs_web_dinov3_20261119.json",
    }

    def leaves(value: Any, prefix: str = "") -> Iterable[tuple[str, Any]]:
        if isinstance(value, Mapping):
            for key, child in value.items():
                path = f"{prefix}/{key}" if prefix else str(key)
                yield from leaves(child, path)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                yield from leaves(child, f"{prefix}/{index}")
        elif isinstance(value, (str, int, float, bool)) or value is None:
            yield prefix, value

    tables: dict[str, list[dict[str, Any]]] = {}
    for table_name, filename in selected.items():
        path = benchmark_dir / filename
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        tables[table_name] = [
            {
                "metric_path": metric_path,
                "value": value,
                "source_file": str(path.relative_to(repo_root)),
            }
            for metric_path, value in leaves(payload)
        ]
    return tables


def publish_retrospective(
    *,
    tables: Mapping[str, list[dict[str, Any]]],
    output_root: Path,
    entity: str,
    project: str,
    mode: str,
    supplemental_tables: Mapping[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    tracker = ExperimentTracker.start(
        WandbConfig(
            mode=mode,
            project=project,
            entity=entity,
            run_name=f"historical-benchmark-report-final-{now_version()}",
            group="retrospective_reporting",
            tags=("retrospective", "aggregate-tables", "no-training", "no-inference"),
            local_root=output_root,
            phase="retrospective_reporting",
            retrospective_reporting=True,
        ),
        config={
            "purpose": "Aggregate verified historical benchmark results",
            "new_training": False,
            "new_inference": False,
            "upload_policy": "aggregate scalar W&B tables only",
            "source": "version-controlled local benchmark CSV files",
        },
        job_type="reporting",
    )
    table_objects: dict[str, Any] = {}
    table_columns = (
        "model",
        "dataset",
        "split",
        "configuration",
        "training_images",
        "AP",
        "AP50",
        "AP75",
        "AR100",
        "recall",
        "R20",
        "R40",
        "FP_per_image",
        "threshold",
        "run_id",
        "source_file",
    )
    for name, rows in tables.items():
        values = [
            [None if row.get(column, "") == "" else row.get(column) for column in table_columns]
            for row in rows
        ]
        table_objects[name] = tracker.log_table(name, columns=table_columns, rows=values)
    chart_count = 0
    for name, rows in tables.items():
        for metric in ("AP", "AP75", "recall", "FP_per_image"):
            chart_rows = []
            for index, row in enumerate(rows):
                value = row.get(metric)
                if not isinstance(value, (int, float)):
                    continue
                label_parts = [str(row.get("model") or "model")]
                if row.get("configuration"):
                    label_parts.append(str(row["configuration"]))
                if row.get("training_images") not in ("", None):
                    label_parts.append(f"n={row['training_images']}")
                chart_rows.append((f"{' | '.join(label_parts)} [{index + 1}]", value))
            if len(chart_rows) < 2:
                continue
            metric_table = tracker.log_table(
                f"{name}_{metric}_chart_data",
                columns=("configuration", metric),
                rows=chart_rows,
            )
            tracker.log_native_bar(
                f"{name}_{metric}",
                metric_table,
                label="configuration",
                value=metric,
                title=f"{name.replace('_', ' ').title()} {metric}",
            )
            chart_count += 1
    few_shot_rows = [
        row
        for row in tables.get("few_shot", [])
        if "frozen" in str(row.get("model", "")).lower()
        and row.get("training_images") not in ("", None)
        and row.get("AP") not in ("", None)
    ]
    if few_shot_rows:
        columns = ("training_images", "AP")
        data = [[row["training_images"], row["AP"]] for row in few_shot_rows]
        table = tracker.log_table("few_shot_frozen_curve", columns=columns, rows=data)
        tracker.log_native_line(
            "few_shot_frozen_ap",
            table,
            x="training_images",
            y="AP",
            title="Frozen DINOv3 label efficiency",
        )
        chart_count += 1
    supplemental_count = 0
    for name, rows in (supplemental_tables or {}).items():
        tracker.log_table(
            name,
            columns=("metric_path", "value", "source_file"),
            # A W&B Table column has one inferred type.  JSON-only phase files
            # intentionally mix status text, booleans and numeric metrics, so
            # preserve their exact scalar representation as text.
            rows=[
                (
                    row["metric_path"],
                    json.dumps(row["value"], ensure_ascii=False),
                    row["source_file"],
                )
                for row in rows
            ],
        )
        supplemental_count += 1
    tracker.update_summary(
        {
            "reporting": {
                "comparison_table_count": len(table_objects),
                "supplemental_table_count": supplemental_count,
                "native_chart_count": chart_count,
                "row_count": sum(len(rows) for rows in tables.values())
                + sum(len(rows) for rows in (supplemental_tables or {}).values()),
                "new_training": 0,
                "new_inference": 0,
            }
        }
    )
    result = {"run_id": tracker.run_id, "run_url": tracker.run_url, "local_dir": str(tracker.local_dir)}
    tracker.finish()
    return result


def write_discrepancy_report(
    path: Path,
    *,
    runs: list[dict[str, Any]],
    discrepancies: list[dict[str, Any]],
    normalized_count: int,
    accepted_count: int,
    base_url: str,
) -> None:
    states = Counter(str(row["state"]) for row in runs)
    lines = [
        "# W&B historical recovery and discrepancy report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"Server: {base_url}",
        f"Runs retrieved: {len(runs)}",
        f"Run states: {dict(states)}",
        f"Registry-accepted run IDs: {accepted_count}",
        f"Normalized local benchmark rows: {normalized_count}",
        f"Metric discrepancies requiring review: {len(discrepancies)}",
        "",
        "Historical W&B history is exported only where it exists. Missing history is not interpolated.",
        "Failed, crashed, killed, smoke and superseded runs remain in the catalog but are excluded from primary benchmark tables.",
        "The retrospective reporting run contains aggregate scalar tables only and does not represent new training or inference.",
        "W&B does not expose a supported public API for exporting dashboard panels as PNG/SVG. Native table CSVs and chart provenance are retained; any later API-rendered figure must be labelled as such.",
        "",
    ]
    if discrepancies:
        lines.extend(["## Metric differences", ""])
        for row in discrepancies[:200]:
            lines.append(
                f"- {row['run_id']} {row['metric']}: local={row['local_value']} "
                f"W&B={row['wandb_value']} ({row['source_file']} row {row['source_row']})"
            )
    else:
        lines.extend(["## Metric differences", "", "No directly comparable differing scalar values were found."])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    import wandb

    base_url = str(wandb.Settings().base_url).rstrip("/")
    if base_url != EXPECTED_BASE_URL:
        raise RuntimeError(f"Unexpected W&B server {base_url!r}; expected {EXPECTED_BASE_URL!r}")
    api = wandb.Api()
    registry = args.repo_root / "docs/experiment_registry/experiments.csv"
    accepted, phase_by_run = accepted_run_map(registry)
    normalized = normalize_benchmarks(args.repo_root / "docs/benchmarks")
    version = now_version()
    exports = args.output_root / "exports" / version
    exports.mkdir(parents=True, exist_ok=False)
    atomic_write_csv(exports / "wandb_normalized_metrics.csv", NORMALIZED_COLUMNS, normalized)
    catalog = export_runs(
        api=api,
        path=f"{args.entity}/{args.project}",
        accepted=accepted,
        phase_by_run=phase_by_run,
        output_root=args.output_root,
        history_mode=args.history,
        recovery_version=version,
    )
    atomic_write_csv(exports / "wandb_runs.csv", RUN_COLUMNS, catalog)
    run_summaries: dict[str, Mapping[str, Any]] = {}
    for row in catalog:
        summary_path = (
            args.output_root
            / "runs"
            / row["phase"]
            / row["run_id"]
            / "historical_recovery"
            / version
            / "summary.json"
        )
        run_summaries[row["run_id"]] = json.loads(summary_path.read_text(encoding="utf-8"))
    discrepancies = discrepancy_rows(normalized, run_summaries)
    atomic_write_csv(
        exports / "metric_discrepancies.csv",
        (
            "run_id",
            "source_file",
            "source_row",
            "metric",
            "local_value",
            "wandb_value",
            "difference",
            "interpretation",
        ),
        discrepancies,
    )
    tables = retrospective_tables(normalized)
    supplemental = supplemental_json_tables(args.repo_root)
    comparison_root = args.output_root / "comparisons"
    for name, rows in tables.items():
        atomic_write_csv(comparison_root / name / f"{name}_{version}.csv", NORMALIZED_COLUMNS, rows)
    reporting = None
    if args.publish_retrospective:
        reporting = publish_retrospective(
            tables=tables,
            output_root=args.output_root,
            entity=args.entity,
            project=args.project,
            mode=args.wandb_mode,
            supplemental_tables=supplemental,
        )
    elif args.existing_retrospective_run_id or args.existing_retrospective_run_url:
        reporting = {
            "run_id": args.existing_retrospective_run_id,
            "url": args.existing_retrospective_run_url,
            "reused_existing_reporting_run": True,
            "new_training": False,
            "new_inference": False,
        }
    provenance = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "wandb_server": base_url,
        "entity": args.entity,
        "project": args.project,
        "run_count": len(catalog),
        "registry_referenced_run_id_count": len(accepted),
        "finished_accepted_primary_run_count": sum(
            bool(row["accepted_primary"]) for row in catalog
        ),
        "normalized_benchmark_rows": len(normalized),
        "history_export_mode": args.history,
        "retrospective_reporting": reporting,
        "local_sources": sorted({row["source_file"] for row in normalized}),
        "supplemental_json_tables": sorted(supplemental),
        "policy": {
            "permitted_upload": "aggregate scalar W&B tables and native plots derived from them",
            "prohibited_uploads": [
                "datasets",
                "images",
                "per-image predictions",
                "raw annotations",
                "feature caches",
                "checkpoints",
                "credentials",
            ],
        },
    }
    atomic_write_json(exports / "metric_provenance.json", provenance)
    write_discrepancy_report(
        exports / "discrepancy_report.md",
        runs=catalog,
        discrepancies=discrepancies,
        normalized_count=len(normalized),
        accepted_count=len(accepted),
        base_url=base_url,
    )
    print(json.dumps({"exports": str(exports), "reporting": reporting}, indent=2))


if __name__ == "__main__":
    main()
