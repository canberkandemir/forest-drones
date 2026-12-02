#!/usr/bin/env python3
"""Append Phase 16A.10 scalar benchmark sheets to a copied tracking workbook."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill


def add_csv_sheet(workbook, name: str, path: Path) -> None:
    if name in workbook.sheetnames:
        del workbook[name]
    sheet = workbook.create_sheet(name)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle):
            sheet.append(row)
    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F4E78")
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    for column in sheet.columns:
        width = min(42, max(len(str(cell.value or "")) for cell in column) + 2)
        sheet.column_dimensions[column[0].column_letter].width = width


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--benchmark-json", type=Path, required=True)
    parser.add_argument("--tables-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    benchmark = json.loads(args.benchmark_json.read_text(encoding="utf-8"))
    workbook = load_workbook(args.base)
    add_csv_sheet(workbook, "Phase16A10 Benchmarks", args.tables_dir / "pop_benchmark_comparison.csv")
    add_csv_sheet(workbook, "Phase16A10 Source", args.tables_dir / "forestpersons_ir_benchmark_comparison.csv")
    add_csv_sheet(workbook, "Phase16A10 Calibration", args.tables_dir / "shared_versus_domain_specific_calibration.csv")
    add_csv_sheet(workbook, "Phase16A10 Visibility", args.tables_dir / "visibility_performance.csv")
    add_csv_sheet(workbook, "Phase16A10 Costs", args.tables_dir / "computational_costs.csv")
    if "Phase16A10 Provenance" in workbook.sheetnames:
        del workbook["Phase16A10 Provenance"]
    provenance = workbook.create_sheet("Phase16A10 Provenance")
    provenance.append(["field", "value"])
    provenance.append(["benchmark", str(args.benchmark_json.resolve())])
    provenance.append(["execution_date", benchmark["execution_date"]])
    provenance.append(["status", benchmark["status"]])
    provenance.append(["W&B aggregate run", "imk49pxw"])
    provenance.append(["media included", "no"])
    for cell in provenance[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F4E78")
    provenance.column_dimensions["A"].width = 28
    provenance.column_dimensions["B"].width = 100
    args.output.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
