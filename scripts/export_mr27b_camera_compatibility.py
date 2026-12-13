"""Rebuild measurement CSVs without model execution or mutable research outputs."""

import argparse, csv, json
from pathlib import Path


def export(results, destination):
    study = json.loads(results.read_text())
    summary = study["summary"]
    if summary["budget"] != 0.425 or not summary["run_id"]:
        raise ValueError("Unverified study")
    destination.mkdir(parents=True, exist_ok=True)
    for name, rows in study["tables"].items():
        if not rows or any(row.keys() != rows[0].keys() for row in rows):
            raise ValueError(name)
        for row in rows:
            domain = "Real O6 validation" if row["domain"].startswith("Real") else "Simulated 35 m"
            cal = summary[domain]["thresholds"][row["method"]]
            if row["threshold"] != cal["threshold"] or cal["cal_fp25"] > 0.425:
                raise ValueError("Calibration mismatch")
            for key in (
                "AP25",
                "AP50",
                "AP75",
                "R25",
                "R50",
                "R75",
                "FROC25_0425",
                "FROC50_0425",
                "mean_iou25",
            ):
                if not 0 <= row[key] <= 1:
                    raise ValueError(key)
            row["calibration_feasible"] = cal["feasible"]
            if "parameter" in row:
                row["parameter"] = {
                    "D_geom_coverage": "geometry aware",
                    "adjacent": "index proximity",
                    "baseline_diverse": "baseline diverse",
                }.get(row["parameter"], row["parameter"])
        with (destination / f"mr27b_{name}.csv").open("x") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.results, args.destination)
