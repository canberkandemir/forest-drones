"""Aggregate-only online consolidation. Supply a private W&B metadata snapshot."""

import sys, json, os
from pathlib import Path
from consolidate import OUT, SLUG, build, read, snapshot


def run(snapshot_file):
    import wandb

    if not snapshot_file.exists():
        snapshot(snapshot_file)
    entity, project = SLUG.split("/")
    with wandb.init(
        entity=entity,
        project=project,
        group="mr13_consolidation",
        name="mr13_evidence_20261213",
        job_type="retrospective",
        mode="online",
        dir=os.environ["LOGXY_EXPERIMENT_TRACKING_ROOT"],
        settings=wandb.Settings(console="off", disable_git=True, save_code=False),
    ) as session:
        if session.offline:
            raise RuntimeError("Online tracking required")
        print(session.url, flush=True)
        build(snapshot_file)
        path = OUT / "mr13_summary.json"
        summary = json.loads(path.read_text())
        summary["tracking_run"] = session.url
        path.write_text(json.dumps(summary, indent=2) + "\n")
        for key, val in summary.items():
            if isinstance(val, int):
                session.summary[key] = val
            if isinstance(val, dict):
                for k, n in val.items():
                    session.summary[key + "/" + k] = n
        for group in ("roles", "states"):
            t = wandb.Table(columns=["category", "count"], data=list(map(list, summary[group].items())))
            session.log(
                {
                    group + "_counts": t,
                    group + "_plot": wandb.plot.bar(t, "category", "count", title="Historical W&B " + group),
                }
            )
        rows = read(OUT / "mr13_final_candidate_matrix.csv")
        cols = ["method", "benchmark", "recall25", "AP50", "FROC25_0425", "FP25"]
        session.log(
            {
                "candidate_context": wandb.Table(
                    columns=cols,
                    data=[
                        [r[c] if i < 2 else float(r[c]) if r[c] else None for i, c in enumerate(cols)]
                        for r in rows
                    ],
                )
            }
        )
        t = wandb.Table(
            columns=["pipeline", "recall"],
            data=[[r["method"], float(r["recall25"])] for r in rows if r["benchmark"] == "AOS LOSO"],
        )
        session.log(
            {
                "loso_recall": wandb.plot.bar(
                    t, "pipeline", "recall", title="AOS six-scene LOSO Recall25, different inputs"
                )
            }
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
