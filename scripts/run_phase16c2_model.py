"""Sequential single-system AIResQ inference with a hash-bound SQLite journal."""
import argparse
import io
import json
import os
from pathlib import Path
import resource
import sqlite3
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from forestpersons.experiment_tracking import ExperimentTracker, WandbConfig
from forestpersons.statistical_validation import sha256_file
from forestpersons.thermal_preprocessing import preprocess_thermal


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_HASH = "740a7acd587c3439243460995ee709e24dc08fefe7076aeb932221eba62302bb"
SYSTEMS = {
    "frozen": ("thermal_frozen_full_mvr_train1000","forestpersons_ir/phase5_thermal_scaling_20261116/train1000_frozen_steps750/final.pt"),
    "lora": ("thermal_lora_full_mvr_train3000","forestpersons_ir/phase5_thermal_scaling_20261116/train3000_lora_r4_steps750/final.pt"),
    "yolo": ("thermal_yolo11s_train1000","forestpersons_ir/phase16a6_thermal_yolo_20261126/train1000_e20_seed20261116/weights/last.pt"),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("system",choices=SYSTEMS)
    p.add_argument("--device",choices=("mps","cuda","cpu"),required=True)
    args = p.parse_args()
    root = Path(os.environ["LOGXY_ARTIFACT_ROOT"])
    out = root/"outputs/phase16c2_airesq"
    archive = Path(os.environ["LOGXY_DATA_ROOT"])/"airesq/AIResQ_Benchmark.zip"
    identity, relative = SYSTEMS[args.system]
    ref = next(x for x in json.loads((ROOT/"configs/checkpoints.json").read_text())["checkpoints"] if x["id"]==identity)
    ckpt = root/"outputs"/relative
    targets = out/"targets.json"
    if sha256_file(archive)!=ARCHIVE_HASH or sha256_file(ckpt)!=ref["sha256"]:
        raise ValueError("archive or checkpoint digest mismatch")
    images = json.loads(targets.read_text())["images"]
    cfg = dict(model=identity,checkpoint_sha256=ref["sha256"],source_threshold=ref["threshold"],
               archive_sha256=ARCHIVE_HASH,targets_sha256=sha256_file(targets),device=args.device,
               runner_sha256=sha256_file(Path(__file__)),preprocessing="identity",score_floor=.001,
               nms_iou=.5,candidate_limit=300,input_side=640 if args.system=="yolo" else 672)
    db = sqlite3.connect(out/f"{args.system}.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY, config TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS predictions (id INTEGER PRIMARY KEY, boxes TEXT)")
    stamp = json.dumps(cfg,sort_keys=True)
    db.execute("INSERT OR IGNORE INTO metadata VALUES (1,?)",(stamp,))
    if db.execute("SELECT config FROM metadata WHERE id=1").fetchone()[0]!=stamp:
        raise ValueError("resume configuration mismatch")
    db.commit()
    tracker = ExperimentTracker.start(WandbConfig(mode="online",group="phase16c2",phase="phase16c2",
        run_name=f"AIResQ_{identity}"),config=cfg,job_type="evaluation")
    start = time.monotonic()
    peak = 0
    if args.system=="yolo":
        from ultralytics import YOLO
        model = YOLO(str(ckpt))
        def infer(image):
            res = model.predict(np.asarray(image),device=args.device,imgsz=640,conf=.001,iou=.50,max_det=300,
                                verbose=False,save=False)[0].boxes
            return [dict(box=v[:4],confidence=v[4]) for v in res.data.cpu().tolist() if v[5]==0]
    else:
        from scripts.evaluate_phase15_pop import load_model
        _,infer = load_model(ckpt,torch.device(args.device))
    with ZipFile(archive) as z, torch.inference_mode():
        for i,row in enumerate(images):
            if db.execute("SELECT 1 FROM predictions WHERE id=?",(row["id"],)).fetchone():
                continue
            with Image.open(io.BytesIO(z.read(row["file_name"]))) as im:
                pred = infer(preprocess_thermal(im))
            db.execute("INSERT INTO predictions VALUES (?,?)",(row["id"],json.dumps(pred,allow_nan=False)))
            db.commit()
            if args.device=="mps":
                peak=max(peak,torch.mps.driver_allocated_memory())
            if i%100==0:
                print(i+1,len(images),peak,flush=True)
    stats=dict(images=len(images),wall_seconds=time.monotonic()-start,peak_observed_driver_bytes=peak,
               maxrss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    tracker.update_summary(stats)
    (out/f"{args.system}_runtime.json").write_text(json.dumps(dict(**stats,wandb=tracker.run_url)))
    tracker.finish()
    db.close()


if __name__=="__main__":
    main()
