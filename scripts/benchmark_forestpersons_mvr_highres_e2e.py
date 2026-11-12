#!/usr/bin/env python3
"""Matched uncached latency for Full-MVR FCOS and RGB high-resolution FCOS."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]; SRC = ROOT / "src"
for path in (ROOT, SRC):
    if str(path) not in sys.path: sys.path.insert(0, str(path))

from forestpersons.dinov3_detector import choose_device, decode_fcos_predictions, image_to_tensor, resize_to_patch_grid  # noqa: E402
from forestpersons.thermal_highres import ThermalHighResolutionFCOS  # noqa: E402
from scripts.evaluate_dinov3_mvr_tood_pilot import DEFAULT_CALIBRATION, load_samples  # noqa: E402
from scripts.train_dinov3_mvr_roi_refiner import DEFAULT_DETECTOR, DEFAULT_ROOT, extract_full_mvr, load_frozen_detector  # noqa: E402


CHECKPOINT = Path("/Users/canberk/Desktop/LogXY/outputs/dinov3_mvr/forestpersons_highres_stride8_pilot/train400_e2_seed20261104/head.pt")
OUTPUT = Path("/Users/canberk/Desktop/LogXY/outputs/dinov3_mvr/forestpersons_highres_stride8_pilot/evaluation/e2e_latency.json")


def sync(device):
    if device.type == "mps": torch.mps.synchronize()


def summary(values):
    return {"mean_seconds": statistics.mean(values), "median_seconds": statistics.median(values), "p95_seconds": float(np.percentile(values,95))}


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--images",type=int,default=50);parser.add_argument("--warmup",type=int,default=5);parser.add_argument("--output",type=Path,default=OUTPUT);parser.add_argument("--device",default="mps");args=parser.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True,exist_ok=True);device=choose_device(args.device)
    samples=load_samples(DEFAULT_ROOT,DEFAULT_CALIBRATION,None)[:args.images+args.warmup]
    processor,backbone,detector=load_frozen_detector(DEFAULT_DETECTOR,device)
    payload=torch.load(CHECKPOINT,map_location="cpu",weights_only=False);highres=ThermalHighResolutionFCOS(use_mvr_context=True).to(device).eval();highres.load_state_dict(payload["model_state"],strict=True)
    values={"control":[],"highres":[]};peak=0
    with torch.inference_mode():
        for index,sample in enumerate(samples):
            with Image.open(sample.image_path) as handle:image=handle.convert("RGB")
            start=time.perf_counter();context,info,_=extract_full_mvr(image,processor,backbone,detector,device,672);control=detector.fcos(context);decode_fcos_predictions(*control,info,.001,.5,300);sync(device);control_seconds=time.perf_counter()-start
            start=time.perf_counter();resized,pixel_info=resize_to_patch_grid(image,672);tensor=image_to_tensor(resized,processor,device);context2,info2,_=extract_full_mvr(image,processor,backbone,detector,device,672)
            if pixel_info!=info2:raise ValueError("preprocess mismatch")
            output=highres(tensor,context2);decode_fcos_predictions(*output,info2,.001,.5,300,stride=8);sync(device);highres_seconds=time.perf_counter()-start
            if index>=args.warmup:values["control"].append(control_seconds);values["highres"].append(highres_seconds)
            if device.type=="mps":peak=max(peak,int(torch.mps.driver_allocated_memory()))
    result={"images":args.images,"warmup":args.warmup,"source":"calibration200","feature_cache_used":False,"timing":{k:summary(v) for k,v in values.items()},"overhead_ratio":statistics.mean(values["highres"])/statistics.mean(values["control"]),"peak_mps_driver_bytes":peak}
    args.output.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2))


if __name__=="__main__":main()
