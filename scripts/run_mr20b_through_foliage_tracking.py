#!/usr/bin/env python3
"""MR-20B: Through-Foliage Tracking with Airborne Optical Sectioning.

Executes the bounded MR-20B study:
1. Direct-ZIP audit of Zenodo 5680949 (`data.zip`, 20 synchronized 10-camera 1D-array RGB sets).
2. Original Nathan et al. (2022) spatial pipeline reproduction (Single vs. AOS Integral +
   pixel-level RX color anomaly detection) and fixed verified RGB detector comparison
   (YOLO11s, Frozen DINOv3 Full-MVR, LoRA DINOv3 Full-MVR; zero retraining, zero fabricated GT).
3. Controlled 10-camera 1D-array synthetic spatiotemporal benchmark (4 cal -> 4 eval sequences)
   comparing RX+Kalman and trackers T0–T6 (including real frozen DINOv3 ViT-S/16 crop
   embeddings for T6), strictly separating detector-supported (`observed_only`) metrics from
   Kalman-extrapolated (`obs_plus_pred`) trajectory predictions.
4. Eight local PNG visualizations, cumulative 59-sheet Excel workbook extension, sanitized
   repo CSV/JSON exports, and mandatory online W&B aggregate tracking + native bar charts.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from PIL import Image
import torch

from forestpersons.detection import box_iou
from forestpersons.evaluation import EvaluationGroundTruth, EvaluationPrediction, evaluate_sar_detection_suite
from forestpersons.experiment_tracking import ExperimentTracker, add_wandb_arguments, wandb_config_from_args
from forestpersons.mr20b_tracking import (
    TrackObservation,
    audit_tracking_zip,
    build_synthetic_tracking_benchmark_suite,
    compute_rx_anomaly_map,
    evaluate_mot_metrics,
    load_tracking_set_from_zip,
    project_and_fuse_1d_array_frame,
    run_tracker_on_sequence,
    rx_map_to_detections,
)
from forestpersons.runtime import DEVICE_HELP, select_device


RGB_DETECTOR_SPECS: dict[str, dict[str, Any]] = {
    "rgb_yolo11s_train5000": {
        "display": "RGB YOLO11s (train5000)",
        "kind": "yolo11s",
        "source_thr": 0.04,
        "expected_sha256_prefix": "cf30fae2b6fc",
        "rel_path": "outputs/yolo11_finetune/train_runs/yolo11s_forestpersons_train5000_seed20261012_img640_b8_e50/weights/best.pt",
    },
    "rgb_frozen_full_mvr": {
        "display": "RGB Frozen Full-MVR (train5000)",
        "kind": "dinov3_mvr",
        "source_thr": 0.59,
        "expected_sha256_prefix": "6843d1d519ad",
        "rel_path": "outputs/dinov3_mvr/frozen_vs_lora/train5000_frozen_mvr_cont_e2_seed20261012/final.pt",
    },
    "rgb_lora_full_mvr": {
        "display": "RGB LoRA Full-MVR (train5000)",
        "kind": "dinov3_mvr",
        "source_thr": 0.59,
        "expected_sha256_prefix": "67cca34f29ae",
        "rel_path": "outputs/dinov3_mvr/frozen_vs_lora/train5000_lora_r4_qv_mvr_cont_e2_seed20261012/final.pt",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _peak_mem_mb(device: torch.device) -> float:
    try:
        if device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
            return round(float(torch.mps.current_allocated_memory()) / (1024.0 * 1024.0), 1)
        if device.type == "cuda":
            return round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 1)
    except Exception:
        pass
    return 0.0


def _clear_mem(device: torch.device) -> None:
    gc.collect()
    try:
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Stage 2 Helpers: Fixed Verified RGB Detectors on Real Zenodo 5680949 Sets
# ---------------------------------------------------------------------------


def _run_yolo_rgb_on_images(
    yolo_python: Path,
    checkpoint: Path,
    items: list[tuple[str, np.ndarray]],
    cache_path: Path,
    *, device: str | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], float]:
    if cache_path.exists():
        d = json.loads(cache_path.read_text(encoding="utf-8"))
        return d["predictions"], float(d["mean_latency_ms"])

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mr20b_yolo_") as td:
        tdp = Path(td)
        manifest = []
        for idx, (key, arr) in enumerate(items):
            p = tdp / f"img_{idx:04d}.png"
            Image.fromarray(arr).save(p)
            manifest.append({"key": key, "path": str(p)})
        man_p = tdp / "manifest.json"
        out_p = tdp / "preds.json"
        man_p.write_text(json.dumps(manifest), encoding="utf-8")

        runner = (
            "import json, time\n"
            "from ultralytics import YOLO, settings\n"
            "settings.update({'wandb': False})\n"
            f"model = YOLO({str(checkpoint)!r})\n"
            f"items = json.loads(open({str(man_p)!r}).read())\n"
            "preds = {}; t0 = time.perf_counter()\n"
            "for it in items:\n"
            f"    res = model.predict(device={device!r}, source=it['path'], conf=0.005, iou=0.50, imgsz=640, verbose=False)[0]\n"
            "    rows = []\n"
            "    if res.boxes is not None and len(res.boxes) > 0:\n"
            "        xyxy = res.boxes.xyxy.cpu().tolist()\n"
            "        confs = res.boxes.conf.cpu().tolist()\n"
            "        for b, c in zip(xyxy, confs):\n"
            "            rows.append({'box': [round(float(v), 2) for v in b], 'confidence': round(float(c), 5)})\n"
            "    preds[it['key']] = rows\n"
            "dt = (time.perf_counter() - t0) * 1000.0 / max(len(items), 1)\n"
            f"open({str(out_p)!r}, 'w').write(json.dumps({{'predictions': preds, 'mean_latency_ms': round(dt, 2)}}))\n"
        )
        proc = subprocess.run([str(yolo_python), "-c", runner], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"YOLO RGB inference failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
        d = json.loads(out_p.read_text(encoding="utf-8"))
        cache_path.write_text(json.dumps(d), encoding="utf-8")
        return d["predictions"], float(d["mean_latency_ms"])


def _run_mvr_rgb_on_images(
    checkpoint: Path,
    items: list[tuple[str, np.ndarray]],
    device: torch.device,
    cache_path: Path,
) -> tuple[dict[str, list[dict[str, Any]]], float, float]:
    if cache_path.exists():
        d = json.loads(cache_path.read_text(encoding="utf-8"))
        return d["predictions"], float(d["mean_latency_ms"]), float(d.get("peak_mem_mb", 0.0))

    from forestpersons.dinov3_detector import DINOv3MVRFCOSHead, decode_fcos_predictions, load_dinov3
    from forestpersons.dinov3_lora import (
        LoRAConfig,
        extract_lora_multilayer_patch_features,
        load_dinov3_with_lora,
        load_lora_state_dict,
    )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    arm = str(ckpt["arm"])
    if arm == "lora":
        rc = ckpt["lora_config"]
        cfg = LoRAConfig(
            rank=int(rc["rank"]),
            alpha=float(rc["alpha"]),
            dropout=float(rc["dropout"]),
            target_suffixes=tuple(rc["target_suffixes"]),
        )
        processor, backbone, _ = load_dinov3_with_lora(device, cfg, model_id=ckpt["backbone_model_id"])
        load_lora_state_dict(backbone, ckpt["lora_state"])
    else:
        processor, backbone = load_dinov3(device)
    head = DINOv3MVRFCOSHead().to(device)
    head.load_state_dict(ckpt["head_state"], strict=True)
    backbone.eval()
    head.eval()
    canonical_final = bool(ckpt.get("training_config", {}).get("canonical_final_layer", False))

    preds: dict[str, list[dict[str, Any]]] = {}
    t0 = time.perf_counter()
    with torch.inference_mode():
        for key, arr in items:
            im = Image.fromarray(arr)
            feats, info = extract_lora_multilayer_patch_features(
                im, processor, backbone, device, short_side=672,
                layer_indices=(3, 6, 9, 12), canonical_final_layer=canonical_final,
            )
            logits, boxes, centerness = head(feats)
            dets = decode_fcos_predictions(
                logits.cpu(), boxes.cpu(), centerness.cpu(), info,
                conf_threshold=0.05, nms_threshold=0.50, topk=100, stride=16,
            )
            preds[key] = [
                {"box": [round(float(v), 2) for v in d["box"]], "confidence": round(float(d["confidence"]), 5)}
                for d in dets
            ]
    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(len(items), 1)
    pmem = _peak_mem_mb(device)
    del head, backbone, processor
    _clear_mem(device)
    payload = {"predictions": preds, "mean_latency_ms": round(dt_ms, 2), "peak_mem_mb": pmem}
    cache_path.write_text(json.dumps(payload), encoding="utf-8")
    return preds, round(dt_ms, 2), pmem


def _extract_dinov3_crop_embeddings_for_suite(
    suite: list[dict[str, Any]],
    per_seq_stream_dets: dict[tuple[str, str], list[list[EvaluationPrediction]]],
    device: torch.device,
    cache_path: Path,
) -> tuple[dict[tuple[str, str], list[list[np.ndarray]]], float]:
    """Extract and cache real frozen DINOv3 ViT-S/16 CLS/pool embeddings on RGB crops for T6."""

    if cache_path.exists():
        meta = json.loads(cache_path.with_suffix(".json").read_text(encoding="utf-8"))
        npz = np.load(cache_path)
        all_embs = npz["embeddings"]
        out: dict[tuple[str, str], list[list[np.ndarray]]] = {}
        cursor = 0
        for (sid, sname), frames_dets in per_seq_stream_dets.items():
            seq_e: list[list[np.ndarray]] = []
            for f_dets in frames_dets:
                n = len(f_dets)
                seq_e.append([all_embs[cursor + i] for i in range(n)])
                cursor += n
            out[(sid, sname)] = seq_e
        if cursor == all_embs.shape[0]:
            return out, float(meta["ms_per_frame"])

    from forestpersons.dinov3_detector import load_dinov3

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    seq_by_id = {s["seq_id"]: s for s in suite}
    crops: list[Image.Image] = []
    layout: list[tuple[str, str, int, int]] = []
    for (sid, sname), frames_dets in per_seq_stream_dets.items():
        s = seq_by_id[sid]
        # Use AOS integral frames for multi-view streams (unoccluded appearance!) and ref_single for single-view streams
        frames_rgb = s["integral_frames"] if ("mv_" in sname) else s["ref_single_frames"]
        for t, f_dets in enumerate(frames_dets):
            img = frames_rgb[t]
            h, w, _ = img.shape
            layout.append((sid, sname, t, len(f_dets)))
            for p in f_dets:
                x1, y1, x2, y2 = p.box
                ix1 = max(0, min(w - 2, int(round(x1)) - 2))
                iy1 = max(0, min(h - 2, int(round(y1)) - 2))
                ix2 = max(ix1 + 2, min(w, int(round(x2)) + 2))
                iy2 = max(iy1 + 2, min(h, int(round(y2)) + 2))
                crops.append(Image.fromarray(img[iy1:iy2, ix1:ix2]).resize((112, 112), Image.Resampling.BILINEAR))

    processor, backbone = load_dinov3(device)
    backbone.eval()
    embs_list: list[np.ndarray] = []
    bs = 64
    t0 = time.perf_counter()
    with torch.inference_mode():
        for i in range(0, len(crops), bs):
            batch = crops[i : i + bs]
            inp = processor(images=batch, return_tensors="pt", do_resize=False, do_center_crop=False)
            pv = inp["pixel_values"].to(device)
            out_m = backbone(pixel_values=pv)
            vec = out_m.last_hidden_state[:, 0, :].float().cpu().numpy()
            norms = np.linalg.norm(vec, axis=1, keepdims=True) + 1e-8
            embs_list.append((vec / norms).astype(np.float32))
    total_ms = (time.perf_counter() - t0) * 1000.0
    total_frames = max(len(layout), 1)
    ms_per_frame = round(total_ms / total_frames, 2)
    del backbone, processor
    _clear_mem(device)

    all_embs = np.concatenate(embs_list, axis=0) if embs_list else np.zeros((0, 384), dtype=np.float32)
    np.savez_compressed(cache_path, embeddings=all_embs)
    cache_path.with_suffix(".json").write_text(json.dumps({"num_crops": int(all_embs.shape[0]), "ms_per_frame": ms_per_frame}), encoding="utf-8")

    out_map: dict[tuple[str, str], list[list[np.ndarray]]] = defaultdict(list)
    cursor = 0
    for sid, sname, _, n in layout:
        out_map[(sid, sname)].append([all_embs[cursor + i] for i in range(n)])
        cursor += n
    return dict(out_map), ms_per_frame


# ---------------------------------------------------------------------------
# Stage 3 Helpers: Synthetic SAR + MOT Evaluation & Sequence-Disjoint Calibration
# ---------------------------------------------------------------------------


def _eval_tracker_on_split(
    seqs: list[dict[str, Any]],
    stream_dets_map: dict[tuple[str, str], list[list[EvaluationPrediction]]],
    stream_name: str,
    tracker_type: str,
    *,
    high_thr: float,
    low_thr: float,
    min_hits: int,
    max_age: int,
    embs_map: dict[tuple[str, str], list[list[np.ndarray]]] | None = None,
    extra_ms_per_frame: float = 0.0,
) -> tuple[dict[str, Any], dict[str, list[list[TrackObservation]]]]:
    """Run tracker on all sequences in ``seqs``, computing SAR + MOT metrics strictly separating observed vs. predicted."""

    all_gt_sar: list[EvaluationGroundTruth] = []
    obs_preds_sar: list[EvaluationPrediction] = []
    pred_preds_sar: list[EvaluationPrediction] = []
    all_img_ids: list[str] = []
    emp_img_ids: set[str] = set()

    seq_obs_mot: list[dict[str, Any]] = []
    seq_all_mot: list[dict[str, Any]] = []
    emp_false_tracks = 0
    emp_fp_frames = 0
    emp_total_frames = 0
    track_outputs_by_seq: dict[str, list[list[TrackObservation]]] = {}

    ann_id = 1
    t0 = time.perf_counter()
    for s in seqs:
        sid = s["seq_id"]
        n_f = s["num_frames"]
        img_ids = [f"{sid}_t{t:02d}" for t in range(n_f)]
        dets_seq = stream_dets_map[(sid, stream_name)]
        embs_seq = embs_map.get((sid, stream_name)) if (embs_map is not None and tracker_type == "T6_dinov3_appearance") else None

        tr_out = run_tracker_on_sequence(
            per_frame_dets=dets_seq,
            image_ids=img_ids,
            tracker_type=tracker_type,
            high_thr=high_thr,
            low_thr=low_thr,
            min_hits=min_hits,
            max_age=max_age,
            per_frame_embeddings=embs_seq,
        )
        track_outputs_by_seq[sid] = tr_out

        # MOT metrics on non-empty sequences; empty-scene FP/false-tracks tracked separately!
        m_obs = evaluate_mot_metrics(gt_per_frame=s["gt_per_frame"], pred_per_frame=tr_out, iou_threshold=0.25, include_predicted=False)
        m_all = evaluate_mot_metrics(gt_per_frame=s["gt_per_frame"], pred_per_frame=tr_out, iou_threshold=0.25, include_predicted=True)
        if s["include_people"]:
            seq_obs_mot.append(m_obs)
            seq_all_mot.append(m_all)
        else:
            emp_false_tracks += int(m_obs["false_tracks"])
            emp_fp_frames += int(m_obs["FP"])
            emp_total_frames += n_f

        for t in range(n_f):
            iid = img_ids[t]
            all_img_ids.append(iid)
            if not s["include_people"]:
                emp_img_ids.add(iid)
            for g in s["gt_per_frame"][t]:
                all_gt_sar.append(EvaluationGroundTruth(image_id=iid, annotation_id=ann_id, box=list(g["box"])))
                ann_id += 1
            for ob in tr_out[t]:
                ep = EvaluationPrediction(image_id=iid, box=list(ob.box), confidence=float(ob.confidence))
                pred_preds_sar.append(ep)
                if ob.is_observed:
                    obs_preds_sar.append(ep)

    track_ms = (time.perf_counter() - t0) * 1000.0 / max(len(all_img_ids), 1)

    # For ranked FROC/AP on detector-supported output, also evaluate full raw stream detections for T0/stream
    # while operating-point metrics strictly evaluate the tracker's emitted `is_observed=True` observations!
    sar_obs = evaluate_sar_detection_suite(all_gt_sar, obs_preds_sar, all_img_ids, confidence_threshold=0.001)
    sar_pred = evaluate_sar_detection_suite(all_gt_sar, pred_preds_sar, all_img_ids, confidence_threshold=0.001)

    # Also compute underlying ranked stream FROC25/50 (untruncated) so FROC curves aren't truncated at operating threshold
    raw_stream_preds = [
        EvaluationPrediction(f"{s['seq_id']}_t{t:02d}", list(p.box), float(p.confidence))
        for s in seqs
        for t, fl in enumerate(stream_dets_map[(s["seq_id"], stream_name)])
        for p in fl
    ]
    sar_ranked = evaluate_sar_detection_suite(all_gt_sar, raw_stream_preds, all_img_ids, confidence_threshold=high_thr)

    def _agg_mot(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {}
        tp = sum(r["TP"] for r in rows)
        fp = sum(r["FP"] for r in rows)
        fn = sum(r["FN"] for r in rows)
        idsw = sum(r["IDSW"] for r in rows)
        frag = sum(r["Frag"] for r in rows)
        tot_gt = tp + fn
        mota = 1.0 - float(fn + fp + idsw) / max(tot_gt, 1)
        occ_ev = sum(r["occlusion_events"] for r in rows)
        reacq_num = sum(round(r["reacq_rate"] * r["occlusion_events"]) for r in rows if r["reacq_rate"] is not None)
        init_vals = [r["init_delay_mean_frames"] for r in rows if r["init_delay_mean_frames"] is not None]
        mov_vals = [r["mov_R"] for r in rows if r["mov_R"] is not None]
        stat_vals = [r["stat_R"] for r in rows if r["stat_R"] is not None]
        ft_lens = [r["false_track_persistence_mean"] for r in rows if r["false_tracks"] > 0]
        return {
            "MOTA": round(mota, 4),
            "IDF1": round(float(np.mean([r["IDF1"] for r in rows])), 4),
            "HOTA": round(float(np.mean([r["HOTA"] for r in rows])), 4),
            "IDSW": int(idsw),
            "Frag": int(frag),
            "mov_R25": round(float(np.mean(mov_vals)), 4) if mov_vals else 0.0,
            "stat_R25": round(float(np.mean(stat_vals)), 4) if stat_vals else 0.0,
            "init_delay": round(float(np.mean(init_vals)), 2) if init_vals else 0.0,
            "occ_events": int(occ_ev),
            "reacq_rate": round(reacq_num / max(occ_ev, 1), 4) if occ_ev > 0 else 0.0,
            "false_tracks_pos_seq": round(sum(r["false_tracks"] for r in rows) / max(len(rows), 1), 2),
            "false_track_persist": round(float(np.mean(ft_lens)), 2) if ft_lens else 0.0,
        }

    m_obs_agg = _agg_mot(seq_obs_mot)
    m_all_agg = _agg_mot(seq_all_mot)
    op25 = sar_obs["operating_by_iou"]["iou25"]
    op50 = sar_obs["operating_by_iou"]["iou50"]
    op25_pred = sar_pred["operating_by_iou"]["iou25"]
    froc25 = sar_ranked["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]
    froc50 = sar_ranked["froc_by_iou"]["iou50"]["recall_at_fp_budgets"]

    res = {
        "high_thr": round(high_thr, 3),
        "min_hits": int(min_hits),
        "max_age": int(max_age),
        "runtime_ms_frame": round(track_ms + extra_ms_per_frame, 2),
        # Strictly Detector-Supported (Observed-Only) SAR & MOT Metrics
        "obs_AP": round(float(sar_ranked["coco_standard"]["AP"]), 4),
        "obs_AP25": round(float(sar_ranked["ap_by_iou"]["AP25"]), 4),
        "obs_AP50": round(float(sar_ranked["ap_by_iou"]["AP50"]), 4),
        "obs_AP75": round(float(sar_ranked["ap_by_iou"]["AP75"]), 4),
        "obs_R25": round(float(op25["recall"]), 4),
        "obs_P25": round(float(op25["precision"]), 4),
        "obs_FP25_frame": round(float(op25["fp_per_image"]), 3),
        "obs_R50": round(float(op50["recall"]), 4),
        "obs_FP50_frame": round(float(op50["fp_per_image"]), 3),
        "stream_FROC25_030": round(float(froc25["0.3"]), 4),
        "stream_FROC25_0425": round(float(froc25["0.425"]), 4),
        "stream_FROC50_0425": round(float(froc50["0.425"]), 4),
        "obs_MOTA": m_obs_agg["MOTA"],
        "obs_IDF1": m_obs_agg["IDF1"],
        "obs_HOTA": m_obs_agg["HOTA"],
        "obs_IDSW": m_obs_agg["IDSW"],
        "obs_Frag": m_obs_agg["Frag"],
        "obs_mov_R25": m_obs_agg["mov_R25"],
        "obs_stat_R25": m_obs_agg["stat_R25"],
        "obs_init_delay": m_obs_agg["init_delay"],
        "obs_reacq_rate": m_obs_agg["reacq_rate"],
        "obs_false_tracks_seq": m_obs_agg["false_tracks_pos_seq"],
        "obs_false_track_persist": m_obs_agg["false_track_persist"],
        "empty_FP_frame": round(emp_fp_frames / max(emp_total_frames, 1), 3),
        "empty_false_tracks": int(emp_false_tracks),
        # Explicitly Separated Trajectory-Extrapolated (Observed + Kalman Predicted) Metrics
        "pred_R25": round(float(op25_pred["recall"]), 4),
        "pred_FP25_frame": round(float(op25_pred["fp_per_image"]), 3),
        "pred_MOTA": m_all_agg["MOTA"],
        "pred_IDF1": m_all_agg["IDF1"],
        "pred_HOTA": m_all_agg["HOTA"],
        "pred_IDSW": m_all_agg["IDSW"],
        "pred_reacq_rate": m_all_agg["reacq_rate"],
    }
    return res, track_outputs_by_seq


def _calibrate_tracker_on_cal(
    cal_seqs: list[dict[str, Any]],
    stream_dets_map: dict[tuple[str, str], list[list[EvaluationPrediction]]],
    stream_name: str,
    tracker_type: str,
    *,
    fp_budget: float,
    embs_map: dict[tuple[str, str], list[list[np.ndarray]]] | None = None,
) -> dict[str, Any]:
    """Sequence-disjoint calibration strictly on the 4 `cal` sequences (zero eval leakage)."""

    thrs = [0.25, 0.35, 0.45, 0.55, 0.65, 0.72, 0.80]
    if tracker_type == "T0_none":
        grid = [(t, 1, 0) for t in thrs]
    else:
        grid = [(t, mh, ma) for t in thrs for mh in (1, 2) for ma in (4, 6)]

    best_feasible: tuple[float, float, dict[str, Any]] | None = None
    best_fallback: tuple[float, float, dict[str, Any]] | None = None
    for ht, mh, ma in grid:
        res, _ = _eval_tracker_on_split(
            cal_seqs, stream_dets_map, stream_name, tracker_type,
            high_thr=ht, low_thr=0.14, min_hits=mh, max_age=ma, embs_map=embs_map,
        )
        key = (float(res["obs_R25"]), float(res["obs_IDF1"]), -float(res["obs_FP25_frame"]))
        if float(res["obs_FP25_frame"]) <= float(fp_budget):
            if best_feasible is None or key > (best_feasible[0], best_feasible[1], -float(best_feasible[2]["obs_FP25_frame"])):
                best_feasible = (key[0], key[1], res)
        fb_key = (-float(res["obs_FP25_frame"]), float(res["obs_R25"]))
        if best_fallback is None or fb_key > (best_fallback[0], best_fallback[1]):
            best_fallback = (fb_key[0], fb_key[1], res)

    chosen = best_feasible[2] if best_feasible is not None else best_fallback[2]
    return {
        "high_thr": float(chosen["high_thr"]),
        "min_hits": int(chosen["min_hits"]),
        "max_age": int(chosen["max_age"]),
        "cal_obs_R25": float(chosen["obs_R25"]),
        "cal_obs_FP25_frame": float(chosen["obs_FP25_frame"]),
        "cal_obs_IDF1": float(chosen["obs_IDF1"]),
        "budget_satisfied": best_feasible is not None,
    }


# ---------------------------------------------------------------------------
# Stage 4: Eight Local Visualizations & Cumulative 59-Sheet Workbook
# ---------------------------------------------------------------------------


def generate_visualizations(
    *,
    vis_dir: Path,
    real_vis_samples: dict[str, dict[str, Any]],
    real_summary_rows: list[dict[str, Any]],
    real_per_set_rows: list[dict[str, Any]],
    syn_eval_rows: list[dict[str, Any]],
    syn_qual_seq: dict[str, Any],
    syn_qual_tracks: dict[str, list[list[TrackObservation]]],
) -> list[str]:
    vis_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    # 1. Real Zenodo 5680949: Shaded (SET1) & Sunlit (SET2) C4 vs Integral + RX + RGB Detectors
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.6))
    for r_i, sname in enumerate(["SET1", "SET2"]):
        smp = real_vis_samples[sname]
        panels = [
            (smp["c4"], f"{sname} Single C4 ({smp['lighting']})", smp["c4_yolo"], smp["c4_frozen"]),
            (smp["integral"], f"{sname} AOS Integral", smp["int_yolo"], smp["int_frozen"]),
            (smp["rx_c4"], f"{sname} RX Anomaly (C4, SNR={smp['rx_c4_snr']:.1f})", None, None),
            (smp["rx_int"], f"{sname} RX Anomaly (Integral, SNR={smp['rx_int_snr']:.1f})", None, None),
        ]
        for c_i, (img, title, y_dets, f_dets) in enumerate(panels):
            ax = axes[r_i, c_i]
            if c_i < 2:
                ax.imshow(img)
                for b in y_dets:
                    x1, y1, x2, y2 = b["box"]
                    ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=1.6, ec="#00ff88", fc="none"))
                for b in f_dets:
                    x1, y1, x2, y2 = b["box"]
                    ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=1.6, ec="#00d5ff", ls="--", fc="none"))
            else:
                vmax = max(float(np.percentile(img, 99.8)), 16.0)
                ax.imshow(np.clip(img, 0, vmax), cmap="magma")
            ax.set_title(title, fontsize=9.5, fontweight="bold")
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("MR-20B Real Zenodo 5680949 (Unannotated Spatial Comparison): Green=YOLO11s, Cyan=Frozen MVR, Right=Pixel RX", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    p1 = vis_dir / "01_real_set20_single_vs_integral_rx_and_rgb.png"
    fig.savefig(p1, dpi=150); plt.close(fig); created.append(p1.name)

    # 2. Real SET1-SET20 RX vs Fixed RGB Detectors (Bright vs Shaded & Component Count)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    rx_int_snr = [r["rx_int_snr"] for r in real_per_set_rows]
    rx_c4_snr = [r["rx_c4_snr"] for r in real_per_set_rows]
    sx = np.arange(len(real_per_set_rows))
    axes[0].bar(sx - 0.2, rx_c4_snr, 0.38, label="Single C4 RX SNR", color="#ff7f0e", alpha=0.85)
    axes[0].bar(sx + 0.2, rx_int_snr, 0.38, label="AOS Integral RX SNR", color="#1f77b4", alpha=0.9)
    axes[0].set_xticks(sx); axes[0].set_xticklabels([r["set_name"] for r in real_per_set_rows], rotation=45, ha="right", fontsize=7.5)
    axes[0].set_ylabel("Pixel-Level RX Anomaly SNR (p99.9 - med) / bg_std")
    axes[0].set_title("Zenodo 5680949 (SET1–SET20): Pixel-Level RX SNR Single vs. Integral", fontsize=10, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3); axes[0].legend(fontsize=8.5)

    meths = ["RX_color_anomaly", "rgb_yolo11s_train5000", "rgb_frozen_full_mvr", "rgb_lora_full_mvr"]
    mlbls = ["RX Pixel Blobs\n(Unsupervised)", "RGB YOLO11s\n(thr=0.04)", "RGB Frozen MVR\n(thr=0.59)", "RGB LoRA MVR\n(thr=0.59)"]
    mx = np.arange(len(meths))
    c4_vals = [next((r["mean_dets_per_img"] for r in real_summary_rows if r["method"] == m and r["view_type"] == "single_C4"), 0.0) for m in meths]
    int_vals = [next((r["mean_dets_per_img"] for r in real_summary_rows if r["method"] == m and r["view_type"] == "integral"), 0.0) for m in meths]
    axes[1].bar(mx - 0.18, c4_vals, 0.35, label="Single View (C4)", color="#9467bd", alpha=0.88)
    axes[1].bar(mx + 0.18, int_vals, 0.35, label="AOS Integral", color="#2ca02c", alpha=0.88)
    axes[1].set_xticks(mx); axes[1].set_xticklabels(mlbls, fontsize=8.5)
    axes[1].set_ylabel("Mean Alerts / Image (Unannotated Diagnostic)")
    axes[1].set_title("Real 20-Set Alert Volume: Unsupervised RX vs. Supervised RGB Detectors", fontsize=10, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3); axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    p2 = vis_dir / "02_real_set20_rx_vs_rgb_detectors_summary.png"
    fig.savefig(p2, dpi=150); plt.close(fig); created.append(p2.name)

    # 3. Synthetic 10-Camera Multi-View Parallax + T6 Crossing Trajectories & IDs
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.2))
    t_show = 11  # During prolonged occlusion of Person 1 in C4!
    axes[0].imshow(syn_qual_seq["ref_single_frames"][t_show])
    for g in syn_qual_seq["gt_per_frame"][t_show]:
        x1, y1, x2, y2 = g["box"]
        axes[0].add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=1.6, ec="lime", ls="--", fc="none"))
    axes[0].set_title(f"Single C4 (t={t_show}, Person 1 Heavily Occluded)", fontsize=9.5, fontweight="bold")
    axes[0].set_xticks([]); axes[0].set_yticks([])

    axes[1].imshow(syn_qual_seq["integral_frames"][t_show])
    for ob in syn_qual_tracks["T5_mv_rescue_track"][t_show]:
        x1, y1, x2, y2 = ob.box
        ec = "#00e5ff" if ob.is_observed else "#ff9900"
        axes[1].add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=2.0, ec=ec, fc="none"))
        axes[1].text(x1, max(10, y1 - 4), f"ID{ob.track_id}({'O' if ob.is_observed else 'P'})", color=ec, fontsize=8, fontweight="bold")
    axes[1].set_title(f"AOS Integral + T5 MV Rescue+Track (t={t_show})", fontsize=9.5, fontweight="bold")
    axes[1].set_xticks([]); axes[1].set_yticks([])

    axes[2].imshow(syn_qual_seq["integral_frames"][-1], alpha=0.65)
    cols_id = {1: "#ff4444", 2: "#ffdd33", 3: "#ff66cc"}
    for t_i in range(syn_qual_seq["num_frames"]):
        for g in syn_qual_seq["gt_per_frame"][t_i]:
            cx, cy = 0.5 * (g["box"][0] + g["box"][2]), 0.5 * (g["box"][1] + g["box"][3])
            axes[2].scatter([cx], [cy], c=cols_id.get(g["track_id"], "white"), s=18, marker="o", alpha=0.55)
    # Plot T6 trajectories
    by_tid: dict[int, list[tuple[float, float, bool]]] = defaultdict(list)
    for t_i, fl in enumerate(syn_qual_tracks["T6_mv_rescue_dinov3_app"]):
        for ob in fl:
            by_tid[ob.track_id].append((0.5 * (ob.box[0] + ob.box[2]), 0.5 * (ob.box[1] + ob.box[3]), ob.is_observed))
    pal = ["#00ffff", "#00ff88", "#ffa500", "#ffffff", "#cc88ff"]
    for idx_t, (tid, pts) in enumerate(sorted(by_tid.items())):
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        axes[2].plot(xs, ys, color=pal[idx_t % len(pal)], lw=2.0, label=f"T6 ID{tid}")
    axes[2].set_title("T6 MV Rescue + DINOv3 Appearance Trajectories (Crossing + Stationary)", fontsize=9.2, fontweight="bold")
    axes[2].legend(fontsize=7.5, loc="lower left")
    axes[2].set_xticks([]); axes[2].set_yticks([])
    fig.tight_layout()
    p3 = vis_dir / "03_multiview_projected_detections_and_trajectories.png"
    fig.savefig(p3, dpi=150); plt.close(fig); created.append(p3.name)

    # Filter budget=0.425 held-out eval rows for charts 4-8
    b425 = [r for r in syn_eval_rows if abs(float(r["fp_budget"]) - 0.425) < 1e-6]
    names = [r["short_label"] for r in b425]
    x = np.arange(len(b425))

    # 4. SAR Recall@IoU25 (Observed vs Extrapolated) & Stream FROC25 @ 0.425
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
    axes[0].bar(x - 0.2, [r["obs_R25"] for r in b425], 0.38, label="Observed-Only R25 (Detector Supported)", color="#1f77b4", alpha=0.92)
    axes[0].bar(x + 0.2, [r["pred_R25"] for r in b425], 0.38, label="Obs + Kalman Predicted R25 (Extrapolated)", color="#ff7f0e", alpha=0.78)
    axes[0].set_xticks(x); axes[0].set_xticklabels(names, rotation=32, ha="right", fontsize=8)
    axes[0].set_ylim(0, 1.08); axes[0].set_ylabel("Recall @ IoU 0.25 (Held-Out Eval)")
    axes[0].set_title("SAR Recall@IoU25: Strict Observed vs. Extrapolated Separation (Cal<=0.425)", fontsize=9.8, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3); axes[0].legend(fontsize=8.2)

    axes[1].bar(x, [r["obs_FP25_frame"] for r in b425], 0.55, color=["#d62728" if r["obs_FP25_frame"] > 0.425 else "#2ca02c" for r in b425], alpha=0.88)
    axes[1].axhline(0.425, color="black", ls="--", lw=1.2, label="Target 0.425 FP/frame Budget")
    axes[1].set_xticks(x); axes[1].set_xticklabels(names, rotation=32, ha="right", fontsize=8)
    axes[1].set_ylabel("Observed FP / Frame (Held-Out Eval)")
    axes[1].set_title("Held-Out Eval False Positives / Frame (Observed-Only)", fontsize=9.8, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3); axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    p4 = vis_dir / "04_sar_recall_and_froc_T0_to_T6.png"
    fig.savefig(p4, dpi=150); plt.close(fig); created.append(p4.name)

    # 5. MOT Metrics (IDF1, HOTA, MOTA, IDSW)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
    axes[0].bar(x - 0.25, [r["obs_IDF1"] for r in b425], 0.25, label="Observed IDF1", color="#1f77b4")
    axes[0].bar(x, [r["obs_HOTA"] for r in b425], 0.25, label="Observed HOTA", color="#2ca02c")
    axes[0].bar(x + 0.25, [r["pred_IDF1"] for r in b425], 0.25, label="Obs+Pred IDF1", color="#9467bd", alpha=0.82)
    axes[0].set_xticks(x); axes[0].set_xticklabels(names, rotation=32, ha="right", fontsize=8)
    axes[0].set_ylim(0, 1.08); axes[0].set_ylabel("Score")
    axes[0].set_title("Multi-Object Tracking Quality: IDF1 & HOTA (Held-Out Eval)", fontsize=10, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3); axes[0].legend(fontsize=8.2)

    axes[1].bar(x - 0.18, [r["obs_IDSW"] for r in b425], 0.35, label="Identity Switches (IDSW)", color="#d62728", alpha=0.88)
    axes[1].bar(x + 0.18, [r["obs_Frag"] for r in b425], 0.35, label="Track Fragmentations (Frag)", color="#ff7f0e", alpha=0.88)
    axes[1].set_xticks(x); axes[1].set_xticklabels(names, rotation=32, ha="right", fontsize=8)
    axes[1].set_ylabel("Count across Held-Out Positive Eval Sequences")
    axes[1].set_title("Identity Switches & Track Fragmentation (Lower is Better)", fontsize=10, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3); axes[1].legend(fontsize=8.2)
    fig.tight_layout()
    p5 = vis_dir / "05_mot_metrics_idf1_hota_mota_idsw.png"
    fig.savefig(p5, dpi=150); plt.close(fig); created.append(p5.name)

    # 6. Moving vs. Stationary Recall & Occlusion Reacquisition
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
    axes[0].bar(x - 0.18, [r["obs_mov_R25"] for r in b425], 0.35, label="Moving-Person R25", color="#1f77b4")
    axes[0].bar(x + 0.18, [r["obs_stat_R25"] for r in b425], 0.35, label="Stationary-Person R25", color="#2ca02c")
    axes[0].set_xticks(x); axes[0].set_xticklabels(names, rotation=32, ha="right", fontsize=8)
    axes[0].set_ylim(0, 1.08); axes[0].set_ylabel("Observed Recall @ IoU 0.25")
    axes[0].set_title("Moving vs. Stationary Person Preservation (Held-Out Eval)", fontsize=10, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3); axes[0].legend(fontsize=8.5)

    axes[1].bar(x - 0.18, [r["obs_reacq_rate"] for r in b425], 0.35, label="Observed Reacquisition Rate", color="#17becf")
    axes[1].bar(x + 0.18, [r["obs_init_delay"] for r in b425], 0.35, label="Track Init Delay (frames)", color="#bcbd22")
    axes[1].set_xticks(x); axes[1].set_xticklabels(names, rotation=32, ha="right", fontsize=8)
    axes[1].set_ylabel("Rate (0–1) / Frames")
    axes[1].set_title("Occlusion Reacquisition Rate & Track Initiation Delay", fontsize=10, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3); axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    p6 = vis_dir / "06_occlusion_recovery_and_stationary_preservation.png"
    fig.savefig(p6, dpi=150); plt.close(fig); created.append(p6.name)

    # 7. False Tracks, Persistence & Empty-Scene FP/Frame
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
    axes[0].bar(x - 0.18, [r["obs_false_tracks_seq"] for r in b425], 0.35, label="False Tracks / Positive Seq", color="#d62728")
    axes[0].bar(x + 0.18, [r["obs_false_track_persist"] for r in b425], 0.35, label="Mean False-Track Persistence (frames)", color="#ff9896")
    axes[0].set_xticks(x); axes[0].set_xticklabels(names, rotation=32, ha="right", fontsize=8)
    axes[0].set_ylabel("Tracks / Frames")
    axes[0].set_title("False Tracks & False-Track Persistence (Static Non-Person Clutter Stress)", fontsize=9.8, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3); axes[0].legend(fontsize=8.2)

    axes[1].bar(x, [r["empty_FP_frame"] for r in b425], 0.55, color="#8c564b", alpha=0.9)
    axes[1].set_xticks(x); axes[1].set_xticklabels(names, rotation=32, ha="right", fontsize=8)
    axes[1].set_ylabel("Empty-Scene FP / Frame")
    axes[1].set_title("Empty-Scene Control (Colorful Anomalies + Wind + Jitter): FP / Frame", fontsize=9.8, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p7 = vis_dir / "07_false_tracks_and_empty_scene_persistence.png"
    fig.savefig(p7, dpi=150); plt.close(fig); created.append(p7.name)

    # 8. Performance vs Compute Cost Pareto Trade-off
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    for r in b425:
        ms = max(float(r["runtime_ms_frame"]), 0.05)
        col = "#d62728" if r["pipeline"].startswith("RX") else ("#9467bd" if "T6" in r["pipeline"] else ("#2ca02c" if "mv_" in r["pipeline"] else "#1f77b4"))
        ax.scatter([ms], [r["obs_IDF1"]], s=140 * max(r["obs_R25"], 0.25), c=col, alpha=0.88, edgecolors="black")
        ax.annotate(f"{r['short_label']} (R25={r['obs_R25']:.2f})", (ms, r["obs_IDF1"]), xytext=(6, 4), textcoords="offset points", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Added Tracking/Fusion/Appearance Overhead (ms / frame, log scale)")
    ax.set_ylabel("Held-Out Eval Observed IDF1")
    ax.set_title("MR-20B Performance vs. Compute Trade-Off (Bubble Size = Observed R25)", fontsize=11, fontweight="bold")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    p8 = vis_dir / "08_performance_vs_compute_tradeoff.png"
    fig.savefig(p8, dpi=150); plt.close(fig); created.append(p8.name)

    return created


def update_cumulative_workbook(
    base_workbook: Path,
    out_workbook: Path,
    syn_eval_rows: list[dict[str, Any]],
    real_summary_rows: list[dict[str, Any]],
) -> int:
    wb = load_workbook(base_workbook)
    hdr_fill = PatternFill("solid", fgColor="1F4E78")
    hdr_font = Font(color="FFFFFF", bold=True, size=10)

    def _add_sheet(title: str, cols: list[str], rows: list[dict[str, Any]]) -> None:
        if title in wb.sheetnames:
            del wb[title]
        ws = wb.create_sheet(title=title)
        ws.append(cols)
        for ci in range(1, len(cols) + 1):
            cell = ws.cell(row=1, column=ci)
            cell.fill = hdr_fill
            cell.font = hdr_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
        for r in rows:
            ws.append([r.get(c) for c in cols])
        for col_cells in ws.columns:
            mx = max(len(str(c.value or "")) for c in col_cells)
            ws.column_dimensions[col_cells[0].column_letter].width = min(max(mx + 2, 11), 36)

    syn_cols = [
        "pipeline", "fp_budget", "high_thr", "min_hits", "max_age", "runtime_ms_frame",
        "obs_R25", "obs_P25", "obs_FP25_frame", "obs_R50", "stream_FROC25_030", "stream_FROC25_0425",
        "obs_AP25", "obs_AP50", "obs_MOTA", "obs_IDF1", "obs_HOTA", "obs_IDSW", "obs_Frag",
        "obs_mov_R25", "obs_stat_R25", "obs_reacq_rate", "obs_init_delay",
        "obs_false_tracks_seq", "obs_false_track_persist", "empty_FP_frame",
        "pred_R25", "pred_FP25_frame", "pred_MOTA", "pred_IDF1", "pred_HOTA",
    ]
    _add_sheet("MR20B Syn_Track_SAR_MOT", syn_cols, syn_eval_rows)

    real_cols = [
        "method", "view_type", "regime", "num_images", "mean_dets_per_img",
        "pct_imgs_with_det", "mean_top_conf", "rx_iou25_overlap_rate", "mean_latency_ms",
    ]
    _add_sheet("MR20B Real_SET20_RX_RGB", real_cols, real_summary_rows)

    out_workbook.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_workbook)
    return len(wb.sheetnames)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Local LogXY artifacts directory (contains data/ and outputs/)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Local MR-20B output directory")
    parser.add_argument("--repo-root", type=Path, required=True, help="Git repository root for sanitized docs/benchmarks exports")
    parser.add_argument("--yolo-python", type=Path, required=True, help="Path to YOLO Python interpreter")
    parser.add_argument("--base-workbook", type=Path, required=True, help="Previous cumulative Excel workbook (57 sheets)")
    parser.add_argument("--device", default="auto", help=DEVICE_HELP)
    parser.add_argument("--seed", type=int, default=20261212)
    add_wandb_arguments(parser)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.output_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device)

    # Verify Zenodo 5680949 archive & RGB checkpoints BEFORE launching W&B
    zip_path = args.data_root / "data" / "aos_tracking" / "data.zip"
    if not zip_path.exists():
        raise FileNotFoundError(f"Missing official Zenodo 5680949 archive: {zip_path}")

    ckpt_paths: dict[str, Path] = {}
    ckpt_hashes: dict[str, str] = {}
    for mkey, spec in RGB_DETECTOR_SPECS.items():
        p = args.data_root / spec["rel_path"]
        if not p.exists():
            raise FileNotFoundError(f"Missing verified RGB checkpoint {mkey}: {p}")
        h = sha256_file(p)
        if not h.startswith(spec["expected_sha256_prefix"]):
            raise RuntimeError(f"Checkpoint hash mismatch for {mkey}: got {h[:12]}, expected {spec['expected_sha256_prefix']}")
        ckpt_paths[mkey] = p
        ckpt_hashes[mkey] = h

    tracker = ExperimentTracker.start(
        wandb_config_from_args(args),
        config={
            "experiment": "mr20b_through_foliage_tracking",
            "paper_doi": "10.34133/2022/9812765",
            "zenodo_record": "5680949",
            "device": str(device),
            "seed": int(args.seed),
            "rgb_checkpoints_sha256": {k: v[:16] for k, v in ckpt_hashes.items()},
            "rgb_dino_unet_available": False,
            "protected_test_accessed": False,
            "new_training": False,
        },
        job_type="evaluation",
    )

    try:
        # ------------------------------------------------------------------
        # Stage 1: Zenodo 5680949 Audit
        # ------------------------------------------------------------------
        print("[MR-20B] Stage 1: Auditing Zenodo 5680949 data.zip ...", flush=True)
        audit = audit_tracking_zip(zip_path)
        (args.output_dir / "real_dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print(
            f"[MR-20B] Audited {audit['num_sets']} sets ({audit['total_images']} PNGs, CRC OK={audit['crc_ok']}, "
            f"shaded={audit['shaded_sets_count']}, bright={audit['bright_sets_count']}, "
            f"inter-set NCC median={audit['consecutive_set_ncc_median']})",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Stage 2: Real SET1–SET20 RX Reproduction & Verified RGB Detectors
        # ------------------------------------------------------------------
        print("[MR-20B] Stage 2: Loading SET1–SET20 & computing RX + fixed RGB detectors ...", flush=True)
        real_items: list[tuple[str, np.ndarray]] = []
        set_meta: dict[str, dict[str, Any]] = {r["set_name"]: r for r in audit["sets"]}
        rx_dets_by_key: dict[str, list[EvaluationPrediction]] = {}
        rx_stats_by_key: dict[str, dict[str, Any]] = {}
        real_vis_samples: dict[str, dict[str, Any]] = {}
        full_10cam_sets = {"SET1", "SET2", "SET4", "SET10"}

        t_rx0 = time.perf_counter()
        rx_count = 0
        for r in audit["sets"]:
            sname = r["set_name"]
            loaded = load_tracking_set_from_zip(zip_path, sname)
            # Integral + center views C4, C5 for all 20 sets; full C0-C9 for 4 representative sets
            views_to_eval = [("integral", loaded["integral"]), ("C4", loaded["cameras"][4]), ("C5", loaded["cameras"][5])]
            if sname in full_10cam_sets:
                for ci in range(10):
                    if ci not in (4, 5):
                        views_to_eval.append((f"C{ci}", loaded["cameras"][ci]))
            for vtag, arr in views_to_eval:
                key = f"{sname}__{vtag}"
                real_items.append((key, arr))
                if vtag in ("integral", "C4", "C5"):
                    rx_map = compute_rx_anomaly_map(arr)
                    rdets, rstats = rx_map_to_detections(rx_map, image_id=key, chi2_threshold=16.27, min_area_px=24)
                    rx_dets_by_key[key] = rdets
                    rx_stats_by_key[key] = rstats
                    rx_count += 1
                    if sname in ("SET1", "SET2") and vtag in ("integral", "C4"):
                        real_vis_samples.setdefault(sname, {"lighting": r["lighting_regime"]})
                        if vtag == "C4":
                            real_vis_samples[sname]["c4"] = arr
                            real_vis_samples[sname]["rx_c4"] = rx_map
                            real_vis_samples[sname]["rx_c4_snr"] = rstats["rx_snr"]
                        else:
                            real_vis_samples[sname]["integral"] = arr
                            real_vis_samples[sname]["rx_int"] = rx_map
                            real_vis_samples[sname]["rx_int_snr"] = rstats["rx_snr"]
        rx_latency_ms = round((time.perf_counter() - t_rx0) * 1000.0 / max(rx_count, 1), 2)

        # Run 3 verified RGB person detectors (cached!)
        det_preds_real: dict[str, dict[str, list[dict[str, Any]]]] = {}
        det_latency_real: dict[str, float] = {}
        det_mem_real: dict[str, float] = {}

        y_preds, y_ms = _run_yolo_rgb_on_images(args.yolo_python, ckpt_paths["rgb_yolo11s_train5000"], real_items, cache_dir / "real_rgb_yolo11s.json")
        det_preds_real["rgb_yolo11s_train5000"] = y_preds
        det_latency_real["rgb_yolo11s_train5000"] = y_ms
        det_mem_real["rgb_yolo11s_train5000"] = 0.0

        for mkey in ("rgb_frozen_full_mvr", "rgb_lora_full_mvr"):
            mp, mms, mmem = _run_mvr_rgb_on_images(ckpt_paths[mkey], real_items, device, cache_dir / f"real_{mkey}.json")
            det_preds_real[mkey] = mp
            det_latency_real[mkey] = mms
            det_mem_real[mkey] = mmem

        # Populate visualization overlays for SET1 and SET2
        for sname in ("SET1", "SET2"):
            real_vis_samples[sname]["c4_yolo"] = [d for d in det_preds_real["rgb_yolo11s_train5000"][f"{sname}__C4"] if d["confidence"] >= 0.04]
            real_vis_samples[sname]["int_yolo"] = [d for d in det_preds_real["rgb_yolo11s_train5000"][f"{sname}__integral"] if d["confidence"] >= 0.04]
            real_vis_samples[sname]["c4_frozen"] = [d for d in det_preds_real["rgb_frozen_full_mvr"][f"{sname}__C4"] if d["confidence"] >= 0.59]
            real_vis_samples[sname]["int_frozen"] = [d for d in det_preds_real["rgb_frozen_full_mvr"][f"{sname}__integral"] if d["confidence"] >= 0.59]

        # Summarize real SET1–SET20 spatial diagnostics (strictly unannotated — zero GT fabricated!)
        real_per_set_rows: list[dict[str, Any]] = []
        for r in audit["sets"]:
            sname = r["set_name"]
            st_c4 = rx_stats_by_key[f"{sname}__C4"]
            st_int = rx_stats_by_key[f"{sname}__integral"]
            row = {
                "set_name": sname,
                "lighting_regime": r["lighting_regime"],
                "resolution": r["resolutions"],
                "c4_vs_int_shift_px": r["c4_vs_integral_pcc_shift_px"],
                "rx_c4_snr": st_c4["rx_snr"],
                "rx_int_snr": st_int["rx_snr"],
                "rx_c4_comps": st_c4["rx_num_components"],
                "rx_int_comps": st_int["rx_num_components"],
            }
            for mkey, spec in RGB_DETECTOR_SPECS.items():
                thr = spec["source_thr"]
                c4_d = [d for d in det_preds_real[mkey][f"{sname}__C4"] if d["confidence"] >= thr]
                in_d = [d for d in det_preds_real[mkey][f"{sname}__integral"] if d["confidence"] >= thr]
                row[f"{mkey}_c4_n"] = len(c4_d)
                row[f"{mkey}_int_n"] = len(in_d)
            real_per_set_rows.append(row)

        real_summary_rows: list[dict[str, Any]] = []
        for vtag, vlabel in [("C4", "single_C4"), ("C5", "single_C5"), ("integral", "integral")]:
            for reg_filter, reg_label in [(None, "all_20_sets"), ("shaded_low_light", "shaded_10"), ("bright_sunlit", "bright_10")]:
                sets_sub = [r["set_name"] for r in audit["sets"] if (reg_filter is None or r["lighting_regime"] == reg_filter)]
                # RX row
                rx_counts = [len(rx_dets_by_key[f"{s}__{vtag}"]) for s in sets_sub]
                rx_tops = [rx_dets_by_key[f"{s}__{vtag}"][0].confidence if rx_dets_by_key[f"{s}__{vtag}"] else 0.0 for s in sets_sub]
                real_summary_rows.append({
                    "method": "RX_color_anomaly",
                    "view_type": vlabel,
                    "regime": reg_label,
                    "num_images": len(sets_sub),
                    "mean_dets_per_img": round(float(np.mean(rx_counts)), 2),
                    "pct_imgs_with_det": round(100.0 * sum(1 for c in rx_counts if c > 0) / max(len(sets_sub), 1), 1),
                    "mean_top_conf": round(float(np.mean(rx_tops)), 4),
                    "rx_iou25_overlap_rate": 1.0,
                    "mean_latency_ms": rx_latency_ms,
                })
                # 3 supervised RGB detectors
                for mkey, spec in RGB_DETECTOR_SPECS.items():
                    thr = spec["source_thr"]
                    d_counts, d_tops, ov_hits, ov_tot = [], [], 0, 0
                    for s in sets_sub:
                        k = f"{s}__{vtag}"
                        filt = [d for d in det_preds_real[mkey][k] if d["confidence"] >= thr]
                        d_counts.append(len(filt))
                        d_tops.append(max((d["confidence"] for d in filt), default=0.0))
                        rx_boxes = [p.box for p in rx_dets_by_key[k]]
                        for d in filt:
                            ov_tot += 1
                            if any(box_iou(d["box"], rb) >= 0.25 for rb in rx_boxes):
                                ov_hits += 1
                    real_summary_rows.append({
                        "method": mkey,
                        "view_type": vlabel,
                        "regime": reg_label,
                        "num_images": len(sets_sub),
                        "mean_dets_per_img": round(float(np.mean(d_counts)), 2),
                        "pct_imgs_with_det": round(100.0 * sum(1 for c in d_counts if c > 0) / max(len(sets_sub), 1), 1),
                        "mean_top_conf": round(float(np.mean(d_tops)), 4),
                        "rx_iou25_overlap_rate": round(ov_hits / max(ov_tot, 1), 4) if ov_tot > 0 else 0.0,
                        "mean_latency_ms": det_latency_real[mkey],
                    })

        # ------------------------------------------------------------------
        # Stage 3: Controlled 10-Camera 1D-Array Synthetic Spatiotemporal Suite
        # ------------------------------------------------------------------
        print("[MR-20B] Stage 3: Building 10-camera 1D-array synthetic spatiotemporal suite (4 cal + 4 eval) ...", flush=True)
        suite = build_synthetic_tracking_benchmark_suite(seed=args.seed)
        cal_seqs = [s for s in suite if s["split"] == "cal"]
        eval_seqs = [s for s in suite if s["split"] == "eval"]

        # Build per-frame detection streams for each representation (single C4, RX single, RX integral, MR-25 strict, MR-25 rescue)
        stream_dets: dict[tuple[str, str], list[list[EvaluationPrediction]]] = {}
        stream_extra_ms: dict[str, float] = {}

        t_rx_s = time.perf_counter()
        t_rx_i = 0.0
        t_mv_s = 0.0
        t_mv_r = 0.0
        tot_f = sum(s["num_frames"] for s in suite)

        for s in suite:
            sid = s["seq_id"]
            n_f = s["num_frames"]
            ref_idx = s["ref_idx"]
            K, M_est, alt = s["K"], s["M_est"], s["altitude_m"]

            s_single, s_rx_single, s_rx_int, s_mv_strict, s_mv_rescue = [], [], [], [], []
            for t in range(n_f):
                iid = f"{sid}_t{t:02d}"
                # Single reference view C4 detections
                s_single.append([
                    EvaluationPrediction(iid, list(p.box), float(p.confidence))
                    for p in s["per_view_det_by_frame"][t][ref_idx]
                ])
                # RX on single C4
                rx_s = compute_rx_anomaly_map(s["ref_single_frames"][t])
                ds, _ = rx_map_to_detections(rx_s, image_id=iid, chi2_threshold=16.27, min_area_px=16)
                s_rx_single.append(ds)
                # RX on AOS Integral
                ti0 = time.perf_counter()
                rx_i = compute_rx_anomaly_map(s["integral_frames"][t])
                di, _ = rx_map_to_detections(rx_i, image_id=iid, chi2_threshold=16.27, min_area_px=16)
                t_rx_i += time.perf_counter() - ti0
                s_rx_int.append(di)
                # MR-25 Strict geometric consensus (no single-view rescue)
                tm0 = time.perf_counter()
                fs = project_and_fuse_1d_array_frame(
                    s["per_view_det_by_frame"][t], K=K, extrinsics_m3x4=M_est, ref_idx=ref_idx,
                    altitude_m=alt, image_id=iid, use_rescue=False,
                )
                t_mv_s += time.perf_counter() - tm0
                s_mv_strict.append(fs)
                # MR-25 Consensus with high-confidence single-view rescue
                tr0 = time.perf_counter()
                fr = project_and_fuse_1d_array_frame(
                    s["per_view_det_by_frame"][t], K=K, extrinsics_m3x4=M_est, ref_idx=ref_idx,
                    altitude_m=alt, image_id=iid, use_rescue=True, rescue_conf=0.78,
                )
                t_mv_r += time.perf_counter() - tr0
                s_mv_rescue.append(fr)

            stream_dets[(sid, "single")] = s_single
            stream_dets[(sid, "rx_single")] = s_rx_single
            stream_dets[(sid, "rx_integral")] = s_rx_int
            stream_dets[(sid, "mv_strict")] = s_mv_strict
            stream_dets[(sid, "mv_rescue")] = s_mv_rescue

        rx_s_tot = (time.perf_counter() - t_rx_s) - t_rx_i - t_mv_s - t_mv_r
        stream_extra_ms["single"] = 0.0
        stream_extra_ms["rx_single"] = round(max(rx_s_tot, 0.0) * 1000.0 / tot_f, 2)
        stream_extra_ms["rx_integral"] = round(t_rx_i * 1000.0 / tot_f, 2)
        stream_extra_ms["mv_strict"] = round(t_mv_s * 1000.0 / tot_f, 2)
        stream_extra_ms["mv_rescue"] = round(t_mv_r * 1000.0 / tot_f, 2)

        # Extract real frozen DINOv3 ViT-S/16 crop embeddings for T6 (single & mv_rescue streams)
        print("[MR-20B] Extracting real frozen DINOv3 ViT-S/16 crop embeddings for T6 appearance tracking ...", flush=True)
        emb_subset = {k: v for k, v in stream_dets.items() if k[1] in ("single", "mv_rescue")}
        embs_map, dino_emb_ms = _extract_dinov3_crop_embeddings_for_suite(
            suite, emb_subset, device, cache_dir / "syn_dinov3_crop_embeddings.npz",
        )
        print(f"[MR-20B] Cached DINOv3 crop embeddings ({dino_emb_ms:.2f} ms/frame).", flush=True)

        # Define the 12 pipelines spanning RX baselines + T0..T6
        pipelines = [
            ("RX_Single_Kalman", "RX Single+KF", "rx_single", "T1_kalman_center"),
            ("RX_Integral_Kalman", "RX Integral+KF", "rx_integral", "T1_kalman_center"),
            ("T0_single", "T0 Single", "single", "T0_none"),
            ("T0_mv_strict", "T0 MV Strict", "mv_strict", "T0_none"),
            ("T0_mv_rescue", "T0 MV Rescue", "mv_rescue", "T0_none"),
            ("T1_single_kalman_center", "T1 Single+KF", "single", "T1_kalman_center"),
            ("T2_single_iou_gated", "T2 Single+IoU", "single", "T2_iou_gated"),
            ("T3_single_bytetrack", "T3 Single+Byte", "single", "T3_bytetrack_inspired"),
            ("T6_single_dinov3_app", "T6 Single+DINO", "single", "T6_dinov3_appearance"),
            ("T4_mv_strict_track", "T4 MV Strict+Trk", "mv_strict", "T3_bytetrack_inspired"),
            ("T5_mv_rescue_track", "T5 MV Rescue+Trk", "mv_rescue", "T3_bytetrack_inspired"),
            ("T6_mv_rescue_dinov3_app", "T6 MV+DINO App", "mv_rescue", "T6_dinov3_appearance"),
        ]

        syn_eval_rows: list[dict[str, Any]] = []
        cal_records: list[dict[str, Any]] = []
        qual_tracks_eval0: dict[str, list[list[TrackObservation]]] = {}
        qual_seq = eval_seqs[0]  # trk_eval_cross_occ65

        for fp_budget in (0.425, 0.30):
            for pname, slbl, sname, ttype in pipelines:
                cal_cfg = _calibrate_tracker_on_cal(
                    cal_seqs, stream_dets, sname, ttype, fp_budget=fp_budget,
                    embs_map=(embs_map if ttype == "T6_dinov3_appearance" else None),
                )
                extra_ms = stream_extra_ms[sname] + (dino_emb_ms if ttype == "T6_dinov3_appearance" else 0.0)
                ev_res, tr_by_seq = _eval_tracker_on_split(
                    eval_seqs, stream_dets, sname, ttype,
                    high_thr=cal_cfg["high_thr"], low_thr=0.14,
                    min_hits=cal_cfg["min_hits"], max_age=cal_cfg["max_age"],
                    embs_map=(embs_map if ttype == "T6_dinov3_appearance" else None),
                    extra_ms_per_frame=extra_ms,
                )
                row = {"pipeline": pname, "short_label": slbl, "stream": sname, "tracker_type": ttype, "fp_budget": fp_budget, **ev_res}
                syn_eval_rows.append(row)
                cal_records.append({"pipeline": pname, "fp_budget": fp_budget, **cal_cfg})
                if abs(fp_budget - 0.425) < 1e-6:
                    qual_tracks_eval0[pname] = tr_by_seq[qual_seq["seq_id"]]

        # Print concise held-out eval summary (budget=0.425)
        print("\n[MR-20B] Held-Out Eval Summary (Cal <= 0.425 FP/frame, Observed-Only vs. Extrapolated):", flush=True)
        for r in [x for x in syn_eval_rows if abs(x["fp_budget"] - 0.425) < 1e-6]:
            print(
                f"  {r['pipeline']:26s} | obsR25={r['obs_R25']:.4f} FP25={r['obs_FP25_frame']:.3f} "
                f"IDF1={r['obs_IDF1']:.4f} HOTA={r['obs_HOTA']:.4f} MOTA={r['obs_MOTA']:.4f} "
                f"IDSW={r['obs_IDSW']:2d} movR={r['obs_mov_R25']:.3f} statR={r['obs_stat_R25']:.3f} "
                f"empFP={r['empty_FP_frame']:.3f} | predR25={r['pred_R25']:.4f} predIDF1={r['pred_IDF1']:.4f}",
                flush=True,
            )

        # ------------------------------------------------------------------
        # Stage 4: Local Visualizations, 59-Sheet Workbook, Sanitized Exports & W&B
        # ------------------------------------------------------------------
        print("[MR-20B] Stage 4: Generating 8 visualizations, 59-sheet workbook, and sanitized exports ...", flush=True)
        vis_files = generate_visualizations(
            vis_dir=args.output_dir / "visualizations",
            real_vis_samples=real_vis_samples,
            real_summary_rows=real_summary_rows,
            real_per_set_rows=real_per_set_rows,
            syn_eval_rows=syn_eval_rows,
            syn_qual_seq=qual_seq,
            syn_qual_tracks=qual_tracks_eval0,
        )

        out_wb = args.output_dir / "LogXY_Benchmark_20261212_mr20b.xlsx"
        n_sheets = update_cumulative_workbook(args.base_workbook, out_wb, syn_eval_rows, real_summary_rows)
        print(f"[MR-20B] Workbook saved ({n_sheets} sheets): {out_wb.name}", flush=True)

        # Sanitized repo exports under docs/benchmarks/ (zero personal paths!)
        bench_dir = args.repo_root / "docs" / "benchmarks"
        bench_dir.mkdir(parents=True, exist_ok=True)

        def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
            if not rows:
                return
            cols = list(rows[0].keys())
            with path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(rows)

        _write_csv(bench_dir / "mr20b_synthetic_tracking_2026-12-12.csv", syn_eval_rows)
        _write_csv(bench_dir / "mr20b_real_set20_rx_rgb_2026-12-12.csv", real_summary_rows)
        _write_csv(bench_dir / "mr20b_real_set20_per_set_2026-12-12.csv", real_per_set_rows)

        summary_payload = {
            "experiment": "MR-20B_through_foliage_tracking",
            "date": "2026-12-12",
            "paper_doi": "10.34133/2022/9812765",
            "zenodo_record": "5680949",
            "dataset_audit": {k: v for k, v in audit.items() if k != "sets"},
            "rgb_checkpoints_sha256_prefix": {k: v[:16] for k, v in ckpt_hashes.items()},
            "rgb_dino_unet_available": False,
            "dinov3_crop_embedding_ms_per_frame": dino_emb_ms,
            "calibration_records": cal_records,
            "real_summary_rows": real_summary_rows,
            "synthetic_eval_rows": syn_eval_rows,
            "visualizations_generated": vis_files,
            "workbook_sheets": n_sheets,
            "wandb_run_id": tracker.run_id,
            "wandb_run_url": tracker.run_url,
        }
        (bench_dir / "mr20b_summary_2026-12-12.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
        (args.output_dir / "mr20b_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

        # Online W&B aggregate-only tables + native bar charts + summary
        b425 = [r for r in syn_eval_rows if abs(r["fp_budget"] - 0.425) < 1e-6]
        t_syn = tracker.log_table(
            "mr20b/synthetic_tracking_eval_0425",
            columns=["pipeline", "obs_R25", "obs_FP25_frame", "obs_IDF1", "obs_HOTA", "obs_MOTA", "obs_IDSW", "obs_mov_R25", "obs_stat_R25", "empty_FP_frame", "pred_R25", "pred_IDF1", "runtime_ms_frame"],
            rows=[[r["short_label"], r["obs_R25"], r["obs_FP25_frame"], r["obs_IDF1"], r["obs_HOTA"], r["obs_MOTA"], r["obs_IDSW"], r["obs_mov_R25"], r["obs_stat_R25"], r["empty_FP_frame"], r["pred_R25"], r["pred_IDF1"], r["runtime_ms_frame"]] for r in b425],
        )
        tracker.log_native_bar("mr20b/chart_obs_R25_eval", t_syn, label="pipeline", value="obs_R25", title="MR-20B Held-Out Eval: Observed Recall@IoU25 (Cal<=0.425)")
        tracker.log_native_bar("mr20b/chart_obs_IDF1_eval", t_syn, label="pipeline", value="obs_IDF1", title="MR-20B Held-Out Eval: Observed IDF1 (Cal<=0.425)")
        tracker.log_native_bar("mr20b/chart_obs_HOTA_eval", t_syn, label="pipeline", value="obs_HOTA", title="MR-20B Held-Out Eval: Observed HOTA (Cal<=0.425)")
        tracker.log_native_bar("mr20b/chart_empty_FP_eval", t_syn, label="pipeline", value="empty_FP_frame", title="MR-20B Held-Out Eval: Empty-Scene FP/Frame")

        real_all = [r for r in real_summary_rows if r["regime"] == "all_20_sets" and r["view_type"] in ("single_C4", "integral")]
        t_real = tracker.log_table(
            "mr20b/real_set20_rx_vs_rgb",
            columns=["label", "method", "view_type", "mean_dets_per_img", "pct_imgs_with_det", "rx_iou25_overlap_rate", "mean_latency_ms"],
            rows=[[f"{r['method']}_{r['view_type']}", r["method"], r["view_type"], r["mean_dets_per_img"], r["pct_imgs_with_det"], r["rx_iou25_overlap_rate"], r["mean_latency_ms"]] for r in real_all],
        )
        tracker.log_native_bar("mr20b/chart_real_set20_alerts", t_real, label="label", value="mean_dets_per_img", title="MR-20B Real SET1–SET20: Mean Alerts/Image (RX vs. Supervised RGB)")

        by_p = {r["pipeline"]: r for r in b425}
        tracker.update_summary({
            "mr20b_real_sets": audit["num_sets"],
            "mr20b_real_images": audit["total_images"],
            "mr20b_t0_single_obs_R25": by_p["T0_single"]["obs_R25"],
            "mr20b_t0_mv_rescue_obs_R25": by_p["T0_mv_rescue"]["obs_R25"],
            "mr20b_t5_mv_rescue_track_obs_R25": by_p["T5_mv_rescue_track"]["obs_R25"],
            "mr20b_t5_mv_rescue_track_obs_IDF1": by_p["T5_mv_rescue_track"]["obs_IDF1"],
            "mr20b_t6_mv_dinov3_obs_R25": by_p["T6_mv_rescue_dinov3_app"]["obs_R25"],
            "mr20b_t6_mv_dinov3_obs_IDF1": by_p["T6_mv_rescue_dinov3_app"]["obs_IDF1"],
            "mr20b_t6_mv_dinov3_obs_HOTA": by_p["T6_mv_rescue_dinov3_app"]["obs_HOTA"],
            "mr20b_t6_mv_dinov3_obs_IDSW": by_p["T6_mv_rescue_dinov3_app"]["obs_IDSW"],
            "mr20b_rx_integral_obs_IDF1": by_p["RX_Integral_Kalman"]["obs_IDF1"],
            "mr20b_rx_integral_empty_FP": by_p["RX_Integral_Kalman"]["empty_FP_frame"],
            "mr20b_workbook_sheets": n_sheets,
        })
        print(f"[MR-20B] Complete! W&B run: {tracker.run_id} ({tracker.run_url})", flush=True)
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
