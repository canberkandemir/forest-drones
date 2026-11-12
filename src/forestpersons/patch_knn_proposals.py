"""Deterministic proposalization of cached patch-kNN anomaly maps."""
from __future__ import annotations
import numpy as np
from .detection import box_iou
from .dinov3_detector import PATCH_SIZE, PreprocessInfo

def connected_components(mask: np.ndarray) -> list[np.ndarray]:
    mask=np.asarray(mask,dtype=bool); seen=np.zeros_like(mask,dtype=bool); out=[]; h,w=mask.shape
    for y,x in zip(*np.where(mask)):
        if seen[y,x]: continue
        stack=[(int(y),int(x))]; seen[y,x]=True; cells=[]
        while stack:
            cy,cx=stack.pop(); cells.append((cy,cx))
            for dy in (-1,0,1):
                for dx in (-1,0,1):
                    ny,nx=cy+dy,cx+dx
                    if (dy or dx) and 0<=ny<h and 0<=nx<w and mask[ny,nx] and not seen[ny,nx]: seen[ny,nx]=True; stack.append((ny,nx))
        out.append(np.asarray(cells,dtype=np.int32))
    return out

def patch_scores_to_proposals(scores: np.ndarray, info: PreprocessInfo, threshold: float, min_component_patches: int=1, nms_threshold: float=.5, max_proposals: int=100) -> list[dict[str,object]]:
    scores=np.asarray(scores,dtype=np.float32)
    if scores.shape != (info.grid_height,info.grid_width): raise ValueError(f"score grid {scores.shape} != {(info.grid_height,info.grid_width)}")
    proposals=[]
    for cells in connected_components(scores>=float(threshold)):
        if len(cells)<min_component_patches: continue
        y1=int(cells[:,0].min())*PATCH_SIZE; x1=int(cells[:,1].min())*PATCH_SIZE; y2=min(info.resized_height,(int(cells[:,0].max())+1)*PATCH_SIZE); x2=min(info.resized_width,(int(cells[:,1].max())+1)*PATCH_SIZE)
        proposals.append({"box":[x1/info.scale_x,y1/info.scale,x2/info.scale_x,y2/info.scale],"confidence":float(scores[cells[:,0],cells[:,1]].max()),"patch_count":int(len(cells))})
    proposals.sort(key=lambda p:-float(p["confidence"])); kept=[]
    for p in proposals[:max_proposals]:
        if all(box_iou(p["box"],q["box"])<nms_threshold for q in kept): kept.append(p)
    return kept
