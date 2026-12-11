"""WiSARD dataset manifest adapter, integrity checks, and RGB-thermal alignment audit.

Supports direct read-only inspection of the official ``WiSARD_Multi_Modal_Sample.zip``
archive (avoiding duplicate disk extraction) as well as extracted multi-flight
``WiSARDv1`` directory trees.

Design principles:
- Never assume temporal synchronization implies pixel-level spatial registration.
- Never use ground-truth bounding boxes to estimate a transform and then claim
  independent alignment validation.  Label-free registration evaluators consume
  image pixels only; any static-rig affine diagnostic fitted to matched boxes is
  explicitly labeled as a post-hoc geometric upper-bound / sync-jitter diagnostic.
- Integrate with :mod:`forestpersons.rgb_thermal_feasibility` so unregistered
  pairs cannot silently pass coordinate-level fusion gates and flight groups
  cannot leak across train/calibration/val/test splits.
"""

from __future__ import annotations

import hashlib
import io
import math
import re
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from forestpersons import rgb_thermal_feasibility as rtf
from forestpersons import rgbt_registration as reg

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
AUXILIARY_TXT_NAMES = {"count.txt", "classes.txt", "readme.txt", "license.txt"}
FRAME_SUFFIX_RE = re.compile(r"^(?P<prefix>.+?)_(?P<frame>\d+)$")


@dataclass(frozen=True)
class YoloBox:
    class_id: int
    cx: float
    cy: float
    w: float
    h: float

    def is_valid(self, tol: float = 1e-4) -> bool:
        if self.w <= 0.0 or self.h <= 0.0:
            return False
        if not all(math.isfinite(v) for v in (self.cx, self.cy, self.w, self.h)):
            return False
        return (
            self.cx - self.w / 2.0 >= -tol
            and self.cy - self.h / 2.0 >= -tol
            and self.cx + self.w / 2.0 <= 1.0 + tol
            and self.cy + self.h / 2.0 <= 1.0 + tol
        )

    def to_xyxy_norm(self) -> tuple[float, float, float, float]:
        return (
            self.cx - self.w / 2.0,
            self.cy - self.h / 2.0,
            self.cx + self.w / 2.0,
            self.cy + self.h / 2.0,
        )

    def to_xywh_px(self, width: int, height: int) -> list[float]:
        x1 = (self.cx - self.w / 2.0) * width
        y1 = (self.cy - self.h / 2.0) * height
        return [x1, y1, self.w * width, self.h * height]


@dataclass(frozen=True)
class WisardPairRecord:
    pair_id: str
    flight_id: str
    pair_index: int
    rgb_path: str
    thermal_path: str
    rgb_label_path: str | None
    thermal_label_path: str | None
    rgb_frame_id: int
    thermal_frame_id: int
    frame_index_offset: int
    split: str = "sample_audit_only"
    group_id: str = ""

    def to_manifest_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if not payload["group_id"]:
            payload["group_id"] = self.flight_id
        return payload


def parse_yolo_label_text(text: str) -> tuple[list[YoloBox], int, int]:
    """Parse YOLO normalized box text.

    Returns ``(boxes, malformed_lines, out_of_bounds_boxes)``.
    """

    boxes: list[YoloBox] = []
    malformed = 0
    oob = 0
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            malformed += 1
            continue
        try:
            box = YoloBox(
                class_id=int(parts[0]),
                cx=float(parts[1]),
                cy=float(parts[2]),
                w=float(parts[3]),
                h=float(parts[4]),
            )
        except ValueError:
            malformed += 1
            continue
        if not box.is_valid():
            oob += 1
        boxes.append(box)
    return boxes, malformed, oob


def box_iou_norm(a: YoloBox, b: YoloBox) -> float:
    ax1, ay1, ax2, ay2 = a.to_xyxy_norm()
    bx1, by1, bx2, by2 = b.to_xyxy_norm()
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = a.w * a.h + b.w * b.h - inter
    return float(inter / union) if union > 0.0 else 0.0


def box_iou_xywh(a: Iterable[float], b: Iterable[float]) -> float:
    ax, ay, aw, ah = map(float, a)
    bx, by, bw, bh = map(float, b)
    if aw <= 0.0 or ah <= 0.0 or bw <= 0.0 or bh <= 0.0:
        return 0.0
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0.0 else 0.0


def parse_frame_id(path_str: str) -> int:
    stem = Path(path_str).stem
    match = FRAME_SUFFIX_RE.match(stem)
    if not match:
        raise ValueError(f"Could not parse trailing numeric frame ID from {path_str!r}")
    return int(match.group("frame"))


def infer_flight_id(rgb_dir_name: str, thermal_dir_name: str) -> str:
    """Derive a stable flight identifier from paired VIS/IR folder names.

    Example: ``210417_MtErie_Enterprise_VIS_0003`` + ``210417_MtErie_Enterprise_IR_0004``
    -> ``210417_MtErie_Enterprise``.
    """

    rgb_tokens = Path(rgb_dir_name).name.split("_")
    ir_tokens = Path(thermal_dir_name).name.split("_")
    common: list[str] = []
    for a, b in zip(rgb_tokens, ir_tokens):
        if a == b:
            common.append(a)
        else:
            break
    if common:
        return "_".join(common)
    return Path(rgb_dir_name).name


def compute_dhash(image: Image.Image, hash_size: int = 8) -> np.ndarray:
    """Compute a 64-bit horizontal-gradient perceptual hash."""

    gray = np.asarray(
        image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR),
        dtype=np.int16,
    )
    return (gray[:, 1:] > gray[:, :-1]).ravel()


class WisardArchiveReader:
    """Uniform read-only accessor for either a WiSARD `.zip` archive or directory."""

    def __init__(self, source: str | Path) -> None:
        self.source = Path(source)
        self._zf: zipfile.ZipFile | None = None
        if self.source.is_file() and self.source.suffix.lower() == ".zip":
            self.is_zip = True
            self._zf = zipfile.ZipFile(self.source, "r")
        elif self.source.is_dir():
            self.is_zip = False
        else:
            raise FileNotFoundError(f"WiSARD source must be a .zip file or directory: {self.source}")

    def close(self) -> None:
        if self._zf is not None:
            self._zf.close()
            self._zf = None

    def __enter__(self) -> "WisardArchiveReader":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def list_files(self) -> list[str]:
        if self._zf is not None:
            out: list[str] = []
            for info in self._zf.infolist():
                if info.is_dir():
                    continue
                p = Path(info.filename)
                if "__MACOSX" in p.parts or p.name == ".DS_Store":
                    continue
                out.append(info.filename)
            return sorted(out)
        out = []
        for p in sorted(self.source.rglob("*")):
            if p.is_file() and "__MACOSX" not in p.parts and p.name != ".DS_Store":
                out.append(p.relative_to(self.source).as_posix())
        return out

    def read_bytes(self, rel_path: str) -> bytes:
        if self._zf is not None:
            return self._zf.read(rel_path)
        return (self.source / rel_path).read_bytes()

    def read_text(self, rel_path: str) -> str:
        return self.read_bytes(rel_path).decode("utf-8", errors="replace")

    def open_image(self, rel_path: str) -> Image.Image:
        data = self.read_bytes(rel_path)
        im = Image.open(io.BytesIO(data))
        im.load()
        return im


def discover_paired_modality_dirs(file_list: Iterable[str]) -> tuple[str, str]:
    """Identify one VIS (RGB) directory and one IR (thermal) directory from paths."""

    dirs_with_images: set[str] = set()
    for rel in file_list:
        p = Path(rel)
        if p.suffix.lower() in IMAGE_EXTENSIONS:
            dirs_with_images.add(p.parent.as_posix())
    vis_dirs = sorted(d for d in dirs_with_images if re.search(r"(^|[/_-])(vis|rgb)([/_-]|$)", d, re.I))
    ir_dirs = sorted(d for d in dirs_with_images if re.search(r"(^|[/_-])(ir|thermal|lwir)([/_-]|$)", d, re.I))
    if len(vis_dirs) != 1 or len(ir_dirs) != 1:
        raise ValueError(
            f"Expected exactly 1 VIS and 1 IR image directory in single-flight source, "
            f"found VIS={vis_dirs}, IR={ir_dirs}"
        )
    return vis_dirs[0], ir_dirs[0]


def build_single_flight_pair_manifest(
    reader: WisardArchiveReader,
    *,
    split: str = "sample_audit_only",
    pairing_mode: str = "synchronized_order",
) -> tuple[list[WisardPairRecord], dict[str, Any]]:
    """Build a validated pair manifest for a single synchronized WiSARD flight.

    ``pairing_mode``:
    - ``"synchronized_order"`` (default): pairs sorted VIS and IR frames by
      synchronized sequence position (capturing 0-based vs. 1-based frame-ID
      indexing offsets explicitly in ``frame_index_offset``).
    - ``"exact_frame_id"``: pairs only frames sharing the exact integer suffix
      (useful for diagnostic comparison against synchronized order).
    """

    files = reader.list_files()
    file_set = set(files)
    vis_dir, ir_dir = discover_paired_modality_dirs(files)
    flight_id = infer_flight_id(vis_dir, ir_dir)

    vis_imgs = sorted(
        f for f in files if Path(f).parent.as_posix() == vis_dir and Path(f).suffix.lower() in IMAGE_EXTENSIONS
    )
    ir_imgs = sorted(
        f for f in files if Path(f).parent.as_posix() == ir_dir and Path(f).suffix.lower() in IMAGE_EXTENSIONS
    )
    vis_by_fid = {parse_frame_id(f): f for f in vis_imgs}
    ir_by_fid = {parse_frame_id(f): f for f in ir_imgs}

    def label_for(img_path: str) -> str | None:
        cand = str(Path(img_path).with_suffix(".txt"))
        return cand if cand in file_set else None

    records: list[WisardPairRecord] = []
    if pairing_mode == "synchronized_order":
        if len(vis_imgs) != len(ir_imgs):
            raise ValueError(
                f"Cannot pair by synchronized_order with unequal stream lengths: "
                f"VIS={len(vis_imgs)}, IR={len(ir_imgs)}"
            )
        offsets = set()
        for idx, (vis_p, ir_p) in enumerate(zip(vis_imgs, ir_imgs)):
            vfid = parse_frame_id(vis_p)
            ifid = parse_frame_id(ir_p)
            offset = vfid - ifid
            offsets.add(offset)
            records.append(
                WisardPairRecord(
                    pair_id=f"{flight_id}_pair_{idx:05d}",
                    flight_id=flight_id,
                    pair_index=idx,
                    rgb_path=vis_p,
                    thermal_path=ir_p,
                    rgb_label_path=label_for(vis_p),
                    thermal_label_path=label_for(ir_p),
                    rgb_frame_id=vfid,
                    thermal_frame_id=ifid,
                    frame_index_offset=offset,
                    split=split,
                    group_id=flight_id,
                )
            )
        index_offsets = sorted(offsets)
    elif pairing_mode == "exact_frame_id":
        common_fids = sorted(set(vis_by_fid) & set(ir_by_fid))
        for idx, fid in enumerate(common_fids):
            vis_p = vis_by_fid[fid]
            ir_p = ir_by_fid[fid]
            records.append(
                WisardPairRecord(
                    pair_id=f"{flight_id}_fid_{fid:08d}",
                    flight_id=flight_id,
                    pair_index=idx,
                    rgb_path=vis_p,
                    thermal_path=ir_p,
                    rgb_label_path=label_for(vis_p),
                    thermal_label_path=label_for(ir_p),
                    rgb_frame_id=fid,
                    thermal_frame_id=fid,
                    frame_index_offset=0,
                    split=split,
                    group_id=flight_id,
                )
            )
        index_offsets = [0]
    else:
        raise ValueError(f"Unsupported pairing_mode: {pairing_mode}")

    # Validate pair manifest integrity using the repository's canonical feasibility gate
    manifest_dicts = [r.to_manifest_dict() for r in records]
    split_counts = rtf.validate_pair_manifest(manifest_dicts)

    aux_files = sorted(
        f for f in files if Path(f).name.lower() in AUXILIARY_TXT_NAMES or Path(f).suffix.lower() in {".yaml", ".yml", ".json", ".csv"}
    )
    meta = {
        "flight_id": flight_id,
        "vis_dir": vis_dir,
        "ir_dir": ir_dir,
        "vis_image_count": len(vis_imgs),
        "ir_image_count": len(ir_imgs),
        "vis_frame_id_range": [min(vis_by_fid), max(vis_by_fid)] if vis_by_fid else [],
        "ir_frame_id_range": [min(ir_by_fid), max(ir_by_fid)] if ir_by_fid else [],
        "common_exact_frame_ids": len(set(vis_by_fid) & set(ir_by_fid)),
        "vis_only_frame_ids": sorted(set(vis_by_fid) - set(ir_by_fid)),
        "ir_only_frame_ids": sorted(set(ir_by_fid) - set(vis_by_fid)),
        "pairing_mode": pairing_mode,
        "observed_frame_index_offsets": index_offsets,
        "paired_count": len(records),
        "split_counts": split_counts,
        "auxiliary_and_metadata_files": aux_files,
    }
    return records, meta


def match_cross_modal_boxes_diagnostic(
    vis_boxes: list[YoloBox],
    ir_boxes: list[YoloBox],
    *,
    approx_sx: float = 1.55,
    approx_sy: float = 1.10,
    max_norm_cost: float = 0.25,
) -> list[tuple[int, int, float]]:
    """Pair corresponding person annotations across VIS and IR for alignment auditing.

    Uses rough centered FoV rescaling solely to establish person identity correspondence
    when computing raw displacement, IoU, and scale ratios.  Never used to estimate a
    label-free image registration transform.
    """

    if not vis_boxes or not ir_boxes:
        return []
    vc = np.array([[b.cx, b.cy] for b in vis_boxes], dtype=np.float64)
    ic = np.array([[b.cx, b.cy] for b in ir_boxes], dtype=np.float64)
    vc_scaled = np.column_stack([(vc[:, 0] - 0.5) * approx_sx + 0.5, (vc[:, 1] - 0.5) * approx_sy + 0.5])
    cost = np.linalg.norm(vc_scaled[:, None, :] - ic[None, :, :], axis=2)
    ri, ci = linear_sum_assignment(cost)
    matches: list[tuple[int, int, float]] = []
    for r, c in zip(ri, ci):
        if float(cost[r, c]) <= max_norm_cost:
            matches.append((int(r), int(c), float(cost[r, c])))
    return matches


def scale_translation_matrix(
    sx: float,
    sy: float,
    dx: float,
    dy: float,
    *,
    cx: float,
    cy: float,
) -> np.ndarray:
    """Return 3x3 homogeneous matrix scaling around ``(cx, cy)`` then translating by ``(dx, dy)``."""

    return np.array(
        [
            [sx, 0.0, dx + (1.0 - sx) * cx],
            [0.0, sy, dy + (1.0 - sy) * cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def label_free_multiscale_content_registration(
    moving_rgb: np.ndarray,
    fixed_ir: np.ndarray,
    *,
    sx_grid: Iterable[float] = (1.0, 1.2, 1.4, 1.55, 1.7),
    sy_grid: Iterable[float] = (1.0, 1.1, 1.25),
    shift_grid: Iterable[int] = (-40, -20, 0, 20, 40),
    refine_step: int = 8,
) -> reg.RegistrationResult:
    """Strictly label-free coarse-to-fine scale+translation probe using image pixels only.

    Input ``moving_rgb`` must already be resized to ``fixed_ir.shape[:2]``.  Optimizes
    :func:`forestpersons.rgbt_registration.content_score` (NMI + edge-NCC) without
    ever reading bounding boxes or annotations.
    """

    h, w = fixed_ir.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    before = reg.content_score(fixed_ir, moving_rgb)
    # Coarse search on 2x downsampled images for bounded runtime
    small_h, small_w = max(64, h // 2), max(64, w // 2)
    fixed_s = ndimage.zoom(reg.grayscale(fixed_ir), (small_h / h, small_w / w), order=1)
    moving_s = ndimage.zoom(reg.grayscale(moving_rgb), (small_h / h, small_w / w), order=1)
    best = (-np.inf, 1.0, 1.0, 0.0, 0.0)
    for sx in sx_grid:
        for sy in sy_grid:
            for dy in shift_grid:
                for dx in shift_grid:
                    mat_s = scale_translation_matrix(
                        float(sx),
                        float(sy),
                        float(dx) * (small_w / w),
                        float(dy) * (small_h / h),
                        cx=small_w / 2.0,
                        cy=small_h / 2.0,
                    )
                    warped_s, valid_s = reg.warp_global(moving_s, mat_s, (small_h, small_w))
                    if float(valid_s.mean()) < 0.35:
                        continue
                    score = reg.content_score(fixed_s, warped_s, valid_s)
                    if np.isfinite(score) and score > best[0]:
                        best = (float(score), float(sx), float(sy), float(dx), float(dy))

    _, best_sx, best_sy, best_dx, best_dy = best
    # Full-res local refinement around best coarse candidate
    best_full = (-np.inf, best_sx, best_sy, best_dx, best_dy)
    for dsx in (-0.075, 0.0, 0.075):
        for dsy in (-0.05, 0.0, 0.05):
            sx = max(0.8, best_sx + dsx)
            sy = max(0.8, best_sy + dsy)
            for ddy in (-refine_step, 0, refine_step):
                for ddx in (-refine_step, 0, refine_step):
                    dx, dy = best_dx + ddx, best_dy + ddy
                    mat = scale_translation_matrix(sx, sy, dx, dy, cx=cx, cy=cy)
                    warped, valid = reg.warp_global(moving_rgb, mat, (h, w))
                    if float(valid.mean()) < 0.35:
                        continue
                    score = reg.content_score(fixed_ir, warped, valid)
                    if np.isfinite(score) and score > best_full[0]:
                        best_full = (float(score), sx, sy, dx, dy)

    after, sx, sy, dx, dy = best_full
    matrix = scale_translation_matrix(sx, sy, dx, dy, cx=cx, cy=cy)
    success = bool(np.isfinite(after) and after > before)
    reason = "" if success else "content score did not improve"
    return reg.RegistrationResult(
        method="label_free_multiscale_nmi_edge",
        success=success,
        matrix=matrix,
        reason=reason,
        content_score_before=float(before),
        content_score_after=float(after) if np.isfinite(after) else None,
    )


def build_wisard_feasibility_record(
    *,
    pair_count: int,
    raw_median_iou: float,
    raw_median_center_disp_ir_px: float,
    has_calibration_metadata: bool,
    sync_jitter_r: float | None = None,
) -> dict[str, Any]:
    """Construct and validate the canonical ``rgb_thermal_feasibility`` record for WiSARD Stage W0."""

    record: dict[str, Any] = {
        "name": "WiSARD_Multi_Modal_Sample_MtErie_Enterprise",
        "pairing_status": "verified_paired_unregistered",
        "local_available": True,
        "modalities": ["rgb", "thermal"],
        "pair_count": int(pair_count),
        "common_coordinate_frame": False,
        "has_calibration_metadata": bool(has_calibration_metadata),
        "registration_evidence": (
            f"Stage W0 audit: raw normalized median IoU={raw_median_iou:.4f}, "
            f"raw median center shift={raw_median_center_disp_ir_px:.2f} IR px (640x512), "
            f"VIS 3840x2160 (16:9) vs IR 640x512 (5:4) FoV mismatch (~1.55x H / ~1.08x V), "
            f"motion-speed vs static-rig residual correlation r={sync_jitter_r:.4f} "
            if sync_jitter_r is not None
            else f"Stage W0 audit: raw median IoU={raw_median_iou:.4f}, shift={raw_median_center_disp_ir_px:.2f} IR px"
        ),
    }
    rtf.validate_dataset_record(record)
    return record


def assign_flight_disjoint_splits(
    flights: Iterable[Mapping[str, Any]],
    *,
    train_frac: float = 0.50,
    cal_frac: float = 0.15,
    val_frac: float = 0.15,
    test_frac: float = 0.20,
    seed: int = 20261211,
) -> dict[str, str]:
    """Deterministically assign whole flights to disjoint train/calibration/val/test_locked splits.

    Requires at least 4 distinct flights (so a single-flight sample is explicitly
    rejected).  Each flight appears in exactly one split.
    """

    flight_list = list(flights)
    flight_ids = [str(f["flight_id"]) for f in flight_list]
    if len(set(flight_ids)) != len(flight_ids):
        raise ValueError("Duplicate flight_id in flights list")
    if len(flight_list) < 4:
        raise ValueError(
            f"Flight-disjoint train/cal/val/test splitting requires at least 4 distinct flights; "
            f"got {len(flight_list)}. A single flight cannot form a generalization benchmark."
        )
    total_frac = train_frac + cal_frac + val_frac + test_frac
    if abs(total_frac - 1.0) > 1e-6:
        raise ValueError(f"Split fractions must sum to 1.0, got {total_frac}")

    # Sort deterministically by (stratum, -image_count, flight_id) then distribute in blocks
    rng = np.random.default_rng(seed)
    by_stratum: dict[str, list[dict[str, Any]]] = {}
    for item in flight_list:
        stratum = str(item.get("stratum", "default"))
        by_stratum.setdefault(stratum, []).append(dict(item))

    ordered: list[dict[str, Any]] = []
    for stratum in sorted(by_stratum):
        group = sorted(by_stratum[stratum], key=lambda x: str(x["flight_id"]))
        perm = rng.permutation(len(group))
        ordered.extend(group[int(i)] for i in perm)

    n = len(ordered)
    n_test = max(1, int(round(n * test_frac)))
    n_val = max(1, int(round(n * val_frac)))
    n_cal = max(1, int(round(n * cal_frac)))
    n_train = n - n_test - n_val - n_cal
    if n_train < 1:
        n_train = 1
        while n_train + n_cal + n_val + n_test > n:
            if n_test > 1:
                n_test -= 1
            elif n_val > 1:
                n_val -= 1
            elif n_cal > 1:
                n_cal -= 1

    assignments: dict[str, str] = {}
    split_labels = (
        ["train"] * n_train
        + ["calibration"] * n_cal
        + ["val"] * n_val
        + ["test_locked"] * n_test
    )
    for item, sp in zip(ordered, split_labels):
        assignments[str(item["flight_id"])] = sp
    return assignments


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
