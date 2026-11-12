"""Run the bounded ForestPersons masked-background EfficientAD-S adaptation.

This is not standard EfficientAD: training images are annotation-excluded
background crops sampled from ForestPersons. The Anomalib EfficientAD-S model,
teacher/student/autoencoder losses, ImageNette penalty, optimizer, and map
normalization are retained.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.transforms.functional import pil_to_tensor

from forestpersons import ForestPersonsDataset
from forestpersons.efficientad_masked import (
    PATCH_SIZE,
    annotations_to_ground_truth,
    binary_classification_metrics,
    dilate_boxes,
    labels_from_ground_truth,
    patch_mean_scores,
    resize_to_patch_grid,
    sample_background_crop,
    split_selected_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["prepare", "smoke", "train", "evaluate"], required=True)
    parser.add_argument("--root", type=Path, default=Path("/Users/canberk/Desktop/LogXY/data"))
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--imagenette-root", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    parser.add_argument("--seed", type=int, default=20261031)
    parser.add_argument("--source-images", type=int, default=300)
    parser.add_argument("--source-short-side", type=int, default=672)
    parser.add_argument("--input-size", type=int, default=256)
    parser.add_argument("--margin", type=float, default=32.0)
    parser.add_argument("--min-crop", type=int, default=128)
    parser.add_argument("--max-crop", type=int, default=336)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-val-images", type=int)
    return parser.parse_args()


def read_manifest(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data["images"] if isinstance(data, dict) else data)


def tensor_from_pil(image: Image.Image, size: int | None = None) -> torch.Tensor:
    if size is not None:
        image = image.resize((size, size), Image.Resampling.BILINEAR)
    return pil_to_tensor(image.convert("RGB")).float().div_(255.0)


class CropDataset(Dataset[torch.Tensor]):
    def __init__(self, records: list[dict[str, Any]], input_size: int) -> None:
        self.records = records
        self.input_size = input_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> torch.Tensor:
        record = self.records[index]
        with Image.open(record["image_path"]) as source:
            resized = source.convert("RGB").resize(
                (record["resized_width"], record["resized_height"]),
                Image.Resampling.BICUBIC,
            )
            crop = resized.crop(tuple(record["crop_xyxy"]))
        return tensor_from_pil(crop, self.input_size)


def build_crop_manifest(args: argparse.Namespace) -> dict[str, Any]:
    dataset = ForestPersonsDataset(args.root, split="train")
    by_id = {str(sample.image_id): sample for sample in dataset.samples}
    requested = sorted(read_manifest(args.train_manifest), key=lambda item: str(item["file_name"]))
    rng = random.Random(args.seed)
    rng.shuffle(requested)
    records: list[dict[str, Any]] = []
    rejected = 0
    for item in requested:
        sample = by_id.get(str(item["image_id"]))
        if sample is None or sample.file_name != item["file_name"]:
            raise RuntimeError(f"image_id/file_name mismatch: {item}")
        if not sample.image_path.is_file():
            raise FileNotFoundError(sample.image_path)
        with Image.open(sample.image_path) as image:
            _, info = resize_to_patch_grid(image.convert("RGB"), short_side=args.source_short_side)
        ground_truth = annotations_to_ground_truth(sample.annotations)
        excluded = dilate_boxes(
            [gt["box"] for gt in ground_truth],
            info.scale_x,
            info.scale_y,
            info.resized_width,
            info.resized_height,
            args.margin,
        )
        crop = sample_background_crop(
            info.resized_width,
            info.resized_height,
            excluded,
            rng,
            min_size=args.min_crop,
            max_size=args.max_crop,
        )
        if crop is None:
            rejected += 1
            continue
        records.append(
            {
                "image_id": sample.image_id,
                "file_name": sample.file_name,
                "folder": item.get("folder", Path(sample.file_name).parent.as_posix()),
                "image_path": str(sample.image_path),
                "resized_width": info.resized_width,
                "resized_height": info.resized_height,
                "scale_x": info.scale_x,
                "scale_y": info.scale_y,
                "crop_xyxy": crop.as_list(),
                "excluded_boxes": excluded,
                "annotation_count": len(ground_truth),
            }
        )
        if len(records) == args.source_images:
            break
    if len(records) != args.source_images:
        raise RuntimeError(f"Only {len(records)} valid crops found; required {args.source_images}")
    train, calibration = split_selected_records(records, calibration_fraction=0.2, seed=args.seed)
    if not train or not calibration:
        raise RuntimeError("Train-derived crop split is empty")
    train_names = {item["file_name"] for item in train}
    calibration_names = {item["file_name"] for item in calibration}
    if train_names & calibration_names:
        raise RuntimeError("Crop train/calibration leakage")
    result = {
        "protocol": "masked-background EfficientAD adaptation",
        "seed": args.seed,
        "source_manifest": str(args.train_manifest),
        "source_short_side": args.source_short_side,
        "margin_resized_pixels": args.margin,
        "minimum_crop_size": args.min_crop,
        "maximum_crop_size": args.max_crop,
        "requested_images": args.source_images,
        "rejected_before_completion": rejected,
        "train": train,
        "calibration": calibration,
        "residual_risk": "Unannotated or severely occluded people may remain outside annotated boxes.",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "crop_manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def load_crop_manifest(output_dir: Path) -> dict[str, Any]:
    return json.loads((output_dir / "crop_manifest.json").read_text(encoding="utf-8"))


def make_model(teacher_path: Path, device: torch.device) -> torch.nn.Module:
    from anomalib.models.image.efficient_ad.torch_model import EfficientAdModel, EfficientAdModelSize

    model = EfficientAdModel(
        teacher_out_channels=384,
        model_size=EfficientAdModelSize.S,
        padding=False,
        pad_maps=True,
    )
    state = torch.load(teacher_path, map_location="cpu", weights_only=True)
    model.teacher.load_state_dict(state, strict=True)
    model.teacher.requires_grad_(False).eval()
    return model.to(device)


@torch.no_grad()
def set_teacher_stats(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> None:
    total = torch.zeros(384, device=device)
    total_sq = torch.zeros(384, device=device)
    count = 0
    model.teacher.eval()
    for batch in loader:
        output = model.teacher(batch.to(device))
        total += output.sum(dim=(0, 2, 3))
        total_sq += output.square().sum(dim=(0, 2, 3))
        count += output.shape[0] * output.shape[2] * output.shape[3]
    mean = total / count
    variance = (total_sq / count - mean.square()).clamp_min(1e-12)
    model.mean_std["mean"].data.copy_(mean[None, :, None, None])
    model.mean_std["std"].data.copy_(variance.sqrt()[None, :, None, None])


def make_imagenette_loader(root: Path, input_size: int, seed: int) -> DataLoader:
    transform = transforms.Compose(
        [
            transforms.Resize((input_size * 2, input_size * 2)),
            transforms.RandomGrayscale(p=0.3),
            transforms.CenterCrop((input_size, input_size)),
            transforms.ToTensor(),
        ]
    )
    dataset = ImageFolder(root, transform=transform)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=1, shuffle=True, generator=generator, num_workers=0)


def device_peak_bytes(device: torch.device) -> int | None:
    if device.type == "mps":
        return int(torch.mps.driver_allocated_memory())
    return None


def train_steps(args: argparse.Namespace, smoke: bool) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device if args.device != "mps" or torch.backends.mps.is_available() else "cpu")
    manifest = load_crop_manifest(args.output_dir)
    train_dataset = CropDataset(manifest["train"], args.input_size)
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, generator=torch.Generator().manual_seed(args.seed))
    stats_loader = DataLoader(train_dataset, batch_size=1, shuffle=False)
    imagenette_loader = make_imagenette_loader(args.imagenette_root, args.input_size, args.seed)
    model = make_model(args.teacher, device)
    set_teacher_stats(model, stats_loader, device)
    model.train()
    model.teacher.eval()
    optimizer = torch.optim.Adam(
        list(model.student.parameters()) + list(model.ae.parameters()),
        lr=1e-4,
        weight_decay=1e-5,
    )
    planned_steps = 10 if smoke else args.epochs * len(train_loader)
    if args.max_steps is not None:
        planned_steps = min(planned_steps, args.max_steps)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=max(1, int(0.95 * planned_steps)),
        gamma=0.1,
    )
    if device.type == "mps":
        torch.mps.empty_cache()
    losses: list[dict[str, float]] = []
    step_times: list[float] = []
    imagenette_iterator = iter(imagenette_loader)
    started = time.perf_counter()
    step = 0
    for _epoch in range(math.ceil(planned_steps / len(train_loader))):
        for batch in train_loader:
            if step >= planned_steps:
                break
            try:
                imagenette, _ = next(imagenette_iterator)
            except StopIteration:
                imagenette_iterator = iter(imagenette_loader)
                imagenette, _ = next(imagenette_iterator)
            before = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss_st, loss_ae, loss_stae = model(batch.to(device), imagenette.to(device))
            total_loss = loss_st + loss_ae + loss_stae
            if not torch.isfinite(total_loss):
                raise FloatingPointError(f"Nonfinite loss at step {step}: {total_loss}")
            total_loss.backward()
            grad_values = [
                parameter.grad.detach().norm()
                for parameter in list(model.student.parameters()) + list(model.ae.parameters())
                if parameter.grad is not None
            ]
            grad_norm = torch.stack(grad_values).norm() if grad_values else torch.tensor(0.0)
            if not torch.isfinite(grad_norm) or grad_norm <= 0:
                raise FloatingPointError(f"Invalid gradient norm at step {step}: {grad_norm}")
            optimizer.step()
            scheduler.step()
            step_times.append(time.perf_counter() - before)
            losses.append(
                {
                    "step": step + 1,
                    "student_teacher": float(loss_st.detach().cpu()),
                    "autoencoder": float(loss_ae.detach().cpu()),
                    "student_autoencoder": float(loss_stae.detach().cpu()),
                    "total": float(total_loss.detach().cpu()),
                    "gradient_norm": float(grad_norm.detach().cpu()),
                }
            )
            step += 1
        if step >= planned_steps:
            break
    elapsed = time.perf_counter() - started
    result = {
        "stage": "smoke" if smoke else "training",
        "device": str(device),
        "steps": step,
        "epochs_requested": args.epochs,
        "elapsed_seconds": elapsed,
        "mean_step_seconds": float(np.mean(step_times)),
        "projected_20_epoch_seconds": float(np.mean(step_times) * 20 * len(train_loader)),
        "peak_driver_allocated_bytes": device_peak_bytes(device),
        "losses": losses,
        "finite": True,
    }
    name = "smoke_results.json" if smoke else "training_results.json"
    (args.output_dir / name).write_text(json.dumps(result, indent=2), encoding="utf-8")
    if not smoke:
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "config": vars(args),
                "steps": step,
            },
            args.output_dir / "efficientad_masked_background.pt",
        )
    return result


@torch.no_grad()
def calibrate_quantiles(
    model: torch.nn.Module, records: list[dict[str, Any]], input_size: int, device: torch.device
) -> dict[str, float]:
    loader = DataLoader(CropDataset(records, input_size), batch_size=1, shuffle=False)
    maps_st: list[torch.Tensor] = []
    maps_ae: list[torch.Tensor] = []
    model.eval()
    for batch in loader:
        map_st, map_ae = model.get_maps(batch.to(device), normalize=False)
        maps_st.append(map_st.flatten().cpu())
        maps_ae.append(map_ae.flatten().cpu())
    st = torch.cat(maps_st)
    ae = torch.cat(maps_ae)
    values = {
        "qa_st": torch.quantile(st, 0.9),
        "qb_st": torch.quantile(st, 0.995),
        "qa_ae": torch.quantile(ae, 0.9),
        "qb_ae": torch.quantile(ae, 0.995),
    }
    for key, value in values.items():
        model.quantiles[key].data.copy_(value.to(device))
    return {key: float(value) for key, value in values.items()}


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device if args.device != "mps" or torch.backends.mps.is_available() else "cpu")
    manifest = load_crop_manifest(args.output_dir)
    model = make_model(args.teacher, device)
    checkpoint = torch.load(args.output_dir / "efficientad_masked_background.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    quantiles = calibrate_quantiles(model, manifest["calibration"], args.input_size, device)
    model.eval()
    dataset = ForestPersonsDataset(args.root, split="val")
    by_id = {str(sample.image_id): sample for sample in dataset.samples}
    items = read_manifest(args.val_manifest)
    if args.max_val_images is not None:
        items = items[: args.max_val_images]
    all_scores: list[float] = []
    all_labels: list[bool] = []
    all_visibility: list[int] = []
    image_rows: list[dict[str, Any]] = []
    inference_times: list[float] = []
    saved_scores: dict[str, np.ndarray] = {}
    for item in items:
        sample = by_id.get(str(item["image_id"]))
        if sample is None or sample.file_name != item["file_name"]:
            raise RuntimeError(f"val image_id/file_name mismatch: {item}")
        with Image.open(sample.image_path) as image:
            resized, info = resize_to_patch_grid(image.convert("RGB"), short_side=672)
        tensor = tensor_from_pil(resized).unsqueeze(0).to(device)
        before = time.perf_counter()
        prediction = model(tensor, normalize=True)
        if device.type == "mps":
            torch.mps.synchronize()
        inference_times.append(time.perf_counter() - before)
        anomaly = prediction.anomaly_map[0, 0].detach().cpu().numpy()
        scores = patch_mean_scores(anomaly, patch_size=PATCH_SIZE)
        ground_truth = annotations_to_ground_truth(sample.annotations)
        person_mask, visibility = labels_from_ground_truth(ground_truth, info)
        if scores.shape != person_mask.shape:
            raise RuntimeError(f"Patch geometry mismatch: {scores.shape} vs {person_mask.shape}")
        flat_scores = scores.reshape(-1)
        flat_labels = person_mask.reshape(-1)
        flat_visibility = visibility.reshape(-1)
        all_scores.extend(flat_scores.tolist())
        all_labels.extend(flat_labels.tolist())
        all_visibility.extend(flat_visibility.tolist())
        metric = binary_classification_metrics(flat_labels, flat_scores)
        image_rows.append({"image_id": sample.image_id, "file_name": sample.file_name, **metric})
        saved_scores[str(sample.image_id)] = scores.astype(np.float32)
    labels_np = np.asarray(all_labels, dtype=bool)
    scores_np = np.asarray(all_scores, dtype=np.float64)
    visibility_np = np.asarray(all_visibility, dtype=np.int16)
    overall = binary_classification_metrics(labels_np, scores_np)
    by_visibility: dict[str, Any] = {}
    for level in (20, 40, 70, 100):
        selected = (visibility_np == level) | (~labels_np)
        by_visibility[str(level)] = binary_classification_metrics(labels_np[selected], scores_np[selected])
    result = {
        "experiment": "masked-background EfficientAD adaptation",
        "checkpoint": str(args.output_dir / "efficientad_masked_background.pt"),
        "teacher": str(args.teacher),
        "val_manifest": str(args.val_manifest),
        "images": len(items),
        "patch_size": PATCH_SIZE,
        "evaluation_short_side": 672,
        "overall": overall,
        "by_visibility": by_visibility,
        "quantiles": quantiles,
        "latency_seconds_per_image": float(np.mean(inference_times)),
        "peak_driver_allocated_bytes": device_peak_bytes(device),
        "limitations": [
            "Training crops are annotation-excluded, not verified person-free.",
            "Patch anomaly metrics are not bounding-box detection metrics.",
            "EfficientAD is trained on 256x256 crops and evaluated convolutionally on short-side-672 images.",
        ],
    }
    (args.output_dir / "evaluation_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (args.output_dir / "image_metrics.json").write_text(json.dumps(image_rows, indent=2), encoding="utf-8")
    np.savez_compressed(args.output_dir / "val600_patch_scores.npz", **saved_scores)
    return result


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    if args.stage == "prepare":
        result = build_crop_manifest(args)
        print(json.dumps({"train": len(result["train"]), "calibration": len(result["calibration"])}, indent=2))
    elif args.stage == "smoke":
        print(json.dumps(train_steps(args, smoke=True), indent=2))
    elif args.stage == "train":
        print(json.dumps(train_steps(args, smoke=False), indent=2))
    else:
        print(json.dumps(evaluate(args), indent=2))


if __name__ == "__main__":
    main()
