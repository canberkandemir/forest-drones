"""Named DINOv3 backbone specifications and portable checkpoint utilities for DinoUNetInspired.

Supports matched publication comparisons (Stage 11.2 SAT-493M and prepared Stage 11.3 Web
LVD-1689M control) without modifying historical ViT-S/16 defaults or checkpoints.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from forestpersons.segmentation.dino_unet import DinoUNetInspired


VITS_REFERENCE_TRAINABLE_PARAMS = 2_924_281


@dataclass(frozen=True)
class DinoUNetBackboneSpec:
    """Immutable verified specification for a frozen DINOv3 backbone variant."""

    key: str
    model_id: str
    pretraining_corpus: str
    hidden_size: int
    num_hidden_layers: int
    patch_size: int
    num_register_tokens: int
    layer_indices: tuple[int, int, int, int]
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]
    expected_safetensors_sha256: str | None = None
    notes: str = ""


BACKBONE_SPECS: dict[str, DinoUNetBackboneSpec] = {
    "vits16_lvd1689m": DinoUNetBackboneSpec(
        key="vits16_lvd1689m",
        model_id="facebook/dinov3-vits16-pretrain-lvd1689m",
        pretraining_corpus="LVD-1689M (Web)",
        hidden_size=384,
        num_hidden_layers=12,
        patch_size=16,
        num_register_tokens=4,
        layer_indices=(3, 6, 9, 12),
        image_mean=(0.485, 0.456, 0.406),
        image_std=(0.229, 0.224, 0.225),
        expected_safetensors_sha256=None,
        notes="Canonical internship reference backbone (Phase 16C.6/16C.7/MR-25).",
    ),
    "vitl16_sat493m": DinoUNetBackboneSpec(
        key="vitl16_sat493m",
        model_id="facebook/dinov3-vitl16-pretrain-sat493m",
        pretraining_corpus="SAT-493M (Satellite/Aerial)",
        hidden_size=1024,
        num_hidden_layers=24,
        patch_size=16,
        num_register_tokens=4,
        layer_indices=(6, 12, 18, 24),
        image_mean=(0.43, 0.411, 0.296),
        image_std=(0.213, 0.156, 0.143),
        expected_safetensors_sha256=(
            "4e6356d992c1301b5e7c275f465e47296c5c4ad17052e262b29fc21e82ccc698"
        ),
        notes="Stage 11.2 principal supervisor request (official SAT-493M normalization).",
    ),
    "vitl16_lvd1689m": DinoUNetBackboneSpec(
        key="vitl16_lvd1689m",
        model_id="facebook/dinov3-vitl16-pretrain-lvd1689m",
        pretraining_corpus="LVD-1689M (Web)",
        hidden_size=1024,
        num_hidden_layers=24,
        patch_size=16,
        num_register_tokens=4,
        layer_indices=(6, 12, 18, 24),
        image_mean=(0.485, 0.456, 0.406),
        image_std=(0.229, 0.224, 0.225),
        expected_safetensors_sha256=(
            "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179"
        ),
        notes="Stage 11.3 scale-matched Web control.",
    ),
    "vitb16_lvd1689m": DinoUNetBackboneSpec(
        key="vitb16_lvd1689m",
        model_id="facebook/dinov3-vitb16-pretrain-lvd1689m",
        pretraining_corpus="LVD-1689M (Web)",
        hidden_size=768,
        num_hidden_layers=12,
        patch_size=16,
        num_register_tokens=4,
        layer_indices=(3, 6, 9, 12),
        image_mean=(0.485, 0.456, 0.406),
        image_std=(0.229, 0.224, 0.225),
        expected_safetensors_sha256=(
            "9a21ac3df0c63839d62612dda6f454d816c25611cc7a52966ed5a5a94921dc8b"
        ),
        notes="Stage 11.4 generic ViT-B/16 Web control matched to DINOvTree-B.",
    ),
    "vitb16_dinovtree_qt": DinoUNetBackboneSpec(
        key="vitb16_dinovtree_qt",
        model_id="facebook/dinov3-vitb16-pretrain-lvd1689m",
        pretraining_corpus="LVD-1689M -> Quebec Trees (DINOvTree-B)",
        hidden_size=768,
        num_hidden_layers=12,
        patch_size=16,
        num_register_tokens=4,
        layer_indices=(3, 6, 9, 12),
        image_mean=(0.485, 0.456, 0.406),
        image_std=(0.229, 0.224, 0.225),
        expected_safetensors_sha256=(
            "9a21ac3df0c63839d62612dda6f454d816c25611cc7a52966ed5a5a94921dc8b"
        ),
        notes=(
            "Stage 11.4 forest-fine-tuned ViT-B/16 mapped strictly from "
            "jannikend/dinovtree dinovtreeb_quebectrees.pth (SHA-256 3ca1cae2...)."
        ),
    ),
}


def get_backbone_spec(spec_key: str) -> DinoUNetBackboneSpec:
    if spec_key not in BACKBONE_SPECS:
        valid = ", ".join(sorted(BACKBONE_SPECS))
        raise KeyError(f"Unknown DinoUNet backbone spec {spec_key!r}; expected one of: {valid}")
    return BACKBONE_SPECS[spec_key]


def compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_hf_hub_cache(cache_dir: Path | None = None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir)
    hf_hub = os.environ.get("HF_HUB_CACHE")
    if hf_hub:
        return Path(hf_hub)
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def locate_cached_safetensors(model_id: str, *, cache_dir: Path | None = None) -> Path:
    """Locate the cached ``model.safetensors`` file for a HuggingFace model ID."""

    hub_dir = _resolve_hf_hub_cache(cache_dir)
    folder = hub_dir / f"models--{model_id.replace('/', '--')}"
    snapshots_dir = folder / "snapshots"
    if not snapshots_dir.is_dir():
        raise FileNotFoundError(
            f"HuggingFace cache snapshot directory not found for {model_id}: {snapshots_dir}"
        )
    candidates = sorted(snapshots_dir.glob("*/model.safetensors"))
    if not candidates:
        raise FileNotFoundError(
            f"No cached model.safetensors found under {snapshots_dir} for {model_id}"
        )
    return candidates[-1]


def verify_hf_backbone_cache(
    spec: DinoUNetBackboneSpec,
    *,
    cache_dir: Path | None = None,
    verify_processor: bool = True,
    local_files_only: bool = True,
) -> dict[str, Any]:
    """Verify local safetensors SHA-256, config architecture, and official normalization."""

    safetensors_path = locate_cached_safetensors(spec.model_id, cache_dir=cache_dir)
    actual_sha256 = compute_file_sha256(safetensors_path)
    if (
        spec.expected_safetensors_sha256 is not None
        and actual_sha256.lower() != spec.expected_safetensors_sha256.lower()
    ):
        raise ValueError(
            f"SHA-256 mismatch for {spec.model_id}: "
            f"expected {spec.expected_safetensors_sha256}, got {actual_sha256}"
        )

    info: dict[str, Any] = {
        "spec_key": spec.key,
        "model_id": spec.model_id,
        "pretraining_corpus": spec.pretraining_corpus,
        "safetensors_file_name": safetensors_path.name,
        "safetensors_size_bytes": int(safetensors_path.stat().st_size),
        "safetensors_sha256": actual_sha256,
        "expected_safetensors_sha256": spec.expected_safetensors_sha256,
        "snapshot_revision": safetensors_path.parent.name,
        "layer_indices": list(spec.layer_indices),
        "image_mean": list(spec.image_mean),
        "image_std": list(spec.image_std),
    }

    if verify_processor:
        from transformers import AutoConfig, AutoImageProcessor

        cfg = AutoConfig.from_pretrained(spec.model_id, local_files_only=local_files_only)
        proc = AutoImageProcessor.from_pretrained(spec.model_id, local_files_only=local_files_only)
        proc_mean = tuple(float(v) for v in proc.image_mean)
        proc_std = tuple(float(v) for v in proc.image_std)
        for name, got, want in (("mean", proc_mean, spec.image_mean), ("std", proc_std, spec.image_std)):
            if any(abs(a - b) > 1e-5 for a, b in zip(got, want)):
                raise ValueError(
                    f"Processor image_{name} mismatch for {spec.model_id}: got {got}, expected {want}"
                )
        if int(cfg.hidden_size) != spec.hidden_size:
            raise ValueError(
                f"hidden_size mismatch for {spec.model_id}: got {cfg.hidden_size}, expected {spec.hidden_size}"
            )
        if int(cfg.num_hidden_layers) != spec.num_hidden_layers:
            raise ValueError(
                f"num_hidden_layers mismatch for {spec.model_id}: "
                f"got {cfg.num_hidden_layers}, expected {spec.num_hidden_layers}"
            )
        if int(cfg.patch_size) != spec.patch_size:
            raise ValueError(
                f"patch_size mismatch for {spec.model_id}: got {cfg.patch_size}, expected {spec.patch_size}"
            )
        reg_tokens = int(getattr(cfg, "num_register_tokens", 0))
        if reg_tokens != spec.num_register_tokens:
            raise ValueError(
                f"num_register_tokens mismatch for {spec.model_id}: "
                f"got {reg_tokens}, expected {spec.num_register_tokens}"
            )
        info.update(
            {
                "config_hidden_size": int(cfg.hidden_size),
                "config_num_hidden_layers": int(cfg.num_hidden_layers),
                "config_patch_size": int(cfg.patch_size),
                "config_num_register_tokens": reg_tokens,
                "processor_image_mean": list(proc_mean),
                "processor_image_std": list(proc_std),
            }
        )

    return info


def count_model_parameters(model: DinoUNetInspired) -> dict[str, int]:
    """Return exact frozen, trainable, semantic-projection, and total parameter counts."""

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    semantic_proj_params = sum(p.numel() for p in model.semantic_projections.parameters())
    return {
        "total_params": int(total_params),
        "frozen_backbone_params": int(frozen_params),
        "trainable_params": int(trainable_params),
        "semantic_projection_params": int(semantic_proj_params),
        "trainable_delta_vs_vits": int(trainable_params - VITS_REFERENCE_TRAINABLE_PARAMS),
    }


def build_dino_unet_from_spec(
    spec_key: str,
    *,
    adapter_dim: int = 128,
    fapm_rank: int = 64,
    decoder_channels: tuple[int, int, int, int] = (32, 64, 128, 256),
    local_files_only: bool = True,
    verify_cache: bool = True,
) -> tuple[DinoUNetInspired, dict[str, Any]]:
    """Load a verified frozen DINOv3 backbone and construct a capacity-matched DinoUNetInspired."""

    from transformers import AutoModel

    spec = get_backbone_spec(spec_key)
    cache_info: dict[str, Any] = {}
    if verify_cache:
        cache_info = verify_hf_backbone_cache(spec, local_files_only=local_files_only)

    backbone = AutoModel.from_pretrained(spec.model_id, local_files_only=local_files_only)
    model = DinoUNetInspired(
        backbone,
        hidden_size=spec.hidden_size,
        layer_indices=spec.layer_indices,
        adapter_dim=adapter_dim,
        fapm_rank=fapm_rank,
        decoder_channels=decoder_channels,
        image_mean=spec.image_mean,
        image_std=spec.image_std,
    )
    param_counts = count_model_parameters(model)
    meta = {
        **cache_info,
        "spec_key": spec.key,
        "model_id": spec.model_id,
        "layer_indices": list(spec.layer_indices),
        "hidden_size": spec.hidden_size,
        "adapter_dim": int(adapter_dim),
        "fapm_rank": int(fapm_rank),
        "decoder_channels": list(decoder_channels),
        "image_mean": list(spec.image_mean),
        "image_std": list(spec.image_std),
        "parameter_counts": param_counts,
    }
    return model, meta


def save_publication_dino_unet_checkpoint(
    path: Path,
    model: DinoUNetInspired,
    *,
    spec: DinoUNetBackboneSpec,
    backbone_safetensors_sha256: str | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> str:
    """Save a portable trainable-only checkpoint with full backbone compatibility metadata."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": "logxy_publication_dino_unet_v1",
        "backbone_spec_key": spec.key,
        "model_id": spec.model_id,
        "pretraining_corpus": spec.pretraining_corpus,
        "backbone_safetensors_sha256": backbone_safetensors_sha256 or spec.expected_safetensors_sha256,
        "layer_indices": list(spec.layer_indices),
        "hidden_size": int(model.hidden_size),
        "adapter_dim": int(model.adapter_dim),
        "fapm_rank": int(model.fapm_rank),
        "decoder_channels": list(model.decoder_channels),
        "image_mean": [float(v) for v in model.image_mean.view(-1).tolist()],
        "image_std": [float(v) for v in model.image_std.view(-1).tolist()],
        "parameter_counts": count_model_parameters(model),
        "trainable_state": {
            key: value.detach().cpu().clone()
            for key, value in model.trainable_state_dict().items()
        },
        "extra_meta": dict(extra_meta or {}),
    }
    torch.save(payload, path)
    return compute_file_sha256(path)


def validate_checkpoint_compatibility(
    payload: dict[str, Any],
    model: DinoUNetInspired,
) -> None:
    """Explicitly refuse loading incompatible ViT-S / ViT-L or adapter-dimension weights."""

    ckpt_hidden = int(payload.get("hidden_size", -1))
    if ckpt_hidden != int(model.hidden_size):
        raise ValueError(
            f"Incompatible checkpoint hidden_size={ckpt_hidden} for model hidden_size={model.hidden_size}"
        )
    ckpt_layers = tuple(int(v) for v in payload.get("layer_indices", ()))
    if ckpt_layers != tuple(model.layer_indices):
        raise ValueError(
            f"Incompatible checkpoint layer_indices={ckpt_layers} for model layer_indices={model.layer_indices}"
        )
    ckpt_adapter = int(payload.get("adapter_dim", -1))
    if ckpt_adapter != int(model.adapter_dim):
        raise ValueError(
            f"Incompatible checkpoint adapter_dim={ckpt_adapter} for model adapter_dim={model.adapter_dim}"
        )
    ckpt_fapm = int(payload.get("fapm_rank", -1))
    if ckpt_fapm != int(model.fapm_rank):
        raise ValueError(
            f"Incompatible checkpoint fapm_rank={ckpt_fapm} for model fapm_rank={model.fapm_rank}"
        )
    ckpt_dec = tuple(int(v) for v in payload.get("decoder_channels", ()))
    if ckpt_dec != tuple(model.decoder_channels):
        raise ValueError(
            f"Incompatible checkpoint decoder_channels={ckpt_dec} for model decoder_channels={model.decoder_channels}"
        )
    state = payload.get("trainable_state", {})
    proj_w = state.get("semantic_projections.0.weight")
    if proj_w is not None and int(proj_w.shape[1]) != int(model.hidden_size):
        raise ValueError(
            f"Incompatible semantic projection input dim {proj_w.shape[1]} for hidden_size={model.hidden_size}"
        )


def load_publication_dino_unet_checkpoint(
    path: Path,
    *,
    device: str | torch.device = "cpu",
    backbone: torch.nn.Module | None = None,
    local_files_only: bool = True,
    verify_cache: bool = True,
) -> tuple[DinoUNetInspired, dict[str, Any]]:
    """Rebuild a DinoUNetInspired model from portable checkpoint metadata and load weights."""

    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    spec_key = str(payload["backbone_spec_key"])
    spec = get_backbone_spec(spec_key)
    decoder_channels = tuple(int(v) for v in payload["decoder_channels"])
    if backbone is None:
        model, meta = build_dino_unet_from_spec(
            spec_key,
            adapter_dim=int(payload["adapter_dim"]),
            fapm_rank=int(payload["fapm_rank"]),
            decoder_channels=decoder_channels,
            local_files_only=local_files_only,
            verify_cache=verify_cache,
        )
    else:
        model = DinoUNetInspired(
            backbone,
            hidden_size=int(payload["hidden_size"]),
            layer_indices=tuple(int(v) for v in payload["layer_indices"]),
            adapter_dim=int(payload["adapter_dim"]),
            fapm_rank=int(payload["fapm_rank"]),
            decoder_channels=decoder_channels,
            image_mean=tuple(float(v) for v in payload["image_mean"]),
            image_std=tuple(float(v) for v in payload["image_std"]),
        )
        meta = {
            "spec_key": spec.key,
            "model_id": spec.model_id,
            "layer_indices": list(model.layer_indices),
            "parameter_counts": count_model_parameters(model),
        }
    validate_checkpoint_compatibility(payload, model)
    model.load_trainable_state_dict(payload["trainable_state"])
    model.to(device)
    model.eval()
    return model, {**meta, "checkpoint_payload_meta": {k: v for k, v in payload.items() if k != "trainable_state"}}
