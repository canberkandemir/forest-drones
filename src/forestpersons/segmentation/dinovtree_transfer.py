"""DINOvTree checkpoint audit, exact Meta->HF ViT-B/16 mapping, and spatial-preserving adapters.

Primary reference: Endres, Laliberte, Rolnick & Ouaknine (ECCV 2026, arXiv:2603.23669),
RolnickLab/DINOvTree (Apache-2.0 for heads/adaptations; DINOv3 License for backbone).

Design notes:
- DINOvTree full-fine-tunes all 12 transformer blocks of DINOv3 ViT-B/16 (768-dim) on
  tree-centered UAV RGB imagery; its task heads collapse HxW tokens to a single global
  token for species classification and height regression.
- ``map_dinovtree_backbone_to_hf_vitb`` transfers ONLY the compatible ViT-B/16 backbone
  weights into HuggingFace ``DINOv3ViTModel`` and rejects incompatible task heads.
- ``SpatialQueryCrossAttentionAdapter`` adapts DINOvTree's learnable-query cross-attention
  and 2D sine positional encoding while preserving dense (H, W) spatial grids for Dino U-Net.
- ``GlobalQueryCollapseDiagnostic`` faithfully implements single-query global collapse to
  quantify spatial localization loss relative to dense feature grids.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from forestpersons.segmentation.dino_unet import DinoUNetInspired


DINOVTREE_BACKBONE_PREFIX = "model.backbone.feature_model.feature_model."
DINOVTREE_TASK_HEAD_PREFIX = "model.task_heads."
EXPECTED_QUEBECTREES_SHA256 = (
    "3ca1cae2bd42dfedb30e4319a7a7e9bf0b3a820b4435c7e8b2f4e195ad9be921"
)


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_dinovtree_checkpoint(
    state_dict: dict[str, torch.Tensor],
    *,
    file_sha256: str | None = None,
    file_size_bytes: int | None = None,
) -> dict[str, Any]:
    """Classify every tensor in a DINOvTree checkpoint into transferable vs task-head groups."""

    groups: dict[str, list[str]] = {
        "backbone_embeddings_norm": [],
        "backbone_transformer_blocks": [],
        "backbone_rope_or_mask": [],
        "task_head_mlp": [],
        "task_head_cross_attn": [],
        "task_head_cls_reg": [],
        "other": [],
    }
    param_totals: dict[str, int] = {k: 0 for k in groups}
    for key, tensor in state_dict.items():
        n = int(tensor.numel())
        if key.startswith(DINOVTREE_BACKBONE_PREFIX):
            sub = key[len(DINOVTREE_BACKBONE_PREFIX):]
            if sub.startswith("blocks."):
                grp = "backbone_transformer_blocks"
            elif sub.startswith("rope_embed.") or sub.endswith("bias_mask"):
                grp = "backbone_rope_or_mask"
            else:
                grp = "backbone_embeddings_norm"
        elif key.startswith(DINOVTREE_TASK_HEAD_PREFIX):
            sub = key[len(DINOVTREE_TASK_HEAD_PREFIX):]
            if "mlp_" in sub or sub.startswith(("norm1.", "norm2.")):
                grp = "task_head_mlp"
            elif "cross_attn" in sub or "query_token" in sub:
                grp = "task_head_cross_attn"
            else:
                grp = "task_head_cls_reg"
        else:
            grp = "other"
        groups[grp].append(key)
        param_totals[grp] += n

    return {
        "sha256": file_sha256,
        "file_size_bytes": file_size_bytes,
        "total_tensors": len(state_dict),
        "total_params": sum(param_totals.values()),
        "group_tensor_counts": {k: len(v) for k, v in groups.items()},
        "group_param_counts": param_totals,
        "transferable_backbone_params": (
            param_totals["backbone_embeddings_norm"] + param_totals["backbone_transformer_blocks"]
        ),
        "non_transferable_head_params": (
            param_totals["task_head_mlp"]
            + param_totals["task_head_cross_attn"]
            + param_totals["task_head_cls_reg"]
        ),
        "task_head_keys": (
            groups["task_head_mlp"] + groups["task_head_cross_attn"] + groups["task_head_cls_reg"]
        ),
    }


def map_dinovtree_backbone_state_to_hf(
    dinovtree_state: dict[str, torch.Tensor],
    hf_backbone: nn.Module,
    *,
    num_layers: int = 12,
    hidden_size: int = 768,
    load_into_model: bool = True,
) -> dict[str, Any]:
    """Strictly convert Meta DINOv3 ViT-B/16 weights inside DINOvTree to HF ``DINOv3ViTModel``.

    Verifies zero missing/unexpected mapped keys, confirms ``k_proj`` bias is zero (matching
    Meta/HF bias-free key projection), and computes per-block relative L2 fine-tuning drift
    versus the initial generic ``hf_backbone`` weights.
    """

    p = DINOVTREE_BACKBONE_PREFIX
    hf_sd_before = {k: v.detach().cpu().clone() for k, v in hf_backbone.state_dict().items()}
    mapped: dict[str, torch.Tensor] = {}

    # Embeddings & final norm
    top_map = {
        f"{p}cls_token": "embeddings.cls_token",
        f"{p}mask_token": "embeddings.mask_token",
        f"{p}storage_tokens": "embeddings.register_tokens",
        f"{p}patch_embed.proj.weight": "embeddings.patch_embeddings.weight",
        f"{p}patch_embed.proj.bias": "embeddings.patch_embeddings.bias",
        f"{p}norm.weight": "norm.weight",
        f"{p}norm.bias": "norm.bias",
    }
    for src_k, dst_k in top_map.items():
        if src_k not in dinovtree_state:
            raise KeyError(f"Missing expected DINOvTree backbone key: {src_k}")
        tensor = dinovtree_state[src_k].detach().cpu().clone()
        if dst_k in hf_sd_before and tensor.shape != hf_sd_before[dst_k].shape:
            if dst_k == "embeddings.mask_token" and tensor.numel() == hf_sd_before[dst_k].numel():
                tensor = tensor.reshape(hf_sd_before[dst_k].shape)
            else:
                raise ValueError(
                    f"Shape mismatch for {src_k} -> {dst_k}: "
                    f"{tuple(tensor.shape)} vs {tuple(hf_sd_before[dst_k].shape)}"
                )
        mapped[dst_k] = tensor

    # Transformer blocks 0..num_layers-1
    max_k_bias = 0.0
    block_drifts: list[dict[str, Any]] = []
    for i in range(num_layers):
        bp = f"{p}blocks.{i}."
        hp = f"model.layer.{i}."

        qkv_w = dinovtree_state[f"{bp}attn.qkv.weight"].detach().cpu()
        qkv_b = dinovtree_state[f"{bp}attn.qkv.bias"].detach().cpu()
        q_w, k_w, v_w = qkv_w.split(hidden_size, dim=0)
        q_b, k_b, v_b = qkv_b.split(hidden_size, dim=0)
        max_k_bias = max(max_k_bias, float(k_b.abs().max().item()))
        if float(k_b.abs().max().item()) > 1e-6:
            raise ValueError(
                f"Block {i} has non-zero k_proj bias ({float(k_b.abs().max()):.3e}); "
                "cannot map losslessly into bias-free HF DINOv3 k_proj"
            )

        mapped[f"{hp}norm1.weight"] = dinovtree_state[f"{bp}norm1.weight"].detach().cpu().clone()
        mapped[f"{hp}norm1.bias"] = dinovtree_state[f"{bp}norm1.bias"].detach().cpu().clone()
        mapped[f"{hp}attention.q_proj.weight"] = q_w.clone()
        mapped[f"{hp}attention.q_proj.bias"] = q_b.clone()
        mapped[f"{hp}attention.k_proj.weight"] = k_w.clone()
        mapped[f"{hp}attention.v_proj.weight"] = v_w.clone()
        mapped[f"{hp}attention.v_proj.bias"] = v_b.clone()
        mapped[f"{hp}attention.o_proj.weight"] = dinovtree_state[f"{bp}attn.proj.weight"].detach().cpu().clone()
        mapped[f"{hp}attention.o_proj.bias"] = dinovtree_state[f"{bp}attn.proj.bias"].detach().cpu().clone()
        mapped[f"{hp}layer_scale1.lambda1"] = dinovtree_state[f"{bp}ls1.gamma"].detach().cpu().clone()
        mapped[f"{hp}norm2.weight"] = dinovtree_state[f"{bp}norm2.weight"].detach().cpu().clone()
        mapped[f"{hp}norm2.bias"] = dinovtree_state[f"{bp}norm2.bias"].detach().cpu().clone()
        mapped[f"{hp}mlp.up_proj.weight"] = dinovtree_state[f"{bp}mlp.fc1.weight"].detach().cpu().clone()
        mapped[f"{hp}mlp.up_proj.bias"] = dinovtree_state[f"{bp}mlp.fc1.bias"].detach().cpu().clone()
        mapped[f"{hp}mlp.down_proj.weight"] = dinovtree_state[f"{bp}mlp.fc2.weight"].detach().cpu().clone()
        mapped[f"{hp}mlp.down_proj.bias"] = dinovtree_state[f"{bp}mlp.fc2.bias"].detach().cpu().clone()
        mapped[f"{hp}layer_scale2.lambda1"] = dinovtree_state[f"{bp}ls2.gamma"].detach().cpu().clone()

        # Per-block relative L2 drift vs generic DINOv3 ViT-B/16 Web
        if f"{hp}attention.q_proj.weight" in hf_sd_before:
            ref_qkv = torch.cat([
                hf_sd_before[f"{hp}attention.q_proj.weight"],
                hf_sd_before[f"{hp}attention.k_proj.weight"],
                hf_sd_before[f"{hp}attention.v_proj.weight"],
            ], dim=0)
            ref_up = hf_sd_before[f"{hp}mlp.up_proj.weight"]
            ref_dn = hf_sd_before[f"{hp}mlp.down_proj.weight"]
            block_drifts.append({
                "block": i + 1,
                "qkv_rel_l2_pct": round(float((qkv_w - ref_qkv).norm() / ref_qkv.norm().clamp_min(1e-12)) * 100.0, 4),
                "mlp_up_rel_l2_pct": round(float((mapped[f"{hp}mlp.up_proj.weight"] - ref_up).norm() / ref_up.norm().clamp_min(1e-12)) * 100.0, 4),
                "mlp_dn_rel_l2_pct": round(float((mapped[f"{hp}mlp.down_proj.weight"] - ref_dn).norm() / ref_dn.norm().clamp_min(1e-12)) * 100.0, 4),
            })

    # Verify exact key coverage (allow HF RoPE inv_freq buffer if non-persistent/unmapped)
    hf_keys = set(hf_sd_before.keys())
    mapped_keys = set(mapped.keys())
    missing_non_rope = sorted(k for k in (hf_keys - mapped_keys) if "rope" not in k.lower() and "inv_freq" not in k.lower())
    unexpected = sorted(mapped_keys - hf_keys)
    if missing_non_rope or unexpected:
        raise RuntimeError(
            f"DINOvTree->HF key mapping mismatch: missing={missing_non_rope}, unexpected={unexpected}"
        )

    if load_into_model:
        missing, unexp = hf_backbone.load_state_dict(mapped, strict=False)
        miss_bad = [k for k in missing if "rope" not in k.lower() and "inv_freq" not in k.lower()]
        if miss_bad or unexp:
            raise RuntimeError(f"load_state_dict mismatch: missing={miss_bad}, unexpected={unexp}")

    embed_drifts = {}
    for lbl, hk in [
        ("patch_embed_w", "embeddings.patch_embeddings.weight"),
        ("cls_token", "embeddings.cls_token"),
        ("register_tokens", "embeddings.register_tokens"),
        ("final_norm_w", "norm.weight"),
    ]:
        if hk in hf_sd_before and hk in mapped:
            t0, t1 = hf_sd_before[hk], mapped[hk]
            embed_drifts[lbl] = round(float((t1 - t0).norm() / t0.norm().clamp_min(1e-12)) * 100.0, 4)

    return {
        "mapped_tensor_count": len(mapped),
        "max_k_bias_abs": max_k_bias,
        "missing_non_rope": missing_non_rope,
        "unexpected": unexpected,
        "embedding_rel_l2_pct": embed_drifts,
        "block_rel_l2_pct": block_drifts,
    }


class PositionEmbeddingSine2D(nn.Module):
    """Exact 2D sine-cosine positional encoding matching RolnickLab/DINOvTree."""

    def __init__(self, num_pos_feats: int, *, normalize: bool = True, scale: float = 2.0 * math.pi) -> None:
        super().__init__()
        self.num_pos_feats = int(num_pos_feats)
        self.normalize = bool(normalize)
        self.scale = float(scale)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        b = x.shape[0]
        y_embed = torch.arange(height, device=x.device, dtype=torch.float32).unsqueeze(1).repeat(1, width)
        x_embed = torch.arange(width, device=x.device, dtype=torch.float32).unsqueeze(0).repeat(height, 1)
        y_embed = y_embed.unsqueeze(0).repeat(b, 1, 1)
        x_embed = x_embed.unsqueeze(0).repeat(b, 1, 1)
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale
        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = 10000.0 ** (2.0 * (dim_t // 2) / self.num_pos_feats)
        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        return torch.cat((pos_y, pos_x), dim=3).view(b, height * width, -1)


class NativeDINOvTreeAttentionProbe(nn.Module):
    """Frozen diagnostic probe reconstructing DINOvTree's native cls & height cross-attention maps.

    Used strictly for interpretable attention visualization (NEVER as a person detector).
    """

    def __init__(self, dim: int = 768, num_heads: int = 8) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.norm1 = nn.LayerNorm(self.dim)
        self.mlp_cls = nn.Sequential(nn.Linear(self.dim, self.dim * 4), nn.GELU(), nn.Linear(self.dim * 4, self.dim))
        self.mlp_height = nn.Sequential(nn.Linear(self.dim, self.dim * 4), nn.GELU(), nn.Linear(self.dim * 4, self.dim))
        self.norm2 = nn.LayerNorm(self.dim)
        self.pos_emb = PositionEmbeddingSine2D(self.dim // 2, normalize=True)
        self.query_cls = nn.Parameter(torch.zeros(1, 1, self.dim))
        self.query_height = nn.Parameter(torch.zeros(1, 1, self.dim))
        for pfx in ("cls", "height"):
            setattr(self, f"q_{pfx}", nn.Linear(self.dim, self.dim))
            setattr(self, f"k_{pfx}", nn.Linear(self.dim, self.dim))

    @classmethod
    def from_dinovtree_state(cls, state: dict[str, torch.Tensor], *, dim: int = 768, num_heads: int = 8) -> "NativeDINOvTreeAttentionProbe":
        probe = cls(dim=dim, num_heads=num_heads)
        hp = DINOVTREE_TASK_HEAD_PREFIX
        with torch.no_grad():
            probe.norm1.weight.copy_(state[f"{hp}norm1.weight"])
            probe.norm1.bias.copy_(state[f"{hp}norm1.bias"])
            probe.norm2.weight.copy_(state[f"{hp}norm2.weight"])
            probe.norm2.bias.copy_(state[f"{hp}norm2.bias"])
            probe.mlp_cls[0].weight.copy_(state[f"{hp}mlp_cls.fc1.weight"])
            probe.mlp_cls[0].bias.copy_(state[f"{hp}mlp_cls.fc1.bias"])
            probe.mlp_cls[2].weight.copy_(state[f"{hp}mlp_cls.fc2.weight"])
            probe.mlp_cls[2].bias.copy_(state[f"{hp}mlp_cls.fc2.bias"])
            probe.mlp_height[0].weight.copy_(state[f"{hp}mlp_height.fc1.weight"])
            probe.mlp_height[0].bias.copy_(state[f"{hp}mlp_height.fc1.bias"])
            probe.mlp_height[2].weight.copy_(state[f"{hp}mlp_height.fc2.weight"])
            probe.mlp_height[2].bias.copy_(state[f"{hp}mlp_height.fc2.bias"])
            probe.query_cls.copy_(state[f"{hp}query_token_cls"])
            probe.query_height.copy_(state[f"{hp}query_token_height"])
            for pfx in ("cls", "height"):
                getattr(probe, f"q_{pfx}").weight.copy_(state[f"{hp}cross_attn_{pfx}.q_proj.weight"])
                getattr(probe, f"q_{pfx}").bias.copy_(state[f"{hp}cross_attn_{pfx}.q_proj.bias"])
                getattr(probe, f"k_{pfx}").weight.copy_(state[f"{hp}cross_attn_{pfx}.k_proj.weight"])
                getattr(probe, f"k_{pfx}").bias.copy_(state[f"{hp}cross_attn_{pfx}.k_proj.bias"])
        probe.requires_grad_(False).eval()
        return probe

    def forward(self, patch_grid: torch.Tensor) -> dict[str, torch.Tensor]:
        b, c, h, w = patch_grid.shape
        x = patch_grid.flatten(2).transpose(1, 2).float()
        xn = self.norm1(x)
        pos = self.pos_emb(x, h, w)
        out: dict[str, torch.Tensor] = {}
        for pfx, mlp, qry in (("cls", self.mlp_cls, self.query_cls), ("height", self.mlp_height, self.query_height)):
            v = self.norm2(x + mlp(xn))
            k = v + pos
            q_p = getattr(self, f"q_{pfx}")(qry.expand(b, -1, -1)).view(b, 1, self.num_heads, self.head_dim).transpose(1, 2)
            k_p = getattr(self, f"k_{pfx}")(k).view(b, h * w, self.num_heads, self.head_dim).transpose(1, 2)
            logits = (q_p @ k_p.transpose(-2, -1)) * self.scale
            attn = F.softmax(logits, dim=-1).mean(dim=1).view(b, h, w)
            out[f"attn_{pfx}"] = attn
        return out


class SpatialQueryCrossAttentionAdapter(nn.Module):
    """DINOvTree-inspired learnable-query cross-attention that preserves dense ``(H, W)`` grids.

    Forward:
      1. ``LayerNorm -> Residual MLP -> LayerNorm -> + 2D Sine PE`` (DINOvTree pattern).
      2. ``K`` learnable queries cross-attend over all ``H*W`` patches -> global context tokens
         and interpretable spatial attention maps ``(B, heads, K, H, W)``.
      3. Reverse cross-attention broadcasts query-refined context back to every spatial patch
         token individually, gated by a zero-initialized learnable scalar ``tanh(alpha)`` so
         training starts identically to the base Dino U-Net decoder.
    """

    def __init__(self, dim: int = 128, *, num_queries: int = 8, num_heads: int = 4, mlp_ratio: int = 2) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_queries = int(num_queries)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(self.dim)
        hidden = self.dim * int(mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(self.dim, hidden), nn.GELU(), nn.Linear(hidden, self.dim))
        self.norm2 = nn.LayerNorm(self.dim)
        self.pos_emb = PositionEmbeddingSine2D(self.dim // 2, normalize=True)

        self.queries = nn.Parameter(torch.randn(1, self.num_queries, self.dim) * 0.02)
        self.q_proj = nn.Linear(self.dim, self.dim)
        self.k_proj = nn.Linear(self.dim, self.dim)
        self.v_proj = nn.Linear(self.dim, self.dim)
        self.ctx_out = nn.Linear(self.dim, self.dim)

        # Reverse projection back to dense HxW patch tokens (preserves spatial coordinates!)
        self.rev_q = nn.Linear(self.dim, self.dim)
        self.rev_k = nn.Linear(self.dim, self.dim)
        self.rev_v = nn.Linear(self.dim, self.dim)
        self.rev_out = nn.Linear(self.dim, self.dim)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, feature_map: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = feature_map.shape
        n = h * w
        tokens = feature_map.flatten(2).transpose(1, 2)  # (B, N, C)
        refined = self.norm2(tokens + self.mlp(self.norm1(tokens)))
        k_in = refined + self.pos_emb(tokens, h, w)

        # Forward query <- patch cross-attention
        q = self.q_proj(self.queries.expand(b, -1, -1)).view(b, self.num_queries, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(k_in).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(refined).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        attn = F.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)  # (B, H, K, N)
        ctx = self.ctx_out((attn @ v).transpose(1, 2).reshape(b, self.num_queries, c))

        # Reverse patch <- query cross-attention (spatial-preserving)
        rq = self.rev_q(k_in).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        rk = self.rev_k(ctx).view(b, self.num_queries, self.num_heads, self.head_dim).transpose(1, 2)
        rv = self.rev_v(ctx).view(b, self.num_queries, self.num_heads, self.head_dim).transpose(1, 2)
        r_attn = F.softmax((rq @ rk.transpose(-2, -1)) * self.scale, dim=-1)
        mod = self.rev_out((r_attn @ rv).transpose(1, 2).reshape(b, n, c))

        out_tokens = tokens + torch.tanh(self.alpha) * mod
        out_map = out_tokens.transpose(1, 2).reshape(b, c, h, w).contiguous()
        return out_map, attn.view(b, self.num_heads, self.num_queries, h, w)


class GlobalQueryCollapseAdapter(nn.Module):
    """Diagnostic implementing DINOvTree's native single-query global collapse (loses HxW layout)."""

    def __init__(self, dim: int = 128, *, num_heads: int = 4) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.norm1 = nn.LayerNorm(self.dim)
        self.pos_emb = PositionEmbeddingSine2D(self.dim // 2, normalize=True)
        self.query = nn.Parameter(torch.randn(1, 1, self.dim) * 0.02)
        self.q_proj = nn.Linear(self.dim, self.dim)
        self.k_proj = nn.Linear(self.dim, self.dim)
        self.v_proj = nn.Linear(self.dim, self.dim)
        self.out_proj = nn.Linear(self.dim, self.dim)

    def forward(self, feature_map: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = feature_map.shape
        n = h * w
        tokens = self.norm1(feature_map.flatten(2).transpose(1, 2))
        k_in = tokens + self.pos_emb(tokens, h, w)
        q = self.q_proj(self.query.expand(b, -1, -1)).view(b, 1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(k_in).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(tokens).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        attn = F.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)
        # Single global vector broadcast identically across every (h, w) cell!
        g_vec = self.out_proj((attn @ v).transpose(1, 2).reshape(b, 1, c))
        out_map = g_vec.expand(b, n, c).transpose(1, 2).reshape(b, c, h, w).contiguous()
        return out_map, attn.view(b, self.num_heads, 1, h, w)


class DinoUNetWithQueryAdapter(nn.Module):
    """DinoUNetInspired augmented with DINOvTree-inspired attention on deepest semantic scale(s).

    Preserves exact ``forward_from_semantic_grids(images, semantic_grids)`` equivalence.
    """

    def __init__(
        self,
        base_model: DinoUNetInspired,
        *,
        mode: str = "spatial_query",
        num_queries: int = 8,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.base = base_model
        self.mode = mode
        dim = base_model.adapter_dim
        if mode == "spatial_query":
            self.scale3_adapter = SpatialQueryCrossAttentionAdapter(dim, num_queries=num_queries, num_heads=num_heads)
            self.scale4_adapter = SpatialQueryCrossAttentionAdapter(dim, num_queries=num_queries, num_heads=num_heads)
        elif mode == "global_collapse":
            self.scale3_adapter = GlobalQueryCollapseAdapter(dim, num_heads=num_heads)
            self.scale4_adapter = GlobalQueryCollapseAdapter(dim, num_heads=num_heads)
        else:
            raise ValueError(f"Unsupported query adapter mode: {mode!r}")

    @property
    def backbone(self) -> nn.Module:
        return self.base.backbone

    @property
    def layer_indices(self) -> tuple[int, ...]:
        return self.base.layer_indices

    def train(self, mode: bool = True) -> "DinoUNetWithQueryAdapter":
        super().train(mode)
        self.base.backbone.eval()
        return self

    def extract_semantic_grids(self, inputs: torch.Tensor) -> list[torch.Tensor]:
        return self.base.extract_semantic_grids(inputs)

    def forward_from_semantic_grids_with_attention(
        self,
        inputs: torch.Tensor,
        semantic_grids: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        spatial = self.base.spatial_prior(inputs)
        semantic = [
            projection(grid.float())
            for projection, grid in zip(self.base.semantic_projections, semantic_grids)
        ]
        semantic[2], attn3 = self.scale3_adapter(semantic[2])
        semantic[3], attn4 = self.scale4_adapter(semantic[3])
        fused = [
            fusion(sp, se) for fusion, sp, se in zip(self.base.fusions, spatial, semantic)
        ]
        f4, f8, f16, f32 = self.base.fapm(fused)
        dec = self.base.decode16(f32, f16)
        dec = self.base.decode8(dec, f8)
        dec = self.base.decode4(dec, f4)
        dec = F.interpolate(dec, size=inputs.shape[-2:], mode="bilinear", align_corners=False)
        return self.base.full_resolution(dec), {"attn_scale3": attn3, "attn_scale4": attn4}

    def forward_from_semantic_grids(
        self,
        inputs: torch.Tensor,
        semantic_grids: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        logits, _ = self.forward_from_semantic_grids_with_attention(inputs, semantic_grids)
        return logits

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.forward_from_semantic_grids(inputs, self.extract_semantic_grids(inputs))

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return {
            key: value
            for key, value in self.state_dict().items()
            if not key.startswith("base.backbone.")
        }

    def load_trainable_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        missing, unexpected = self.load_state_dict(state, strict=False)
        bad_miss = [k for k in missing if not k.startswith("base.backbone.")]
        if bad_miss or unexpected:
            raise RuntimeError(f"Adapter checkpoint mismatch: missing={bad_miss}, unexpected={unexpected}")
