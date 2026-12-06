"""TrackFlow-Amodal v3: Causal-Clean Target-Centric Amodal World-Action Flow Policy.

Core upgrades over v2 (directly fixing closed-loop causal confusion + HOG 56% miss rate):
  1. Strict Causal-Clean Conditioning (ZERO a0 / ego-history / gravity shortcut):
     - Context encoder NEVER sees current acceleration a0, multi-frame ego velocity history,
       or gravity tilt (which all leak a0 and cause copy-last-acceleration runaway in closed loop).
     - Context receives ONLY current single-frame body velocity v0 (+ Gaussian noise sigma=0.2 m/s
       during training) and d_ref, while BoundedBernsteinHead uses exact v0 for C1 continuity.
  2. RGBD + Learned Person-Heatmap Attention + Prompt + Delay PE:
     - 4-channel RGB + Depth ResNet-18 backbone.
     - Learned dense Person Heatmap head (supervised by audit/person_mask during training only)
       produces differentiable soft-attention person tokens [expected cx, cy, depth, conf + RoI feat]
       on EVERY frame—eliminating blindness on the 56% of frames where HOG misses, while still
       fusing HOG prompts when available and emitting low-conf tokens during genuine tree occlusion.
  3. Structured Joint Amodal Flow DiT (21 tokens) + BoundedBernsteinHead:
     - Jointly denoises 4 ego accel ctrl pts + 5 yaw-rate ctrl pts + 12 amodal target 3D pts.
     - Closed-form differentiable 13-face polytope projection certifying
       ||a(t)||_2 <= 6.8 m/s^2 < 7.0 and |yaw_rate(t)| <= 1.50 rad/s < 1.57 for all t in [0, 0.96 s].
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

from trackflow.bernstein_dynamics import BoundedBernsteinHead


DEFAULT_TARGET_SHIFT = (4.5, 0.0, 0.0)
DEFAULT_TARGET_SCALE = (6.0, 3.0, 2.0)


def _sinusoidal_1d(positions: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=positions.device, dtype=torch.float32) / max(half - 1, 1)
    )
    args = positions.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def _sinusoidal_2d(h: int, w: int, dim: int, device: torch.device) -> torch.Tensor:
    assert dim % 2 == 0
    ys = torch.linspace(-1.0, 1.0, h, device=device)
    xs = torch.linspace(-1.0, 1.0, w, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    ey = _sinusoidal_1d(yy.reshape(-1) * math.pi, dim // 2)
    ex = _sinusoidal_1d(xx.reshape(-1) * math.pi, dim // 2)
    return torch.cat([ey, ex], dim=-1)


class SinusoidalMLP(nn.Module):
    def __init__(self, dim: int, scale: float = 1000.0):
        super().__init__()
        self.dim = dim
        self.scale = scale
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        orig_shape = values.shape
        emb = _sinusoidal_1d(values.reshape(-1) * self.scale, self.dim)
        return self.mlp(emb).reshape(*orig_shape, self.dim)


class RGBDPromptDelayEncoder(nn.Module):
    """Module 1: RGBD ResNet-18 + MinPool 6x10 Depth Geometry + Learned Person Heatmap + HOG Prompt + Delay PE."""

    def __init__(self, d_model: int = 256, grid_size: Tuple[int, int] = (6, 10)):
        super().__init__()
        backbone = resnet18(weights=None)
        self.depth_conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.rgb_conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        nn.init.kaiming_normal_(self.depth_conv1.weight, mode="fan_out", nonlinearity="relu")
        nn.init.kaiming_normal_(self.rgb_conv1.weight, mode="fan_out", nonlinearity="relu")

        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4  # 512 channels

        self.grid_size = grid_size
        self.global_depth_proj = nn.Sequential(
            nn.Linear(512, d_model),
            nn.LayerNorm(d_model),
        )
        # 512 ResNet channels + 4 exact depth-geometry channels [min_depth, avg_depth, valid_ratio, person_hm]
        self.spatial_proj = nn.Sequential(
            nn.Conv2d(512 + 4, d_model, kernel_size=1),
            nn.GroupNorm(8, d_model),
            nn.SiLU(),
        )

        # Learned dense person heatmap head on ResNet layer4 feature map (fh x fw)
        self.person_heatmap_head = nn.Sequential(
            nn.Conv2d(512, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, 1, kernel_size=1),
        )
        self.learned_person_proj = nn.Sequential(
            nn.Linear(512 + 4, d_model),  # [heatmap-pooled feat(512), cx, cy, depth_est, peak_prob]
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

        # Decoupled HOG Target Prompt fusion: [RoI feat (512) + box geom (6)] -> d_model
        self.roi_proj = nn.Sequential(
            nn.Linear(512, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.box_mlp = nn.Sequential(
            nn.Linear(6, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, d_model),
            nn.LayerNorm(d_model),
        )
        self.prompt_fuse = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        # Learnable [OCCLUDED] token for missing/occluded HOG prompt frames
        self.occluded_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # Continuous sensor delay PE: delta_t_k = decision_s - available_s[k] in seconds
        self.delay_pe = SinusoidalMLP(d_model, scale=200.0)

    def _build_spatial_tokens(
        self, feat_latest: torch.Tensor, depth_latest: torch.Tensor, hm_prob_latest: torch.Tensor
    ) -> torch.Tensor:
        """Build 6x10 spatial tokens combining ResNet features with exact MinPool depth geometry.

        Prevents thin foreground tree trunks from being averaged into 10 m background by AvgPool.
        """
        grid_feat = F.adaptive_avg_pool2d(feat_latest, self.grid_size)  # (B, 512, gh, gw)
        d = depth_latest.to(feat_latest.dtype)  # (B, 1, H, W)
        valid = d > 1e-4
        d_safe = torch.where(valid, d, torch.ones_like(d))
        min_d = -F.adaptive_max_pool2d(-d_safe, self.grid_size)
        avg_d = F.adaptive_avg_pool2d(d_safe, self.grid_size)
        val_ratio = F.adaptive_avg_pool2d(valid.to(feat_latest.dtype), self.grid_size)
        hm_grid = F.interpolate(
            hm_prob_latest.unsqueeze(1).to(feat_latest.dtype),
            size=self.grid_size,
            mode="bilinear",
            align_corners=False,
        )
        fused = torch.cat([grid_feat, min_d, avg_d, val_ratio, hm_grid], dim=1)  # (B, 516, gh, gw)
        spatial = self.spatial_proj(fused).flatten(2).transpose(1, 2)  # (B, gh*gw, D)
        pos2d = _sinusoidal_2d(self.grid_size[0], self.grid_size[1], spatial.shape[-1], spatial.device)
        return spatial + pos2d.unsqueeze(0).to(spatial.dtype)

    def forward(
        self,
        depth_obs: torch.Tensor,
        rgb_obs: Optional[torch.Tensor],
        prompt_mask: torch.Tensor,
        person_box_feat: torch.Tensor,
        prompt_valid: torch.Tensor,
        delay_s: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, k, _, h, w = depth_obs.shape
        xd = depth_obs.reshape(b * k, 1, h, w)
        stem = self.depth_conv1(xd)
        if rgb_obs is not None:
            xr = rgb_obs.reshape(b * k, 3, h, w)
            stem = stem + self.rgb_conv1(xr)

        feat = self.maxpool(self.relu(self.bn1(stem)))
        feat = self.layer1(feat)
        feat = self.layer2(feat)
        feat = self.layer3(feat)
        feat = self.layer4(feat)  # (B*K, 512, fh, fw)
        fh, fw = feat.shape[-2], feat.shape[-1]

        delay_emb = self.delay_pe(delay_s.clamp(0.0, 2.0))  # (B, K, D)

        # 1) Global scene temporal tokens
        pooled = feat.mean(dim=(2, 3)).reshape(b, k, 512)
        depth_temp = self.global_depth_proj(pooled) + delay_emb

        # 2) Learned person heatmap + soft-attention target token (works even when HOG misses!)
        hm_logits = self.person_heatmap_head(feat).squeeze(1)  # (B*K, fh, fw)
        hm_prob = torch.sigmoid(hm_logits)  # (B*K, fh, fw)
        hm_weight = hm_prob / hm_prob.sum(dim=(1, 2), keepdim=True).clamp(min=1e-4)

        ys = torch.linspace(0.5 / fh, 1.0 - 0.5 / fh, fh, device=feat.device, dtype=feat.dtype)
        xs = torch.linspace(0.5 / fw, 1.0 - 0.5 / fw, fw, device=feat.device, dtype=feat.dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        cx_est = (hm_weight * xx.unsqueeze(0)).sum(dim=(1, 2))
        cy_est = (hm_weight * yy.unsqueeze(0)).sum(dim=(1, 2))
        depth_small = F.adaptive_avg_pool2d(xd.to(feat.dtype), (fh, fw)).squeeze(1)
        d_est = (hm_weight * depth_small).sum(dim=(1, 2))
        peak_prob = hm_prob.amax(dim=(1, 2))

        hm_feat = (feat * hm_weight.unsqueeze(1)).sum(dim=(2, 3))  # (B*K, 512)
        learned_in = torch.cat(
            [hm_feat, cx_est.unsqueeze(-1), cy_est.unsqueeze(-1), d_est.unsqueeze(-1), peak_prob.unsqueeze(-1)],
            dim=-1,
        ).reshape(b, k, 512 + 4)
        learned_person_temp = self.learned_person_proj(learned_in) + delay_emb

        # 3) HOG target-centric RoI pooling + box geometry + [OCCLUDED] gate
        pm_small = F.interpolate(prompt_mask.reshape(b * k, 1, h, w), size=(fh, fw), mode="area")
        pm_sum = pm_small.sum(dim=(2, 3)).clamp(min=1e-5)
        roi_raw = (feat * pm_small).sum(dim=(2, 3)) / pm_sum
        roi_emb = self.roi_proj(roi_raw.reshape(b, k, 512))
        box_emb = self.box_mlp(person_box_feat.float())
        valid_tok = self.prompt_fuse(torch.cat([roi_emb, box_emb], dim=-1))

        occ_tok = self.occluded_token.expand(b, k, -1).to(valid_tok.dtype)
        pv = prompt_valid.bool().unsqueeze(-1)
        hog_temp = torch.where(pv, valid_tok, occ_tok) + delay_emb

        # 4) Latest-frame 2D spatial grid tokens (MinPool depth preserves sharp tree-trunk geometry!)
        latest = feat.reshape(b, k, 512, fh, fw)[:, -1]
        hm_latest = hm_prob.reshape(b, k, fh, fw)[:, -1]
        spatial_tok = self._build_spatial_tokens(latest, depth_obs[:, -1], hm_latest)

        return (
            depth_temp,
            learned_person_temp,
            hog_temp,
            spatial_tok,
            hm_logits.reshape(b, k, fh, fw),
            delay_emb,
        )

    @torch.no_grad()
    def encode_single_frame(
        self,
        depth_frame: torch.Tensor,
        prompt_mask: torch.Tensor,
        person_box_feat: torch.Tensor,
        prompt_valid: torch.Tensor,
        rgb_frame: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run ResNet-18 backbone ONCE on the newest camera frame for <10 ms streaming inference.

        Args:
          depth_frame:     (1, 1, H, W)
          prompt_mask:     (1, 1, H, W)
          person_box_feat: (1, 6)
          prompt_valid:    (1,) bool
        """
        h, w = depth_frame.shape[-2], depth_frame.shape[-1]
        stem = self.depth_conv1(depth_frame)
        if rgb_frame is not None:
            stem = stem + self.rgb_conv1(rgb_frame)
        feat = self.maxpool(self.relu(self.bn1(stem)))
        feat = self.layer1(feat)
        feat = self.layer2(feat)
        feat = self.layer3(feat)
        feat = self.layer4(feat)  # (1, 512, fh, fw)
        fh, fw = feat.shape[-2], feat.shape[-1]

        depth_tok = self.global_depth_proj(feat.mean(dim=(2, 3)))  # (1, D)

        hm_logits = self.person_heatmap_head(feat).squeeze(1)  # (1, fh, fw)
        hm_prob = torch.sigmoid(hm_logits)
        hm_weight = hm_prob / hm_prob.sum(dim=(1, 2), keepdim=True).clamp(min=1e-4)

        ys = torch.linspace(0.5 / fh, 1.0 - 0.5 / fh, fh, device=feat.device, dtype=feat.dtype)
        xs = torch.linspace(0.5 / fw, 1.0 - 0.5 / fw, fw, device=feat.device, dtype=feat.dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        cx_est = (hm_weight * xx.unsqueeze(0)).sum(dim=(1, 2))
        cy_est = (hm_weight * yy.unsqueeze(0)).sum(dim=(1, 2))
        depth_small = F.adaptive_avg_pool2d(depth_frame.to(feat.dtype), (fh, fw)).squeeze(1)
        d_est = (hm_weight * depth_small).sum(dim=(1, 2))
        peak_prob = hm_prob.amax(dim=(1, 2))

        hm_feat = (feat * hm_weight.unsqueeze(1)).sum(dim=(2, 3))
        learned_in = torch.cat(
            [hm_feat, cx_est.unsqueeze(-1), cy_est.unsqueeze(-1), d_est.unsqueeze(-1), peak_prob.unsqueeze(-1)],
            dim=-1,
        )
        learned_tok = self.learned_person_proj(learned_in)  # (1, D)

        pm_small = F.interpolate(prompt_mask, size=(fh, fw), mode="area")
        pm_sum = pm_small.sum(dim=(2, 3)).clamp(min=1e-5)
        roi_raw = (feat * pm_small).sum(dim=(2, 3)) / pm_sum
        roi_emb = self.roi_proj(roi_raw)
        box_emb = self.box_mlp(person_box_feat.float())
        valid_tok = self.prompt_fuse(torch.cat([roi_emb, box_emb], dim=-1))
        occ_tok = self.occluded_token.squeeze(1).to(valid_tok.dtype)
        hog_tok = torch.where(prompt_valid.bool().unsqueeze(-1), valid_tok, occ_tok)  # (1, D)

        spatial_tok = self._build_spatial_tokens(feat, depth_frame, hm_prob)

        return {
            "depth_tok": depth_tok,
            "learned_tok": learned_tok,
            "hog_tok": hog_tok,
            "spatial_tok": spatial_tok,
            "hm_prob": hm_prob,
        }


class AdaLNZeroDiTBlock(nn.Module):
    def __init__(self, d_model: int = 256, nhead: int = 8, mlp_ratio: float = 4.0, dropout: float = 0.05):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ctx_norm = nn.LayerNorm(d_model)

        self.norm3 = nn.LayerNorm(d_model, elementwise_affine=False)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )
        self.ada_ln = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 9 * d_model))
        nn.init.zeros_(self.ada_ln[-1].weight)
        nn.init.zeros_(self.ada_ln[-1].bias)

    @staticmethod
    def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(self, x: torch.Tensor, context: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = self.ada_ln(t_emb).chunk(9, dim=-1)
        h = self._modulate(self.norm1(x), s1, sc1)
        h_sa, _ = self.self_attn(h, h, h, need_weights=False)
        x = x + g1.unsqueeze(1) * h_sa

        h = self._modulate(self.norm2(x), s2, sc2)
        ctx = self.ctx_norm(context)
        h_ca, _ = self.cross_attn(h, ctx, ctx, need_weights=False)
        x = x + g2.unsqueeze(1) * h_ca

        h = self._modulate(self.norm3(x), s3, sc3)
        x = x + g3.unsqueeze(1) * self.mlp(h)
        return x


class LocalBEVEncoder(nn.Module):
    """Lightweight 2D CNN encoding 0.8 s pure-onboard Local BEV (3x32x32) -> 16 spatial tokens."""

    def __init__(self, d_model: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),  # 16x16
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),  # 8x8
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),  # 4x4
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, d_model, kernel_size=1),
            nn.GroupNorm(8, d_model),
            nn.SiLU(),
        )

    def forward(self, local_bev: torch.Tensor) -> torch.Tensor:
        feat = self.net(local_bev.float())  # (B, D, 4, 4)
        tokens = feat.flatten(2).transpose(1, 2)  # (B, 16, D)
        pos2d = _sinusoidal_2d(4, 4, tokens.shape[-1], tokens.device)
        return tokens + pos2d.unsqueeze(0).to(tokens.dtype)


class TrackFlowAmodal(nn.Module):
    """Causal-Clean Target-Centric Amodal World-Action Flow with C1-Anchored Bernstein Polytope Head."""

    def __init__(
        self,
        history_len: int = 6,
        horizon: int = 12,
        d_model: int = 256,
        nhead: int = 8,
        num_context_layers: int = 2,
        num_dit_layers: int = 4,
        grid_size: Tuple[int, int] = (6, 10),
        max_accel_mps2: float = 6.8,
        max_yaw_rate_radps: float = 1.50,
        v0_noise_std: float = 0.20,
        dropout: float = 0.10,
        use_bev: bool = False,
    ):
        super().__init__()
        self.history_len = history_len
        self.horizon = horizon
        self.d_model = d_model
        self.num_accel_ctrl = 4
        self.num_yaw_ctrl = 5
        self.v0_noise_std = float(v0_noise_std)
        self.use_bev = bool(use_bev)

        self.bernstein = BoundedBernsteinHead(
            horizon_s=0.96,
            num_steps=horizon,
            max_accel_mps2=max_accel_mps2,
            max_yaw_rate_radps=max_yaw_rate_radps,
        )
        self.register_buffer("accel_scale", torch.tensor(max_accel_mps2, dtype=torch.float32))
        self.register_buffer("yaw_rate_scale", torch.tensor(max_yaw_rate_radps, dtype=torch.float32))
        self.register_buffer("target_shift", torch.tensor(DEFAULT_TARGET_SHIFT, dtype=torch.float32))
        self.register_buffer("target_scale", torch.tensor(DEFAULT_TARGET_SCALE, dtype=torch.float32))

        # Module 1: RGBD + Learned Person Heatmap + HOG Prompt + Delay PE
        self.visual_encoder = RGBDPromptDelayEncoder(d_model=d_model, grid_size=grid_size)

        # Causal-clean anchor state: ONLY single-frame [v0(3), d_ref(1)] = 4 dims!
        # NO a0, NO multi-frame ego velocity history, NO gravity tilt!
        self.anchor_state_enc = nn.Sequential(
            nn.Linear(4, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        # Modality type embeddings: [anchor_v0, scene_hist, learned_person_hist, hog_hist, spatial_grid]
        self.ctx_type_emb = nn.Embedding(5, d_model)
        if self.use_bev:
            self.bev_encoder = LocalBEVEncoder(d_model=d_model)
            self.bev_type_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        ctx_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.context_encoder = nn.TransformerEncoder(ctx_layer, num_layers=num_context_layers)

        # Training-only privileged anchor target head
        self.anchor_target_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 6),
        )
        # Training-only auxiliary 14-direction local obstacle clearance head (zero inference cost)
        self.clearance_aux_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 14),
        )

        # Module 2: Structured 21-token Joint Amodal Flow DiT
        self.flow_time_emb = SinusoidalMLP(d_model, scale=1000.0)
        self.accel_in = nn.Sequential(nn.Linear(3, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.yaw_in = nn.Sequential(nn.Linear(1, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.target_in = nn.Sequential(nn.Linear(3, d_model), nn.SiLU(), nn.Linear(d_model, d_model))

        self.token_pos_emb = nn.Parameter(
            torch.randn(1, self.num_accel_ctrl + self.num_yaw_ctrl + horizon, d_model) * 0.02
        )
        self.dit_blocks = nn.ModuleList(
            [AdaLNZeroDiTBlock(d_model=d_model, nhead=nhead, dropout=dropout) for _ in range(num_dit_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        self.accel_vel_head = nn.Linear(d_model, 3)
        self.yaw_vel_head = nn.Linear(d_model, 1)
        self.target_vel_head = nn.Linear(d_model, 3)
        for head in (self.accel_vel_head, self.yaw_vel_head, self.target_vel_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

        self.visibility_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )

    def normalize_state(
        self, a_ctrl: torch.Tensor, w_ctrl: torch.Tensor, target_xyz: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            a_ctrl / self.accel_scale,
            w_ctrl / self.yaw_rate_scale,
            (target_xyz - self.target_shift) / self.target_scale,
        )

    def denormalize_state(
        self, a_norm: torch.Tensor, w_norm: torch.Tensor, tgt_norm: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            a_norm * self.accel_scale,
            w_norm * self.yaw_rate_scale,
            tgt_norm * self.target_scale + self.target_shift,
        )

    @staticmethod
    def extract_anchor_vel_acc(batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        if "anchor_ego_vel_acc_flu" in batch and batch["anchor_ego_vel_acc_flu"] is not None:
            return batch["anchor_ego_vel_acc_flu"].float()
        ego_v = batch["ego_state"][:, -1, :3].float()
        return torch.cat([ego_v, torch.zeros_like(ego_v)], dim=-1)

    @staticmethod
    def extract_delay_s(batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        if "available_s" in batch and "decision_s" in batch:
            dt = batch["decision_s"].double().unsqueeze(1) - batch["available_s"].double()
            return dt.clamp(min=0.0, max=2.0).float()
        k = batch["depth_obs"].shape[1]
        b = batch["depth_obs"].shape[0]
        return (
            torch.arange(k - 1, -1, -1, device=batch["depth_obs"].device, dtype=torch.float32)
            .unsqueeze(0)
            .expand(b, k)
            * 0.08
        )

    def encode_context(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        depth_obs = batch["depth_obs"]
        rgb_obs = batch.get("rgb_obs")
        prompt_mask = batch["prompt_mask"]
        box_feat = batch["person_box_feat"]
        prompt_valid = batch["prompt_valid"]
        anchor_va = self.extract_anchor_vel_acc(batch)
        v0 = anchor_va[:, :3]
        if self.training and self.v0_noise_std > 0:
            v0 = v0 + torch.randn_like(v0) * self.v0_noise_std
        delay_s = self.extract_delay_s(batch)
        d_ref = batch.get("d_ref")
        if d_ref is None:
            d_ref = torch.full((v0.shape[0], 1), 3.0, device=v0.device, dtype=v0.dtype)

        depth_temp, learned_person_temp, hog_temp, spatial_tok, hm_logits, _ = self.visual_encoder(
            depth_obs=depth_obs,
            rgb_obs=rgb_obs,
            prompt_mask=prompt_mask,
            person_box_feat=box_feat,
            prompt_valid=prompt_valid,
            delay_s=delay_s,
        )
        anchor_tok = self.anchor_state_enc(torch.cat([v0, d_ref.float()], dim=-1)).unsqueeze(1)

        t0, t1, t2, t3, t4 = [self.ctx_type_emb.weight[i].view(1, 1, -1) for i in range(5)]
        tok_list = [
            anchor_tok + t0,
            depth_temp + t1,
            learned_person_temp + t2,
            hog_temp + t3,
            spatial_tok + t4,
        ]
        if self.use_bev:
            bev = batch.get("local_bev")
            if bev is None:
                bev = torch.zeros((v0.shape[0], 3, 32, 32), device=v0.device, dtype=torch.float32)
            tok_list.append(self.bev_encoder(bev) + self.bev_type_emb)
        tokens = torch.cat(tok_list, dim=1)
        context = self.context_encoder(tokens)
        anchor_target_pred = self.anchor_target_head(context[:, 0])
        clearance_pred = self.clearance_aux_head(context[:, 0])
        return context, anchor_target_pred, hm_logits, clearance_pred

    def predict_velocity(
        self,
        a_t_norm: torch.Tensor,
        w_t_norm: torch.Tensor,
        tgt_t_norm: torch.Tensor,
        t: torch.Tensor,
        context: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        t_emb = self.flow_time_emb(t)
        h_a = self.accel_in(a_t_norm)
        h_w = self.yaw_in(w_t_norm.unsqueeze(-1))
        h_tgt = self.target_in(tgt_t_norm)

        h = torch.cat([h_a, h_w, h_tgt], dim=1) + self.token_pos_emb
        for blk in self.dit_blocks:
            h = blk(h, context, t_emb)
        h = self.final_norm(h)

        n_a = self.num_accel_ctrl
        n_w = self.num_yaw_ctrl
        va = self.accel_vel_head(h[:, :n_a])
        vw = self.yaw_vel_head(h[:, n_a : n_a + n_w]).squeeze(-1)
        vtgt = self.target_vel_head(h[:, n_a + n_w :])
        vis_logits = self.visibility_head(h[:, n_a + n_w :]).squeeze(-1)
        return va, vw, vtgt, vis_logits

    @torch.no_grad()
    def sample(
        self,
        batch: Dict[str, torch.Tensor],
        steps: int = 6,
        project_dynamics: bool = True,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        """Heun 2nd-order Rectified Flow ODE sampler + exact Bernstein polytope projection."""
        context, anchor_target_pred, hm_logits, _ = self.encode_context(batch)
        anchor_va = self.extract_anchor_vel_acc(batch)
        v0 = anchor_va[:, :3]
        b = v0.shape[0]
        device = v0.device

        a = torch.randn((b, self.num_accel_ctrl, 3), device=device, dtype=torch.float32, generator=generator)
        w = torch.randn((b, self.num_yaw_ctrl), device=device, dtype=torch.float32, generator=generator)
        tgt = torch.randn((b, self.horizon, 3), device=device, dtype=torch.float32, generator=generator)
        dt = 1.0 / steps
        vis_logits = None

        for i in range(steps):
            t0 = torch.full((b,), i * dt, device=device, dtype=torch.float32)
            va0, vw0, vt0, vis_logits = self.predict_velocity(a, w, tgt, t0, context)
            a_e, w_e, tgt_e = a + dt * va0, w + dt * vw0, tgt + dt * vt0
            if i < steps - 1:
                t1 = torch.full((b,), (i + 1) * dt, device=device, dtype=torch.float32)
                va1, vw1, vt1, vis_logits = self.predict_velocity(a_e, w_e, tgt_e, t1, context)
                a = a + 0.5 * dt * (va0 + va1)
                w = w + 0.5 * dt * (vw0 + vw1)
                tgt = tgt + 0.5 * dt * (vt0 + vt1)
            else:
                a, w, tgt = a_e, w_e, tgt_e

        a_raw, w_raw, tgt_xyz = self.denormalize_state(a, w, tgt)
        a_safe, w_safe = self.bernstein.project_controls(a_raw, w_raw) if project_dynamics else (a_raw, w_raw)
        ego_traj = self.bernstein.evaluate_waypoints(a_safe, w_safe, v0, project=False)
        ego_traj_raw = self.bernstein.evaluate_waypoints(a_raw, w_raw, v0, project=False)
        cert = self.bernstein.continuous_bounds_certificate(a_safe, w_safe)

        return {
            "ego_traj": ego_traj,
            "ego_traj_raw": ego_traj_raw,
            "a_ctrl": a_safe,
            "w_ctrl": w_safe,
            "a_ctrl_raw": a_raw,
            "w_ctrl_raw": w_raw,
            "target_traj": tgt_xyz,
            "vis_prob": torch.sigmoid(vis_logits),
            "anchor_target_pred": anchor_target_pred,
            "person_heatmap_prob": torch.sigmoid(hm_logits),
            **cert,
        }

    @torch.no_grad()
    def sample_cached_multi(
        self,
        cached_frames: list[Dict[str, torch.Tensor]],
        v0: torch.Tensor,
        delay_s: torch.Tensor,
        d_ref: torch.Tensor,
        num_hypotheses: int = 4,
        steps: int = 2,
        project_dynamics: bool = True,
        noise_scale: float = 0.5,
        local_bev: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Fast <10 ms streaming multi-hypothesis Euler sampler using cached per-frame visual tokens.

        Hypothesis 0 starts from x_0 = 0 (deterministic mean flow); hypotheses 1..N-1 use fixed-seed
        structured noise so predictions are 100% deterministic across ticks (zero temporal jitter)
        while exploring multimodal bypass trajectories in parallel on GPU.
        """
        device = v0.device
        delay_emb = self.visual_encoder.delay_pe(delay_s.clamp(0.0, 2.0))  # (1, K, D)
        depth_temp = torch.cat([f["depth_tok"] for f in cached_frames], dim=0).unsqueeze(0) + delay_emb
        learned_temp = torch.cat([f["learned_tok"] for f in cached_frames], dim=0).unsqueeze(0) + delay_emb
        hog_temp = torch.cat([f["hog_tok"] for f in cached_frames], dim=0).unsqueeze(0) + delay_emb
        spatial_tok = cached_frames[-1]["spatial_tok"]  # (1, 28, D)

        anchor_tok = self.anchor_state_enc(torch.cat([v0.float(), d_ref.float()], dim=-1)).unsqueeze(1)
        t0, t1, t2, t3, t4 = [self.ctx_type_emb.weight[i].view(1, 1, -1) for i in range(5)]
        tok_list = [
            anchor_tok + t0,
            depth_temp + t1,
            learned_temp + t2,
            hog_temp + t3,
            spatial_tok + t4,
        ]
        if self.use_bev:
            bev_in = local_bev if local_bev is not None else torch.zeros((1, 3, 32, 32), device=device, dtype=torch.float32)
            tok_list.append(self.bev_encoder(bev_in) + self.bev_type_emb)
        tokens = torch.cat(tok_list, dim=1)
        context = self.context_encoder(tokens)  # (1, 47, D)
        anchor_target_pred = self.anchor_target_head(context[:, 0])

        n_h = max(1, int(num_hypotheses))
        ctx_batch = context.expand(n_h, -1, -1)

        # Deterministic fixed-seed noise bank: hyp 0 = zero noise, hyps 1..N-1 = fixed diverse noise
        gen = torch.Generator(device=device)
        gen.manual_seed(12345)
        a = torch.randn((n_h, self.num_accel_ctrl, 3), device=device, dtype=torch.float32, generator=gen) * noise_scale
        w = torch.randn((n_h, self.num_yaw_ctrl), device=device, dtype=torch.float32, generator=gen) * noise_scale
        tgt = torch.randn((n_h, self.horizon, 3), device=device, dtype=torch.float32, generator=gen) * noise_scale
        a[0].zero_()
        w[0].zero_()
        tgt[0].zero_()

        dt = 1.0 / float(steps)
        vis_logits = None
        for i in range(steps):
            t_cur = torch.full((n_h,), i * dt, device=device, dtype=torch.float32)
            va, vw, vt, vis_logits = self.predict_velocity(a, w, tgt, t_cur, ctx_batch)
            a = a + dt * va
            w = w + dt * vw
            tgt = tgt + dt * vt

        a_raw, w_raw, tgt_xyz = self.denormalize_state(a, w, tgt)
        a_safe, w_safe = self.bernstein.project_controls(a_raw, w_raw) if project_dynamics else (a_raw, w_raw)
        v0_b = v0.float().expand(n_h, -1)
        ego_traj = self.bernstein.evaluate_waypoints(a_safe, w_safe, v0_b, project=False)
        cert = self.bernstein.continuous_bounds_certificate(a_safe, w_safe)

        return {
            "ego_traj": ego_traj,          # (N, 12, 4)
            "a_ctrl": a_safe,              # (N, 4, 3)
            "w_ctrl": w_safe,              # (N, 5)
            "target_traj": tgt_xyz,        # (N, 12, 3)
            "vis_prob": torch.sigmoid(vis_logits),  # (N, 12)
            "anchor_target_pred": anchor_target_pred,
            "hm_prob_latest": cached_frames[-1]["hm_prob"],  # (1, fh, fw)
            **cert,
        }
