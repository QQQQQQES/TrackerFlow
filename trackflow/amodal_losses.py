"""Losses for TrackFlow-Amodal v2: Joint Amodal Flow + Bernstein Polytope + Causal Weighting."""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from trackflow.amodal_model import TrackFlowAmodal


class TrackFlowAmodalLoss(nn.Module):
    """Joint Rectified Flow Matching on (a_ctrl, w_ctrl, amodal_target) + Physics & Privileged Losses."""

    def __init__(
        self,
        w_ego_flow: float = 1.0,
        w_yaw_flow: float = 0.5,
        w_target_flow: float = 1.0,
        w_waypoint: float = 0.5,
        w_gap: float = 0.25,
        w_polytope: float = 0.30,
        w_sfc: float = 1.50,
        w_clr_aux: float = 0.25,
        w_vis: float = 0.15,
        w_anchor_target: float = 0.35,
        w_heatmap: float = 0.35,
        blind_spot_weight: float = 0.25,
        maneuver_weight_alpha: float = 0.0,
    ):
        super().__init__()
        self.w_ego_flow = w_ego_flow
        self.w_yaw_flow = w_yaw_flow
        self.w_target_flow = w_target_flow
        self.w_waypoint = w_waypoint
        self.w_gap = w_gap
        self.w_polytope = w_polytope
        self.w_sfc = w_sfc
        self.w_clr_aux = w_clr_aux
        self.w_vis = w_vis
        self.w_anchor_target = w_anchor_target
        self.w_heatmap = w_heatmap
        self.blind_spot_weight = blind_spot_weight
        self.maneuver_weight_alpha = float(maneuver_weight_alpha)

    def forward(self, model: TrackFlowAmodal, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        ego_gt = batch["expert_traj"].float()  # (B, 12, 4)
        tgt_gt = batch["target_future_xyz_flu"].float()  # (B, 12, 3)
        vis_gt = batch["target_future_visible_mask"].float()  # (B, 12)
        anchor_tgt_gt = batch["target_anchor_xyz_vel_flu"].float()  # (B, 6)
        anchor_va = model.extract_anchor_vel_acc(batch)
        v0 = anchor_va[:, :3]
        blind_spot = batch.get("latest_switch_after_last_image")

        # 1) Fit exact GT 5th-order C1 Bernstein controls (closed-form, ~0.2 mm residual)
        a_gt, w_gt = model.bernstein.fit_gt_controls(ego_gt, v0)
        a1_n, w1_n, tgt1_n = model.normalize_state(a_gt, w_gt, tgt_gt)

        b = ego_gt.shape[0]
        device = ego_gt.device
        # Logit-normal flow time sampling + 15% exact t=0 anchor for sharp 1-2 step Euler inference
        t = torch.sigmoid(torch.randn((b,), device=device, dtype=torch.float32))
        t_zero_mask = torch.rand((b,), device=device) < 0.15
        t = torch.where(t_zero_mask, torch.zeros_like(t), t)
        t_3 = t.view(b, 1, 1)
        t_2 = t.view(b, 1)

        a0_n = torch.randn_like(a1_n)
        w0_n = torch.randn_like(w1_n)
        tgt0_n = torch.randn_like(tgt1_n)

        a_t = (1.0 - t_3) * a0_n + t_3 * a1_n
        w_t = (1.0 - t_2) * w0_n + t_2 * w1_n
        tgt_t = (1.0 - t_3) * tgt0_n + t_3 * tgt1_n

        va_gt = a1_n - a0_n
        vw_gt = w1_n - w0_n
        vtgt_gt = tgt1_n - tgt0_n

        context, anchor_tgt_pred, hm_logits, clr_pred = model.encode_context(batch)
        va_pred, vw_pred, vtgt_pred, vis_logits = model.predict_velocity(a_t, w_t, tgt_t, t, context)

        # Causal blind-spot weighting (reduces hallucinated braking on unobservable CRUISE->BRAKE switches)
        if blind_spot is not None:
            bs_mask = blind_spot.bool()
            w_causal = torch.where(bs_mask, self.blind_spot_weight, 1.0)
        else:
            bs_mask = None
            w_causal = torch.ones((b,), device=device, dtype=torch.float32)

        # 2) Rectified Flow Matching losses (optional single-variable lateral maneuver weighting)
        a_sq = (va_pred.float() - va_gt).pow(2).mean(dim=(1, 2))
        w_sq = (vw_pred.float() - vw_gt).pow(2).mean(dim=1)
        if self.maneuver_weight_alpha > 0.0:
            lat_mag = a_gt[:, :, 1].abs().mean(dim=1).clamp(0.0, 2.5)
            w_maneuver = 1.0 + self.maneuver_weight_alpha * lat_mag
            w_ego = w_causal * w_maneuver
            loss_ego_flow = (a_sq * w_ego).sum() / w_ego.sum().clamp(min=1e-4)
        else:
            w_maneuver = torch.ones_like(w_causal)
            loss_ego_flow = (a_sq * w_causal).mean()
        loss_yaw_flow = (w_sq * w_causal).mean()
        loss_target_flow = F.mse_loss(vtgt_pred.float(), vtgt_gt)

        if bs_mask is not None:
            blind_ego_flow = a_sq[bs_mask].mean() if bs_mask.any() else a_sq.new_zeros(())
            obs_ego_flow = a_sq[~bs_mask].mean() if (~bs_mask).any() else a_sq.new_zeros(())
        else:
            blind_ego_flow = a_sq.new_zeros(())
            obs_ego_flow = loss_ego_flow

        # 3) Implied clean controls & integrated waypoints (evaluated on cleaner steps t > 0.5)
        a_hat_n = a_t + (1.0 - t_3) * va_pred.float()
        w_hat_n = w_t + (1.0 - t_2) * vw_pred.float()
        tgt_hat_n = tgt_t + (1.0 - t_3) * vtgt_pred.float()
        a_hat, w_hat, tgt_hat = model.denormalize_state(a_hat_n, w_hat_n, tgt_hat_n)

        clean_w = (torch.clamp(t - 0.5, min=0.0) * 2.0).pow(2) * w_causal
        clean_denom = clean_w.sum().clamp(min=1e-4)

        # Direct waypoint reconstruction loss prevents double-integration endpoint drift
        ego_hat = model.bernstein.evaluate_waypoints(a_hat, w_hat, v0, project=False)
        wp_err = F.smooth_l1_loss(ego_hat, ego_gt, reduction="none").mean(dim=(1, 2))
        wp_w = clean_w * w_maneuver
        loss_waypoint = (wp_w * wp_err).sum() / wp_w.sum().clamp(min=1e-4)

        # Coupled relative tracking vector consistency
        rel_pred = tgt_hat - ego_hat[:, :, :3]
        rel_gt = tgt_gt - ego_gt[:, :, :3]
        gap_err = F.smooth_l1_loss(rel_pred, rel_gt, reduction="none").mean(dim=(1, 2))
        loss_gap = (clean_w * gap_err).sum() / clean_denom

        # 13-face polytope acceleration & yaw-rate hinge penalty directly on Bernstein control points
        poly_a, poly_w = model.bernstein.polytope_violation_loss(a_hat, w_hat)
        loss_polytope = (clean_w * (poly_a + poly_w)).sum() / clean_denom

        # Spatial SFC convex corridor polytope loss on Bernstein position control points c_2..c_5
        sfc_b = batch.get("sfc_b_flu")
        sfc_valid = batch.get("sfc_valid")
        if sfc_b is not None and sfc_valid is not None:
            sfc_viol = model.bernstein.sfc_corridor_violation_loss(a_hat, v0, sfc_b)
            # Apply on t > 0.35 (wider window so spatial safety gradient propagates strongly)
            sfc_w = (torch.clamp(t - 0.35, min=0.0) / 0.65).pow(2) * sfc_valid.float() * w_causal
            loss_sfc = (sfc_w * sfc_viol).sum() / sfc_w.sum().clamp(min=1e-4)
            # Auxiliary 14-direction local obstacle clearance supervision (forces backbone to encode near trees!)
            c2_drift = (2.0 * model.bernstein.horizon_s / 5.0) * v0.float()  # (B, 3)
            clr_gt = (sfc_b[:, 0, :].float() - torch.einsum("bd,md->bm", c2_drift, model.bernstein.sfc_normals)).clamp(-1.0, 2.5)
            clr_per_sample = F.smooth_l1_loss(clr_pred.float(), clr_gt, reduction="none").mean(dim=1)
            loss_clr_aux = (sfc_valid.float() * clr_per_sample).sum() / sfc_valid.float().sum().clamp(min=1e-4)
        else:
            loss_sfc = loss_polytope.new_zeros(())
            loss_clr_aux = loss_polytope.new_zeros(())

        # 4) Future visibility BCE (3x weight on occluded frames) + Privileged Anchor Target Aux + Person Heatmap Aux
        vis_weight = torch.where(vis_gt < 0.5, 3.0, 1.0)
        loss_vis = F.binary_cross_entropy_with_logits(vis_logits.float(), vis_gt, weight=vis_weight)
        loss_anchor_target = F.smooth_l1_loss(anchor_tgt_pred.float(), anchor_tgt_gt)

        pm_gt = batch.get("person_mask_gt")
        if pm_gt is not None:
            # Downsample binary person mask (B, K, H, W) -> (B, K, fh, fw) via max-pool so thin person stays active
            b_hm, k_hm, fh, fw = hm_logits.shape
            pm_small = F.adaptive_max_pool2d(pm_gt.float().reshape(b_hm * k_hm, 1, pm_gt.shape[-2], pm_gt.shape[-1]), (fh, fw)).squeeze(1)
            pos_w = torch.tensor(12.0, device=device, dtype=torch.float32)
            loss_heatmap = F.binary_cross_entropy_with_logits(hm_logits.float().reshape(b_hm * k_hm, fh, fw), pm_small, pos_weight=pos_w)
        else:
            loss_heatmap = loss_vis.new_zeros(())

        total = (
            self.w_ego_flow * loss_ego_flow
            + self.w_yaw_flow * loss_yaw_flow
            + self.w_target_flow * loss_target_flow
            + self.w_waypoint * loss_waypoint
            + self.w_gap * loss_gap
            + self.w_polytope * loss_polytope
            + self.w_sfc * loss_sfc
            + self.w_clr_aux * loss_clr_aux
            + self.w_vis * loss_vis
            + self.w_anchor_target * loss_anchor_target
            + self.w_heatmap * loss_heatmap
        )

        return {
            "total": total,
            "ego_flow": loss_ego_flow.detach(),
            "yaw_flow": loss_yaw_flow.detach(),
            "target_flow": loss_target_flow.detach(),
            "waypoint": loss_waypoint.detach(),
            "gap": loss_gap.detach(),
            "polytope": loss_polytope.detach(),
            "sfc": loss_sfc.detach(),
            "clr_aux": loss_clr_aux.detach(),
            "vis": loss_vis.detach(),
            "anchor_target": loss_anchor_target.detach(),
            "heatmap": loss_heatmap.detach(),
            "ego_flow_blind": blind_ego_flow.detach(),
            "ego_flow_obs": obs_ego_flow.detach(),
        }
