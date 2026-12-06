#!/usr/bin/env python3
"""Train TrackFlow-Amodal v6 on FastRAM cache or finalized episode.h5 datasets (RTX 4070 12 GB ready)."""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Sampler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
COLLECTOR_V3 = REPO_ROOT / "collector"
if str(COLLECTOR_V3) not in sys.path:
    sys.path.insert(0, str(COLLECTOR_V3))

from dataset import TrackingHDF5Dataset  # noqa: E402
from trackflow.amodal_losses import TrackFlowAmodalLoss  # noqa: E402
from trackflow.amodal_model import TrackFlowAmodal  # noqa: E402
from trackflow.fast_cache_dataset import FastCacheDataset, prepare_gpu_batch  # noqa: E402


def discover_h5_files(data_dirs: List[Path], runs_manifest: Path | None) -> List[Path]:
    roots: List[Path] = list(data_dirs)
    if runs_manifest is not None:
        for line in runs_manifest.read_text().splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                roots.append(Path(s))
    found: List[Path] = []
    for r in roots:
        if r.is_file() and r.name == "episode.h5":
            found.append(r)
        elif r.is_dir():
            for p in sorted(r.rglob("episode.h5")):
                if all(not part.endswith(".partial") for part in p.parts):
                    found.append(p)
    unique = list(dict.fromkeys(found))
    if not unique:
        raise FileNotFoundError(f"No finalized episode.h5 found in {roots}")
    return unique


def split_episodes(files: List[Path], val_ratio: float, seed: int):
    rng = random.Random(seed)
    shuffled = list(files)
    rng.shuffle(shuffled)
    if len(shuffled) == 1:
        return shuffled, shuffled
    n_val = max(1, int(round(len(shuffled) * val_ratio)))
    n_val = min(n_val, len(shuffled) - 1)
    return sorted(shuffled[n_val:]), sorted(shuffled[:n_val])


def build_dataset(files: List[Path], augment: bool, delay_jitter: bool, max_depth: float, use_rgb: bool = False):
    datasets = []
    for p in files:
        try:
            ds = TrackingHDF5Dataset(
                p,
                history_len=6,
                max_depth=max_depth,
                augment=augment,
                action="realized",
                delay_jitter=delay_jitter,
                include_privileged=True,
                depth_only=not use_rgb,
            )
            if len(ds) > 0:
                datasets.append(ds)
        except Exception as exc:
            print(f"[warn] skipping {p}: {exc}", flush=True)
    if not datasets:
        raise RuntimeError("No valid episode.h5 with privileged TrackFlow-Amodal fields found.")
    return ConcatDataset(datasets)


class EpisodeBlockSampler(Sampler[int]):
    """HDD-friendly hierarchical shuffle: shuffles episodes into small blocks (~2-3 GB)
    that fit inside OS page cache, then shuffles all anchors inside each block."""

    def __init__(self, concat_ds: ConcatDataset, episodes_per_block: int = 12, seed: int = 2026):
        self.concat_ds = concat_ds
        self.episodes_per_block = max(1, int(episodes_per_block))
        self.seed = int(seed)
        self.epoch = 0
        self.ep_ranges: List[tuple[int, int]] = []
        start = 0
        for end in concat_ds.cumulative_sizes:
            self.ep_ranges.append((start, end))
            start = end

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 9973)
        ep_order = list(range(len(self.ep_ranges)))
        rng.shuffle(ep_order)
        indices: List[int] = []
        for i in range(0, len(ep_order), self.episodes_per_block):
            block_eps = ep_order[i : i + self.episodes_per_block]
            block_idx: List[int] = []
            for e in block_eps:
                lo, hi = self.ep_ranges[e]
                block_idx.extend(range(lo, hi))
            rng.shuffle(block_idx)
            indices.extend(block_idx)
        return iter(indices)

    def __len__(self) -> int:
        return len(self.concat_ds)


def move_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def update_ema(ema_model: TrackFlowAmodal, model: TrackFlowAmodal, decay: float):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.copy_(b)


@torch.no_grad()
def evaluate(
    model: TrackFlowAmodal,
    criterion: TrackFlowAmodalLoss,
    loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
    sample_steps: int = 6,
    max_batches: int = 0,
    fast_cache: bool = False,
) -> Dict[str, float]:
    model.eval()
    totals: Dict[str, float] = {}
    n_samples = 0
    viol_a_count = 0
    viol_w_count = 0
    max_a_seen = 0.0
    max_w_seen = 0.0
    blind_delta_a = 0.0
    bev_delta_a = 0.0
    gen = torch.Generator(device=device)
    gen.manual_seed(42)

    for bi, batch in enumerate(loader):
        if max_batches > 0 and bi >= max_batches:
            break
        batch = prepare_gpu_batch(batch, device, augment=False) if fast_cache else move_batch(batch, device)
        b = batch["expert_traj"].shape[0]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            losses = criterion(model, batch)
            pred = model.sample(batch, steps=sample_steps, project_dynamics=True, generator=gen)
            if bi == 0:
                blind_batch = dict(batch)
                blind_batch["depth_obs"] = torch.zeros_like(batch["depth_obs"])
                if "rgb_obs" in batch:
                    blind_batch["rgb_obs"] = torch.zeros_like(batch["rgb_obs"])
                if "local_bev" in batch:
                    blind_batch["local_bev"] = torch.zeros_like(batch["local_bev"])
                blind_batch["prompt_mask"] = torch.zeros_like(batch["prompt_mask"])
                blind_batch["person_box_feat"] = torch.zeros_like(batch["person_box_feat"])
                blind_batch["prompt_valid"] = torch.zeros_like(batch["prompt_valid"])
                gen_b = torch.Generator(device=device).manual_seed(42)
                pred_blind = model.sample(blind_batch, steps=sample_steps, project_dynamics=True, generator=gen_b)
                blind_delta_a = float(torch.linalg.norm(pred["a_ctrl"].float() - pred_blind["a_ctrl"].float(), dim=-1).mean().item())
                if getattr(model, "use_bev", False) and "local_bev" in batch:
                    nb = dict(batch)
                    nb["local_bev"] = torch.zeros_like(batch["local_bev"])
                    gen_bv = torch.Generator(device=device).manual_seed(42)
                    pred_nobev = model.sample(nb, steps=sample_steps, project_dynamics=True, generator=gen_bv)
                    bev_delta_a = float(torch.linalg.norm(pred["a_ctrl"].float() - pred_nobev["a_ctrl"].float(), dim=-1).mean().item())

        ego_gt = batch["expert_traj"].float()
        tgt_gt = batch["target_future_xyz_flu"].float()
        vis_gt = batch["target_future_visible_mask"].float()

        ego_pred = pred["ego_traj"].float()
        tgt_pred = pred["target_traj"].float()

        ego_err = torch.linalg.norm(ego_pred[:, :, :3] - ego_gt[:, :, :3], dim=-1)
        tgt_err = torch.linalg.norm(tgt_pred - tgt_gt, dim=-1)
        yaw_err_deg = (ego_pred[:, :, 3] - ego_gt[:, :, 3]).abs() * (180.0 / math.pi)

        gap_pred = torch.linalg.norm((tgt_pred - ego_pred[:, :, :3])[:, :, :2], dim=-1)
        gap_gt = torch.linalg.norm((tgt_gt - ego_gt[:, :, :3])[:, :, :2], dim=-1)
        rel_gap_mae = (gap_pred - gap_gt).abs().mean()
        vis_acc = ((pred["vis_prob"] >= 0.5).float() == vis_gt).float().mean()

        a_hull = pred["max_accel_hull"]
        w_hull = pred["max_yaw_rate_hull"]
        viol_a_count += int((a_hull > 7.0).sum().item())
        viol_w_count += int((w_hull > 1.57).sum().item())
        max_a_seen = max(max_a_seen, float(a_hull.max().item()))
        max_w_seen = max(max_w_seen, float(w_hull.max().item()))

        metrics = {
            "val_loss": float(losses["total"].item()),
            "val_ego_flow": float(losses["ego_flow"].item()),
            "val_target_flow": float(losses["target_flow"].item()),
            "val_sfc": float(losses["sfc"].item()),
            "val_clr_aux": float(losses["clr_aux"].item()),
            "val_ego_ade_m": float(ego_err.mean().item()),
            "val_ego_fde_m": float(ego_err[:, -1].mean().item()),
            "val_ego_yaw_mae_deg": float(yaw_err_deg.mean().item()),
            "val_target_ade_m": float(tgt_err.mean().item()),
            "val_target_fde_m": float(tgt_err[:, -1].mean().item()),
            "val_rel_gap_mae_m": float(rel_gap_mae.item()),
            "val_vis_acc": float(vis_acc.item()),
        }
        for k, v in metrics.items():
            totals[k] = totals.get(k, 0.0) + v * b
        n_samples += b

    out = {k: v / max(n_samples, 1) for k, v in totals.items()}
    out["val_max_accel_hull"] = max_a_seen
    out["val_max_yaw_rate_hull"] = max_w_seen
    out["val_accel_viol_rate"] = viol_a_count / max(n_samples, 1)
    out["val_yaw_viol_rate"] = viol_w_count / max(n_samples, 1)
    out["val_blind_delta_a"] = blind_delta_a
    out["val_bev_delta_a"] = bev_delta_a
    return out


def main():
    parser = argparse.ArgumentParser(description="Train TrackFlow-Amodal v6 (FastRAM + 0.8s Local BEV + TruthPrompt).")
    parser.add_argument("--data-dirs", type=Path, nargs="*", default=[])
    parser.add_argument("--runs-manifest", type=Path, default=None, help="Text file listing run directories")
    parser.add_argument("--dagger-manifest", type=Path, default=None, help="Optional DAgger run manifest (split into train+val, train oversampled)")
    parser.add_argument("--dagger-repeat", type=int, default=2, help="Oversampling factor for DAgger recovery episodes in training")
    parser.add_argument("--resume-weights", type=Path, default=None, help="Initialize model & EMA from an existing checkpoint")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=3e-4)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--maneuver-weight-alpha", type=float, default=0.0, help="Single-variable ablation: lateral maneuver importance weight alpha (0.0 = uniform v5)")
    parser.add_argument("--grid-h", type=int, default=6)
    parser.add_argument("--grid-w", type=int, default=10)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--dit-layers", type=int, default=4)
    parser.add_argument("--delay-jitter", action="store_true")
    parser.add_argument("--use-rgb", action="store_true", help="Include RGB stream (slower HDD I/O; default is Sim-to-Real depth-only)")
    parser.add_argument("--fast-cache", type=Path, default=None, help="Path to /dev/shm fast RAM cache from build_fast_cache.py")
    parser.add_argument("--prompt-source", type=str, choices=("truth", "hog"), default="truth", help="Prompt box source when using --fast-cache")
    parser.add_argument("--use-bev", action="store_true", help="Enable 0.8 s pure-onboard Local BEV obstacle encoder (16 spatial tokens)")
    parser.add_argument("--max-train-anchors", type=int, default=0, help="Optional anchor cap for 2-min Gate-1 overfit tests")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--sample-steps", type=int, default=6)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-steps", type=int, default=0, help="Optional step cap for smoke tests")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    use_fast_cache = args.fast_cache is not None
    if use_fast_cache:
        cache_meta = json.loads((args.fast_cache / "meta.json").read_text())
        train_ds = FastCacheDataset(
            args.fast_cache,
            split="train",
            prompt_source=args.prompt_source,
            dagger_repeat=args.dagger_repeat,
            delay_jitter=args.delay_jitter,
            max_anchors=args.max_train_anchors,
        )
        val_ds = FastCacheDataset(
            args.fast_cache,
            split="val",
            prompt_source=args.prompt_source,
            dagger_repeat=1,
            delay_jitter=False,
        )
        train_sampler = None
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=device.type == "cuda",
            drop_last=len(train_ds) >= args.batch_size,
            persistent_workers=args.workers > 0,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=min(args.workers, 2),
            pin_memory=device.type == "cuda",
            persistent_workers=min(args.workers, 2) > 0,
        )
        n_tr_ep = cache_meta["splits"]["train"]["episodes"] - cache_meta["splits"]["train"]["dagger_episodes"]
        n_tr_dag = cache_meta["splits"]["train"]["dagger_episodes"]
        n_va_ep = cache_meta["splits"]["val"]["episodes"]
        n_va_dag = cache_meta["splits"]["val"]["dagger_episodes"]
        train_files, dagger_train_unique, all_val_files, dagger_val_files = [None]*n_tr_ep, [None]*n_tr_dag, [None]*n_va_ep, [None]*n_va_dag
        val_files = [None] * (n_va_ep - n_va_dag)
    else:
        files = discover_h5_files(args.data_dirs, args.runs_manifest)
        train_files, val_files = split_episodes(files, args.val_ratio, args.seed)
        dagger_train_unique: List[Path] = []
        dagger_val_files: List[Path] = []
        dagger_train_files: List[Path] = []
        if args.dagger_manifest is not None:
            dagger_files = discover_h5_files([], args.dagger_manifest)
            dagger_train_unique, dagger_val_files = split_episodes(dagger_files, args.val_ratio, args.seed)
            dagger_train_files = dagger_train_unique * max(1, int(args.dagger_repeat))
        all_train_files = train_files + dagger_train_files
        all_val_files = val_files + dagger_val_files
        train_ds = build_dataset(
            all_train_files,
            augment=not args.no_augment,
            delay_jitter=args.delay_jitter,
            max_depth=15.0,
            use_rgb=args.use_rgb,
        )
        val_ds = build_dataset(all_val_files, augment=False, delay_jitter=False, max_depth=15.0, use_rgb=args.use_rgb)

        train_sampler = EpisodeBlockSampler(train_ds, episodes_per_block=12, seed=args.seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            sampler=train_sampler,
            num_workers=args.workers,
            pin_memory=device.type == "cuda",
            drop_last=len(train_ds) >= args.batch_size,
            persistent_workers=args.workers > 0,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=min(args.workers, 2),
            pin_memory=device.type == "cuda",
            persistent_workers=min(args.workers, 2) > 0,
        )

    model = TrackFlowAmodal(
        history_len=6,
        horizon=12,
        d_model=args.d_model,
        num_dit_layers=args.dit_layers,
        grid_size=(args.grid_h, args.grid_w),
        dropout=args.dropout,
        use_bev=args.use_bev,
    ).to(device)
    if args.resume_weights is not None:
        prev = torch.load(args.resume_weights, map_location=device, weights_only=False)
        sd = prev["ema_model"] if "ema_model" in prev else prev["model"]
        model.load_state_dict(sd, strict=True)
        print(f"Loaded initial weights from {args.resume_weights}", flush=True)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    criterion = TrackFlowAmodalLoss(maneuver_weight_alpha=args.maneuver_weight_alpha)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    total_steps = args.max_steps if args.max_steps > 0 else max(1, args.epochs * max(1, len(train_loader) // args.grad_accum))

    def lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        prog = (step - args.warmup_steps) / float(max(1, total_steps - args.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    n_params = sum(p.numel() for p in model.parameters())
    cfg = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "data_dirs": [str(p) for p in args.data_dirs],
        "grid_size": [args.grid_h, args.grid_w],
        "num_train_episodes": len(train_files),
        "num_dagger_train_episodes": len(dagger_train_unique),
        "num_val_episodes": len(all_val_files),
        "num_dagger_val_episodes": len(dagger_val_files),
        "num_train_anchors": len(train_ds),
        "num_val_anchors": len(val_ds),
        "params": n_params,
        "device": str(device),
        "bf16": use_bf16,
        "use_bev": args.use_bev,
        "input_depth_hw": [135, 240] if use_fast_cache else [270, 480],
        "architecture": (
            "TrackFlowAmodal_v6_FastRAM_LocalBEV0p8s_TruthPrompt"
            if args.use_bev
            else "TrackFlowAmodal_v5_MinPool6x10_ClearanceAux_SFCPolytope_HFlip"
        ),
    }
    (args.out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(
        f"TrackFlow-Amodal v6 | params={n_params/1e6:.2f}M | grid=({args.grid_h},{args.grid_w}) | "
        f"device={device} bf16={use_bf16} | "
        f"train={len(train_files)}+{len(dagger_train_unique)}x{args.dagger_repeat} eps ({len(train_ds)} anchors) | "
        f"val={len(val_files)}+{len(dagger_val_files)} eps ({len(val_ds)} anchors)",
        flush=True,
    )

    best_score = float("inf")
    global_step = 0
    metrics_path = args.out_dir / "metrics.jsonl"

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, args.epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        t0 = time.time()
        epoch_logs: Dict[str, float] = {}
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for bi, batch in enumerate(train_loader, start=1):
            batch = (
                prepare_gpu_batch(batch, device, augment=not args.no_augment)
                if use_fast_cache
                else move_batch(batch, device)
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                losses = criterion(model, batch)
                loss = losses["total"] / args.grad_accum
            loss.backward()

            if bi % args.grad_accum == 0 or bi == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                update_ema(ema_model, model, args.ema_decay)
                global_step += 1

            for k, v in losses.items():
                epoch_logs[k] = epoch_logs.get(k, 0.0) + float(v.item())
            n_batches += 1

            if args.max_steps > 0 and global_step >= args.max_steps:
                break

        train_summary = {f"train_{k}": v / max(n_batches, 1) for k, v in epoch_logs.items()}
        rec = {
            "epoch": epoch,
            "step": global_step,
            "lr": scheduler.get_last_lr()[0],
            "epoch_s": round(time.time() - t0, 2),
            **train_summary,
        }

        if epoch % args.val_every == 0 or epoch == args.epochs or (args.max_steps > 0 and global_step >= args.max_steps):
            val_metrics = evaluate(
                ema_model,
                criterion,
                val_loader,
                device,
                use_bf16=use_bf16,
                sample_steps=args.sample_steps,
                max_batches=4 if args.max_steps > 0 else 0,
                fast_cache=use_fast_cache,
            )
            rec.update(val_metrics)
            if device.type == "cuda":
                rec["peak_vram_mb"] = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)

            val_score = val_metrics["val_ego_ade_m"] + 1.0 * val_metrics["val_sfc"]
            val_metrics["val_score"] = val_score
            rec["val_score"] = val_score
            ckpt = {
                "epoch": epoch,
                "step": global_step,
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": cfg,
                "val_metrics": val_metrics,
            }
            torch.save(ckpt, args.out_dir / "last.pt")
            if val_score < best_score:
                best_score = val_score
                torch.save(ckpt, args.out_dir / "best.pt")

        with metrics_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"[ep {epoch:03d} | step {global_step:05d} | {rec['epoch_s']:.1f}s] "
            f"loss={rec['train_total']:.4f} (a={rec['train_ego_flow']:.3f}, w={rec['train_yaw_flow']:.3f}, "
            f"tgt={rec['train_target_flow']:.3f}, sfc={rec['train_sfc']:.3f}, clr={rec['train_clr_aux']:.3f}) | "
            + (
                f"val_ego_ade={rec['val_ego_ade_m']:.3f}m val_sfc={rec['val_sfc']:.4f} val_clr={rec['val_clr_aux']:.3f} "
                f"val_tgt={rec['val_target_ade_m']:.3f}m blind_da={rec['val_blind_delta_a']:.2f} "
                f"bev_da={rec.get('val_bev_delta_a', 0.0):.2f} "
                f"a_hull={rec['val_max_accel_hull']:.2f} vram={rec.get('peak_vram_mb', 0):.0f}MB"
                if "val_ego_ade_m" in rec
                else ""
            ),
            flush=True,
        )
        if args.max_steps > 0 and global_step >= args.max_steps:
            break


if __name__ == "__main__":
    main()
