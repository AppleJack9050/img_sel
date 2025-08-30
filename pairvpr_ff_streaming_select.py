#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Pair-VPR Stage-2 Farthest-First selection (streaming) WITH optional seeding
============================================================================

This script implements a streaming farthest-first selector that:
  - does NOT rely on Stage-1 top-M neighbors,
  - does NOT build a full NxN similarity matrix,
  - iteratively selects k images using Stage-2 symmetric pair scores,
  - CAN start from a user-provided seed set (filenames or indices).

Distance uses the kernel trick:
  D(i, j) = sqrt( max(0, Kii[i] + Kii[j] - 2 * Kij) ),
where Kij = s(i, j) + s(j, i) are symmetric Stage-2 scores.

Typical usage:
python pairvpr_ff_streaming_select.py \
  --root_dir /path/to/dataset \
  --output_dir ./results \
  --k 200 \
  --repo_dir ./Pair-VPR \
  --config_file_eval ./Pair-VPR/pairvpr/configs/pairvpr_performance.yaml \
  --trained_ckpt ./pairvpr-vitG.pth \
  --batch_size 96 \
  --stage2_batch 512 \
  --mode ff_streaming \
  --seed_file ./test_list.txt

The seeds file accepts:
  - plain filenames: 'IMG_0123.jpg'
  - relative paths: 'images/IMG_0123.jpg' (basename will be used)
  - 0-based integer indices: '42'
Lines starting with '#' or blank lines are ignored.

Notes:
- This script expects all images under {root_dir}/images (a single flat directory).
- If duplicate basenames are detected, it will throw a clear error.
- This version PRESERVES original filenames and extensions (no lowercase conversion).
"""

import os
import sys
import argparse
import shutil
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from omegaconf import OmegaConf
from torchvision import transforms


# ----------------------------- Repo import helpers -----------------------------
def import_pairvpr(repo_dir: str):
    repo_path = Path(repo_dir).resolve()
    if not repo_path.exists():
        raise FileNotFoundError(f"--repo_dir not found: {repo_dir}")
    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))

    # Pair-VPR public repo modules
    from pairvpr.models.pairvpr import PairVPRNet
    from pairvpr.models.tools.pos_embed import interpolate_pos_embed
    from pairvpr.configs import pairvpr_speed
    return PairVPRNet, interpolate_pos_embed, pairvpr_speed


def load_cfg(config_file_eval: str, pairvpr_speed):
    default_cfg = OmegaConf.create(pairvpr_speed)
    user_cfg = OmegaConf.load(config_file_eval) if config_file_eval else OmegaConf.create({})
    cfg = OmegaConf.merge(default_cfg, user_cfg)
    return cfg


def build_model(repo_dir: str, config_file_eval: str, trained_ckpt: str, device: torch.device):
    PairVPRNet, interpolate_pos_embed, pairvpr_speed = import_pairvpr(repo_dir)
    cfg = load_cfg(config_file_eval, pairvpr_speed)
    model = PairVPRNet(cfg)
    state = torch.load(trained_ckpt, map_location="cpu")
    interpolate_pos_embed(cfg, model, state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[Warn] Missing keys: {len(missing)} (first 10) -> {missing[:10]}")
    if unexpected:
        print(f"[Warn] Unexpected keys: {len(unexpected)} (first 10) -> {unexpected[:10]}")
    model = model.to(device).eval()
    return model, cfg


# ----------------------------- IO & preprocessing -----------------------------
def collect_images(images_dir: str) -> List[str]:
    """
    Collect all image files in a single flat directory, sorted by filename.
    """
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    files = [
        os.path.join(images_dir, f)
        for f in os.listdir(images_dir)
        if os.path.splitext(f)[1].lower() in exts
    ]
    files.sort()
    return files


def assert_unique_basenames(image_paths: List[str]):
    """
    Ensure all basenames are unique. If duplicates exist, raise a helpful error.
    """
    seen: Dict[str, str] = {}
    dups = []
    for p in image_paths:
        b = os.path.basename(p)
        if b in seen:
            dups.append((b, seen[b], p))
        else:
            seen[b] = p
    if dups:
        msg_lines = ["Duplicate basenames detected in images directory:"]
        for b, p1, p2 in dups[:20]:
            msg_lines.append(f"  - {b}\n      {p1}\n      {p2}")
        if len(dups) > 20:
            msg_lines.append(f"  ... and {len(dups) - 20} more")
        msg_lines.append("Please ensure unique filenames (or modify the script to use full paths).")
        raise RuntimeError("\n".join(msg_lines))


def build_transform(img_size: int = 224):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


# ----------------------------- Stage-1 extraction -----------------------------
@torch.no_grad()
def extract_maps(
    image_paths: List[str],
    model,
    device: torch.device,
    batch_size: int,
    img_size: int
) -> List[torch.Tensor]:
    """
    Extract dense feature maps for Stage-2 (no need to keep global descriptors).
    We keep maps on CPU (float16) to save VRAM; Stage-2 will move micro-batches to GPU.
    """
    tfm = build_transform(img_size)
    maps_list: List[torch.Tensor] = []

    for i in tqdm(range(0, len(image_paths), batch_size), desc="Extracting dense maps"):
        batch_paths = image_paths[i:i + batch_size]
        imgs = [tfm(Image.open(p).convert("RGB")) for p in batch_paths]
        imgs = torch.stack(imgs).to(device)
        fmap, _ = model(imgs, None, mode='global')  # fmap: (B,C,H,W) or (B,N,C)
        maps_list.extend([fmap[j].detach().to("cpu", dtype=torch.float16) for j in range(fmap.shape[0])])

    return maps_list


# ----------------------------- Decoder adapters (shape/dtype helpers) -----------------------------
def _get_decoder_in_features(model: torch.nn.Module) -> int:
    """
    Try to infer the decoder's expected last-dim (C). Fallback to 1536 (ViT-G) if unknown.
    """
    if hasattr(model, "decoder_embed") and isinstance(model.decoder_embed, torch.nn.Linear):
        return int(model.decoder_embed.in_features)
    cand = 0
    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            cand = max(cand, int(m.in_features))
    return cand if cand > 0 else 1536  # ViT-G default as last resort


def _ensure_tokens_BNC(x: torch.Tensor, C_expected: int) -> torch.Tensor:
    """
    Normalize input to (B, N, C_expected):
      - (B,C,H,W) -> (B,HW,C)
      - (B,N,C)   -> pass if last==C_expected; (B,C,N) with C==C_expected -> transpose
      - (N,C)     -> (1,N,C); (C,N) with C==C_expected -> (1,N,C)
    """
    if x.dim() == 4:
        B, C, H, W = x.shape
        return x.permute(0, 2, 3, 1).reshape(B, H * W, C).contiguous()
    if x.dim() == 3:
        if x.shape[-1] == C_expected:
            return x
        if x.shape[1] == C_expected:
            return x.permute(0, 2, 1).contiguous()
        return x
    if x.dim() == 2:
        A, Bdim = x.shape
        if Bdim == C_expected:
            return x.unsqueeze(0)
        if A == C_expected:
            return x.permute(1, 0).unsqueeze(0).contiguous()
        return x.unsqueeze(0)
    if x.dim() == 1:
        if x.numel() == C_expected:
            return x.view(1, 1, C_expected)
        return x.view(1, -1, 1)
    return x


@torch.no_grad()
def pair_score_batch(
    model,
    q_maps: torch.Tensor,   # CPU or CUDA, (K,...) or (1,...)
    db_maps: torch.Tensor,  # CPU or CUDA, (K,...)
    device: torch.device
) -> torch.Tensor:
    """
    Compute symmetric Stage-2 score for K pairs: (q, db) and (db, q).
    Return shape: (K,) float32 on CPU.
    """
    model_dtype = next(model.parameters()).dtype
    C_expected = _get_decoder_in_features(model)

    q_maps = q_maps.to(device=device, dtype=model_dtype, non_blocking=True)
    db_maps = db_maps.to(device=device, dtype=model_dtype, non_blocking=True)

    if q_maps.dim() == 2:
        q_maps = q_maps.unsqueeze(0)
    if db_maps.dim() == 2:
        db_maps = db_maps.unsqueeze(0)

    q_maps = _ensure_tokens_BNC(q_maps, C_expected)
    db_maps = _ensure_tokens_BNC(db_maps, C_expected)

    if q_maps.size(-1) != C_expected or db_maps.size(-1) != C_expected:
        raise RuntimeError(
            f"Token last dim mismatch: q={tuple(q_maps.shape)}, db={tuple(db_maps.shape)}, "
            f"decoder expects C={C_expected}."
        )

    s_ab = model(q_maps, db_maps, "pairvpr").squeeze(1)
    s_ba = model(db_maps, q_maps, "pairvpr").squeeze(1)
    return (s_ab + s_ba).detach().float().cpu()


# ----------------------------- helpers to build q-batches -----------------------------
def make_q_batch(q_single: torch.Tensor, batch_len: int) -> torch.Tensor:
    """
    Turn a single feature map (any rank>=1) into a batch of size `batch_len`
    without materializing copies. It creates a (1, ...) and expands to (batch_len, ...).
    """
    if batch_len <= 0:
        raise ValueError("batch_len must be > 0")
    q = q_single.unsqueeze(0)
    q = q.expand((batch_len, ) + q.shape[1:])
    return q


# ----------------------------- seeding utils -----------------------------
def build_seed_indices(seed_file: str, image_paths: List[str]) -> List[int]:
    """
    Parse a seed file into dataset indices.
    Accepted line formats:
      - integer index (0-based)
      - filename (e.g., 'IMG_0123.jpg' or 'img.png')
      - path like 'images/IMG_0123.jpg' (basename matched)
    Blank lines and lines starting with '#' are ignored.

    This implementation matches by basename only and requires unique basenames
    in the dataset (enforced by assert_unique_basenames()).
    """
    if not seed_file:
        return []
    path = Path(seed_file).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"--seed_file not found: {seed_file}")

    with path.open("r", encoding="utf-8") as f:
        raw_lines = [ln.strip() for ln in f.readlines()]

    # Build mapping from basename to index
    name_to_idx: Dict[str, int] = {os.path.basename(p): i for i, p in enumerate(image_paths)}

    seeds: List[int] = []
    seen = set()

    for ln in raw_lines:
        if not ln or ln.startswith("#"):
            continue
        idx: Optional[int] = None

        # Try integer index first
        if ln.isdigit():
            idx = int(ln)
        else:
            # Normalize to basename
            base = os.path.basename(ln)
            if base in name_to_idx:
                idx = name_to_idx[base]
            else:
                raise ValueError(f"Seed entry not found in dataset: '{ln}'")

        if idx < 0 or idx >= len(image_paths):
            raise IndexError(f"Seed index out of range: {idx}")

        if idx not in seen:
            seeds.append(idx)
            seen.add(idx)

    return seeds


# ----------------------------- ff_streaming core -----------------------------
@torch.no_grad()
def precompute_diag_K(maps_cpu: List[torch.Tensor], model, device: torch.device, stage2_batch: int) -> np.ndarray:
    """
    Compute diagonal kernel terms Kii = s(i,i) + s(i,i) for all i (in batches).
    """
    N = len(maps_cpu)
    Kii = np.zeros(N, dtype=np.float32)
    for s in tqdm(range(0, N, stage2_batch), desc="Precomputing Kii (self scores)"):
        e = min(N, s + stage2_batch)
        idx = list(range(s, e))
        q_maps = torch.stack([maps_cpu[i] for i in idx], dim=0)
        db_maps = q_maps  # same
        scores = pair_score_batch(model, q_maps, db_maps, device).numpy()
        Kii[s:e] = scores
    return Kii


@torch.no_grad()
def _update_dmin_with_pivot(
    pivot_idx: int,
    selected_mask: np.ndarray,
    maps_cpu: List[torch.Tensor],
    model,
    device: torch.device,
    stage2_batch: int,
    Kii: np.ndarray,
    d_min: np.ndarray
):
    """
    Update d_min using distances from pivot_idx to all currently unselected items.
    """
    N = len(maps_cpu)
    for s in range(0, N, stage2_batch):
        e = min(N, s + stage2_batch)
        idx = [j for j in range(s, e) if not selected_mask[j] and j != pivot_idx]
        if not idx:
            continue
        db_maps = torch.stack([maps_cpu[j] for j in idx], dim=0)
        q_maps  = make_q_batch(maps_cpu[pivot_idx], len(idx))
        Kij = pair_score_batch(model, q_maps, db_maps, device).numpy()
        Dij_sq = (Kii[pivot_idx] + Kii[idx] - 2.0 * Kij).clip(min=0.0)
        Dij = np.sqrt(Dij_sq, dtype=np.float32)
        d_min[idx] = np.minimum(d_min[idx], Dij)


@torch.no_grad()
def ff_streaming_select(
    maps_cpu: List[torch.Tensor],
    model,
    device: torch.device,
    k: int,
    stage2_batch: int,
    seed_indices: Optional[List[int]] = None
) -> List[int]:
    """
    Streaming farthest-first with Stage-2 distances, NO top-m, NO full NxN precomp.
    Supports optional seeding: start from provided seed indices.
    """
    N = len(maps_cpu)
    k = min(k, N)
    if k <= 0:
        return []

    # 1) Precompute diag Kii
    Kii = precompute_diag_K(maps_cpu, model, device, stage2_batch)

    selected: List[int] = []
    selected_mask = np.zeros(N, dtype=bool)
    d_min = np.full(N, np.inf, dtype=np.float32)

    # 2) Initialize from seeds if provided
    if seed_indices:
        seeds = []
        for i in seed_indices:
            if 0 <= i < N and not selected_mask[i]:
                seeds.append(i)
                selected_mask[i] = True
        if not seeds:
            raise ValueError("Provided seed_indices are empty or invalid.")

        selected.extend(seeds)
        d_min[selected] = 0.0
        print(f"[Info] Seeding with {len(seeds)} images.")

        # Initialize d_min with distances to all seeds
        for pivot in seeds:
            _update_dmin_with_pivot(
                pivot_idx=pivot,
                selected_mask=selected_mask,
                maps_cpu=maps_cpu,
                model=model,
                device=device,
                stage2_batch=stage2_batch,
                Kii=Kii,
                d_min=d_min,
            )

        if len(selected) >= k:
            return selected[:k]

    else:
        # No seeds: start from the image with largest Kii
        i0 = int(np.argmax(Kii))
        selected.append(i0)
        selected_mask[i0] = True
        d_min[i0] = 0.0
        _update_dmin_with_pivot(
            pivot_idx=i0,
            selected_mask=selected_mask,
            maps_cpu=maps_cpu,
            model=model,
            device=device,
            stage2_batch=stage2_batch,
            Kii=Kii,
            d_min=d_min,
        )

    # 3) Iteratively select until we have k images
    for _ in tqdm(range(len(selected), k), desc="Farthest-First (streaming)"):
        nxt = int(np.argmax(d_min))
        if selected_mask[nxt]:
            # Very rare tie/corner case; skip and continue
            d_min[nxt] = 0.0
            continue
        selected.append(nxt)
        selected_mask[nxt] = True
        d_min[nxt] = 0.0

        _update_dmin_with_pivot(
            pivot_idx=nxt,
            selected_mask=selected_mask,
            maps_cpu=maps_cpu,
            model=model,
            device=device,
            stage2_batch=stage2_batch,
            Kii=Kii,
            d_min=d_min,
        )

    return selected


# ----------------------------- Save utilities -----------------------------
def save_selection(selected_indices: List[int], image_paths: List[str], output_dir: str):
    """
    Copy selected images to {output_dir}/images and write the relative paths
    into {output_dir}/selected.txt (one per line).
    This version PRESERVES original filenames and extensions (no lowercase conversion).
    """
    out_img_dir = os.path.join(output_dir, "images")
    os.makedirs(out_img_dir, exist_ok=True)
    out_txt = os.path.join(output_dir, "selected.txt")

    written = []
    for i in tqdm(selected_indices, desc="Copying selected images"):
        src = image_paths[i]
        fname = os.path.basename(src)
        # Keep original filename and extension exactly as source (no .lower()).
        new_name = fname
        shutil.copy2(src, os.path.join(out_img_dir, new_name))
        written.append(new_name)

    with open(out_txt, "w") as f:
        for name in written:
            f.write(f"images/{name}\n")

    print(f"Saved {len(written)} images to {out_img_dir}")
    print(f"Saved selected.txt to {out_txt}")


# ----------------------------- Main -----------------------------
def main():
    ap = argparse.ArgumentParser("Pair-VPR Stage-2 streaming FF (with optional seeding)")
    ap.add_argument("--root_dir", required=True, help="Mother directory containing 'images'")
    ap.add_argument("--output_dir", required=True, help="Directory to save results")
    ap.add_argument("--k", type=int, required=True, help="Total number of images to select")
    ap.add_argument("--repo_dir", required=True, help="Local path to csiro-robotics/Pair-VPR repo")
    ap.add_argument("--config_file_eval", required=True, help="Stage-1 config yaml (e.g., pairvpr_performance.yaml)")
    ap.add_argument("--trained_ckpt", required=True, help="Path to finetuned checkpoint (.pth state_dict)")

    ap.add_argument("--batch_size", type=int, default=64, help="Batch size for dense map extraction (Stage-1)")
    ap.add_argument("--stage2_batch", type=int, default=128, help="Pairs per Stage-2 micro-batch on GPU")
    ap.add_argument("--mode", type=str, default="ff_streaming", choices=["ff_streaming"])
    ap.add_argument("--seed_file", type=str, default="", help="Optional path to seeds file (indices or filenames)")

    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("--- Warning: running without GPU will be slow")

    images_dir = os.path.join(args.root_dir, "images")
    image_paths = collect_images(images_dir)
    if len(image_paths) == 0:
        raise RuntimeError(f"No images found under: {images_dir}")
    assert_unique_basenames(image_paths)
    N = len(image_paths)
    print(f"Found {N} images in {images_dir}")

    model, cfg = build_model(args.repo_dir, args.config_file_eval, args.trained_ckpt, device)
    img_size = 224
    try:
        # Configs may store img_res at cfg.augmentation.img_res
        img_size = int(cfg.augmentation.img_res)
    except Exception:
        pass

    # Stage-1: extract dense maps once
    maps_cpu = extract_maps(
        image_paths=image_paths,
        model=model,
        device=device,
        batch_size=args.batch_size,
        img_size=img_size
    )

    # Parse seeds (optional)
    seeds = build_seed_indices(args.seed_file, image_paths) if args.seed_file else []

    # Stage-2: streaming farthest-first to reach k total
    selected = ff_streaming_select(
        maps_cpu=maps_cpu,
        model=model,
        device=device,
        k=args.k,
        stage2_batch=args.stage2_batch,
        seed_indices=seeds if seeds else None
    )

    # Save outputs
    os.makedirs(args.output_dir, exist_ok=True)
    save_selection(selected, image_paths, args.output_dir)


if __name__ == "__main__":
    main()
