"""Fine-tune ViT-DD (Attention-Only) on SFDDD with strict 18/8 driver-held-out split.

Freezes the 58.04M non-MHSA backbone parameters (MLPs, LayerNorms, PatchEmbeds,
Positional Embeddings) and trains only the 28.36M MHSA layers, task class tokens,
and distraction/emotion classification heads.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from datasets.vit_dd_dataset import (  # noqa: E402
    EMOTION_IGNORE_INDEX,
    FaceCropExtractor,
    aucdd_status,
    build_sfddd_dataloaders,
    load_sfddd_records,
)
from models.vit_dd import ViTDriverDistraction  # noqa: E402

REPO = SRC.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=REPO / "data" / "statefarm")
    parser.add_argument("--aucdd-root", type=Path, default=REPO / "data" / "aucdd")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO / "checkpoints" / "vit_dd_sfddd" / "last.pt",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=float, default=1.0)
    parser.add_argument("--emotion-loss-weight", type=float, default=0.5)
    parser.add_argument("--val-drivers", type=int, default=0)
    parser.add_argument(
        "--face-backend",
        choices=["auto", "mtcnn", "haar", "none"],
        default="auto",
    )
    parser.add_argument("--face-box-cache", type=Path, default=None)
    parser.add_argument(
        "--precompute-face-boxes",
        action="store_true",
        help="Detect and save face bounding boxes to --face-box-cache before training.",
    )
    parser.add_argument("--emotion-pseudo-labels", type=Path, default=None)
    parser.add_argument("--vit-name", type=str, default="vit_base_patch16_224")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--seed", type=int, default=412)
    parser.add_argument(
        "--overfit-steps",
        type=int,
        default=0,
        help="If > 0, fit a single batch for N steps as a sanity check and exit.",
    )
    parser.add_argument(
        "--allow-custom-driver-count",
        action="store_true",
        help="Disable strict 26-driver SFDDD check (for small unit-test fixtures).",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def precompute_sfddd_face_boxes(
    data_root: Path,
    cache_path: Path,
    backend: str,
    strict_sfddd: bool,
    chunk_size: int = 64,
) -> Dict[str, Optional[List[float]]]:
    """Run batched face detection once across SFDDD images and cache boxes as JSON."""
    from concurrent.futures import ThreadPoolExecutor

    records, _ = load_sfddd_records(data_root, split="all", strict_sfddd=strict_sfddd)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    extractor = FaceCropExtractor(backend=backend, device=device)
    boxes: Dict[str, Optional[List[float]]] = {}

    def _load_rgb(path: str) -> Image.Image:
        with Image.open(path) as img:
            return img.convert("RGB")

    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(records), chunk_size):
            chunk = records[start : start + chunk_size]
            imgs = list(pool.map(_load_rgb, [r.path for r in chunk]))
            # Group by image size in case resolutions vary
            by_size: Dict[tuple, List[int]] = {}
            for idx, im in enumerate(imgs):
                by_size.setdefault(im.size, []).append(idx)
            chunk_boxes: List[Optional[List[float]]] = [None] * len(chunk)
            for indices in by_size.values():
                sub_imgs = [imgs[i] for i in indices]
                sub_boxes = extractor.detect_boxes_batch(sub_imgs)
                for i, b in zip(indices, sub_boxes):
                    chunk_boxes[i] = b
            for rec, box in zip(chunk, chunk_boxes):
                boxes[rec.rel_path] = box
            done = min(start + chunk_size, len(records))
            if done % 2048 == 0 or done == len(records):
                print(f"Face precompute progress: {done}/{len(records)}", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(boxes) + "\n", encoding="utf-8")
    detected = sum(1 for v in boxes.values() if v is not None)
    print(f"Cached face boxes for {len(boxes)} images ({detected} detected) -> {cache_path}")
    return boxes


def compute_multitask_loss(
    dist_logits: torch.Tensor,
    emo_logits: torch.Tensor,
    dist_targets: torch.Tensor,
    emo_targets: torch.Tensor,
    emotion_loss_weight: float,
) -> Dict[str, torch.Tensor]:
    """Compute L = L_distraction + lambda * L_emotion (ignoring unannotated -100 targets)."""
    loss_dist = F.cross_entropy(dist_logits, dist_targets)
    valid_emo = emo_targets != EMOTION_IGNORE_INDEX
    if emotion_loss_weight > 0.0 and valid_emo.any():
        loss_emo = F.cross_entropy(
            emo_logits,
            emo_targets,
            ignore_index=EMOTION_IGNORE_INDEX,
        )
        total = loss_dist + emotion_loss_weight * loss_emo
    else:
        loss_emo = torch.zeros((), device=dist_logits.device, dtype=dist_logits.dtype)
        total = loss_dist
    return {"total": total, "dist": loss_dist, "emo": loss_emo}


@torch.no_grad()
def evaluate_split(
    model: ViTDriverDistraction,
    loader: DataLoader,
    device: torch.device,
    emotion_loss_weight: float,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for batch in loader:
        driver_img = batch["driver_img"].to(device, non_blocking=True)
        face_crop = batch["face_crop"].to(device, non_blocking=True)
        dist_targets = batch["distraction_label"].to(device, non_blocking=True)
        emo_targets = batch["emotion_label"].to(device, non_blocking=True)
        out = model(driver_img, face_crop)
        losses = compute_multitask_loss(
            out.distraction_logits,
            out.emotion_logits,
            dist_targets,
            emo_targets,
            emotion_loss_weight,
        )
        bs = driver_img.size(0)
        total_loss += float(losses["total"].item()) * bs
        preds = out.distraction_logits.argmax(dim=1)
        correct += int((preds == dist_targets).sum().item())
        total += bs
    return {
        "loss": total_loss / max(total, 1),
        "top1": correct / max(total, 1),
        "n": total,
    }


def build_lr_lambda(total_steps: int, warmup_steps: int):
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    strict_sfddd = not args.allow_custom_driver_count

    if args.precompute_face_boxes:
        cache_target = args.face_box_cache or (args.data_root / "face_boxes.json")
        precompute_sfddd_face_boxes(args.data_root, cache_target, args.face_backend, strict_sfddd)
        args.face_box_cache = cache_target
    elif args.face_box_cache is None and (args.data_root / "face_boxes.json").is_file():
        args.face_box_cache = args.data_root / "face_boxes.json"

    bundle = build_sfddd_dataloaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_drivers=args.val_drivers,
        face_backend=args.face_backend,
        face_box_cache=args.face_box_cache,
        emotion_pseudo_labels_path=args.emotion_pseudo_labels,
        strict_sfddd=strict_sfddd,
    )
    train_loader: DataLoader = bundle["train_loader"]  # type: ignore[assignment]
    val_loader: Optional[DataLoader] = bundle["val_loader"]  # type: ignore[assignment]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and (not args.no_amp)

    model = ViTDriverDistraction(
        driver_img_size=224,
        face_img_size=32,
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        num_distraction_classes=10,
        num_emotion_classes=8,
        drop_rate=0.1,
        attn_drop_rate=0.1,
        freeze_non_mhsa=True,
    )
    if not args.no_pretrained:
        load_stats = model.load_pretrained_vit_b16(model_name=args.vit_name, pretrained=True)
        print(f"Loaded pretrained {args.vit_name}: {load_stats}")
    model.freeze_non_mhsa_backbone()
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    print(
        f"ViT-DD Params | Total: {total_params / 1e6:.2f}M | "
        f"Trainable (MHSA+Heads): {trainable_params / 1e6:.2f}M | "
        f"Frozen Backbone: {frozen_params / 1e6:.2f}M"
    )
    print(
        f"SFDDD Split | Train drivers ({len(bundle['fit_drivers'])}): {bundle['fit_drivers']} | "
        f"Val drivers ({len(bundle['val_drivers'])}): {bundle['val_drivers']} | "
        f"Test drivers ({len(bundle['test_drivers'])}): {bundle['test_drivers']}"
    )
    print(f"AUCDD status: {aucdd_status(args.aucdd_root)}")

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if args.overfit_steps > 0:
        batch = next(iter(train_loader))
        driver_img = batch["driver_img"].to(device)
        face_crop = batch["face_crop"].to(device)
        dist_targets = batch["distraction_label"].to(device)
        emo_targets = batch["emotion_label"].to(device)
        model.train()
        for step in range(1, args.overfit_steps + 1):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(driver_img, face_crop)
                losses = compute_multitask_loss(
                    out.distraction_logits,
                    out.emotion_logits,
                    dist_targets,
                    emo_targets,
                    args.emotion_loss_weight,
                )
            scaler.scale(losses["total"]).backward()
            scaler.step(optimizer)
            scaler.update()
            acc = float((out.distraction_logits.argmax(dim=1) == dist_targets).float().mean().item())
            print(f"[overfit step {step}/{args.overfit_steps}] loss={losses['total'].item():.4f} acc={acc:.4f}")
        return

    steps_per_epoch = max(1, len(train_loader))
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = int(round(args.warmup_epochs * steps_per_epoch))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=build_lr_lambda(total_steps, warmup_steps)
    )

    history: List[Dict[str, float]] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_dist = 0.0
        running_emo = 0.0
        correct = 0
        seen = 0

        for batch in train_loader:
            driver_img = batch["driver_img"].to(device, non_blocking=True)
            face_crop = batch["face_crop"].to(device, non_blocking=True)
            dist_targets = batch["distraction_label"].to(device, non_blocking=True)
            emo_targets = batch["emotion_label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(driver_img, face_crop)
                losses = compute_multitask_loss(
                    out.distraction_logits,
                    out.emotion_logits,
                    dist_targets,
                    emo_targets,
                    args.emotion_loss_weight,
                )

            scaler.scale(losses["total"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            bs = driver_img.size(0)
            running_loss += float(losses["total"].item()) * bs
            running_dist += float(losses["dist"].item()) * bs
            running_emo += float(losses["emo"].item()) * bs
            correct += int((out.distraction_logits.argmax(dim=1) == dist_targets).sum().item())
            seen += bs

        epoch_stats: Dict[str, float] = {
            "epoch": float(epoch),
            "train_loss": running_loss / max(seen, 1),
            "train_dist_loss": running_dist / max(seen, 1),
            "train_emo_loss": running_emo / max(seen, 1),
            "train_top1": correct / max(seen, 1),
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        if val_loader is not None:
            val_stats = evaluate_split(model, val_loader, device, args.emotion_loss_weight)
            epoch_stats["val_loss"] = val_stats["loss"]
            epoch_stats["val_top1"] = val_stats["top1"]
        history.append(epoch_stats)

        msg = (
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train_loss={epoch_stats['train_loss']:.4f} | "
            f"train_top1={epoch_stats['train_top1'] * 100:.2f}%"
        )
        if "val_top1" in epoch_stats:
            msg += f" | val_loss={epoch_stats['val_loss']:.4f} | val_top1={epoch_stats['val_top1'] * 100:.2f}%"
        print(msg)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "spec": {
            "architecture": "ViTDriverDistraction",
            "vit_name": None if args.no_pretrained else args.vit_name,
            "pretrained": not args.no_pretrained,
            "freeze_non_mhsa": True,
            "total_params": int(total_params),
            "trainable_params": int(trainable_params),
            "frozen_params": int(frozen_params),
            "train_drivers": bundle["fit_drivers"],
            "val_drivers": bundle["val_drivers"],
            "test_drivers": bundle["test_drivers"],
            "total_images": int(bundle["total_images"]),
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "emotion_loss_weight": float(args.emotion_loss_weight),
            "face_backend": bundle["train_dataset"].face_extractor.active_backend,  # type: ignore[union-attr]
            "seed": int(args.seed),
            "history": history,
        },
    }
    torch.save(payload, args.output)
    print(f"Saved checkpoint to {args.output}")


if __name__ == "__main__":
    main()
