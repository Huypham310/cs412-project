"""Fine-tune Kinetics-pretrained SlowFast R50 (8x8) on SFDDD clips.

The run is seeded. The classification head is the only randomly initialized
part of the network: the Kinetics-400 head is skipped because it has 400
logits. Batch-norm keeps the pretrained running statistics. There is no
horizontal flip.

The checkpoint written here is the last epoch. Evaluation is a separate
script so the test set is not used to pick this checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from datasets.slowfast_dataset import (  # noqa: E402
    SlowFastClipDataset,
    aucdd_status,
    dump_prepare_summary,
    prepare_sfddd,
)
from models.slowfast import build_slowfast_dd, load_cfg, pack_pathways  # noqa: E402

REPO = SRC.parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--aucdd-root", type=Path, default=REPO / "data" / "aucdd")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Kinetics-400 .pkl")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--num-frames", type=int, default=32)
    parser.add_argument("--train-stride", type=int, default=16)
    parser.add_argument("--eval-stride", type=int, default=32)
    parser.add_argument("--crop-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-4, help="Backbone AdamW learning rate")
    parser.add_argument("--head-lr-mult", type=float, default=10.0)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=412)
    parser.add_argument("--output", type=Path, default=REPO / "checkpoints" / "slowfast_sfddd" / "last.pt")
    parser.add_argument("--resume", action="store_true", help="Continue from --output if it exists")
    parser.add_argument("--allow-random-init", action="store_true")
    parser.add_argument(
        "--overfit-steps",
        type=int,
        default=0,
        help="If > 0, fit a single batch for this many steps and exit. Not a reported result.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def freeze_batchnorm(model: nn.Module) -> None:
    for module in model.modules():
        if module.__class__.__name__.startswith("BatchNorm"):
            module.eval()
            for param in module.parameters():
                param.requires_grad = False


def split_params(model: nn.Module):
    backbone, head = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("head."):
            head.append(param)
        else:
            backbone.append(param)
    if not head:
        raise RuntimeError("no trainable classification-head parameters were found")
    if not backbone:
        raise RuntimeError("no trainable backbone parameters were found")
    return backbone, head


def cosine_scale(epoch: int, epochs: int) -> float:
    return 0.5 * (1.0 + math.cos(math.pi * epoch / epochs))


def make_loader(dataset, batch_size: int, shuffle: bool, num_workers: int, seed: int):
    generator = torch.Generator()
    generator.manual_seed(seed)

    def _seed_worker(worker_id: int) -> None:
        worker_seed = (seed + worker_id) % 2**32
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        worker_init_fn=_seed_worker,
        generator=generator,
    )


def forward_loss(model, cfg, frames, labels):
    inputs = pack_pathways(cfg, frames)
    if torch.cuda.is_available():
        inputs = [x.cuda(non_blocking=True) for x in inputs]
        labels = labels.cuda(non_blocking=True)
    logits = model(inputs)
    if logits.ndim != 2 or logits.shape[1] != 10:
        raise RuntimeError(f"expected logits [N, 10], got {tuple(logits.shape)}")
    loss = torch.nn.functional.cross_entropy(logits, labels)
    return loss, logits, labels


def run_overfit(model, cfg, batch, steps: int) -> None:
    frames, labels = batch
    model.train()
    freeze_batchnorm(model)
    # Dropout would hide a broken label pipeline in a short memorization check.
    if hasattr(model, "head") and hasattr(model.head, "dropout"):
        model.head.dropout.p = 0.0
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    print(f"overfit probe: batch {tuple(frames.shape)} labels {labels.tolist()}")
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss, logits, labels_device = forward_loss(model, cfg, frames, labels)
        loss.backward()
        optimizer.step()
        pred = logits.argmax(dim=1)
        correct = int((pred == labels_device).sum().item())
        print(f"  step {step:02d} loss {loss.item():.4f} correct {correct}/{labels.shape[0]}")
    if not math.isfinite(loss.item()):
        raise RuntimeError("overfit probe produced a non-finite loss")


def main():
    args = parse_args()
    if not ALLOW_FLIP_GUARD():
        raise AssertionError("horizontal flip must stay disabled")
    # Spawn, not fork, so DataLoader workers do not inherit a CUDA context.
    import torch.multiprocessing as mp

    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    set_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for SlowFast fine-tuning in this script")

    print(aucdd_status(args.aucdd_root))
    print(f"preparing SFDDD clips from {args.data_root}")
    prepared = prepare_sfddd(
        args.data_root,
        num_frames=args.num_frames,
        train_stride=args.train_stride,
        eval_stride=args.eval_stride,
    )
    print(
        f"order method {prepared['order_method']} "
        f"diagnostic {json.dumps({k: round(v, 4) for k, v in prepared['order_diagnostic'].items()})} "
        f"train clips {len(prepared['train_clips'])} test clips {len(prepared['test_clips'])} "
        f"short groups {prepared['n_short_groups']}/{prepared['n_groups']}"
    )
    print(f"train drivers {prepared['train_drivers']}")
    print(f"test drivers {prepared['test_drivers']}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dump_prepare_summary(prepared, args.output.with_suffix(".prepare.json"))

    cfg = load_cfg(num_classes=10, num_gpus=1)
    cfg.DATA.NUM_FRAMES = args.num_frames
    cfg.DATA.TRAIN_CROP_SIZE = args.crop_size
    cfg.DATA.TEST_CROP_SIZE = args.crop_size
    from models.slowfast import DEFAULT_CHECKPOINT

    checkpoint = args.checkpoint
    if checkpoint is None:
        checkpoint = DEFAULT_CHECKPOINT
    if not Path(checkpoint).is_file():
        if not args.allow_random_init:
            raise FileNotFoundError(
                f"Kinetics checkpoint not found at {checkpoint}. "
                "Pass --checkpoint or --allow-random-init."
            )
        checkpoint = None
        print("training from random initialization")
    else:
        print(f"loading Kinetics checkpoint {checkpoint}")

    model = build_slowfast_dd(cfg, checkpoint)
    model.train()
    freeze_batchnorm(model)

    train_ds = SlowFastClipDataset(
        prepared["train_clips"],
        num_frames=args.num_frames,
        train=True,
        crop_size=args.crop_size,
        seed=args.seed,
    )
    loader = make_loader(train_ds, args.batch_size, True, args.num_workers, args.seed)

    if args.overfit_steps > 0:
        batch = next(iter(loader))
        run_overfit(model, cfg, batch, args.overfit_steps)
        print("overfit probe finished; official checkpoint was not written")
        return

    backbone, head = split_params(model)
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone, "lr": args.lr},
            {"params": head, "lr": args.lr * args.head_lr_mult},
        ],
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda")
    history = []
    start_epoch = 0
    if args.resume and args.output.is_file():
        saved = torch.load(args.output, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        history = list(saved["spec"]["history"])
        start_epoch = len(history)
        print(f"resumed {args.output} at epoch {start_epoch}", flush=True)
    for epoch in range(start_epoch, args.epochs):
        train_ds.set_epoch(epoch)
        model.train()
        freeze_batchnorm(model)
        scale = cosine_scale(epoch, args.epochs)
        optimizer.param_groups[0]["lr"] = args.lr * scale
        optimizer.param_groups[1]["lr"] = args.lr * args.head_lr_mult * scale
        running_loss = 0.0
        running_correct = 0
        running_seen = 0
        for step, (frames, labels) in enumerate(loader):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                loss, logits, labels_device = forward_loss(model, cfg, frames, labels)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch} step {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * labels.shape[0]
            running_correct += int((logits.argmax(dim=1) == labels_device).sum().item())
            running_seen += int(labels.shape[0])
            if step % 20 == 0:
                print(
                    f"epoch {epoch} step {step}/{len(loader)} "
                    f"loss {loss.item():.4f} lr {optimizer.param_groups[0]['lr']:.6f}",
                    flush=True,
                )
        row = {
            "epoch": epoch,
            "train_loss": running_loss / max(running_seen, 1),
            "train_batch_top1_with_dropout": running_correct / max(running_seen, 1),
            "backbone_lr": optimizer.param_groups[0]["lr"],
            "head_lr": optimizer.param_groups[1]["lr"],
            "n_clips": running_seen,
        }
        history.append(row)
        print(
            f"epoch {epoch} done loss {row['train_loss']:.4f} "
            f"batch-top1 {row['train_batch_top1_with_dropout']:.3f}",
            flush=True,
        )
        # Persist every epoch so a crashed run can continue with --resume.
        args.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "spec": _spec(args, prepared, checkpoint, history),
            },
            args.output,
        )

    spec = _spec(args, prepared, checkpoint, history)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "spec": spec,
        },
        args.output,
    )
    dump_prepare_summary(prepared, args.output.with_suffix(".prepare.json"))
    (args.output.parent / "train_history.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.output}")


def _spec(args, prepared, checkpoint, history) -> dict:
    return {
        "order_method": prepared["order_method"],
        "order_diagnostic": prepared["order_diagnostic"],
        "train_drivers": prepared["train_drivers"],
        "test_drivers": prepared["test_drivers"],
        "num_frames": args.num_frames,
        "train_stride": args.train_stride,
        "eval_stride": args.eval_stride,
        "crop_size": args.crop_size,
        "thumb_size": 16,
        "dataset": "sfddd",
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "head_lr_mult": args.head_lr_mult,
        "weight_decay": args.weight_decay,
        "kinetics_checkpoint": None if checkpoint is None else str(checkpoint),
        "horizontal_flip": False,
        "history": history,
    }


def ALLOW_FLIP_GUARD() -> bool:
    from datasets.slowfast_dataset import ALLOW_HORIZONTAL_FLIP

    return ALLOW_HORIZONTAL_FLIP is False


if __name__ == "__main__":
    main()
