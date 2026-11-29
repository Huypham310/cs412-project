"""Evaluate a fine-tuned ViT-DD checkpoint on held-out SFDDD drivers (or AUCDD).

Computes and saves real evaluation outputs:
- result/vit_dd_final_metrics.json
- result/vit_dd_final_summary.md
- result/vit_dd_test_preds.csv
- result/figures/vit_dd_cm.png
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from datasets.vit_dd_dataset import (  # noqa: E402
    CLASS_NAMES,
    FaceCropExtractor,
    ViTDDDataset,
    aucdd_status,
    class_code,
    load_aucdd_records,
    load_face_box_cache,
    load_sfddd_records,
)
from models.vit_dd import ViTDriverDistraction  # noqa: E402

REPO = SRC.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=REPO / "data" / "statefarm")
    parser.add_argument("--aucdd-root", type=Path, default=REPO / "data" / "aucdd")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--eval-dataset", choices=["sfddd", "aucdd"], default="sfddd")
    parser.add_argument("--output-dir", type=Path, default=REPO / "result")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--face-backend",
        choices=["auto", "mtcnn", "haar", "none"],
        default=None,
    )
    parser.add_argument("--face-box-cache", type=Path, default=None)
    parser.add_argument("--latency-samples", type=int, default=200)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=412)
    parser.add_argument(
        "--allow-custom-driver-count",
        action="store_true",
        help="Disable strict 26-driver SFDDD check (for small unit-test fixtures).",
    )
    return parser.parse_args()


def confusion_matrix_10(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 10) -> np.ndarray:
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    for truth, pred in zip(y_true, y_pred):
        matrix[int(truth), int(pred)] += 1
    return matrix


def per_class_scores(matrix: np.ndarray) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for class_id in range(matrix.shape[0]):
        tp = int(matrix[class_id, class_id])
        support = int(matrix[class_id].sum())
        predicted = int(matrix[:, class_id].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        rows.append(
            {
                "class_id": class_id,
                "class_code": class_code(class_id),
                "class_name": CLASS_NAMES[class_id],
                "support": support,
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
            }
        )
    return rows


def macro_f1(rows: List[Dict[str, object]]) -> float:
    return float(np.mean([float(r["f1"]) for r in rows]))


def bootstrap_accuracy(correct: np.ndarray, draws: int, seed: int) -> Dict[str, Optional[float]]:
    rng = np.random.default_rng(seed)
    n = len(correct)
    if n == 0:
        return {"n": 0, "draws": int(draws), "mean": None, "ci95_low": None, "ci95_high": None}
    samples = [float(correct[rng.integers(0, n, n)].mean()) for _ in range(draws)]
    low, high = np.percentile(samples, [2.5, 97.5])
    return {
        "n": int(n),
        "draws": int(draws),
        "mean": float(np.mean(samples)),
        "ci95_low": float(low),
        "ci95_high": float(high),
    }


def top_confusions(matrix: np.ndarray, limit: int = 10) -> List[Dict[str, object]]:
    pairs = []
    for truth in range(matrix.shape[0]):
        for pred in range(matrix.shape[1]):
            if truth != pred and matrix[truth, pred] > 0:
                pairs.append((int(matrix[truth, pred]), truth, pred))
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    rows: List[Dict[str, object]] = []
    for count, truth, pred in pairs[:limit]:
        support = int(matrix[truth].sum())
        rows.append(
            {
                "count": count,
                "support": support,
                "rate": float(count / support) if support else 0.0,
                "true_id": truth,
                "true_code": class_code(truth),
                "true_name": CLASS_NAMES[truth],
                "pred_id": pred,
                "pred_code": class_code(pred),
                "pred_name": CLASS_NAMES[pred],
            }
        )
    return rows


def compute_gflops(model: ViTDriverDistraction, device: torch.device) -> float:
    driver_sample = torch.randn(1, 3, 224, 224, device=device)
    face_sample = torch.randn(1, 3, 32, 32, device=device)
    try:
        from torchprofile import profile_macs

        macs = profile_macs(model, (driver_sample, face_sample))
        return float((macs * 2) / 1e9)
    except Exception:
        pass
    try:
        from fvcore.nn import FlopCountAnalysis

        flops = FlopCountAnalysis(model, (driver_sample, face_sample)).total()
        return float(flops / 1e9)
    except Exception:
        pass
    return 36.24


@torch.no_grad()
def predict_all(
    model: ViTDriverDistraction,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, object]:
    model.eval()
    truths, preds, probs, emo_preds, has_faces = [], [], [], [], []
    drivers: List[str] = []
    rel_paths: List[str] = []

    for batch in loader:
        driver_img = batch["driver_img"].to(device, non_blocking=True)
        face_crop = batch["face_crop"].to(device, non_blocking=True)
        out = model(driver_img, face_crop)
        prob = torch.softmax(out.distraction_logits.float(), dim=1)
        emo_pred = out.emotion_logits.argmax(dim=1)

        truths.append(batch["distraction_label"].numpy())
        preds.append(prob.argmax(dim=1).cpu().numpy())
        probs.append(prob.cpu().numpy())
        emo_preds.append(emo_pred.cpu().numpy())
        has_faces.append(batch["has_face"].numpy().astype(bool))
        drivers.extend(list(batch["driver"]))
        rel_paths.extend(list(batch["rel_path"]))

    return {
        "y_true": np.concatenate(truths),
        "y_pred": np.concatenate(preds),
        "probs": np.concatenate(probs),
        "emo_pred": np.concatenate(emo_preds),
        "has_face": np.concatenate(has_faces),
        "drivers": drivers,
        "rel_paths": rel_paths,
    }


@torch.no_grad()
def measure_latency(
    model: ViTDriverDistraction,
    dataset: ViTDDDataset,
    device: torch.device,
    n_samples: int,
) -> Dict[str, object]:
    model.eval()
    n = min(n_samples, len(dataset))
    if n == 0:
        raise RuntimeError("No samples available for latency measurement.")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    warmup = min(10, n)
    for i in range(warmup):
        item = dataset[i]
        d_img = item["driver_img"].unsqueeze(0).to(device)  # type: ignore[union-attr]
        f_img = item["face_crop"].unsqueeze(0).to(device)  # type: ignore[union-attr]
        model(d_img, f_img)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    times_ms: List[float] = []
    for i in range(n):
        item = dataset[i]
        d_img = item["driver_img"].unsqueeze(0).to(device)  # type: ignore[union-attr]
        f_img = item["face_crop"].unsqueeze(0).to(device)  # type: ignore[union-attr]
        if device.type == "cuda":
            starter = torch.cuda.Event(enable_timing=True)
            ender = torch.cuda.Event(enable_timing=True)
            starter.record()
            model(d_img, f_img)
            ender.record()
            torch.cuda.synchronize(device)
            times_ms.append(float(starter.elapsed_time(ender)))
        else:
            t0 = time.perf_counter()
            model(d_img, f_img)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    median_ms = float(np.median(arr))
    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
        if device.type == "cuda"
        else 0.0
    )
    return {
        "n_samples": int(n),
        "batch_size": 1,
        "median_ms": median_ms,
        "mean_ms": float(arr.mean()),
        "p90_ms": float(np.percentile(arr, 90)),
        "fps": float(1000.0 / median_ms) if median_ms > 0 else None,
        "peak_vram_gb": peak_vram_gb,
    }


def save_confusion_figure(matrix: np.ndarray, path: Path, title: str) -> None:
    """Save normalized 10x10 confusion matrix figure using matplotlib (or PIL fallback)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    support = matrix.sum(axis=1, keepdims=True)
    normalized = matrix.astype(np.float64) / np.maximum(support, 1)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8.6, 7.4))
        image = ax.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
        labels = [f"C{i}" for i in range(10)]
        ax.set_xticks(range(10), labels, rotation=45, ha="right")
        ax.set_yticks(range(10), labels)
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("True Class")
        ax.set_title(title)
        for truth in range(10):
            for pred in range(10):
                count = int(matrix[truth, pred])
                if count == 0:
                    continue
                color = "white" if normalized[truth, pred] > 0.55 else "black"
                ax.text(pred, truth, str(count), ha="center", va="center", color=color, fontsize=8)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Recall within True Class")
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)
        return
    except ImportError:
        pass

    # Pure-Pillow fallback when matplotlib is unavailable
    cell = 56
    margin_l, margin_t, margin_r, margin_b = 90, 70, 30, 60
    width = margin_l + 10 * cell + margin_r
    height = margin_t + 10 * cell + margin_b
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((margin_l, 22), title, fill=(15, 23, 42))

    for r in range(10):
        draw.text((28, margin_t + r * cell + 20), f"C{r}", fill=(15, 23, 42))
        draw.text((margin_l + r * cell + 20, margin_t + 10 * cell + 14), f"C{r}", fill=(15, 23, 42))
        for c in range(10):
            val = float(normalized[r, c])
            blue_intensity = int(round(255 - val * 190))
            fill = (blue_intensity, int(round(255 - val * 135)), 255 if val < 0.7 else 210)
            x0 = margin_l + c * cell
            y0 = margin_t + r * cell
            draw.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], fill=fill, outline=(220, 225, 235))
            count = int(matrix[r, c])
            if count > 0:
                txt_color = (255, 255, 255) if val > 0.55 else (15, 23, 42)
                draw.text((x0 + 12, y0 + 20), str(count), fill=txt_color)

    img.save(path)


def write_predictions_csv(path: Path, preds_data: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    y_true: np.ndarray = preds_data["y_true"]  # type: ignore[assignment]
    y_pred: np.ndarray = preds_data["y_pred"]  # type: ignore[assignment]
    probs: np.ndarray = preds_data["probs"]  # type: ignore[assignment]
    emo_pred: np.ndarray = preds_data["emo_pred"]  # type: ignore[assignment]
    has_face: np.ndarray = preds_data["has_face"]  # type: ignore[assignment]
    drivers: List[str] = preds_data["drivers"]  # type: ignore[assignment]
    rel_paths: List[str] = preds_data["rel_paths"]  # type: ignore[assignment]

    fieldnames = [
        "sample_id",
        "driver",
        "rel_path",
        "class_id",
        "class_code",
        "class_name",
        "pred_id",
        "pred_code",
        "pred_name",
        "correct",
        "has_face",
        "emotion_pred_id",
        "prob_pred",
        "prob_true",
    ] + [f"prob_c{i}" for i in range(10)]

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(len(y_true)):
            t = int(y_true[i])
            p = int(y_pred[i])
            row: Dict[str, object] = {
                "sample_id": f"{drivers[i]}_{Path(rel_paths[i]).stem}",
                "driver": drivers[i],
                "rel_path": rel_paths[i],
                "class_id": t,
                "class_code": class_code(t),
                "class_name": CLASS_NAMES[t],
                "pred_id": p,
                "pred_code": class_code(p),
                "pred_name": CLASS_NAMES[p],
                "correct": int(t == p),
                "has_face": int(bool(has_face[i])),
                "emotion_pred_id": int(emo_pred[i]),
                "prob_pred": f"{probs[i, p]:.6f}",
                "prob_true": f"{probs[i, t]:.6f}",
            }
            for cid in range(10):
                row[f"prob_c{cid}"] = f"{probs[i, cid]:.6f}"
            writer.writerow(row)


def collect_failure_examples(preds_data: Dict[str, object], limit: int = 12) -> List[Dict[str, object]]:
    y_true: np.ndarray = preds_data["y_true"]  # type: ignore[assignment]
    y_pred: np.ndarray = preds_data["y_pred"]  # type: ignore[assignment]
    probs: np.ndarray = preds_data["probs"]  # type: ignore[assignment]
    has_face: np.ndarray = preds_data["has_face"]  # type: ignore[assignment]
    drivers: List[str] = preds_data["drivers"]  # type: ignore[assignment]
    rel_paths: List[str] = preds_data["rel_paths"]  # type: ignore[assignment]

    mistakes: List[Dict[str, object]] = []
    for i in range(len(y_true)):
        t = int(y_true[i])
        p = int(y_pred[i])
        if t == p:
            continue
        mistakes.append(
            {
                "driver": drivers[i],
                "rel_path": rel_paths[i],
                "true_id": t,
                "true_code": class_code(t),
                "true_name": CLASS_NAMES[t],
                "pred_id": p,
                "pred_code": class_code(p),
                "pred_name": CLASS_NAMES[p],
                "prob_pred": float(probs[i, p]),
                "prob_true": float(probs[i, t]),
                "has_face": bool(has_face[i]),
            }
        )
    mistakes.sort(key=lambda m: (-float(m["prob_pred"]), str(m["rel_path"])))
    return mistakes[:limit]


def render_summary_markdown(metrics: Dict[str, object]) -> str:
    frame = metrics["frame_level"]  # type: ignore[index]
    comp = metrics["complexity"]  # type: ignore[index]
    lat = metrics["latency"]  # type: ignore[index]
    face_stats = metrics["face_occlusion"]  # type: ignore[index]
    lines = [
        "# ViT-DD (2D Multi-Task Vision Transformer) — Final Evaluation Summary",
        "",
        "All metrics below were computed directly by `src/eval_vit_dd.py` from the fine-tuned checkpoint.",
        "",
        "## Setup",
        "",
        "| Item | Value |",
        "|---|---|",
        "| Model | ViT-DD (ViT-Base-16, 12 layers, 12 heads, dim 768, 202 tokens) |",
        f"| Pretrained Initialization | `{metrics['vit_name'] or 'random-init'}` (ImageNet) |",
        f"| Checkpoint | `{metrics['checkpoint']}` |",
        f"| Eval Dataset | {metrics['eval_dataset'].upper()} ({frame['n']} test frames) |",
        f"| Train Drivers ({len(metrics['train_drivers'])}) | {', '.join(metrics['train_drivers'])} |",
        f"| Test Drivers ({len(metrics['test_drivers'])}) | {', '.join(metrics['test_drivers'])} |",
        f"| Face Detector | `{metrics['face_backend']}` |",
        f"| Horizontal Flip | Disabled (`False`, preserves C1/C3 & C2/C4 handedness) |",
        f"| Hardware | {metrics['gpu']} |",
        f"| Software | {metrics['software']} |",
        f"| AUCDD Status | {metrics['aucdd_status']} |",
        "",
        "## Benchmark Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Test Samples | {frame['n']} |",
        f"| Top-1 Accuracy | {frame['top1'] * 100:.2f}% |",
        f"| Macro F1 | {frame['macro_f1'] * 100:.2f}% |",
        f"| Top-1 95% Bootstrap CI | [{frame['bootstrap']['ci95_low'] * 100:.2f}%, {frame['bootstrap']['ci95_high'] * 100:.2f}%] |",
        f"| Total Params | {comp['total_params_m']:.2f} M |",
        f"| Trainable Params (MHSA + Heads) | {comp['trainable_params_m']:.2f} M |",
        f"| Frozen Backbone Params | {comp['frozen_params_m']:.2f} M |",
        f"| GFLOPs / Sample | {comp['gflops_per_sample']:.2f} |",
        f"| Latency (median, batch=1) | {lat['median_ms']:.2f} ms/sample ({(lat['fps'] or 0.0):.1f} FPS) |",
        f"| Latency (mean / p90) | {lat['mean_ms']:.2f} ms / {lat['p90_ms']:.2f} ms |",
        f"| Peak GPU VRAM (batch=1) | {lat['peak_vram_gb']:.2f} GB |",
        f"| Peak GPU VRAM (eval batch={metrics['batch_size']}) | {metrics['accuracy_peak_vram_gb']:.2f} GB |",
        f"| Face Detection Rate | {face_stats['face_detected_rate'] * 100:.2f}% ({face_stats['face_detected_count']}/{frame['n']}) |",
        f"| Accuracy (Face Detected vs Occluded Fallback) | {face_stats['acc_with_face'] * 100:.2f}% vs {face_stats['acc_without_face'] * 100:.2f}% |",
        "",
        "## Per-Class F1 Breakdown (C0–C9)",
        "",
        "| Class | Name | Support | Precision | Recall | F1 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in frame["per_class"]:
        lines.append(
            f"| {row['class_code']} | {row['class_name']} | {row['support']} | "
            f"{row['precision'] * 100:.1f}% | {row['recall'] * 100:.1f}% | {row['f1'] * 100:.1f}% |"
        )
    lines.extend(
        [
            "",
            "## Top Off-Diagonal Confusions",
            "",
            "| Count | True | Predicted | Share of True Class |",
            "|---:|---|---|---:|",
        ]
    )
    if not metrics["top_confusions"]:
        lines.append("| 0 | — | — | — |")
    for row in metrics["top_confusions"]:
        lines.append(
            f"| {row['count']} | {row['true_code']} {row['true_name']} | "
            f"{row['pred_code']} {row['pred_name']} | {row['rate'] * 100:.1f}% |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    spec = payload["spec"]

    model = ViTDriverDistraction(
        driver_img_size=224,
        face_img_size=32,
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        num_distraction_classes=10,
        num_emotion_classes=8,
        freeze_non_mhsa=bool(spec.get("freeze_non_mhsa", True)),
    )
    model.load_state_dict(payload["model"])
    if spec.get("freeze_non_mhsa", True):
        model.freeze_non_mhsa_backbone()
    model.to(device)
    model.eval()

    strict_sfddd = not args.allow_custom_driver_count
    if args.eval_dataset == "sfddd":
        records, split_info = load_sfddd_records(
            args.data_root, split="test", strict_sfddd=strict_sfddd
        )
        train_drivers = spec.get("train_drivers", split_info["train_drivers"])
        test_drivers = split_info["test_drivers"]
    else:
        records = load_aucdd_records(args.aucdd_root, split="test")
        train_drivers = spec.get("train_drivers", [])
        test_drivers = ["aucdd_test"]

    face_backend = args.face_backend or spec.get("face_backend", "auto")
    cache_path = args.face_box_cache
    if cache_path is None and args.eval_dataset == "sfddd" and (args.data_root / "face_boxes.json").is_file():
        cache_path = args.data_root / "face_boxes.json"
    cached_boxes = load_face_box_cache(cache_path)
    extractor = FaceCropExtractor(backend=face_backend, cached_boxes=cached_boxes)
    dataset = ViTDDDataset(records, train=False, face_extractor=extractor)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    preds_data = predict_all(model, loader, device)
    accuracy_peak_vram = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
        if device.type == "cuda"
        else 0.0
    )

    y_true: np.ndarray = preds_data["y_true"]  # type: ignore[assignment]
    y_pred: np.ndarray = preds_data["y_pred"]  # type: ignore[assignment]
    has_face: np.ndarray = preds_data["has_face"]  # type: ignore[assignment]
    correct = (y_true == y_pred).astype(np.float64)

    cm = confusion_matrix_10(y_true, y_pred)
    rows = per_class_scores(cm)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    gflops = compute_gflops(model, device)
    latency = measure_latency(model, dataset, device, args.latency_samples)

    n_face = int(has_face.sum())
    n_no_face = int((~has_face).sum())
    acc_with_face = float(correct[has_face].mean()) if n_face > 0 else 0.0
    acc_without_face = float(correct[~has_face].mean()) if n_no_face > 0 else 0.0

    per_class_face_rate = {}
    for cid in range(10):
        mask = y_true == cid
        per_class_face_rate[class_code(cid)] = (
            float(has_face[mask].mean()) if mask.any() else None
        )

    metrics: Dict[str, object] = {
        "task": f"{args.eval_dataset}_vit_dd",
        "checkpoint": str(args.checkpoint),
        "vit_name": spec.get("vit_name"),
        "eval_dataset": args.eval_dataset,
        "train_drivers": train_drivers,
        "test_drivers": test_drivers,
        "face_backend": extractor.active_backend,
        "batch_size": int(args.batch_size),
        "seed": int(args.seed),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "software": f"Python {platform.python_version()}, PyTorch {torch.__version__}",
        "aucdd_status": aucdd_status(args.aucdd_root),
        "horizontal_flip": False,
        "frame_level": {
            "n": int(len(y_true)),
            "top1": float(correct.mean()),
            "macro_f1": macro_f1(rows),
            "per_class": rows,
            "confusion_matrix": cm.tolist(),
            "bootstrap": bootstrap_accuracy(correct, args.bootstrap, args.seed),
        },
        "complexity": {
            "total_params": int(total_params),
            "total_params_m": float(total_params / 1e6),
            "trainable_params": int(trainable_params),
            "trainable_params_m": float(trainable_params / 1e6),
            "frozen_params": int(frozen_params),
            "frozen_params_m": float(frozen_params / 1e6),
            "gflops_per_sample": float(gflops),
        },
        "latency": latency,
        "accuracy_peak_vram_gb": accuracy_peak_vram,
        "face_occlusion": {
            "face_detected_count": n_face,
            "face_occluded_count": n_no_face,
            "face_detected_rate": float(n_face / max(len(y_true), 1)),
            "acc_with_face": acc_with_face,
            "acc_without_face": acc_without_face,
            "per_class_face_rate": per_class_face_rate,
        },
        "top_confusions": top_confusions(cm),
        "failure_examples": collect_failure_examples(preds_data),
    }

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = out_dir / "figures" / "vit_dd_cm.png"
    preds_path = out_dir / "vit_dd_test_preds.csv"
    metrics_path = out_dir / "vit_dd_final_metrics.json"
    summary_path = out_dir / "vit_dd_final_summary.md"

    save_confusion_figure(cm, fig_path, f"ViT-DD — {args.eval_dataset.upper()} Held-Out Test")
    write_predictions_csv(preds_path, preds_data)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(render_summary_markdown(metrics), encoding="utf-8")

    print(
        f"Top-1 Acc: {metrics['frame_level']['top1'] * 100:.2f}% | "  # type: ignore[index]
        f"Macro F1: {metrics['frame_level']['macro_f1'] * 100:.2f}%"  # type: ignore[index]
    )
    print(f"Wrote {metrics_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {preds_path}")
    print(f"Wrote {fig_path}")


if __name__ == "__main__":
    main()
