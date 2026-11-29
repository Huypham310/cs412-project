"""Evaluate a fine-tuned SlowFast R50 checkpoint on held-out SFDDD drivers.

Writes only numbers computed in this process:

- result/slowfast_final_metrics.json
- result/slowfast_final_summary.md
- result/slowfast_test_preds.csv
- result/figures/slowfast_cm.png
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from datasets.slowfast_dataset import (  # noqa: E402
    CLASS_NAMES,
    SlowFastClipDataset,
    aucdd_status,
    class_code,
    clips_from_checkpoint_spec,
)
from models.slowfast import build_slowfast_dd, load_cfg, pack_pathways  # noqa: E402

REPO = SRC.parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Fine-tuned last.pt")
    parser.add_argument("--aucdd-root", type=Path, default=REPO / "data" / "aucdd")
    parser.add_argument("--output-dir", type=Path, default=REPO / "result")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--latency-clips", type=int, default=100)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=412)
    return parser.parse_args()


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 10) -> np.ndarray:
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    for truth, pred in zip(y_true, y_pred):
        matrix[int(truth), int(pred)] += 1
    return matrix


def per_class_scores(matrix: np.ndarray) -> list[dict]:
    rows = []
    for class_id in range(matrix.shape[0]):
        tp = int(matrix[class_id, class_id])
        support = int(matrix[class_id].sum())
        predicted = int(matrix[:, class_id].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(
            {
                "class_id": class_id,
                "class_code": class_code(class_id),
                "class_name": CLASS_NAMES[class_id],
                "support": support,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return rows


def macro_f1(rows: list[dict]) -> float:
    return float(np.mean([row["f1"] for row in rows]))


def sequence_votes(clips, y_pred: np.ndarray, probs: np.ndarray):
    """Majority vote over the non-overlapping clips of one driver-class recording."""
    buckets: dict[tuple[str, int], list[int]] = {}
    for index, clip in enumerate(clips):
        buckets.setdefault((clip.driver, clip.class_id), []).append(index)
    truths, preds, drivers = [], [], []
    for (driver, class_id), indices in sorted(buckets.items()):
        votes = y_pred[indices]
        # Break ties by mean predicted probability, then by the smaller class id.
        counts = np.bincount(votes, minlength=10)
        top = np.flatnonzero(counts == counts.max())
        if len(top) == 1:
            chosen = int(top[0])
        else:
            mean_prob = probs[indices].mean(axis=0)
            chosen = int(min(top, key=lambda class_id_: (-mean_prob[class_id_], class_id_)))
        truths.append(class_id)
        preds.append(chosen)
        drivers.append(driver)
    return np.array(truths), np.array(preds), drivers


def bootstrap_accuracy(correct: np.ndarray, draws: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = len(correct)
    if n == 0:
        return {"n": 0, "mean": None, "ci95_low": None, "ci95_high": None}
    samples = []
    for _ in range(draws):
        pick = rng.integers(0, n, n)
        samples.append(float(correct[pick].mean()))
    low, high = np.percentile(samples, [2.5, 97.5])
    return {
        "n": int(n),
        "draws": int(draws),
        "mean": float(np.mean(samples)),
        "ci95_low": float(low),
        "ci95_high": float(high),
    }


def top_confusions(matrix: np.ndarray, limit: int = 8) -> list[dict]:
    pairs = []
    for truth in range(matrix.shape[0]):
        for pred in range(matrix.shape[1]):
            if truth == pred or matrix[truth, pred] == 0:
                continue
            pairs.append((int(matrix[truth, pred]), truth, pred))
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    rows = []
    for count, truth, pred in pairs[:limit]:
        support = int(matrix[truth].sum())
        rows.append(
            {
                "count": count,
                "support": support,
                "true_id": truth,
                "true_name": CLASS_NAMES[truth],
                "pred_id": pred,
                "pred_name": CLASS_NAMES[pred],
            }
        )
    return rows


@torch.no_grad()
def predict(model, cfg, loader):
    model.eval()
    truths, preds, probs = [], [], []
    for frames, labels in loader:
        inputs = pack_pathways(cfg, frames)
        if torch.cuda.is_available():
            inputs = [x.cuda(non_blocking=True) for x in inputs]
        output = model(inputs)
        # ResNetBasicHead applies softmax outside of training.
        prob = output.float()
        if prob.ndim != 2 or prob.shape[1] != 10:
            raise RuntimeError(f"expected [N, 10] probabilities, got {tuple(prob.shape)}")
        totals = prob.sum(dim=1)
        if not torch.allclose(totals, torch.ones_like(totals), atol=1e-2):
            prob = torch.softmax(output.float(), dim=1)
        truths.append(labels.numpy())
        preds.append(prob.argmax(dim=1).cpu().numpy())
        probs.append(prob.cpu().numpy())
    return np.concatenate(truths), np.concatenate(preds), np.concatenate(probs)


@torch.no_grad()
def measure_latency(model, cfg, dataset, n_clips: int):
    model.eval()
    n_clips = min(n_clips, len(dataset))
    if n_clips == 0:
        raise RuntimeError("no clips to time")
    warmup = min(10, n_clips)
    for index in range(warmup):
        frames, _label = dataset[index]
        inputs = pack_pathways(cfg, frames.unsqueeze(0))
        inputs = [x.cuda(non_blocking=True) for x in inputs]
        model(inputs)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)
    times_ms = []
    for index in range(n_clips):
        frames, _label = dataset[index]
        inputs = pack_pathways(cfg, frames.unsqueeze(0))
        inputs = [x.cuda(non_blocking=True) for x in inputs]
        starter.record()
        model(inputs)
        ender.record()
        torch.cuda.synchronize()
        times_ms.append(float(starter.elapsed_time(ender)))
    times = np.array(times_ms, dtype=np.float64)
    median_ms = float(np.median(times))
    return {
        "n_clips": int(n_clips),
        "batch_size": 1,
        "median_ms": median_ms,
        "mean_ms": float(times.mean()),
        "p90_ms": float(np.percentile(times, 90)),
        "clips_per_s": float(1000.0 / median_ms) if median_ms > 0 else None,
        "peak_vram_gb": float(torch.cuda.max_memory_allocated() / 1024**3),
    }


def model_complexity(model, cfg) -> dict:
    from slowfast.utils.misc import get_model_stats

    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    gflops = float(get_model_stats(model, cfg, "flop", use_train_input=False))
    return {
        "params": int(params),
        "params_m": params / 1e6,
        "trainable_params": int(trainable),
        "trainable_params_m": trainable / 1e6,
        "gflops_per_view": gflops,
    }


def save_confusion_figure(matrix: np.ndarray, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    support = matrix.sum(axis=1, keepdims=True)
    normalized = matrix.astype(np.float64) / np.maximum(support, 1)
    fig, ax = plt.subplots(figsize=(8.4, 7.2))
    image = ax.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    labels = [f"C{i}" for i in range(10)]
    ax.set_xticks(range(10), labels, rotation=45, ha="right")
    ax.set_yticks(range(10), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("SlowFast R50 — SFDDD driver-held-out test")
    for truth in range(10):
        for pred in range(10):
            count = int(matrix[truth, pred])
            if count == 0:
                continue
            color = "white" if normalized[truth, pred] > 0.55 else "black"
            ax.text(pred, truth, str(count), ha="center", va="center", color=color, fontsize=8)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Recall within the true class")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def write_predictions(path: Path, clips, y_true, y_pred, probs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "clip_id",
            "dataset",
            "driver",
            "class_id",
            "class_name",
            "n_source_frames",
            "window_start",
            "group_size",
            "pred_id",
            "pred_name",
            "correct",
            "prob_pred",
            "prob_true",
        ] + [f"prob_c{i}" for i in range(10)]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, clip in enumerate(clips):
            pred = int(y_pred[index])
            truth = int(y_true[index])
            row = {
                "clip_id": f"sfddd_{clip.driver}_c{clip.class_id}_{clip.window_start:04d}",
                "dataset": clip.dataset,
                "driver": clip.driver,
                "class_id": truth,
                "class_name": CLASS_NAMES[truth],
                "n_source_frames": len(clip.paths),
                "window_start": clip.window_start,
                "group_size": clip.group_size,
                "pred_id": pred,
                "pred_name": CLASS_NAMES[pred],
                "correct": int(pred == truth),
                "prob_pred": f"{probs[index, pred]:.6f}",
                "prob_true": f"{probs[index, truth]:.6f}",
            }
            for class_id in range(10):
                row[f"prob_c{class_id}"] = f"{probs[index, class_id]:.6f}"
            writer.writerow(row)


def failure_examples(clips, y_true, y_pred, probs, limit: int = 8) -> list[dict]:
    mistakes = []
    for index, clip in enumerate(clips):
        truth = int(y_true[index])
        pred = int(y_pred[index])
        if pred == truth:
            continue
        mistakes.append(
            {
                "clip_id": f"sfddd_{clip.driver}_c{clip.class_id}_{clip.window_start:04d}",
                "driver": clip.driver,
                "true_id": truth,
                "true_name": CLASS_NAMES[truth],
                "pred_id": pred,
                "pred_name": CLASS_NAMES[pred],
                "prob_pred": float(probs[index, pred]),
                "group_size": int(clip.group_size),
                "n_source_frames": len(clip.paths),
            }
        )
    mistakes.sort(key=lambda row: (-row["prob_pred"], row["clip_id"]))
    return mistakes[:limit]


def render_summary(metrics: dict) -> str:
    clip = metrics["clip_level"]
    seq = metrics["sequence_level"]
    latency = metrics["latency"]
    complexity = metrics["complexity"]
    lines = [
        "# SlowFast R50 8x8 — SFDDD Fine-Tune Summary",
        "",
        "Numbers in this file were computed by `src/eval_slowfast.py` from the checkpoint named below. They replace the Kinetics-400 dry-run in `slowfast_summary.md`.",
        "",
        "## Setup",
        "",
        "| Item | Value |",
        "|---|---|",
        "| Model | SlowFast R50, 8x8, 10-way head |",
        f"| Initialization | Kinetics-400 `{metrics['kinetics_checkpoint']}`, head skipped |",
        f"| Fine-tuned checkpoint | `{metrics['finetuned_checkpoint']}` |",
        f"| Dataset | State Farm Distracted Driver Detection, {metrics['n_images']} labeled frames, {metrics['n_groups']} driver-class recordings |",
        f"| Split | {len(metrics['train_drivers'])} train drivers / {len(metrics['test_drivers'])} test drivers |",
        f"| Train drivers | {', '.join(metrics['train_drivers'])} |",
        f"| Test drivers | {', '.join(metrics['test_drivers'])} |",
        f"| Temporal order | `{metrics['order_method']}` (chosen on train drivers by neighbor similarity) |",
        f"| Order diagnostic (mean abs. thumbnail difference) | {', '.join(f'{k}={v:.4f}' for k, v in metrics['order_diagnostic'].items())} |",
        f"| Clip | {metrics['num_frames']} frames, train stride {metrics['train_stride']} (tail covered), eval stride {metrics['eval_stride']} (no overlap) |",
        f"| Crop | {metrics['crop_size']} center crop at test, short side 256. No horizontal flip |",
        f"| Epochs / batch | {metrics['epochs']} / {metrics['batch_size']} |",
        f"| Optimizer | AdamW, backbone lr {metrics['lr']}, head lr x{metrics['head_lr_mult']}, cosine, grad clip 1.0, BN frozen |",
        f"| Seed | {metrics['seed']} |",
        f"| Hardware | {metrics['gpu']} |",
        f"| Software | {metrics['software']} |",
        f"| AUCDD | {metrics['aucdd_status']} |",
        "",
        "## Results",
        "",
        "Clip top-1 counts each non-overlapping 32-frame window once. Sequence top-1 is a majority vote over the windows of one driver-class recording. The bootstrap interval resamples those recordings.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Test clips | {clip['n']} |",
        f"| Clip top-1 accuracy | {clip['top1'] * 100:.2f}% |",
        f"| Clip macro F1 | {clip['macro_f1'] * 100:.2f}% |",
        f"| Test recordings | {seq['n']} |",
        f"| Sequence top-1 accuracy | {seq['top1'] * 100:.2f}% |",
        f"| Sequence macro F1 | {seq['macro_f1'] * 100:.2f}% |",
        f"| Sequence top-1 95% bootstrap CI | [{seq['bootstrap']['ci95_low'] * 100:.2f}%, {seq['bootstrap']['ci95_high'] * 100:.2f}%] |",
        f"| Params | {complexity['params_m']:.2f} M |",
        f"| Trainable params | {complexity['trainable_params_m']:.2f} M |",
        f"| GFLOPs | {complexity['gflops_per_view']:.2f} GFLOPs/view (fvcore, 1x{metrics['crop_size']} crop) |",
        f"| Latency (median GPU forward, batch 1, decode excluded) | {latency['median_ms']:.2f} ms/clip ({latency['clips_per_s']:.2f} clips/s) |",
        f"| Latency (mean / p90) | {latency['mean_ms']:.2f} ms / {latency['p90_ms']:.2f} ms |",
        f"| Peak GPU memory (batch-1 latency pass) | {latency['peak_vram_gb']:.2f} GB |",
        f"| Peak GPU memory (accuracy pass, batch {metrics['batch_size']}) | {metrics['accuracy_peak_vram_gb']:.2f} GB |",
        "",
        "A clip is one classification decision. Clips/s is not a 30 FPS video rate: each decision consumes a "
        f"{metrics['num_frames']}-frame window.",
        "",
        "## Per-class clip recall",
        "",
        "| Class | Name | Support | Precision | Recall | F1 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in clip["per_class"]:
        lines.append(
            f"| {row['class_code']} | {row['class_name']} | {row['support']} | "
            f"{row['precision'] * 100:.1f}% | {row['recall'] * 100:.1f}% | {row['f1'] * 100:.1f}% |"
        )
    lines.extend(
        [
            "",
            "## Failure modes",
            "",
            "The pairs below are the off-diagonal cells of the clip confusion matrix, counted on this test split.",
            "",
            "| Count | True | Predicted | Share of the true class |",
            "|---:|---|---|---:|",
        ]
    )
    if not metrics["top_confusions"]:
        lines.append("| 0 | — | — | — |")
    for row in metrics["top_confusions"]:
        share = row["count"] / row["support"] if row["support"] else 0.0
        lines.append(
            f"| {row['count']} | C{row['true_id']} {row['true_name']} | "
            f"C{row['pred_id']} {row['pred_name']} | {share * 100:.1f}% |"
        )
    lines.extend(["", "Highest-confidence mistakes:", ""])
    if not metrics["failure_examples"]:
        lines.append("None. Every evaluated clip was correct.")
    else:
        lines.append("| Clip | Driver | True | Predicted | P(pred) | Source frames in recording |")
        lines.append("|---|---|---|---|---:|---:|")
        for row in metrics["failure_examples"]:
            lines.append(
                f"| `{row['clip_id']}` | {row['driver']} | C{row['true_id']} {row['true_name']} | "
                f"C{row['pred_id']} {row['pred_name']} | {row['prob_pred']:.3f} | {row['group_size']} |"
            )
    lines.extend(["", "## Training curve", "", "| Epoch | Train loss | Train batch top-1 (dropout on) |", "|---:|---:|---:|"])
    for row in metrics["history"]:
        lines.append(
            f"| {row['epoch']} | {row['train_loss']:.4f} | {row['train_batch_top1_with_dropout'] * 100:.1f}% |"
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Filename integers in SFDDD are not timestamps. The order method above was selected because it had the lowest mean absolute difference between successive 16x16 thumbnails on training drivers. Test recordings were ordered with that same method and were not used to choose it.",
            f"- Recordings shorter than {metrics['num_frames']} frames: {metrics['n_short_groups']} of {metrics['n_groups']}. Those clips repeat frames by truncated linspace so the network still receives {metrics['num_frames']} inputs.",
            "- The Kinetics-400 dry-run (30-view testing, 400 classes) is a different task and is not comparable to this table.",
            "- ViT-DD final numbers are not part of this file.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to measure latency and VRAM")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    spec = payload["spec"]
    cfg = load_cfg(num_classes=10, num_gpus=1)
    cfg.DATA.NUM_FRAMES = int(spec["num_frames"])
    cfg.DATA.TRAIN_CROP_SIZE = int(spec["crop_size"])
    cfg.DATA.TEST_CROP_SIZE = int(spec["crop_size"])
    model = build_slowfast_dd(cfg, checkpoint=None)
    model.load_state_dict(payload["model"])
    model.eval()

    print(f"rebuilding test clips with order method {spec['order_method']}")
    clips = clips_from_checkpoint_spec(args.data_root, spec, "test")
    dataset = SlowFastClipDataset(
        clips,
        num_frames=int(spec["num_frames"]),
        train=False,
        crop_size=int(spec["crop_size"]),
        seed=int(spec.get("seed", args.seed)),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    torch.cuda.reset_peak_memory_stats()
    y_true, y_pred, probs = predict(model, cfg, loader)
    if len(y_true) != len(clips):
        raise RuntimeError("prediction count does not match the test clip list")
    accuracy_peak = float(torch.cuda.max_memory_allocated() / 1024**3)

    clip_cm = confusion(y_true, y_pred)
    clip_rows = per_class_scores(clip_cm)
    seq_true, seq_pred, _drivers = sequence_votes(clips, y_pred, probs)
    seq_cm = confusion(seq_true, seq_pred)
    seq_rows = per_class_scores(seq_cm)
    seq_correct = (seq_true == seq_pred).astype(np.float64)

    complexity = model_complexity(model, cfg)
    latency = measure_latency(model, cfg, dataset, args.latency_clips)
    examples = failure_examples(clips, y_true, y_pred, probs)
    confusions = top_confusions(clip_cm)

    metrics = {
        "task": "sfddd_slowfast_r50_8x8",
        "finetuned_checkpoint": str(args.checkpoint),
        "kinetics_checkpoint": spec.get("kinetics_checkpoint"),
        "n_images": 22424,
        "n_groups": None,
        "n_short_groups": None,
        "train_drivers": spec["train_drivers"],
        "test_drivers": spec["test_drivers"],
        "order_method": spec["order_method"],
        "order_diagnostic": spec["order_diagnostic"],
        "num_frames": spec["num_frames"],
        "train_stride": spec["train_stride"],
        "eval_stride": spec["eval_stride"],
        "crop_size": spec["crop_size"],
        "epochs": spec["epochs"],
        "batch_size": spec["batch_size"],
        "lr": spec["lr"],
        "head_lr_mult": spec["head_lr_mult"],
        "seed": spec["seed"],
        "history": spec["history"],
        "gpu": torch.cuda.get_device_name(0),
        "software": f"torch {torch.__version__}",
        "aucdd_status": aucdd_status(args.aucdd_root),
        "horizontal_flip": False,
        "clip_level": {
            "n": int(len(y_true)),
            "top1": float((y_true == y_pred).mean()),
            "macro_f1": macro_f1(clip_rows),
            "per_class": clip_rows,
            "confusion_matrix": clip_cm.tolist(),
        },
        "sequence_level": {
            "n": int(len(seq_true)),
            "top1": float(seq_correct.mean()) if len(seq_correct) else None,
            "macro_f1": macro_f1(seq_rows),
            "per_class": seq_rows,
            "confusion_matrix": seq_cm.tolist(),
            "bootstrap": bootstrap_accuracy(seq_correct, args.bootstrap, args.seed),
        },
        "complexity": complexity,
        "latency": latency,
        "accuracy_peak_vram_gb": accuracy_peak,
        "top_confusions": confusions,
        "failure_examples": examples,
    }
    prepare_path = Path(args.checkpoint).with_suffix(".prepare.json")
    if prepare_path.is_file():
        prepared = json.loads(prepare_path.read_text(encoding="utf-8"))
        metrics["n_groups"] = prepared.get("n_groups")
        metrics["n_short_groups"] = prepared.get("n_short_groups")
        metrics["n_images"] = prepared.get("n_images", metrics["n_images"])

    out = args.output_dir
    fig = out / "figures" / "slowfast_cm.png"
    preds = out / "slowfast_test_preds.csv"
    metrics_path = out / "slowfast_final_metrics.json"
    summary_path = out / "slowfast_final_summary.md"
    save_confusion_figure(clip_cm, fig)
    write_predictions(preds, clips, y_true, y_pred, probs)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(render_summary(metrics), encoding="utf-8")
    print(
        f"clip top-1 {metrics['clip_level']['top1']:.4f} "
        f"macro F1 {metrics['clip_level']['macro_f1']:.4f} "
        f"sequence top-1 {metrics['sequence_level']['top1']:.4f}"
    )
    print(f"wrote {metrics_path}")
    print(f"wrote {summary_path}")
    print(f"wrote {preds}")
    print(f"wrote {fig}")


if __name__ == "__main__":
    main()
