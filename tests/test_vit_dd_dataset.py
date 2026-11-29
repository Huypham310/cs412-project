"""Tests for ViT-DD dual-input dataset pipeline, pretrained loader, and train/eval scripts."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import timm
import torch

from src.datasets.vit_dd_dataset import (
    ALLOW_HORIZONTAL_FLIP,
    CLASS_NAMES,
    EMOTION_IGNORE_INDEX,
    NON_FACE_EMOTION_ID,
    FaceCropExtractor,
    ViTDDDataset,
    build_sfddd_dataloaders,
    class_code,
    load_sfddd_records,
    parse_class_id,
    split_drivers,
)
from src.models.vit_dd import ViTDriverDistraction

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_fake_sfddd(root: Path, n_drivers: int = 26, imgs_per_driver_class: int = 1) -> Path:
    """Create a tiny synthetic SFDDD directory tree for unit testing."""
    imgs_train = root / "imgs" / "train"
    rows = []
    for d_idx in range(n_drivers):
        driver = f"p{d_idx:03d}"
        for c_idx in range(10):
            c_dir = imgs_train / f"c{c_idx}"
            c_dir.mkdir(parents=True, exist_ok=True)
            for k in range(imgs_per_driver_class):
                fname = f"img_{driver}_c{c_idx}_{k}.jpg"
                # Asymmetric image: left half dark, right half bright (to verify no horizontal flip)
                arr = np.zeros((64, 80, 3), dtype=np.uint8)
                arr[:, :40, :] = 20
                arr[:, 40:, :] = 220
                Image.fromarray(arr).save(c_dir / fname)
                rows.append({"subject": driver, "classname": f"c{c_idx}", "img": fname})

    csv_path = root / "driver_imgs_list.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["subject", "classname", "img"])
        writer.writeheader()
        writer.writerows(rows)
    return root


def test_standard_10_class_taxonomy():
    assert len(CLASS_NAMES) == 10
    expected = [
        "Safe Driving",
        "Texting Right",
        "Phone Call Right",
        "Texting Left",
        "Phone Call Left",
        "Operating Radio",
        "Drinking",
        "Reaching Behind",
        "Hair and Makeup",
        "Talking to Passenger",
    ]
    assert list(CLASS_NAMES) == expected
    for idx, name in enumerate(expected):
        assert class_code(idx) == f"C{idx}"
        assert parse_class_id(f"c{idx}") == idx
        assert parse_class_id(f"C{idx}") == idx
        assert parse_class_id(name) == idx


def test_strict_sfddd_18_8_driver_split(tmp_path: Path):
    drivers = [f"p{i:03d}" for i in range(26)]
    train_d, test_d = split_drivers(drivers, strict_sfddd=True)
    assert len(train_d) == 18
    assert len(test_d) == 8
    assert set(train_d).isdisjoint(set(test_d))
    assert train_d == [f"p{i:03d}" for i in range(18)]
    assert test_d == [f"p{i:03d}" for i in range(18, 26)]

    with pytest.raises(ValueError):
        split_drivers(drivers[:25], strict_sfddd=True)

    root = _make_fake_sfddd(tmp_path / "sfddd", n_drivers=26, imgs_per_driver_class=1)
    bundle = build_sfddd_dataloaders(
        root,
        batch_size=8,
        num_workers=0,
        val_drivers=2,
        face_backend="none",
        strict_sfddd=True,
    )
    assert len(bundle["fit_drivers"]) == 16
    assert len(bundle["val_drivers"]) == 2
    assert len(bundle["test_drivers"]) == 8
    assert bundle["total_images"] == 260
    assert set(bundle["fit_drivers"]).isdisjoint(set(bundle["test_drivers"]))
    assert set(bundle["val_drivers"]).isdisjoint(set(bundle["test_drivers"]))


def test_dual_input_shapes_occlusion_fallback_and_no_flip(tmp_path: Path):
    assert ALLOW_HORIZONTAL_FLIP is False
    root = _make_fake_sfddd(tmp_path / "sfddd", n_drivers=4, imgs_per_driver_class=1)
    records, _ = load_sfddd_records(
        root, split="test", strict_sfddd=False, train_count=2, test_count=2
    )
    assert len(records) == 20

    # Cache face box for sample 0 only; sample 1 gets None (occluded fallback)
    cached_boxes = {
        records[0].rel_path: [10, 10, 50, 50],
        records[1].rel_path: None,
    }
    extractor = FaceCropExtractor(backend="none", cached_boxes=cached_boxes)
    ds = ViTDDDataset(
        records[:2],
        train=False,
        face_extractor=extractor,
        emotion_pseudo_labels={records[0].rel_path: 1},
    )

    sample_face = ds[0]
    assert sample_face["driver_img"].shape == (3, 224, 224)
    assert sample_face["face_crop"].shape == (3, 32, 32)
    assert sample_face["has_face"] is True
    assert sample_face["emotion_label"] == 1
    assert torch.isfinite(sample_face["face_crop"]).all()
    assert sample_face["face_crop"].abs().sum().item() > 0.0

    # Verify left-dark / right-bright orientation was NOT horizontally flipped
    driver_mean_left = sample_face["driver_img"][:, :, :112].mean().item()
    driver_mean_right = sample_face["driver_img"][:, :, 112:].mean().item()
    assert driver_mean_right > driver_mean_left

    sample_occluded = ds[1]
    assert sample_occluded["driver_img"].shape == (3, 224, 224)
    assert sample_occluded["face_crop"].shape == (3, 32, 32)
    assert sample_occluded["has_face"] is False
    assert sample_occluded["emotion_label"] == NON_FACE_EMOTION_ID
    assert torch.equal(sample_occluded["face_crop"], torch.zeros(3, 32, 32))

    # Without pseudo-labels, visible face gets EMOTION_IGNORE_INDEX (-100)
    ds_no_pseudo = ViTDDDataset(records[:1], train=False, face_extractor=extractor)
    assert ds_no_pseudo[0]["emotion_label"] == EMOTION_IGNORE_INDEX


def test_pretrained_vit_b16_loading_preserves_freezing_and_counts():
    model = ViTDriverDistraction(freeze_non_mhsa=True)
    ref_vit = timm.create_model("vit_base_patch16_224", pretrained=False)
    stats = model.load_pretrained_state_dict(ref_vit.state_dict())
    assert stats["skipped"] == 0
    assert stats["loaded"] > 100

    total_m = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_m = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    frozen_m = (sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in model.parameters() if p.requires_grad)) / 1e6

    assert abs(total_m - 86.41) < 0.05
    assert abs(trainable_m - 28.36) < 0.05
    assert abs(frozen_m - 58.04) < 0.05
    assert torch.allclose(
        model.driver_patch_embed.proj.weight,
        ref_vit.patch_embed.proj.weight,
    )
    assert torch.allclose(
        model.face_patch_embed.proj.weight,
        ref_vit.patch_embed.proj.weight,
    )


def test_train_and_eval_scripts_end_to_end_smoke(tmp_path: Path):
    # Create 26 tiny drivers (1 image per driver-class = 260 images) for strict 18/8 split smoke test
    data_root_26 = _make_fake_sfddd(tmp_path / "sfddd26", n_drivers=26, imgs_per_driver_class=1)
    ckpt_path = tmp_path / "checkpoints" / "last.pt"
    out_dir = tmp_path / "result"

    train_cmd = [
        sys.executable,
        str(REPO_ROOT / "src" / "train_vit_dd.py"),
        "--data-root",
        str(data_root_26),
        "--output",
        str(ckpt_path),
        "--epochs",
        "1",
        "--batch-size",
        "16",
        "--num-workers",
        "0",
        "--face-backend",
        "none",
        "--no-pretrained",
        "--no-amp",
    ]
    res_train = subprocess.run(train_cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    assert res_train.returncode == 0, res_train.stderr + "\n" + res_train.stdout
    assert ckpt_path.is_file()

    eval_cmd = [
        sys.executable,
        str(REPO_ROOT / "src" / "eval_vit_dd.py"),
        "--data-root",
        str(data_root_26),
        "--checkpoint",
        str(ckpt_path),
        "--output-dir",
        str(out_dir),
        "--batch-size",
        "16",
        "--num-workers",
        "0",
        "--face-backend",
        "none",
        "--latency-samples",
        "4",
        "--bootstrap",
        "50",
    ]
    res_eval = subprocess.run(eval_cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    assert res_eval.returncode == 0, res_eval.stderr + "\n" + res_eval.stdout

    metrics_file = out_dir / "vit_dd_final_metrics.json"
    summary_file = out_dir / "vit_dd_final_summary.md"
    preds_file = out_dir / "vit_dd_test_preds.csv"
    cm_file = out_dir / "figures" / "vit_dd_cm.png"

    assert metrics_file.is_file()
    assert summary_file.is_file()
    assert preds_file.is_file()
    assert cm_file.is_file()

    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert metrics["frame_level"]["n"] == 80  # 8 test drivers * 10 classes
    assert len(metrics["test_drivers"]) == 8
    assert len(metrics["train_drivers"]) == 18
    assert abs(metrics["complexity"]["total_params_m"] - 86.41) < 0.05
    assert abs(metrics["complexity"]["trainable_params_m"] - 28.36) < 0.05
    assert abs(metrics["complexity"]["frozen_params_m"] - 58.04) < 0.05

    with preds_file.open("r", encoding="utf-8") as handle:
        pred_rows = list(csv.DictReader(handle))
    assert len(pred_rows) == 80
