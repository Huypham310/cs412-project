# ViT-DD (2D Multi-Task Vision Transformer) — Final Evaluation Summary

All metrics below were computed directly by `src/eval_vit_dd.py` from the fine-tuned checkpoint.

## Setup

| Item | Value |
|---|---|
| Model | ViT-DD (ViT-Base-16, 12 layers, 12 heads, dim 768, 202 tokens) |
| Pretrained Initialization | `vit_base_patch16_224` (ImageNet) |
| Checkpoint | `checkpoints/vit_dd_sfddd/last.pt` |
| Eval Dataset | SFDDD (6180 test frames) |
| Train Drivers (18) | p002, p012, p014, p015, p016, p021, p022, p024, p026, p035, p039, p041, p042, p045, p047, p049, p050, p051 |
| Test Drivers (8) | p052, p056, p061, p064, p066, p072, p075, p081 |
| Face Detector | `mtcnn` |
| Horizontal Flip | Disabled (`False`, preserves C1/C3 & C2/C4 handedness) |
| Hardware | NVIDIA GeForce RTX 4060 Laptop GPU |
| Software | Python 3.12.3, PyTorch 2.11.0+cu128 |
| AUCDD Status | not present (/mnt/c/Users/kyand/Downloads/cs412-project/data/aucdd does not exist) |

## Benchmark Metrics

| Metric | Value |
|---|---|
| Test Samples | 6180 |
| Top-1 Accuracy | 66.91% |
| Macro F1 | 66.98% |
| Top-1 95% Bootstrap CI | [65.81%, 68.04%] |
| Total Params | 86.41 M |
| Trainable Params (MHSA + Heads) | 28.36 M |
| Frozen Backbone Params | 58.04 M |
| GFLOPs / Sample | 36.07 |
| Latency (median, batch=1) | 9.63 ms/sample (103.9 FPS) |
| Latency (mean / p90) | 10.07 ms / 10.93 ms |
| Peak GPU VRAM (batch=1) | 0.34 GB |
| Peak GPU VRAM (eval batch=32) | 0.58 GB |
| Face Detection Rate | 51.25% (3167/6180) |
| Accuracy (Face Detected vs Occluded Fallback) | 64.92% vs 69.00% |

## Per-Class F1 Breakdown (C0–C9)

| Class | Name | Support | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| C0 | Safe Driving | 693 | 60.6% | 39.2% | 47.6% |
| C1 | Texting Right | 646 | 64.0% | 99.8% | 78.0% |
| C2 | Phone Call Right | 651 | 93.3% | 62.2% | 74.7% |
| C3 | Texting Left | 613 | 69.6% | 86.5% | 77.1% |
| C4 | Phone Call Left | 621 | 97.3% | 46.9% | 63.3% |
| C5 | Operating Radio | 586 | 99.3% | 70.0% | 82.1% |
| C6 | Drinking | 620 | 99.5% | 64.2% | 78.0% |
| C7 | Reaching Behind | 550 | 66.4% | 91.8% | 77.1% |
| C8 | Hair and Makeup | 591 | 36.1% | 82.9% | 50.3% |
| C9 | Talking to Passenger | 609 | 63.2% | 31.0% | 41.6% |

## Top Off-Diagonal Confusions

| Count | True | Predicted | Share of True Class |
|---:|---|---|---:|
| 223 | C4 Phone Call Left | C8 Hair and Makeup | 35.9% |
| 202 | C2 Phone Call Right | C8 Hair and Makeup | 31.0% |
| 159 | C0 Safe Driving | C1 Texting Right | 22.9% |
| 141 | C0 Safe Driving | C8 Hair and Makeup | 20.3% |
| 131 | C5 Operating Radio | C3 Texting Left | 22.4% |
| 124 | C9 Talking to Passenger | C8 Hair and Makeup | 20.4% |
| 121 | C9 Talking to Passenger | C7 Reaching Behind | 19.9% |
| 109 | C9 Talking to Passenger | C0 Safe Driving | 17.9% |
| 102 | C6 Drinking | C1 Texting Right | 16.5% |
| 85 | C8 Hair and Makeup | C7 Reaching Behind | 14.4% |
