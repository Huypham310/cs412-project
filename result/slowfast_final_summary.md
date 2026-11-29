# SlowFast R50 8x8 — SFDDD Fine-Tune Summary

Numbers in this file were computed by `src/eval_slowfast.py` from the checkpoint named below. They replace the Kinetics-400 dry-run in `slowfast_summary.md`.

## Setup

| Item | Value |
|---|---|
| Model | SlowFast R50, 8x8, 10-way head |
| Initialization | Kinetics-400 `/mnt/c/Users/huyph/CS courses/CS 412/SlowFast/SLOWFAST_8x8_R50.pkl`, head skipped |
| Fine-tuned checkpoint | `/mnt/d/Downloads/cs412-project/checkpoints/slowfast_sfddd/last.pt` |
| Dataset | State Farm Distracted Driver Detection, 22424 labeled frames, 260 driver-class recordings |
| Split | 18 train drivers / 8 test drivers |
| Train drivers | p002, p012, p014, p015, p016, p021, p022, p024, p026, p035, p039, p041, p042, p045, p047, p049, p050, p051 |
| Test drivers | p052, p056, p061, p064, p066, p072, p075, p081 |
| Temporal order | `csv` (chosen on train drivers by neighbor similarity) |
| Order diagnostic (mean abs. thumbnail difference) | seriation=0.0319, frame_id=0.0441, csv=0.0194 |
| Clip | 32 frames, train stride 16 (tail covered), eval stride 32 (no overlap) |
| Crop | 224 center crop at test, short side 256. No horizontal flip |
| Epochs / batch | 8 / 4 |
| Optimizer | AdamW, backbone lr 0.0001, head lr x10.0, cosine, grad clip 1.0, BN frozen |
| Seed | 412 |
| Hardware | NVIDIA GeForce RTX 5070 Ti Laptop GPU |
| Software | torch 2.11.0+cu128 |
| AUCDD | AUCDD directory /mnt/d/Downloads/cs412-project/data/aucdd is not present. |

## Results

Clip top-1 counts each non-overlapping 32-frame window once. Sequence top-1 is a majority vote over the windows of one driver-class recording. The bootstrap interval resamples those recordings.

| Metric | Value |
|---|---|
| Test clips | 160 |
| Clip top-1 accuracy | 93.12% |
| Clip macro F1 | 93.13% |
| Test recordings | 80 |
| Sequence top-1 accuracy | 95.00% |
| Sequence macro F1 | 95.06% |
| Sequence top-1 95% bootstrap CI | [90.00%, 98.75%] |
| Params | 33.67 M |
| Trainable params | 33.67 M |
| GFLOPs | 50.58 GFLOPs/view (fvcore, 1x224 crop) |
| Latency (median GPU forward, batch 1, decode excluded) | 26.57 ms/clip (37.64 clips/s) |
| Latency (mean / p90) | 26.60 ms / 28.17 ms |
| Peak GPU memory (batch-1 latency pass) | 0.29 GB |
| Peak GPU memory (accuracy pass, batch 4) | 0.75 GB |

A clip is one classification decision. Clips/s is not a 30 FPS video rate: each decision consumes a 32-frame window.

## Per-class clip recall

| Class | Name | Support | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| C0 | Safe Driving | 18 | 85.0% | 94.4% | 89.5% |
| C1 | Texting Right | 16 | 100.0% | 100.0% | 100.0% |
| C2 | Phone Call Right | 17 | 92.9% | 76.5% | 83.9% |
| C3 | Texting Left | 16 | 100.0% | 100.0% | 100.0% |
| C4 | Phone Call Left | 16 | 100.0% | 100.0% | 100.0% |
| C5 | Operating Radio | 16 | 100.0% | 81.2% | 89.7% |
| C6 | Drinking | 16 | 100.0% | 100.0% | 100.0% |
| C7 | Reaching Behind | 15 | 93.3% | 93.3% | 93.3% |
| C8 | Hair and Makeup | 15 | 76.5% | 86.7% | 81.2% |
| C9 | Talking to Passenger | 15 | 88.2% | 100.0% | 93.8% |

## Failure modes

The pairs below are the off-diagonal cells of the clip confusion matrix, counted on this test split.

| Count | True | Predicted | Share of the true class |
|---:|---|---|---:|
| 4 | C2 Phone Call Right | C8 Hair and Makeup | 23.5% |
| 2 | C5 Operating Radio | C0 Safe Driving | 12.5% |
| 1 | C0 Safe Driving | C9 Talking to Passenger | 5.6% |
| 1 | C5 Operating Radio | C9 Talking to Passenger | 6.2% |
| 1 | C7 Reaching Behind | C0 Safe Driving | 6.7% |
| 1 | C8 Hair and Makeup | C2 Phone Call Right | 6.7% |
| 1 | C8 Hair and Makeup | C7 Reaching Behind | 6.7% |

Highest-confidence mistakes:

| Clip | Driver | True | Predicted | P(pred) | Source frames in recording |
|---|---|---|---|---:|---:|
| `sfddd_p056_c8_0032` | p056 | C8 Hair and Makeup | C7 Reaching Behind | 1.000 | 83 |
| `sfddd_p072_c7_0000` | p072 | C7 Reaching Behind | C0 Safe Driving | 1.000 | 2 |
| `sfddd_p072_c5_0000` | p072 | C5 Operating Radio | C0 Safe Driving | 1.000 | 6 |
| `sfddd_p061_c2_0000` | p061 | C2 Phone Call Right | C8 Hair and Makeup | 1.000 | 81 |
| `sfddd_p081_c0_0064` | p081 | C0 Safe Driving | C9 Talking to Passenger | 0.999 | 100 |
| `sfddd_p081_c2_0032` | p081 | C2 Phone Call Right | C8 Hair and Makeup | 0.997 | 96 |
| `sfddd_p081_c2_0064` | p081 | C2 Phone Call Right | C8 Hair and Makeup | 0.994 | 96 |
| `sfddd_p052_c5_0000` | p052 | C5 Operating Radio | C9 Talking to Passenger | 0.889 | 72 |

## Training curve

| Epoch | Train loss | Train batch top-1 (dropout on) |
|---:|---:|---:|
| 0 | 1.9040 | 31.5% |
| 1 | 1.1075 | 69.5% |
| 2 | 0.6830 | 87.6% |
| 3 | 0.4421 | 92.4% |
| 4 | 0.2339 | 95.4% |
| 5 | 0.1224 | 98.3% |
| 6 | 0.1225 | 97.7% |
| 7 | 0.0708 | 98.8% |

## Notes

- Filename integers in SFDDD are not timestamps. The order method above was selected because it had the lowest mean absolute difference between successive 16x16 thumbnails on training drivers. Test recordings were ordered with that same method and were not used to choose it.
- Recordings shorter than 32 frames: 4 of 260. Those clips repeat frames by truncated linspace so the network still receives 32 inputs.
- The Kinetics-400 dry-run (30-view testing, 400 classes, 256 crop) is a different task and is not comparable to this table. fvcore skipped `aten::max_pool3d`, `aten::add`, `aten::avg_pool3d`, and `aten::softmax` in this 224-crop count, so 50.58 GFLOPs is a lower bound from the ops it could count, not a full graph total.
- Two of the confident mistakes are clips resampled from recordings of 2 and 6 frames (`p072` C7 and C5). Those repeats are not real motion.
- ViT-DD final numbers are not part of this file.
