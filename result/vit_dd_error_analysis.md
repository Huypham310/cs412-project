# ViT-DD 2D Error Analysis — SFDDD Held-Out Test Split

This note analyzes real failure modes of the fine-tuned **ViT-DD** model (`vit_base_patch16_224` backbone, attention-only fine-tuning of 28.36M MHSA + head parameters) evaluated on the 8 held-out State Farm (SFDDD) test drivers (`p052`, `p056`, `p061`, `p064`, `p066`, `p072`, `p075`, `p081`; `n = 6,180` frames).

All numbers and sample paths below come directly from [vit_dd_final_metrics.json](vit_dd_final_metrics.json), [vit_dd_test_preds.csv](vit_dd_test_preds.csv), and [vit_dd_cm.png](figures/vit_dd_cm.png).

---

## 1. Overall Generalization Snapshot

- **Train vs. Test Gap:** Training accuracy reached `99.99%` on the 18 training drivers (`Epoch 10/10`), whereas held-out test accuracy on the 8 unseen drivers is **66.91% Top-1** (`95% CI: [65.81%, 68.04%]`) and **66.98% Macro F1**.
- **Cross-Driver Variance:** Accuracy varies substantially across unseen driver cabins and viewpoints:
  - Stronger generalization: `p056` (**83.88%**, `n=794`), `p052` (**82.70%**, `n=740`), `p061` (**77.75%**, `n=809`), `p075` (**70.52%**, `n=814`).
  - Severe degradation: `p072` (**43.64%**, `n=346`, `face_rate=22.54%`), `p081` (**50.30%**, `n=823`, `face_rate=49.45%`), `p066` (**52.61%**, `n=1034`, `face_rate=29.30%`), `p064` (**66.46%**, `n=820`).

---

## 2. Temporal Blindness (Static-Frame Ambiguity)

Because ViT-DD processes isolated 2D frames without temporal context, transitional or visually overlapping postures account for the largest off-diagonal errors in [vit_dd_cm.png](figures/vit_dd_cm.png):

1. **Phone Call (`C2` / `C4`) vs. Hair and Makeup (`C8`):**
   - `C4 Phone Call Left -> C8`: **223 / 621 (35.9%)**, e.g., `p066/c4/img_4008.jpg` (`prob_pred = 1.0000`, `has_face = 0`).
   - `C2 Phone Call Right -> C8`: **202 / 651 (31.0%)**, e.g., `p061/c2/img_48080.jpg` (`prob_pred = 1.0000`, `has_face = 0`).
   - *Cause:* Raising a hand toward the ear/temple in a single frame looks nearly indistinguishable from adjusting hair or makeup when the phone handset is obscured by the hand or viewing angle.

2. **Hair and Makeup (`C8`), Reaching Behind (`C7`), and Talking to Passenger (`C9`):**
   - `C8 -> C7`: **85 / 591 (14.4%)**, e.g., `p056/c8/img_72287.jpg` (`prob_pred = 1.0000`, `has_face = 0`).
   - `C7 -> C8`: **38 / 550 (6.9%)**, e.g., `p061/c7/img_67846.jpg` (`prob_pred = 0.9999`, `has_face = 0`).
   - `C9 -> C7`: **121 / 609 (19.9%)** and `C9 -> C8`: **124 / 609 (20.4%)**, plus `C9 -> C0 Safe Driving`: **109 / 609 (17.9%)**, e.g., `p061/c9/img_22614.jpg` (`prob_pred = 1.0000`, `has_face = 0`).
   - *Cause:* Without video motion trajectories, intermediate head turns and torso twists look identical whether the driver is turning to talk (`C9`), reaching into the back seat (`C7`), or adjusting hair/mirror (`C8`).

3. **Drinking (`C6`) and Operating Radio (`C5`) Transitional Frames:**
   - `C6 Drinking -> C1 Texting Right`: **102 / 620 (16.5%)**, e.g., `p061/c6/img_65210.jpg` (`prob_pred = 1.0000`, `has_face = 1`), and `C6 -> C8`: **70 / 620 (11.3%)**, e.g., `p072/c6/img_100109.jpg` (`prob_pred = 1.0000`, `has_face = 0`). Frames where the driver holds a cup/bottle near the lap mimic `C1`, whereas frames lifting it near the face mimic `C8`.
   - `C5 Operating Radio -> C3 Texting Left`: **131 / 586 (22.4%)**, e.g., `p081/c5/img_30493.jpg` (`prob_pred = 1.0000`, `has_face = 1`).
   - `C0 Safe Driving -> C1 Texting Right`: **159 / 693 (22.9%)**, e.g., `p081/c0/img_55683.jpg` (`prob_pred = 1.0000`, `has_face = 1`), and `C0 -> C8`: **141 / 693 (20.3%)**, e.g., `p066/c0/img_82290.jpg` (`prob_pred = 1.0000`, `has_face = 1`).

---

## 3. Occlusion, Left-Hand Asymmetry & Emotion-Branch Behavior

1. **Passenger-Side Camera Asymmetry (`C1`/`C2` Right vs. `C3`/`C4` Left):**
   - SFDDD's camera is mounted on the passenger side, partially occluding left-hand actions behind the steering wheel and driver torso.
   - **Phone Call:** `C2` (Right) achieves **62.2% recall / 74.7% F1**, whereas `C4` (Left) drops to **46.9% recall / 63.3% F1** (**-15.3 pp recall**).
   - **Texting:** `C1` (Right) achieves **99.8% recall / 78.0% F1**, whereas `C3` (Left) drops to **86.5% recall / 77.1% F1** (**-13.4 pp recall**).

2. **Face Occlusion & Blank-Canvas Shortcut Bias:**
   - MTCNN (`min_prob = 0.85`) detected a face in **51.25% (`3,167 / 6,180`)** of test frames; the remaining **48.75% (`3,013`)** used the all-zero `32x32` blank-canvas fallback with emotion class `7` (`Non-Face / Occlusion`).
   - Detection rates vary sharply by posture: **`C8` (22.7%)**, **`C2` (23.0%)**, and **`C7` (30.9%)** have the highest face-occlusion rates, compared with **`C9` (86.9%)** and **`C5` (73.0%)**.
   - On posture classes where face orientation helps disambiguate hand position, missing the face crop causes steep accuracy drops:
     - `C4 Phone Call Left`: **57.5%** (`has_face = 1`) vs. **32.7%** (`has_face = 0`) (**-24.8 pp**).
     - `C9 Talking to Passenger`: **35.0%** (`has_face = 1`) vs. **5.0%** (`has_face = 0`) (**-30.0 pp**).
     - `C5 Operating Radio`: **72.7%** (`has_face = 1`) vs. **62.7%** (`has_face = 0`) (**-10.0 pp**).
   - Conversely, because `C8` (457/591 occluded) and `C7` (380/550 occluded) frequently trigger the all-zero face tensor, the model developed a shortcut associating `face_crop = 0` with `C8` (driving `C2 -> C8` and `C4 -> C8` confusions and inflating `acc_without_face = 69.00%` above `acc_with_face = 64.92%`).

3. **Weakest Classes (`C0` Safe Driving 47.6% F1, `C9` Talking to Passenger 41.6% F1):**
   - Without an external AffectNet-7 teacher providing pseudo-labels (`0..6`) for visible faces, the emotion head only received direct labels on Non-Face fallback samples (`class 7`), leaving `C0` and `C9` without the auxiliary facial-expression regularizer (`neutral` vs. `smiling/speaking`) described in the ViT-DD paper.

---

## 4. Implications for the 2D vs. 3D Benchmark

- **Strengths of ViT-DD (2D):** High inference speed (**9.63 ms/sample**, **103.9 FPS** at batch=1), compact runtime VRAM (**0.34 GB** batch-1 / **0.58 GB** batch-32), and strong performance on spatially distinct postures (`C5` 82.1% F1, `C6` 78.0% F1, `C1` 78.0% F1, `C3` 77.1% F1, `C7` 77.1% F1).
- **Clear Motivation for 3D SlowFast:** Static 2D self-attention cannot resolve transitional motion (`C2/C4` vs. `C8`, `C8` vs. `C7`, `C6` vs. `C1`, `C9` vs. `C0/C7/C8`) and overfits driver-specific appearance cues (`99.99%` train vs. `66.91%` unseen-driver test), motivating spatio-temporal 3D modeling in the head-to-head SlowFast comparison.
