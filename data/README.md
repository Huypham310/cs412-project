# Dataset

Due to GitHub's file size limits and dataset licenses, no raw data is hosted in this repository. Everything in `data/` except this file is ignored by git.

## Kinetics-400 (pretrained model evaluation)

Used for the SlowFast dry-run evaluation in `result/slowfast_summary.md`.

1. Download `part_0.tar.gz` of the Kinetics-400 validation split and `val.csv` from the [CVDF mirror](https://github.com/cvdfoundation/kinetics-dataset).
2. Extract the videos into `data/kinetics400/videos/`.
3. Create `data/kinetics400_50/test.csv` listing the first 50 videos, one per line, in PySlowFast format `<path_to_video> <label_index>`:

   ```
   /path/to/data/kinetics400/videos/--07WQ2iBlw_000001_000011.mp4 166
   ```

4. Pass the folder to PySlowFast with `DATA.PATH_TO_DATA_DIR data/kinetics400_50`.

## State Farm Distracted Driver Detection (SFDDD)

1. Download the dataset from [Kaggle](https://www.kaggle.com/c/state-farm-distracted-driver-detection/data).
2. Extract the contents into `data/statefarm/` (or pass another root to `src/train_slowfast.py --data-root`).
3. The expected structure is:
   - `imgs/train/c0/` ... `imgs/train/c9/`
   - `imgs/test/` (unlabeled; not used)
   - `driver_imgs_list.csv` with columns `subject,classname,img`

The labeled split has 22,424 images and 26 drivers. `src/datasets/slowfast_dataset.py` keeps every image whose name is listed in that CSV and applies a fixed driver split: sort the driver ids, train on the first 18, test on the last 8 (`p052`, `p056`, `p061`, `p064`, `p066`, `p072`, `p075`, `p081`).

Frames are not a video file. Filename integers are not timestamps. The loader groups frames by driver and class, orders each group (appearance seriation, filename order, or CSV order — the choice is the one with the most similar successive frames on the training drivers), and cuts 32-frame clips. Evaluation uses a non-overlapping stride. Horizontal flip is disabled because it swaps the left-hand and right-hand classes.

## AUC Distracted Driver Dataset (AUCDD)

The dataset is available on request from its authors ([Abouelnaga et al., 2017](https://arxiv.org/abs/1706.09498)). Extract it into `data/aucdd/` and keep the original folder structure.

## Expected layout

```
data/
├── README.md
├── kinetics400/
│   └── videos/
├── kinetics400_50/
│   └── test.csv
├── statefarm/
│   ├── imgs/
│   └── driver_imgs_list.csv
└── aucdd/
```
