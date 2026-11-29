"""Deterministic SlowFast clip construction for distracted-driving frames.

State Farm Distracted Driver Detection (SFDDD) publishes still frames, not
videos. Filenames are unique ids: within a driver and class the median gap
between sorted ids is hundreds of frames, so filename order is not time.
Each (driver, class) block is one recorded action. This module:

1. Holds out drivers with a fixed 18/8 split (26 labeled drivers).
2. Chooses one temporal order — appearance seriation, filename id, or CSV
   order — by neighbor similarity on the training drivers only.
3. Cuts that order into clips of ``num_frames`` frames.

Horizontal flips are disabled. C1/C3 and C2/C4 are left/right mirrors, so a
flip would change the label.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Iterable, NamedTuple, Sequence

import numpy as np

CLASS_NAMES = (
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
)

# Kinetics normalization used by PySlowFast (slowfast/config/defaults.py).
MEAN = np.array([0.45, 0.45, 0.45], dtype=np.float32)
STD = np.array([0.225, 0.225, 0.225], dtype=np.float32)

# Official labeled training split of the Kaggle State Farm challenge.
SFDDD_N_DRIVERS = 26
SFDDD_N_IMAGES = 22424
SFDDD_TRAIN_DRIVERS = 18
SFDDD_TEST_DRIVERS = 8

ALLOW_HORIZONTAL_FLIP = False

ORDER_METHODS = ("seriation", "frame_id", "csv")


class FrameRec(NamedTuple):
    driver: str
    class_id: int
    path: str
    frame_id: int
    csv_index: int


class ClipRec(NamedTuple):
    dataset: str
    driver: str
    class_id: int
    paths: tuple[str, ...]
    window_start: int
    group_size: int


def class_code(class_id: int) -> str:
    if not 0 <= class_id < len(CLASS_NAMES):
        raise ValueError(f"class id {class_id} is outside C0–C9")
    return f"C{class_id}"


def parse_class_id(value: str) -> int:
    text = value.strip().lower().replace("_", " ")
    compact = text.replace(" ", "")
    if compact.startswith("c") and compact[1:].isdigit():
        class_id = int(compact[1:])
        if 0 <= class_id < len(CLASS_NAMES):
            return class_id
    aliases = {
        "safe driving": 0,
        "texting right": 1,
        "texting - right": 1,
        "phone call right": 2,
        "talking on the phone right": 2,
        "talking on the phone - right": 2,
        "texting left": 3,
        "texting - left": 3,
        "phone call left": 4,
        "talking on the phone left": 4,
        "talking on the phone - left": 4,
        "operating radio": 5,
        "operating the radio": 5,
        "drinking": 6,
        "reaching behind": 7,
        "hair and makeup": 8,
        "hair or makeup": 8,
        "talking to passenger": 9,
    }
    if text in aliases:
        return aliases[text]
    raise ValueError(f"unrecognized class label {value!r}")


def split_drivers(drivers: Iterable[str]) -> tuple[list[str], list[str]]:
    """Lexicographic 18/8 split. The last eight ids are the test drivers."""
    ordered = sorted(set(drivers))
    if len(ordered) != SFDDD_N_DRIVERS:
        raise ValueError(
            f"SFDDD driver split expects {SFDDD_N_DRIVERS} drivers, found {len(ordered)}: {ordered}"
        )
    train = ordered[:SFDDD_TRAIN_DRIVERS]
    test = ordered[SFDDD_TRAIN_DRIVERS:]
    if len(train) != SFDDD_TRAIN_DRIVERS or len(test) != SFDDD_TEST_DRIVERS:
        raise AssertionError("driver split did not produce 18 train / 8 test")
    return train, test


def sample_indices(n_src: int, n_out: int) -> list[int]:
    """Match PySlowFast's truncated linspace temporal sampling."""
    if n_src <= 0:
        raise ValueError("cannot sample an empty frame list")
    if n_src == n_out:
        return list(range(n_src))
    positions = np.linspace(0, n_src - 1, n_out)
    return [int(x) for x in positions]


def iter_windows(n_frames: int, num_frames: int, stride: int, cover_tail: bool) -> list[int]:
    """Start indices of clips along a sequence of ``n_frames`` source frames."""
    if num_frames <= 0 or stride <= 0:
        raise ValueError("num_frames and stride must be positive")
    if n_frames <= num_frames:
        return [0]
    starts = list(range(0, n_frames - num_frames + 1, stride))
    tail = n_frames - num_frames
    if cover_tail and starts[-1] != tail:
        starts.append(tail)
    return starts


def seriate(vectors: np.ndarray) -> list[int]:
    """Order rows with the Fiedler vector of a Gaussian similarity graph.

    Numpy's eigenvector sign is kept as returned so the order is deterministic.
    Sequences shorter than three frames stay in their input order.
    """
    n = int(vectors.shape[0])
    if n < 3:
        return list(range(n))
    x = vectors.astype(np.float64, copy=False)
    x = x - x.mean(axis=1, keepdims=True)
    norms = np.sum(x * x, axis=1, keepdims=True)
    dist2 = norms + norms.T - 2.0 * (x @ x.T)
    np.maximum(dist2, 0.0, out=dist2)
    np.fill_diagonal(dist2, 0.0)
    upper = dist2[np.triu_indices(n, 1)]
    bandwidth = float(np.median(upper)) if upper.size else 1.0
    bandwidth = max(bandwidth, 1e-8)
    weights = np.exp(-dist2 / bandwidth)
    np.fill_diagonal(weights, 0.0)
    degree = weights.sum(axis=1)
    laplacian = np.diag(degree) - weights
    _evals, evecs = np.linalg.eigh(laplacian)
    fiedler = evecs[:, 1]
    return np.argsort(fiedler, kind="mergesort").tolist()


def _column_map(fieldnames: Sequence[str]) -> dict[str, str]:
    return {name.strip().lower(): name for name in fieldnames}


def _require_column(columns: dict[str, str], *options: str) -> str:
    for option in options:
        if option in columns:
            return columns[option]
    raise ValueError(f"CSV is missing a column among {options}; found {sorted(columns)}")


def find_driver_csv(root: Path) -> Path:
    root = Path(root)
    direct = root / "driver_imgs_list.csv"
    if direct.is_file():
        return direct
    matches = sorted(p for p in root.rglob("driver_imgs_list.csv") if p.is_file())
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected one driver_imgs_list.csv under {root}, found {len(matches)}"
        )
    return matches[0]


def index_images(root: Path) -> dict[str, Path]:
    """Map filename -> path. Skip unlabeled ``test`` folders. Prefer ``train`` paths."""
    index: dict[str, Path] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [name for name in dirnames if name.lower() != "test"]
        for name in filenames:
            if Path(name).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            path = Path(dirpath) / name
            current = index.get(name)
            if current is None or _prefer_train_path(path, current):
                index[name] = path
    return index


def _prefer_train_path(candidate: Path, incumbent: Path) -> bool:
    def _is_train(path: Path) -> bool:
        return any(part.lower() == "train" for part in path.parts)

    return _is_train(candidate) and not _is_train(incumbent)


def frame_id_from_name(name: str, fallback: int) -> int:
    stem = Path(name).stem
    digits = ""
    if stem.lower().startswith("img_"):
        digits = stem[4:]
    elif stem.split("_")[-1].isdigit():
        digits = stem.split("_")[-1]
    if digits.isdigit():
        return int(digits)
    return fallback


def load_frame_records(root: Path) -> list[FrameRec]:
    root = Path(root)
    csv_path = find_driver_csv(root)
    images = index_images(root)
    records: list[FrameRec] = []
    missing: list[str] = []
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"{csv_path} has no header")
        columns = _column_map(reader.fieldnames)
        driver_col = _require_column(columns, "subject", "driver", "driver_id")
        class_col = _require_column(columns, "classname", "class", "label")
        img_col = _require_column(columns, "img", "image", "filename", "file")
        for csv_index, row in enumerate(reader):
            name = row[img_col].strip()
            path = images.get(name) or images.get(Path(name).name)
            if path is None:
                missing.append(name)
                continue
            records.append(
                FrameRec(
                    driver=row[driver_col].strip(),
                    class_id=parse_class_id(row[class_col]),
                    path=str(path),
                    frame_id=frame_id_from_name(name, csv_index),
                    csv_index=csv_index,
                )
            )
    if missing:
        preview = ", ".join(missing[:5])
        raise FileNotFoundError(
            f"{len(missing)} CSV rows have no image under {root} (e.g. {preview})"
        )
    if len(records) != SFDDD_N_IMAGES:
        raise ValueError(
            f"SFDDD labeled split should contain {SFDDD_N_IMAGES} images, found {len(records)}"
        )
    return records


def group_frames(records: Sequence[FrameRec]) -> dict[tuple[str, int], list[FrameRec]]:
    groups: dict[tuple[str, int], list[FrameRec]] = defaultdict(list)
    for record in records:
        groups[(record.driver, record.class_id)].append(record)
    for frames in groups.values():
        frames.sort(key=lambda rec: rec.csv_index)
    return dict(groups)


def _thumbnail_cache_path(records: Sequence[FrameRec], size: int) -> Path:
    parent = Path(records[0].path).parent
    # Images live in class folders; keep the cache next to the CSV's dataset root.
    for candidate in Path(records[0].path).parents:
        if (candidate / "driver_imgs_list.csv").is_file():
            parent = candidate
            break
    return parent / f".thumbs_{size}.npz"


def load_thumbnails(records: Sequence[FrameRec], size: int = 16) -> dict[str, np.ndarray]:
    from PIL import Image

    unique_paths = sorted({record.path for record in records})
    key = hashlib.sha1("\n".join(unique_paths).encode("utf-8")).hexdigest()
    cache_path = _thumbnail_cache_path(records, size)
    print(f"thumbnail cache {cache_path} exists={cache_path.is_file()}", flush=True)
    if cache_path.is_file():
        blob = np.load(cache_path, allow_pickle=False)
        cached_key = blob["key"].item() if hasattr(blob["key"], "item") else str(blob["key"])
        print(f"thumbnail cache key match {str(cached_key) == key}", flush=True)
        if str(cached_key) == key and int(blob["size"]) == size:
            # Read each array once. Indexing the NpzFile inside a loop reloads it.
            data = np.array(blob["data"], copy=True)
            paths = [str(item) for item in np.array(blob["paths"]).tolist()]
            blob.close()
            print(f"thumbnail cache hit {len(paths)}", flush=True)
            return {paths[i]: data[i] for i in range(len(paths))}

    thumbs: dict[str, np.ndarray] = {}
    for path in unique_paths:
        with Image.open(path) as image:
            gray = image.convert("L").resize((size, size), Image.BILINEAR)
        thumbs[path] = np.asarray(gray, dtype=np.float32).reshape(-1) / 255.0
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        key=np.array(key),
        size=np.array(size),
        paths=np.array(unique_paths),
        data=np.stack([thumbs[path] for path in unique_paths]),
    )
    return thumbs


def order_frames(
    frames: Sequence[FrameRec], method: str, thumbs: dict[str, np.ndarray]
) -> list[FrameRec]:
    if method == "csv":
        return sorted(frames, key=lambda rec: rec.csv_index)
    if method == "frame_id":
        return sorted(frames, key=lambda rec: (rec.frame_id, rec.csv_index))
    if method != "seriation":
        raise ValueError(f"unknown order method {method!r}")
    vectors = np.stack([thumbs[rec.path] for rec in frames], axis=0)
    permutation = seriate(vectors)
    return [frames[index] for index in permutation]


def mean_neighbor_distance(frames: Sequence[FrameRec], thumbs: dict[str, np.ndarray]) -> float:
    if len(frames) < 2:
        return 0.0
    distances = [
        float(np.mean(np.abs(thumbs[a.path] - thumbs[b.path])))
        for a, b in zip(frames, frames[1:])
    ]
    return float(np.mean(distances))


def select_order_method(
    groups: dict[tuple[str, int], list[FrameRec]],
    train_drivers: Sequence[str],
    thumbs: dict[str, np.ndarray],
) -> tuple[str, dict[str, float]]:
    """Pick the order whose successive frames are most alike, using train drivers only."""
    train_ids = set(train_drivers)
    scores = {method: [] for method in ORDER_METHODS}
    for (driver, _class_id), frames in groups.items():
        if driver not in train_ids or len(frames) < 2:
            continue
        for method in ORDER_METHODS:
            ordered = order_frames(frames, method, thumbs)
            scores[method].append(mean_neighbor_distance(ordered, thumbs))
    means = {
        method: float(np.mean(values)) if values else float("inf")
        for method, values in scores.items()
    }
    # Ties break toward seriation, then frame_id, then csv (ORDER_METHODS order).
    selected = min(ORDER_METHODS, key=lambda method: (means[method], ORDER_METHODS.index(method)))
    return selected, means


def build_clips(
    groups: dict[tuple[str, int], list[FrameRec]],
    drivers: Sequence[str],
    method: str,
    thumbs: dict[str, np.ndarray],
    num_frames: int,
    stride: int,
    cover_tail: bool,
    dataset: str,
) -> list[ClipRec]:
    wanted = set(drivers)
    clips: list[ClipRec] = []
    for (driver, class_id) in sorted(groups):
        if driver not in wanted:
            continue
        ordered = order_frames(groups[(driver, class_id)], method, thumbs)
        starts = iter_windows(len(ordered), num_frames, stride, cover_tail)
        for start in starts:
            if len(ordered) <= num_frames:
                window = ordered
            else:
                window = ordered[start : start + num_frames]
            clips.append(
                ClipRec(
                    dataset=dataset,
                    driver=driver,
                    class_id=class_id,
                    paths=tuple(rec.path for rec in window),
                    window_start=start,
                    group_size=len(ordered),
                )
            )
    return clips


def prepare_sfddd(
    root: Path,
    num_frames: int = 32,
    train_stride: int = 16,
    eval_stride: int = 32,
    thumb_size: int = 16,
) -> dict:
    """Build train and test clips. Eval clips do not overlap inside a recording."""
    if ALLOW_HORIZONTAL_FLIP:
        raise AssertionError("horizontal flip would swap left/right distraction classes")
    records = load_frame_records(root)
    train_drivers, test_drivers = split_drivers(rec.driver for rec in records)
    groups = group_frames(records)
    thumbs = load_thumbnails(records, size=thumb_size)
    method, diagnostic = select_order_method(groups, train_drivers, thumbs)
    train_clips = build_clips(
        groups, train_drivers, method, thumbs, num_frames, train_stride, True, "sfddd"
    )
    test_clips = build_clips(
        groups, test_drivers, method, thumbs, num_frames, eval_stride, False, "sfddd"
    )
    short = sum(1 for frames in groups.values() if len(frames) < num_frames)
    return {
        "train_clips": train_clips,
        "test_clips": test_clips,
        "train_drivers": train_drivers,
        "test_drivers": test_drivers,
        "order_method": method,
        "order_diagnostic": diagnostic,
        "n_images": len(records),
        "n_groups": len(groups),
        "n_short_groups": short,
        "num_frames": num_frames,
        "train_stride": train_stride,
        "eval_stride": eval_stride,
        "class_names": list(CLASS_NAMES),
    }


def clips_from_checkpoint_spec(
    root: Path,
    spec: dict,
    split: str,
) -> list[ClipRec]:
    """Rebuild clips with the order method stored in a training checkpoint."""
    records = load_frame_records(root)
    groups = group_frames(records)
    thumbs = load_thumbnails(records, size=int(spec.get("thumb_size", 16)))
    method = spec["order_method"]
    num_frames = int(spec["num_frames"])
    if split == "train":
        return build_clips(
            groups,
            spec["train_drivers"],
            method,
            thumbs,
            num_frames,
            int(spec["train_stride"]),
            True,
            spec.get("dataset", "sfddd"),
        )
    if split != "test":
        raise ValueError(split)
    return build_clips(
        groups,
        spec["test_drivers"],
        method,
        thumbs,
        num_frames,
        int(spec["eval_stride"]),
        False,
        spec.get("dataset", "sfddd"),
    )


def aucdd_status(root: Path | None) -> str:
    """Return a human-readable reason. Training stays on SFDDD unless a CSV exists."""
    if root is None:
        return "AUCDD path was not provided."
    root = Path(root)
    if not root.exists():
        return f"AUCDD directory {root} is not present."
    try:
        next(root.iterdir())
    except StopIteration:
        return f"AUCDD directory {root} is empty."
    matches = list(root.rglob("driver_imgs_list.csv"))
    if not matches:
        return (
            f"AUCDD directory {root} has files but no driver_imgs_list.csv, "
            "so no driver-held-out split was constructed."
        )
    return f"AUCDD CSV found at {matches[0]}."


class SlowFastClipDataset:
    """Loads a clip as a normalized ``C x T x H x W`` tensor and an integer label.

    The same crop is applied to every frame in the clip. Horizontal flip is not
    implemented, on purpose.
    """

    def __init__(
        self,
        clips: Sequence[ClipRec],
        num_frames: int = 32,
        train: bool = False,
        crop_size: int = 224,
        seed: int = 412,
    ):
        self.clips = list(clips)
        self.num_frames = num_frames
        self.train = train
        self.crop_size = crop_size
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.clips)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __getitem__(self, index: int):
        import torch
        from PIL import Image

        clip = self.clips[index]
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch * 1_000_003 + index)
        images = []
        for path in clip.paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        indices = sample_indices(len(images), self.num_frames)
        images = [images[i] for i in indices]
        tensor = _clip_tensor(images, self.train, self.crop_size, generator)
        return tensor, clip.class_id


def _resize_short_side(image, short_side: int):
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f"bad image size {image.size}")
    if height < width:
        new_height = short_side
        new_width = max(short_side, int(round(width * short_side / height)))
    else:
        new_width = short_side
        new_height = max(short_side, int(round(height * short_side / width)))
    if (new_width, new_height) == (width, height):
        return image
    from PIL import Image

    return image.resize((new_width, new_height), Image.BILINEAR)


def _clip_tensor(images, train: bool, crop_size: int, generator):
    import torch

    # PySlowFast jitter for a 224 crop draws the short side from [256, 320].
    if train and crop_size == 224:
        scale = int(torch.randint(256, 321, (1,), generator=generator).item())
    elif train:
        scale = int(torch.randint(crop_size, crop_size + 65, (1,), generator=generator).item())
    else:
        scale = 256 if crop_size == 224 else crop_size
    resized = [_resize_short_side(image, scale) for image in images]
    width, height = resized[0].size
    if width < crop_size or height < crop_size:
        resized = [_resize_short_side(image, crop_size) for image in resized]
        width, height = resized[0].size
    if train:
        top_span = max(height - crop_size, 0)
        left_span = max(width - crop_size, 0)
        top = int(torch.randint(0, top_span + 1, (1,), generator=generator).item()) if top_span else 0
        left = int(torch.randint(0, left_span + 1, (1,), generator=generator).item()) if left_span else 0
    else:
        top = max(0, (height - crop_size) // 2)
        left = max(0, (width - crop_size) // 2)
    frames = []
    for image in resized:
        patch = image.crop((left, top, left + crop_size, top + crop_size))
        array = np.asarray(patch, dtype=np.float32) / 255.0
        array = (array - MEAN) / STD
        frames.append(array)
    clip = np.stack(frames, axis=0)  # T, H, W, C
    clip = np.transpose(clip, (3, 0, 1, 2))  # C, T, H, W
    return torch.from_numpy(np.ascontiguousarray(clip))


def dump_prepare_summary(summary: dict, path: Path) -> None:
    payload = {
        key: summary[key]
        for key in (
            "train_drivers",
            "test_drivers",
            "order_method",
            "order_diagnostic",
            "n_images",
            "n_groups",
            "n_short_groups",
            "num_frames",
            "train_stride",
            "eval_stride",
            "class_names",
        )
    }
    payload["n_train_clips"] = len(summary["train_clips"])
    payload["n_test_clips"] = len(summary["test_clips"])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
