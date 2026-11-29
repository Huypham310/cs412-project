"""Dual-input 2D dataset pipeline for ViT-DD (SFDDD & AUCDD).

Enforces:
- Standard 10-class taxonomy (C0-C9).
- Strict SFDDD split-by-driver (18 train drivers / 8 held-out test drivers).
- Zero horizontal flips (preserving left/right hand posture labels C1/C3, C2/C4).
- Dual-modality output: (global_cabin_224x224, face_crop_32x32) with an all-zero
  blank-canvas fallback and Non-Face emotion target (class 7) when occluded.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

CLASS_NAMES: Tuple[str, ...] = (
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

EMOTION_NAMES: Tuple[str, ...] = (
    "Neutral",
    "Happy",
    "Sad",
    "Surprise",
    "Fear",
    "Disgust",
    "Anger",
    "Non-Face / Occlusion",
)

NON_FACE_EMOTION_ID = 7
EMOTION_IGNORE_INDEX = -100

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

SFDDD_N_DRIVERS = 26
SFDDD_TRAIN_DRIVERS = 18
SFDDD_TEST_DRIVERS = 8
ALLOW_HORIZONTAL_FLIP = False

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class DriverSampleRecord(NamedTuple):
    """Single labeled frame metadata for 2D driver distraction detection."""

    dataset: str
    driver: str
    class_id: int
    path: str
    rel_path: str
    frame_id: str


def class_code(class_id: int) -> str:
    """Return canonical class code C0..C9."""
    if not 0 <= class_id < len(CLASS_NAMES):
        raise ValueError(f"class_id {class_id} is outside C0-C9")
    return f"C{class_id}"


def parse_class_id(value: str) -> int:
    """Parse C0-C9 codes or human-readable class names into 0..9."""
    text = value.strip().lower().replace("_", " ").replace("-", " ")
    text = " ".join(text.split())
    compact = text.replace(" ", "")
    if compact.startswith("c") and compact[1:].isdigit():
        cid = int(compact[1:])
        if 0 <= cid < len(CLASS_NAMES):
            return cid
    if compact.isdigit():
        cid = int(compact)
        if 0 <= cid < len(CLASS_NAMES):
            return cid

    aliases = {
        "safe driving": 0,
        "texting right": 1,
        "phone call right": 2,
        "talking on the phone right": 2,
        "texting left": 3,
        "phone call left": 4,
        "talking on the phone left": 4,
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
    raise ValueError(f"Unrecognized distraction class label: {value!r}")


def split_drivers(
    drivers: Iterable[str],
    train_count: int = SFDDD_TRAIN_DRIVERS,
    test_count: int = SFDDD_TEST_DRIVERS,
    strict_sfddd: bool = True,
) -> Tuple[List[str], List[str]]:
    """
    Deterministic lexicographic split-by-driver (default: 18 train / 8 test).
    On full SFDDD (26 drivers), test drivers are:
    p052, p056, p061, p064, p066, p072, p075, p081.
    """
    ordered = sorted(set(drivers))
    if strict_sfddd and len(ordered) != SFDDD_N_DRIVERS:
        raise ValueError(
            f"SFDDD strict split expects {SFDDD_N_DRIVERS} unique drivers, found {len(ordered)}: {ordered}"
        )
    if len(ordered) < train_count + test_count:
        raise ValueError(
            f"Need at least {train_count + test_count} drivers, found {len(ordered)}"
        )
    train_drivers = ordered[:train_count]
    test_drivers = ordered[train_count : train_count + test_count]
    assert set(train_drivers).isdisjoint(set(test_drivers))
    return train_drivers, test_drivers


def load_sfddd_records(
    data_root: Path | str,
    split: str = "all",
    strict_sfddd: bool = True,
    train_count: int = SFDDD_TRAIN_DRIVERS,
    test_count: int = SFDDD_TEST_DRIVERS,
) -> Tuple[List[DriverSampleRecord], Dict[str, List[str]]]:
    """
    Load SFDDD records from `driver_imgs_list.csv` and `imgs/train/<c0..c9>/<img>`.

    Args:
        data_root: Path to `data/statefarm` directory.
        split: One of `"all"`, `"train"`, or `"test"`.
        strict_sfddd: Enforce exact 26 drivers (18 train / 8 test).
    """
    root = Path(data_root)
    csv_path = root / "driver_imgs_list.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"SFDDD metadata CSV not found at {csv_path}. "
            "See data/README.md to download and extract State Farm into data/statefarm/."
        )

    train_dir = root / "imgs" / "train"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"SFDDD training image folder not found at {train_dir}")

    all_records: List[DriverSampleRecord] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"subject", "classname", "img"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(
                f"{csv_path} missing required columns {sorted(required)}; got {reader.fieldnames}"
            )
        for row in reader:
            driver = row["subject"].strip()
            cls_folder = row["classname"].strip()
            img_name = row["img"].strip()
            class_id = parse_class_id(cls_folder)
            img_path = train_dir / cls_folder / img_name
            if not img_path.is_file():
                # Fallback to canonical lowercase c{id} folder name
                alt_path = train_dir / f"c{class_id}" / img_name
                if alt_path.is_file():
                    img_path = alt_path
                else:
                    raise FileNotFoundError(f"Listed SFDDD image missing: {img_path}")
            rel_path = f"{cls_folder}/{img_name}"
            all_records.append(
                DriverSampleRecord(
                    dataset="sfddd",
                    driver=driver,
                    class_id=class_id,
                    path=str(img_path),
                    rel_path=rel_path,
                    frame_id=Path(img_name).stem,
                )
            )

    train_drivers, test_drivers = split_drivers(
        (rec.driver for rec in all_records),
        train_count=train_count,
        test_count=test_count,
        strict_sfddd=strict_sfddd,
    )
    split_info = {"train_drivers": train_drivers, "test_drivers": test_drivers}

    if split == "all":
        return all_records, split_info
    if split == "train":
        allowed = set(train_drivers)
        return [r for r in all_records if r.driver in allowed], split_info
    if split == "test":
        allowed = set(test_drivers)
        return [r for r in all_records if r.driver in allowed], split_info
    raise ValueError(f"Unknown split {split!r}; expected 'all', 'train', or 'test'")


def aucdd_status(aucdd_root: Path | str) -> str:
    """Return human-readable availability status for AUCDD."""
    root = Path(aucdd_root)
    if not root.exists():
        return f"not present ({root} does not exist)"
    images = [p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
    if not images:
        return f"present at {root}, but 0 image files found"
    return f"available ({len(images)} images at {root})"


def load_aucdd_records(
    aucdd_root: Path | str,
    split: str = "test",
) -> List[DriverSampleRecord]:
    """
    Load AUCDD records if extracted under `data/aucdd/`.
    Supports common folder layouts:
      - `Train/c0..c9` and `Test/c0..c9` (or lowercase `train`/`test`)
      - `c0..c9` directly under `aucdd_root`
    """
    root = Path(aucdd_root)
    if not root.is_dir():
        raise FileNotFoundError(f"AUCDD root not found: {root}")

    candidates = []
    if split.lower() == "train":
        candidates.extend([root / "Train", root / "train", root / "imgs" / "train"])
    elif split.lower() == "test":
        candidates.extend([root / "Test", root / "test", root / "imgs" / "test"])
    candidates.append(root)

    split_dir = next((c for c in candidates if c.is_dir() and any((c / f"c{i}").is_dir() or (c / f"C{i}").is_dir() for i in range(10))), None)
    if split_dir is None:
        raise FileNotFoundError(
            f"Could not locate c0-c9 class directories for AUCDD split={split!r} under {root}"
        )

    records: List[DriverSampleRecord] = []
    for class_id in range(10):
        for folder_name in (f"c{class_id}", f"C{class_id}", str(class_id)):
            class_dir = split_dir / folder_name
            if not class_dir.is_dir():
                continue
            for img_path in sorted(class_dir.rglob("*")):
                if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                rel = img_path.relative_to(root).as_posix()
                records.append(
                    DriverSampleRecord(
                        dataset="aucdd",
                        driver="aucdd_unknown",
                        class_id=class_id,
                        path=str(img_path),
                        rel_path=rel,
                        frame_id=img_path.stem,
                    )
                )
    if not records:
        raise RuntimeError(f"Found AUCDD directory {split_dir} but zero images were loaded.")
    return records


class FaceCropExtractor:
    """
    Extracts a localized face crop from an RGB cabin image, returning None when
    no face is detected so callers can apply the all-zero blank-canvas fallback.
    """

    def __init__(
        self,
        backend: str = "auto",
        cached_boxes: Optional[Mapping[str, Optional[Sequence[float]]]] = None,
        margin_ratio: float = 0.2,
        min_box_size: int = 12,
        min_prob: float = 0.85,
        device: str = "cpu",
    ):
        self.backend = backend
        self.cached_boxes = dict(cached_boxes) if cached_boxes is not None else None
        self.margin_ratio = margin_ratio
        self.min_box_size = min_box_size
        self.min_prob = min_prob
        self.device = device
        self._mtcnn = None
        self._haar_cascades = None
        self._resolved_backend = self._resolve_backend(backend)

    def _resolve_backend(self, backend: str) -> str:
        if backend == "none":
            return "none"
        if backend in ("auto", "mtcnn"):
            try:
                from facenet_pytorch import MTCNN  # type: ignore

                self._mtcnn = MTCNN(keep_all=True, device=self.device)
                return "mtcnn"
            except Exception:
                if backend == "mtcnn":
                    raise ImportError("facenet_pytorch is required when detector='mtcnn'")
        if backend in ("auto", "haar"):
            try:
                import cv2  # type: ignore

                frontal = cv2.CascadeClassifier(
                    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                )
                profile = cv2.CascadeClassifier(
                    cv2.data.haarcascades + "haarcascade_profileface.xml"
                )
                if not frontal.empty() or not profile.empty():
                    self._haar_cascades = (cv2, frontal, profile)
                    return "haar"
            except Exception:
                if backend == "haar":
                    raise ImportError("opencv-python is required when detector='haar'")
        return "none"

    @property
    def active_backend(self) -> str:
        return self._resolved_backend

    def _pick_mtcnn_raw_box(
        self,
        boxes: Optional[Sequence],
        probs: Optional[Sequence],
        image_size: Tuple[int, int],
    ) -> Optional[List[float]]:
        if boxes is None or len(boxes) == 0:
            return None
        best_idx = -1
        best_score = -1.0
        for idx, box in enumerate(boxes):
            if box is None:
                continue
            prob = 1.0 if probs is None or idx >= len(probs) or probs[idx] is None else float(probs[idx])
            if prob < self.min_prob:
                continue
            if self._expand_and_clip(box, image_size) is None:
                continue
            if prob > best_score:
                best_score = prob
                best_idx = idx
        if best_idx < 0:
            return None
        return [float(v) for v in boxes[best_idx]]

    def detect_boxes_batch(
        self,
        images: Sequence[Image.Image],
    ) -> List[Optional[List[float]]]:
        """Detect raw unexpanded [x1, y1, x2, y2] boxes for a batch of same-sized RGB images."""
        if not images:
            return []
        if self._resolved_backend == "mtcnn" and self._mtcnn is not None:
            try:
                batch_boxes, batch_probs = self._mtcnn.detect(list(images))
                results: List[Optional[List[float]]] = []
                for img, boxes, probs in zip(images, batch_boxes, batch_probs):
                    results.append(self._pick_mtcnn_raw_box(boxes, probs, img.size))
                return results
            except RuntimeError:
                pass
        out: List[Optional[List[float]]] = []
        for img in images:
            box = self.detect_box(img)
            out.append([float(v) for v in box] if box is not None else None)
        return out

    def detect_box(
        self,
        image: Image.Image,
        cache_key: Optional[str] = None,
    ) -> Optional[Tuple[int, int, int, int]]:
        """Return (x1, y1, x2, y2) face bounding box or None if occluded/undetected."""
        if self.cached_boxes is not None and cache_key is not None and cache_key in self.cached_boxes:
            box = self.cached_boxes[cache_key]
            if box is None or len(box) != 4:
                return None
            return self._expand_and_clip(box, image.size)

        if self._resolved_backend == "mtcnn" and self._mtcnn is not None:
            boxes, probs = self._mtcnn.detect(image)
            raw = self._pick_mtcnn_raw_box(boxes, probs, image.size)
            if raw is None:
                return None
            return self._expand_and_clip(raw, image.size)

        if self._resolved_backend == "haar" and self._haar_cascades is not None:
            cv2, frontal, profile = self._haar_cascades
            gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
            faces = []
            if not frontal.empty():
                det = frontal.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
                if len(det) > 0:
                    faces.extend(det)
            if not faces and not profile.empty():
                det = profile.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
                if len(det) > 0:
                    faces.extend(det)
            if not faces:
                return None
            x, y, w, h = max(faces, key=lambda b: int(b[2]) * int(b[3]))
            return self._expand_and_clip((x, y, x + w, y + h), image.size)

        return None

    def _expand_and_clip(
        self,
        box: Sequence[float],
        image_size: Tuple[int, int],
    ) -> Optional[Tuple[int, int, int, int]]:
        width, height = image_size
        x1, y1, x2, y2 = [float(v) for v in box]
        bw = x2 - x1
        bh = y2 - y1
        if bw < self.min_box_size or bh < self.min_box_size:
            return None
        mx = bw * self.margin_ratio
        my = bh * self.margin_ratio
        cx1 = max(0, int(round(x1 - mx)))
        cy1 = max(0, int(round(y1 - my)))
        cx2 = min(width, int(round(x2 + mx)))
        cy2 = min(height, int(round(y2 + my)))
        if cx2 - cx1 < self.min_box_size or cy2 - cy1 < self.min_box_size:
            return None
        return (cx1, cy1, cx2, cy2)

    def crop(
        self,
        image: Image.Image,
        cache_key: Optional[str] = None,
    ) -> Optional[Image.Image]:
        box = self.detect_box(image, cache_key=cache_key)
        if box is None:
            return None
        return image.crop(box)


def load_face_box_cache(cache_path: Optional[Path | str]) -> Optional[Dict[str, Optional[List[float]]]]:
    """Load precomputed face bounding boxes from JSON if provided."""
    if cache_path is None:
        return None
    path = Path(cache_path)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build_driver_transform(train: bool, driver_img_size: int = 224) -> transforms.Compose:
    """
    Build deterministic or mildly jittered 2D transform for global cabin view.
    Horizontal flip is strictly omitted to preserve left/right hand labels.
    """
    if ALLOW_HORIZONTAL_FLIP:
        raise RuntimeError("Horizontal flip must stay disabled for SFDDD/AUCDD")
    ops: List[Callable] = []
    if train:
        ops.append(
            transforms.RandomResizedCrop(
                driver_img_size,
                scale=(0.88, 1.0),
                ratio=(0.9, 1.1),
                interpolation=transforms.InterpolationMode.BICUBIC,
            )
        )
        ops.append(transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1))
    else:
        ops.append(
            transforms.Resize(
                (driver_img_size, driver_img_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
            )
        )
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(ops)


def build_face_transform(face_img_size: int = 32) -> transforms.Compose:
    """Resize and normalize localized face crop to (3, 32, 32)."""
    return transforms.Compose(
        [
            transforms.Resize(
                (face_img_size, face_img_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class ViTDDDataset(Dataset):
    """
    PyTorch Dataset yielding dual-modality (global_cabin_224x224, face_crop_32x32) pairs.

    Each item returns a dict containing:
      - `driver_img`: FloatTensor (3, 224, 224)
      - `face_crop`: FloatTensor (3, 32, 32) — all-zeros when face is undetected/occluded
      - `distraction_label`: int in 0..9
      - `emotion_label`: int (7 for Non-Face fallback when occluded; pseudo-label or -100 otherwise)
      - `has_face`: bool
      - `driver`: str
      - `rel_path`: str
      - `path`: str
    """

    def __init__(
        self,
        records: Sequence[DriverSampleRecord],
        train: bool = False,
        driver_img_size: int = 224,
        face_img_size: int = 32,
        face_extractor: Optional[FaceCropExtractor] = None,
        emotion_pseudo_labels: Optional[Mapping[str, int]] = None,
        driver_transform: Optional[Callable] = None,
        face_transform: Optional[Callable] = None,
    ):
        self.records = list(records)
        self.train = train
        self.driver_img_size = driver_img_size
        self.face_img_size = face_img_size
        self.face_extractor = face_extractor or FaceCropExtractor(backend="auto")
        self.emotion_pseudo_labels = dict(emotion_pseudo_labels) if emotion_pseudo_labels else {}
        self.driver_transform = driver_transform or build_driver_transform(train, driver_img_size)
        self.face_transform = face_transform or build_face_transform(face_img_size)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        rec = self.records[idx]
        with Image.open(rec.path) as img:
            rgb_img = img.convert("RGB")

        driver_tensor = self.driver_transform(rgb_img)
        face_pil = self.face_extractor.crop(rgb_img, cache_key=rec.rel_path)

        if face_pil is None:
            face_tensor = torch.zeros(3, self.face_img_size, self.face_img_size, dtype=torch.float32)
            has_face = False
            emotion_label = NON_FACE_EMOTION_ID
        else:
            face_tensor = self.face_transform(face_pil)
            has_face = True
            emotion_label = self.emotion_pseudo_labels.get(rec.rel_path, EMOTION_IGNORE_INDEX)

        return {
            "driver_img": driver_tensor,
            "face_crop": face_tensor,
            "distraction_label": int(rec.class_id),
            "emotion_label": int(emotion_label),
            "has_face": bool(has_face),
            "driver": rec.driver,
            "rel_path": rec.rel_path,
            "path": rec.path,
        }


def build_sfddd_dataloaders(
    data_root: Path | str,
    batch_size: int = 32,
    num_workers: int = 4,
    val_drivers: int = 0,
    face_backend: str = "auto",
    face_box_cache: Optional[Path | str] = None,
    emotion_pseudo_labels_path: Optional[Path | str] = None,
    strict_sfddd: bool = True,
    pin_memory: bool = True,
) -> Dict[str, object]:
    """
    Build driver-held-out SFDDD train/(optional val)/test DataLoaders.

    Validation drivers (if val_drivers > 0) are taken strictly from the end of the
    18 training drivers so the 8 test drivers remain untouched during training.
    """
    all_records, split_info = load_sfddd_records(
        data_root, split="all", strict_sfddd=strict_sfddd
    )
    train_driver_list = list(split_info["train_drivers"])
    test_driver_list = list(split_info["test_drivers"])

    if val_drivers < 0 or val_drivers >= len(train_driver_list):
        raise ValueError(f"val_drivers={val_drivers} must be in [0, {len(train_driver_list) - 1}]")

    if val_drivers > 0:
        val_driver_list = train_driver_list[-val_drivers:]
        fit_driver_list = train_driver_list[:-val_drivers]
    else:
        val_driver_list = []
        fit_driver_list = train_driver_list

    fit_set = set(fit_driver_list)
    val_set = set(val_driver_list)
    test_set = set(test_driver_list)

    fit_records = [r for r in all_records if r.driver in fit_set]
    val_records = [r for r in all_records if r.driver in val_set]
    test_records = [r for r in all_records if r.driver in test_set]

    cached_boxes = load_face_box_cache(face_box_cache)
    extractor = FaceCropExtractor(backend=face_backend, cached_boxes=cached_boxes)

    pseudo_labels: Dict[str, int] = {}
    if emotion_pseudo_labels_path is not None and Path(emotion_pseudo_labels_path).is_file():
        pseudo_labels = json.loads(Path(emotion_pseudo_labels_path).read_text(encoding="utf-8"))

    train_ds = ViTDDDataset(fit_records, train=True, face_extractor=extractor, emotion_pseudo_labels=pseudo_labels)
    test_ds = ViTDDDataset(test_records, train=False, face_extractor=extractor, emotion_pseudo_labels=pseudo_labels)
    val_ds = (
        ViTDDDataset(val_records, train=False, face_extractor=extractor, emotion_pseudo_labels=pseudo_labels)
        if val_records
        else None
    )

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory and torch.cuda.is_available(),
    }
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs) if val_ds is not None else None

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "train_dataset": train_ds,
        "val_dataset": val_ds,
        "test_dataset": test_ds,
        "fit_drivers": fit_driver_list,
        "val_drivers": val_driver_list,
        "test_drivers": test_driver_list,
        "total_images": len(all_records),
    }
