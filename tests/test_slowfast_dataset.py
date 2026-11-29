"""Clip construction tests that do not need the State Farm images or a GPU."""

import numpy as np

from src.datasets.slowfast_dataset import (
    ALLOW_HORIZONTAL_FLIP,
    CLASS_NAMES,
    FrameRec,
    build_clips,
    iter_windows,
    parse_class_id,
    sample_indices,
    seriate,
    split_drivers,
)

DRIVERS = [
    "p002",
    "p012",
    "p014",
    "p015",
    "p016",
    "p021",
    "p022",
    "p024",
    "p026",
    "p035",
    "p039",
    "p041",
    "p042",
    "p045",
    "p047",
    "p049",
    "p050",
    "p051",
    "p052",
    "p056",
    "p061",
    "p064",
    "p066",
    "p072",
    "p075",
    "p081",
]


def test_class_taxonomy_is_c0_through_c9():
    assert len(CLASS_NAMES) == 10
    assert CLASS_NAMES == (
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
    assert [parse_class_id(f"c{i}") for i in range(10)] == list(range(10))
    assert parse_class_id("C8") == 8
    assert parse_class_id("talking on the phone - left") == 4


def test_driver_split_is_18_train_and_8_test():
    train, test = split_drivers(DRIVERS)
    assert len(train) == 18
    assert len(test) == 8
    assert train == DRIVERS[:18]
    assert test == [
        "p052",
        "p056",
        "p061",
        "p064",
        "p066",
        "p072",
        "p075",
        "p081",
    ]
    assert set(train).isdisjoint(test)


def test_horizontal_flip_stays_off():
    assert ALLOW_HORIZONTAL_FLIP is False


def test_nonoverlapping_windows_drop_the_tail():
    assert iter_windows(100, 32, 32, cover_tail=False) == [0, 32, 64]


def test_training_windows_cover_the_tail():
    starts = iter_windows(100, 32, 16, cover_tail=True)
    assert starts == [0, 16, 32, 48, 64, 68]


def test_short_sequences_are_resampled_to_the_clip_length():
    assert sample_indices(1, 32) == [0] * 32
    assert sample_indices(32, 32) == list(range(32))


def test_seriation_recovers_a_line_up_to_direction():
    rng = np.random.default_rng(0)
    position = np.arange(25, dtype=np.float64)
    vectors = np.stack(
        [position, 0.2 * position, 0.01 * rng.normal(size=position.shape[0])],
        axis=1,
    )
    order = seriate(vectors)
    correlation = np.corrcoef(np.arange(len(order)), position[order])[0, 1]
    assert abs(correlation) > 0.95
    assert seriate(vectors) == order


def test_clips_follow_filename_order_and_the_driver_split():
    frames = [FrameRec("p052", 3, f"img_{i:04d}.jpg", i, 100 - i) for i in range(40)]
    groups = {("p052", 3): frames, ("p002", 3): frames[:32]}
    clips = build_clips(groups, ["p052"], "frame_id", {}, 32, 32, False, "sfddd")
    assert len(clips) == 1
    assert clips[0].driver == "p052"
    assert clips[0].class_id == 3
    assert clips[0].paths[0] == "img_0000.jpg"
    assert clips[0].paths[-1] == "img_0031.jpg"
    assert clips[0].window_start == 0
