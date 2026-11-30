"""Unit tests (run: pytest -q). They use tiny synthetic arrays, no real data needed."""
import numpy as np
import pandas as pd
import pytest

from src import features, perturb, preprocess
from src.manifest import build_groups
from src.split import check_integrity, make_splits


def noisy(seed=0):
    return np.random.default_rng(seed).integers(0, 255, (200, 300, 3), dtype=np.uint8)


def test_normalize_shape_and_dtype():
    x = preprocess.normalize_chw(preprocess.resize_square(noisy()))
    assert x.shape == (3, 224, 224) and x.dtype == np.float32


def test_blur_lowers_blur_score_and_dim_lowers_brightness():
    img = noisy()
    assert preprocess.quality_metrics(perturb.motion_blur(img, 31))["blur_score"] < preprocess.quality_metrics(img)["blur_score"]
    assert preprocess.quality_metrics(perturb.dim(img))["brightness"] < preprocess.quality_metrics(img)["brightness"]
    assert "too_dark" in preprocess.quality_flags(preprocess.quality_metrics(perturb.dim(img, 0.1, 2.0)))


def test_feature_vector_is_fixed_length():
    assert features.extract(noisy(1)).shape == features.extract(np.zeros((50, 60, 3), np.uint8)).shape


def test_same_plant_and_near_duplicates_share_group():
    h = lambda v: [v, v ^ 1, v ^ 2, v ^ 3]
    groups, near = build_groups(["a:p1", "a:p1", "a:p2", "a:p3"], [h(0), h(2**40), h(0b101), h(0xFFFFFFFF00000000)], max_dist=4)
    assert groups[0] == groups[1]            # same plant id
    assert groups[0] == groups[2]            # near-duplicate hash links p1 and p2
    assert groups[3] != groups[0]            # unrelated


def fake_manifest(n_groups=30, per=3):
    rows = [dict(image_id=f"{g}_{k}", group_id=f"g{g}", label=f"c{g % 3}", lighting_group="L", capture_device="d",
                 usable=True) for g in range(n_groups) for k in range(per)]
    return pd.DataFrame(rows)


def test_split_never_leaks_groups_and_is_reproducible():
    m = fake_manifest()
    s1, s2 = make_splits(m, seed=1), make_splits(m, seed=1)
    check_integrity(s1)
    assert s1["partition"].tolist() == s2["partition"].tolist()
    assert {"train", "val", "test"} <= set(s1.partition)


def test_integrity_check_catches_leakage():
    bad = pd.DataFrame({"group_id": ["a", "a"], "partition": ["train", "test"]})
    with pytest.raises(AssertionError):
        check_integrity(bad)


def test_lighting_shift_split_drops_other_lighting_from_training():
    m = fake_manifest()
    m["lighting_group"] = ["A" if i % 2 else "B" for i in range(len(m))]
    s = make_splits(m, train_lighting=["A"])
    assert set(s[s.partition.isin(["train", "val"])].lighting_group) == {"A"}
