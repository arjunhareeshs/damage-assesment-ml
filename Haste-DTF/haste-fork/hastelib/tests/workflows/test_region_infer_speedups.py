# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The region runner's speed-ups must not change a single output value."""

import numpy as np
import pytest
import rasterio.features
from affine import Affine
from shapely.geometry import Polygon, box
from shapely.affinity import rotate

from hastegeo.core.utils import dtf_constants
from hastegeo.workflows.damage_triage_infer import crop_box_from_mask
from hastegeo.workflows.damage_triage_region_infer import (
    crop_box_from_window_mask,
    footprint_window_mask,
)

SIZE = 1024


def _full_mask(geom, transform):
    return rasterio.features.geometry_mask(
        [geom], out_shape=(SIZE, SIZE), transform=transform,
        all_touched=True, invert=True,
    )


def _random_footprints(rng, n):
    for _ in range(n):
        res = float(rng.choice([1.3e-6, 0.3, 0.6, 1.0]))
        tr = Affine(res, 0, 500.0, 0, -res, 800.0)
        cx, cy = rng.uniform(-60, SIZE + 60, 2)
        w, h = rng.uniform(0.5, 90, 2)
        g = box(cx, cy, cx + w, cy + h)
        if rng.random() < 0.5:
            g = rotate(g, float(rng.uniform(0, 90)))
        # pixel space -> world space
        g = Polygon([tr * pt for pt in g.exterior.coords])
        yield g, tr


def test_window_mask_matches_full_tile_mask():
    rng = np.random.default_rng(3)
    for geom, tr in _random_footprints(rng, 1500):
        full = _full_mask(geom, tr)
        fp = footprint_window_mask(geom, tr, SIZE)
        if fp is None:
            assert not full.any()
            continue
        r0, c0, m = fp
        rebuilt = np.zeros_like(full)
        rebuilt[r0:r0 + m.shape[0], c0:c0 + m.shape[1]] = m
        assert np.array_equal(rebuilt, full)
        if full.any():
            assert crop_box_from_window_mask(m, r0, c0, SIZE, SIZE, 32) == \
                crop_box_from_mask(full, SIZE, SIZE, 32)


def test_footprint_with_holes_uses_the_full_tile():
    tr = Affine(1.0, 0, 0, 0, -1.0, 1024)
    outer = box(100, 100, 160, 140).exterior.coords
    hole = box(120, 110, 140, 130).exterior.coords
    geom = Polygon(outer, [hole])
    fp = footprint_window_mask(geom, tr, SIZE)
    assert fp is not None and fp[2].shape == (SIZE, SIZE)
    assert np.array_equal(fp[2], _full_mask(geom, tr))


def test_model_digest_is_memoised_and_tracks_file_changes(tmp_path):
    p = tmp_path / "w.bin"
    p.write_bytes(b"a" * 100)
    first = dtf_constants.compute_model_digest(str(p))
    assert first == dtf_constants.compute_model_digest(str(p))
    p.write_bytes(b"b" * 101)
    assert dtf_constants.compute_model_digest(str(p)) != first
