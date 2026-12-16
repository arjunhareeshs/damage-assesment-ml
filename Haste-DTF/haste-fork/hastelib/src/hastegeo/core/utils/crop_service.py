# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Footprint reprojection for the region runner.

``damage_triage_region_infer`` reprojects each building footprint from
EPSG:4326 into the imagery's CRS before it rasterizes masks and crop boxes.
The per-building crop helpers that used to live here were retired with the
per-building pipeline; the windowed region runner reads whole 1024 px tiles.

Runs only inside the training Docker image (pyproj/shapely are training-image
dependencies, not ``hastelib``'s own).
"""

from __future__ import annotations

import threading

from shapely.geometry.base import BaseGeometry

_transformers = threading.local()


def _projector(dst_crs):
    """EPSG:4326 -> ``dst_crs`` transform function, built once per thread.

    Building a ``pyproj.Transformer`` costs milliseconds, and the region
    runner reprojected one footprint at a time, so it paid that per building.
    One per thread because Transformer objects are not safe to share.
    """
    import pyproj  # type: ignore

    cache = getattr(_transformers, "cache", None)
    if cache is None:
        cache = _transformers.cache = {}
    key = str(dst_crs)
    project = cache.get(key)
    if project is None:
        project = cache[key] = pyproj.Transformer.from_crs(
            "EPSG:4326", dst_crs, always_xy=True
        ).transform
    return project


def _reproject_geometry(geom: BaseGeometry, dst_crs) -> BaseGeometry:
    """Reproject a shapely geometry from EPSG:4326 into ``dst_crs``."""
    from shapely.ops import transform as shapely_transform  # type: ignore

    if str(dst_crs).upper() in ("EPSG:4326", "4326"):
        return geom
    return shapely_transform(_projector(dst_crs), geom)
