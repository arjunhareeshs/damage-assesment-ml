"""GeoTest: check that building footprints line up with imagery.

Upload (or point at) imagery GeoTIFFs and a footprint file. The server runs
the same steps the HASTE pipeline runs before damage scoring, one by one,
and the page shows each step with what it found and what it means:

  1. Inspect imagery     4. Valid-data footprint   7. Clip footprints
  2. Mosaic (VRT)        5. Read footprints / CRS  8. Register footprints
  3. Image pyramid       6. Overlap check          9. Quality check

Spatial steps call the pipeline's own code, so what you see here is what the
pipeline does: mosaic nodata rules (ImageryUtils._mosaic_nodata_options),
valid-data outline (imagery_update.valid_data_footprint) and registration
(footprint_alignment.align_footprints_local).

Large GeoJSON footprint files have no spatial index, so every read scans the
whole file. The first run converts such a file once to an indexed FlatGeobuf
in usables/geotest/cache/ (safe to delete); later runs read it in well under a
second.

Run:
    python3 usables/geotest/server.py            # then open http://localhost:8765
    python3 usables/geotest/server.py --port 9000

Needs: fastapi, uvicorn, python-multipart, rasterio, geopandas, GDAL python
bindings, Pillow. Work files go to usables/geotest/work/ (safe to delete).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import shutil
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import List, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "Haste-DTF" / "haste-fork" / "hastelib" / "src"))
WORK = HERE / "work"
CACHE = HERE / "cache"

import geopandas as gpd  # noqa: E402
import shapely  # noqa: E402
import rasterio  # noqa: E402
import rasterio.errors  # noqa: E402
import rasterio.windows  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, Response  # noqa: E402
from osgeo import gdal  # noqa: E402
from PIL import Image  # noqa: E402
from rasterio.enums import Resampling  # noqa: E402
from rasterio.warp import reproject, transform_bounds  # noqa: E402
from shapely.geometry import box, mapping  # noqa: E402

from hastegeo.core.utils import footprint_alignment as fa  # noqa: E402
from hastegeo.core.utils.imagery import ImageryUtils  # noqa: E402
from hastegeo.core.utils.imagery_update import area_km2, valid_data_footprint  # noqa: E402
from hastegeo.core.utils.raster_bands import rgb_band_indexes  # noqa: E402

gdal.UseExceptions()
import warnings  # noqa: E402
warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

IMAGE_EXT = {".tif", ".tiff", ".vrt", ".jp2", ".img"}
FOOTPRINT_EXT = {".gpkg", ".geojson", ".json", ".parquet", ".geoparquet", ".shp", ".zip", ".fgb"}
MAX_DISPLAY_BUILDINGS = 40000
# Footprint formats without a spatial index: a bbox read scans the whole file.
UNINDEXED_EXT = {".geojson", ".json"}
INDEX_MIN_BYTES = 200 * 2**20  # smaller files read fast enough as they are

# ---------------------------------------------------------------------------
# What each step is, for the "Learn" panel. Kept next to the code that runs it.
# ---------------------------------------------------------------------------
STEPS = [
    ("inspect", "Inspect imagery",
     "Reads each file's header: the coordinate reference system (CRS) says which map "
     "projection the pixel grid is in; the geotransform ties pixel (0,0) to a real-world "
     "coordinate and gives the pixel size, or ground sample distance (GSD). Colour "
     "interpretation tells which band is red/green/blue (NAIP adds near-infrared). The "
     "alpha band or nodata value marks pixels with no image. PixelIsPoint vs PixelIsArea "
     "says whether a coordinate means a pixel's centre or its corner - half a pixel of "
     "difference, which GDAL corrects for you."),
    ("mosaic", "Mosaic (virtual raster)",
     "Imagery arrives as tiles. A VRT (GDAL Virtual Raster) is a small XML file that "
     "places every tile on one common pixel grid, so the rest of the pipeline sees one "
     "seamless image without copying gigabytes. Tiles must share a CRS; any that don't "
     "(or have a rotated grid) are first warped on the fly into the first tile's CRS. "
     "Where tiles overlap, the later one wins; alpha/nodata keeps blank borders from "
     "covering real pixels (no black seams). Tiles with neither (NAIP, for one) get 0 "
     "declared as nodata, exactly as the pipeline does, so gaps between tiles are "
     "transparent instead of black."),
    ("pyramid", "Image pyramid (overviews)",
     "Overviews are pre-shrunk copies of the image at 1/2, 1/4, 1/8 ... resolution. "
     "Zoomed out, a viewer reads a small overview instead of every full-resolution pixel. "
     "If the source tiles already contain overviews, the VRT uses them; otherwise they are "
     "built here (like gdaladdo)."),
    ("coverage", "Valid-data footprint",
     "The rectangle around an image is not where the image is: ortho tiles are often "
     "rotated or have empty corners. The alpha/nodata mask is vectorised into a polygon "
     "of where real pixels exist. Overlap and clipping use this polygon, not the "
     "bounding box."),
    ("footprints", "Read footprints and compare CRS",
     "Footprints are vector polygons in their own CRS (usually EPSG:4326, lat/lon on "
     "WGS84). To compare them with the imagery they are transformed into the image's CRS. "
     "Changing datum (e.g. NAD83 -> WGS84) has a stated accuracy, shown here: a "
     "'null transformation' at 4 m accuracy means up to ~1-2 m of real error that the "
     "registration step must remove. Missing CRS or swapped lat/lon order is detected. "
     "Like the pipeline, only polygons are kept (as 2D). A large GeoJSON has no spatial "
     "index, so the first run converts it once to an indexed FlatGeobuf (cache/); later "
     "runs read only the buildings near the imagery in under a second."),
    ("overlap", "Geographic overlap check",
     "Do the footprints and the imagery cover the same place? Both are brought to WGS84 "
     "and intersected. If they don't overlap, nothing downstream can work; the distance "
     "and direction between them is reported so you can see how far off the data is "
     "(wrong area, wrong CRS, or swapped axes)."),
    ("clip", "Clip footprints to imagery",
     "Only buildings whose centre lies on real pixels can be scored. Buildings outside "
     "the valid-data polygon are dropped (the pipeline does the same before cropping)."),
    ("register", "Register footprints to the image",
     "Footprints were traced on other imagery, so they sit 1-4 m off the roofs here. "
     "Registration measures that offset from this image: outlines are rasterised and slid "
     "over the image's edge strength (gradient magnitude) using FFT cross-correlation; the "
     "peak is refined to sub-pixel precision with a parabola fit. This is done in many "
     "windows (tie points). Each building moves by the median offset of its 5 nearest tie "
     "points, separately per footprint source (OSM, Microsoft, ...). Offsets beyond 6 m are "
     "never applied: that would mean the footprints belong somewhere else."),
    ("qc", "Quality check",
     "Outline fit = how strongly outlines sit on image edges, compared with chance. It is "
     "measured before and after on a grid of windows. If the shifted footprints don't fit "
     "better, the shift is thrown away and the original footprints are kept. Look at: "
     "fit before -> after (should rise), buildings shifted, and the 90th-percentile shift "
     "(a few metres is normal; near 6 m deserves a look)."),
    ("display", "Prepare map display",
     "Web maps use Web Mercator (EPSG:3857) in 256-px tiles at zoom levels 0-22. Each tile "
     "you see is cut from the mosaic and reprojected on request, using the pyramid level "
     "closest to the zoom. Footprints are sent as GeoJSON in WGS84."),
]
STEP_INFO = {k: {"key": k, "name": n, "learn": t} for k, n, t in STEPS}

JOBS: dict = {}
JOBS_LOCK = threading.Lock()
MAX_JOBS = int(os.environ.get("GEOTEST_MAX_JOBS", "20"))
app = FastAPI(title="GeoTest")


# ---------------------------------------------------------------------------
# Job bookkeeping
# ---------------------------------------------------------------------------
def _evict_old_jobs():
    """Keep the newest MAX_JOBS jobs; drop older finished ones and their work
    folders. Call with JOBS_LOCK held. Running jobs are never evicted."""
    for job_id in list(JOBS):  # insertion order: oldest first
        if len(JOBS) <= MAX_JOBS:
            break
        old = JOBS[job_id]
        if old.state == "running":
            continue
        del JOBS[job_id]
        try:
            if old.folder.resolve().parent == WORK.resolve():  # only our own work dirs
                shutil.rmtree(old.folder, ignore_errors=True)
        except OSError:
            pass


class Job:
    def __init__(self, job_id: str, folder: Path):
        self.id = job_id
        self.folder = folder
        self.state = "running"
        self.error = ""
        self.steps = [dict(STEP_INFO[k], status="pending", details={}, summary="", seconds=None)
                      for k, *_ in STEPS]
        self.result: dict = {}
        self.mosaic: Optional[Path] = None
        self.stretch = None  # (lo, hi) per band for non-8-bit imagery
        self.rgb = [1, 2, 3]

    def step(self, key):
        return next(s for s in self.steps if s["key"] == key)

    def as_dict(self):
        return {"id": self.id, "state": self.state, "error": self.error,
                "steps": self.steps, "result": self.result if self.state == "done" else {}}


class StepRunner:
    """Context manager: marks a step running/done/failed and times it."""

    def __init__(self, job: Job, key: str):
        self.s = job.step(key)

    def __enter__(self):
        self.s["status"] = "running"
        self.t = time.time()
        return self.s

    def __exit__(self, exc_type, exc, tb):
        self.s["seconds"] = round(time.time() - self.t, 2)
        if exc is not None:
            self.s["status"] = "failed"
            self.s["summary"] = f"{exc_type.__name__}: {exc}"
            return False
        if self.s["status"] == "running":
            self.s["status"] = "done"
        return False


def _skip_rest(job: Job, reason: str):
    for s in job.steps:
        if s["status"] == "pending":
            s["status"] = "skipped"
            s["summary"] = reason


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _gsd_m(ds) -> float:
    """Pixel size in metres, also for geographic (degree) CRSs."""
    a = abs(ds.transform.a)
    if ds.crs and ds.crs.is_geographic:
        lat = (ds.bounds.top + ds.bounds.bottom) / 2
        return a * 111_320 * math.cos(math.radians(lat))
    unit = ds.crs.linear_units_factor[1] if ds.crs else 1.0
    return a * unit


def _haversine_km(lon1, lat1, lon2, lat2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def _bearing(lon1, lat1, lon2, lat2):
    y = math.sin(math.radians(lon2 - lon1)) * math.cos(math.radians(lat2))
    x = (math.cos(math.radians(lat1)) * math.sin(math.radians(lat2))
         - math.sin(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.cos(math.radians(lon2 - lon1)))
    deg = (math.degrees(math.atan2(y, x)) + 360) % 360
    return deg, ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int((deg + 22.5) // 45) % 8]


_INDEX_LOCKS: dict = {}


def _fingerprint(path: Path) -> str:
    """Cheap content key: size plus the first and last 4 MB. An uploaded copy
    of the same file gets the same key as the original."""
    size = path.stat().st_size
    h = hashlib.sha1(str(size).encode())
    with path.open("rb") as fh:
        h.update(fh.read(4 << 20))
        fh.seek(max(0, size - (4 << 20)))
        h.update(fh.read())
    return h.hexdigest()[:16]


def _indexed_copy(path: Path):
    """(path to read, note). A large GeoJSON has no spatial index, so a bbox
    read parses all of it (~1-2 min for a statewide file, twice when the
    extent and count are also wanted). It is converted once to a FlatGeobuf
    with a packed R-tree; its header holds count and extent, and a bbox read
    touches only the matching features."""
    if path.suffix.lower() not in UNINDEXED_EXT or path.stat().st_size < INDEX_MIN_BYTES:
        return path, None
    CACHE.mkdir(exist_ok=True)
    out = CACHE / f"{path.stem}-{_fingerprint(path)}.fgb"
    with JOBS_LOCK:
        lock = _INDEX_LOCKS.setdefault(out.name, threading.Lock())
    with lock:  # two jobs on the same file build it once
        if out.exists():
            return out, f"read from indexed copy cache/{out.name}"
        tmp = out.with_name(out.name + ".part")
        t0 = time.time()
        try:
            gdal.VectorTranslate(str(tmp), str(path), format="FlatGeobuf",
                                 layerCreationOptions=["SPATIAL_INDEX=YES"],
                                 geometryType="PROMOTE_TO_MULTI")
            tmp.replace(out)
        except Exception as exc:  # fall back to scanning the original
            tmp.unlink(missing_ok=True)
            return path, f"could not build an indexed copy ({exc}); scanned the whole file"
        return out, (f"built indexed copy cache/{out.name} in {time.time() - t0:.0f} s "
                     "(one time; later runs on this file take under a second)")


def _read_parquet(path: Path, bbox_wgs84):
    """GeoParquet: bbox read (row-group statistics) like the pipeline; count
    and extent from the file metadata, no full read."""
    import pyarrow.parquet as pq
    from pyproj import CRS

    pf = pq.ParquetFile(path)
    total = pf.metadata.num_rows
    geo = json.loads((pf.schema_arrow.metadata or {}).get(b"geo", b"{}") or b"{}")
    col = geo.get("columns", {}).get(geo.get("primary_column"), {})
    crs = CRS.from_user_input(col["crs"]) if col.get("crs") else CRS.from_epsg(4326)
    bb = col.get("bbox")
    tb_wgs = list(transform_bounds(crs, "EPSG:4326", *bb[:4])) if bb and len(bb) == 4 else None
    box_in_file = transform_bounds("EPSG:4326", crs, *bbox_wgs84)
    try:
        gdf = gpd.read_parquet(path, bbox=tuple(box_in_file))
    except Exception:  # no bbox covering column: full read, then filter
        gdf = gpd.read_parquet(path)
        gdf = gdf.cx[box_in_file[0]:box_in_file[2], box_in_file[1]:box_in_file[3]]
    if gdf.crs is None:
        gdf = gdf.set_crs(crs)
    return gdf, total, tb_wgs, None


def _read_footprints(path: Path, bbox_wgs84):
    """Read only the buildings near the imagery.

    Returns (gdf, total_count, total_bounds_wgs84 or None, note or None).
    Statewide files hold millions of buildings; only features inside the
    imagery's box (+1 km) are read. CRS rules follow the pipeline
    (footprint_sources._read_ogr_inner): a GeoJSON without CRS is EPSG:4326
    (RFC 7946); any other file without one is an error.
    """
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".geoparquet"}:
        return _read_parquet(path, bbox_wgs84)
    import pyogrio

    src_path, note = _indexed_copy(path)
    src = f"zip://{src_path}" if suffix == ".zip" else str(src_path)
    indexed = src_path.suffix.lower() in {".fgb", ".gpkg"}
    # Indexed formats keep count/extent in the header; otherwise this is one scan.
    info = pyogrio.read_info(src, force_total_bounds=not indexed, force_feature_count=not indexed)
    crs = info.get("crs")
    if not crs:
        if suffix not in UNINDEXED_EXT:
            raise ValueError(f"{path.name} has no CRS; embed one (e.g. EPSG:4326) and retry "
                             "(the pipeline rejects it too)")
        crs = "EPSG:4326"
        note = ((note + "; ") if note else "") + "no CRS in file: EPSG:4326 assumed (GeoJSON standard)"
    tb = info.get("total_bounds")
    if tb is not None and any(isinstance(v, float) and math.isnan(v) for v in tb):
        tb = None
    tb_wgs = list(transform_bounds(crs, "EPSG:4326", *tb)) if tb is not None else None
    box_in_file = transform_bounds("EPSG:4326", crs, *bbox_wgs84)
    if tb is not None and (tb[2] < box_in_file[0] or tb[0] > box_in_file[2]
                           or tb[3] < box_in_file[1] or tb[1] > box_in_file[3]):
        gdf = gpd.GeoDataFrame(geometry=[], crs=crs)  # extent misses the imagery: skip the read
    else:
        gdf = gpd.read_file(src, bbox=tuple(box_in_file), engine="pyogrio")
    if gdf.crs is None:
        gdf = gdf.set_crs(crs)
    count = info.get("features")
    return gdf, int(count) if count and count > 0 else len(gdf), tb_wgs, note


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------
def run_job(job: Job, images: List[Path], footprint_path: Optional[Path], max_shift_m: float):
    try:
        _run(job, images, footprint_path, max_shift_m)
        job.state = "done"
    except Exception as exc:  # shown on the page
        traceback.print_exc()
        job.state = "failed"
        job.error = f"{type(exc).__name__}: {exc}"
        _skip_rest(job, "not run (an earlier step failed)")


def _run(job: Job, images: List[Path], footprint_path: Optional[Path], max_shift_m: float):
    res = job.result

    # 1. Inspect --------------------------------------------------------------
    with StepRunner(job, "inspect") as s:
        rows, crs_set, files_wgs = [], {}, []
        for p in images:
            with rasterio.open(p) as ds:
                tags = ds.tags()
                rows.append({
                    "file": p.name,
                    "size_px": f"{ds.width} x {ds.height}",
                    "bands": ds.count,
                    "dtype": ds.dtypes[0],
                    "crs": ds.crs.to_string() if ds.crs else "MISSING",
                    "gsd_m": round(_gsd_m(ds), 3) if ds.crs else None,
                    "colours": [c.name for c in ds.colorinterp],
                    "mask": "alpha band" if any(c.name == "alpha" for c in ds.colorinterp)
                            else (f"nodata={ds.nodata}" if ds.nodata is not None else "none (black = empty)"),
                    "raster_type": tags.get("AREA_OR_POINT", "Area"),
                    "overviews": len(ds.overviews(1)),
                })
                if ds.crs is None:
                    raise ValueError(f"{p.name} has no CRS - it is not georeferenced")
                wb = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds, densify_pts=21)
                rows[-1]["wgs84_bounds"] = [round(v, 6) for v in wb]
                files_wgs.append({"name": p.name, "bounds": list(wb)})
                crs_set.setdefault(ds.crs.to_string(), []).append(p.name)
        s["details"] = {"files": rows}
        res["image_files"] = files_wgs
        gsds = [r["gsd_m"] for r in rows]
        s["summary"] = (f"{len(rows)} file(s), {len(crs_set)} CRS, "
                        f"GSD {min(gsds):.3f}-{max(gsds):.3f} m/px")
        if len(set(r["bands"] for r in rows)) > 1:
            s["summary"] += " - WARNING: band counts differ between files"

    # 2. Mosaic ---------------------------------------------------------------
    with StepRunner(job, "mosaic") as s:
        # Same rules as ImageryUtils.mosaic_imagery: tiles in another CRS are
        # warped (bilinear) into the first tile's CRS, rotated grids are warped
        # north-up (nearest), no extra alpha band is added (BuildVRT drops
        # sources whose band count differs), and tiles with neither nodata nor
        # alpha get 0 declared as nodata so collars/gaps are not black.
        target_crs = next(iter(crs_set))
        ref_crs = None
        sources, warped = [], []
        for i, p in enumerate(images):
            with rasterio.open(p) as ds:
                if ref_crs is None:
                    ref_crs = ds.crs
                other_crs = ds.crs != ref_crs
                rotated = ds.transform.b != 0 or ds.transform.d != 0
            if not other_crs and not rotated:
                sources.append(str(p))
                continue
            out = job.folder / f"warp_{i}_{p.stem}.vrt"
            gdal.Warp(str(out), str(p), format="VRT",
                      dstSRS=ref_crs.to_wkt() if other_crs else None,
                      resampleAlg="bilinear" if other_crs else "near")
            sources.append(str(out))
            warped.append(p.name + (" (reprojected)" if other_crs else " (rotated grid)"))
        nodata_opts = ImageryUtils._mosaic_nodata_options(sources)
        mosaic = job.folder / "mosaic.vrt"
        gdal.BuildVRT(str(mosaic), sources,
                      options=gdal.BuildVRTOptions(resolution="highest", **nodata_opts))
        job.mosaic = mosaic
        with rasterio.open(mosaic) as ds:
            job.rgb = rgb_band_indexes(ds)
            s["details"] = {
                "mosaic": mosaic.name, "crs": target_crs, "size_px": f"{ds.width} x {ds.height}",
                "gsd_m": round(_gsd_m(ds), 3), "rgb_bands_used": job.rgb,
                "warped_files": warped or "none",
                "nodata": ("0 declared (tiles have no nodata or alpha; same as the pipeline)"
                           if nodata_opts else "from the tiles' own alpha/nodata"),
                "megapixels": round(ds.width * ds.height / 1e6, 1),
            }
        s["summary"] = (f"{len(sources)} tile(s) -> one {s['details']['size_px']} px virtual mosaic"
                        + (f"; warped {len(warped)}" if warped else ""))

    # 3. Pyramid --------------------------------------------------------------
    with StepRunner(job, "pyramid") as s:
        with rasterio.open(mosaic) as ds:
            have = len(ds.overviews(1))
        built = False
        if have == 0 and min(r["overviews"] for r in rows) == 0:
            g = gdal.Open(str(mosaic), gdal.GA_ReadOnly)
            levels, n = [], 2
            while max(g.RasterXSize, g.RasterYSize) / n > 256:
                levels.append(n)
                n *= 2
            gdal.SetConfigOption("COMPRESS_OVERVIEW", "DEFLATE")
            g.BuildOverviews("AVERAGE", levels)
            g = None
            built = True
        with rasterio.open(mosaic) as ds:
            ovr = ds.overviews(1)
        s["details"] = {"levels": ovr or "using source tile overviews", "built_now": built}
        s["summary"] = (f"built {len(ovr)} levels" if built else
                        f"{len(ovr) or min(r['overviews'] for r in rows)} levels already present")

    # 4. Valid-data footprint ---------------------------------------------------
    with StepRunner(job, "coverage") as s:
        # The pipeline's own outline (nodata / alpha / all-zero bands), in WGS84.
        cover_wgs = valid_data_footprint(str(mosaic))
        with rasterio.open(mosaic) as ds:
            cover_crs = ds.crs
            cover = gpd.GeoSeries([cover_wgs], crs=4326).to_crs(cover_crs).iloc[0].buffer(0)
            # Stretch for non-8-bit imagery (e.g. 16-bit satellite)
            if ds.dtypes[0] != "uint8":
                scale = max(1, int(max(ds.width, ds.height) / 1024))
                h, w = max(1, ds.height // scale), max(1, ds.width // scale)
                small = ds.read(job.rgb, out_shape=(3, h, w), masked=True)
                job.stretch = [(float(np.percentile(b.compressed(), 2)),
                                float(np.percentile(b.compressed(), 98))) for b in small]
            bbox_area = box(*ds.bounds).area
        km2 = area_km2(cover_wgs)
        res["coverage"] = mapping(cover_wgs)
        res["image_bounds"] = list(cover_wgs.bounds)
        s["details"] = {"area_km2": round(km2, 3),
                        "share_of_bounding_box": f"{100 * cover.area / bbox_area:.1f} %",
                        "contrast_stretch": job.stretch or "not needed (8-bit)"}
        s["summary"] = f"{km2:.2f} km² of real pixels ({s['details']['share_of_bounding_box']} of the box)"

    if footprint_path is None:
        res["overlap"] = None
        res["view"] = "imagery"
        res["verdict"] = "IMAGERY ONLY - no footprints given; showing where the imagery sits"
        _skip_rest(job, "skipped: no footprint file given (imagery-only view)")
        return

    # 5. Footprints + CRS -------------------------------------------------------
    with StepRunner(job, "footprints") as s:
        img_box = list(cover_wgs.buffer(0.01).bounds)  # imagery box + ~1 km
        fp, total_count, total_bounds, read_note = _read_footprints(footprint_path, img_box)
        notes = [read_note] if read_note else []
        if total_count > len(fp):
            notes.append(f"large file: read {len(fp):,} of {total_count:,} buildings "
                         "(only those within ~1 km of the imagery)")
        fp = fp[fp.geometry.notna() & ~fp.geometry.is_empty]
        # As footprint_sources._normalise: polygons only, 2D. A point or line
        # has no outline to register and would only add noise.
        poly = fp.geom_type.isin(["Polygon", "MultiPolygon"])
        if not poly.all():
            notes.append(f"dropped {int((~poly).sum()):,} non-polygon geometries (" +
                         ", ".join(sorted(set(fp.geom_type[~poly]))) + "); the pipeline drops them too")
        fp = fp[poly].reset_index(drop=True)
        fp = fp.set_geometry(gpd.GeoSeries(shapely.force_2d(fp.geometry.values),
                                           index=fp.index, crs=fp.crs))
        transform, accuracy = fa._crs_transform_info(fp.crs, cover_crs)
        src_col = next((c for c in ("source_dataset", "source", "sources") if c in fp.columns), None)
        by_source = (fp[src_col].astype(str).str.slice(0, 40).value_counts().head(8).to_dict()
                     if src_col else {"(no source column)": len(fp)})
        s["details"] = {"file": footprint_path.name, "buildings_in_file": total_count,
                        "buildings_near_imagery": len(fp),
                        "footprint_crs": fp.crs.to_string(), "image_crs": cover_crs.to_string(),
                        "transformation": transform or "none needed (same CRS)",
                        "transformation_accuracy_m": accuracy, "by_source": by_source,
                        "notes": notes or "none"}
        s["summary"] = (f"{total_count:,} buildings in file, {len(fp):,} near the imagery; "
                        f"{fp.crs.to_string()} -> {cover_crs.to_string()}")
        if accuracy and accuracy >= 1:
            s["summary"] += f" (datum shift accuracy ±{accuracy:g} m)"

    # 6. Overlap ----------------------------------------------------------------
    with StepRunner(job, "overlap") as s:
        fb = total_bounds or (list(fp.to_crs(4326).total_bounds) if len(fp) else None)
        if fb is None:  # empty read and the file states no extent
            s["status"] = "failed"
            s["summary"] = "no buildings within ~1 km of the imagery (file extent unknown)"
            res["overlap"] = False
            res["view"] = "imagery"
            _skip_rest(job, "skipped: no footprints near the imagery")
            return
        res["footprint_bounds"] = fb
        fp_box = box(*fb)
        inter = fp_box.intersection(cover_wgs)
        ic, fc = cover_wgs.centroid, fp_box.centroid
        dist = _haversine_km(ic.x, ic.y, fc.x, fc.y)
        deg, compass = _bearing(ic.x, ic.y, fc.x, fc.y)
        res["distance_km"] = round(dist, 3)
        s["details"] = {"image_centre": [round(ic.y, 6), round(ic.x, 6)],
                        "footprint_centre": [round(fc.y, 6), round(fc.x, 6)],
                        "centre_distance_km": round(dist, 3),
                        "footprints_lie": f"{compass} of the imagery ({deg:.0f}°)"}
        if inter.is_empty or len(fp) == 0:
            hint = ""
            swapped = box(fb[1], fb[0], fb[3], fb[2])
            if swapped.intersects(cover_wgs):
                hint = " Swapping lat/lon makes them overlap: the footprint file has its axes swapped."
            s["status"] = "failed"
            if inter.is_empty:
                s["summary"] = (f"NO OVERLAP - footprints are {dist:,.1f} km {compass} of the imagery." + hint)
            else:
                s["summary"] = ("Extents overlap, but the file has no buildings within ~1 km of the "
                                "imagery (the imagery sits in a gap of the footprint file).")
            res["overlap"] = False
            job.state = "done"
            _skip_rest(job, "skipped: footprints and imagery do not overlap")
            res["view"] = "both"
            return
        res["overlap"] = True
        res["overlap_bounds"] = list(inter.bounds)
        s["summary"] = f"overlap OK - {len(fp):,} buildings around the imagery"

    # 7. Clip -------------------------------------------------------------------
    with StepRunner(job, "clip") as s:
        fp_img = fp.to_crs(cover_crs)
        inside = fp_img.geometry.representative_point().within(cover)
        clipped = fp[inside.values].reset_index(drop=True)
        s["details"] = {"inside_imagery": int(inside.sum()), "outside_dropped": int((~inside).sum())}
        s["summary"] = f"{int(inside.sum()):,} of {len(fp):,} buildings lie on real pixels"
        if len(clipped) == 0:
            s["status"] = "failed"
            s["summary"] = "no building centre lies on real pixels (extents touch, buildings don't)"
            job.state = "done"
            _skip_rest(job, "skipped: no buildings on the imagery")
            res["view"] = "both"
            return
        # Registration groups by "source_dataset" (one offset field per source).
        if "source_dataset" not in clipped.columns and src_col == "sources":
            try:
                from hastegeo.core.utils.footprints import _geometry_source_dataset
                clipped["source_dataset"] = clipped["sources"].map(_geometry_source_dataset)
            except Exception:
                pass
        elif "source_dataset" not in clipped.columns and src_col == "source":
            # GeoTest's own original.geojson / aligned.gpkg exports name it "source".
            clipped["source_dataset"] = clipped["source"].astype(str)

    # 8. Register ---------------------------------------------------------------
    with StepRunner(job, "register") as s:
        aligned, report = fa.align_footprints_local(str(mosaic), clipped, max_shift_m=max_shift_m)
        rep = report.as_dict()
        res["alignment"] = rep
        s["details"] = {k: rep[k] for k in ("applied", "reason", "tie_points", "buildings",
                                            "buildings_shifted", "shift_m_median", "shift_m_p90",
                                            "shift_m_max", "groups", "global_shift")}
        s["summary"] = rep["reason"]

    # 9. QC -----------------------------------------------------------------------
    with StepRunner(job, "qc") as s:
        utm = clipped.estimate_utm_crs()
        c0 = clipped.to_crs(utm).geometry.representative_point()
        c1 = aligned.to_crs(utm).geometry.representative_point() if len(aligned) else c0
        dx, dy = (c1.x.values - c0.x.values), (c1.y.values - c0.y.values)
        mag = np.hypot(dx, dy)
        fb_, fa_ = rep["fit_before"], rep["fit_after"]
        verdict = ("PASS - shift applied, fit improved" if rep["applied"] else
                   "KEPT ORIGINAL - " + rep["reason"])
        if rep["applied"] and rep["shift_m_p90"] > 0.8 * max_shift_m:
            verdict = "CHECK - large shifts near the limit; inspect buildings below"
        s["details"] = {"fit_before": fb_, "fit_after": fa_,
                        "fit_gain_pct": round(100 * (fa_ - fb_) / fb_, 1) if fb_ else None,
                        "buildings_moved": int((mag > 0.01).sum()),
                        "shift_histogram_m": {
                            "0": int((mag <= 0.01).sum()),
                            "0-1": int(((mag > 0.01) & (mag <= 1)).sum()),
                            "1-2": int(((mag > 1) & (mag <= 2)).sum()),
                            "2-4": int(((mag > 2) & (mag <= 4)).sum()),
                            ">4": int((mag > 4).sum())}}
        s["summary"] = verdict
        res["verdict"] = verdict

    # 10. Display -----------------------------------------------------------------
    with StepRunner(job, "display") as s:
        ali_wgs = aligned.to_crs(4326)
        org_wgs = clipped.to_crs(4326)
        n = len(org_wgs)
        keep = np.arange(n)
        if n > MAX_DISPLAY_BUILDINGS:
            keep = np.argsort(-mag)[:MAX_DISPLAY_BUILDINGS]
        src = (clipped["source_dataset"].astype(str).values if "source_dataset" in clipped.columns
               else np.array(["all"] * n))

        def fc(gdf):
            feats = []
            for i in keep:
                feats.append({"type": "Feature", "geometry": mapping(gdf.geometry.iloc[i]),
                              "properties": {"i": int(i), "shift_m": round(float(mag[i]), 2),
                                             "dx_m": round(float(dx[i]), 2), "dy_m": round(float(dy[i]), 2),
                                             "source": str(src[i])}})
            return {"type": "FeatureCollection", "features": feats}

        (job.folder / "original.geojson").write_text(json.dumps(fc(org_wgs)))
        (job.folder / "aligned.geojson").write_text(json.dumps(fc(ali_wgs)))
        aligned.to_file(job.folder / "aligned.gpkg", driver="GPKG")
        pts = org_wgs.geometry.representative_point()
        order = list(np.argsort(-mag)[:25])
        rng = np.random.default_rng(0)
        order += list(rng.choice(n, size=min(15, n), replace=False))
        seen, samples = set(), []
        for i in order:
            if int(i) in seen:
                continue
            seen.add(int(i))
            samples.append({"i": int(i), "lat": pts.iloc[i].y, "lon": pts.iloc[i].x,
                            "shift_m": round(float(mag[i]), 2), "source": str(src[i])})
        res["samples"] = samples
        res["view"] = "overlap"
        res["displayed"] = int(len(keep))
        s["summary"] = f"{len(keep):,} buildings ready; imagery served as Web-Mercator tiles"
        s["details"] = {"download_aligned": "aligned.gpkg", "tile_url": f"/tiles/{job.id}/{{z}}/{{x}}/{{y}}.png"}


# ---------------------------------------------------------------------------
# Tiles
# ---------------------------------------------------------------------------
_R = 6378137.0
_ORIGIN = math.pi * _R
_EMPTY_PNG = None


def _empty_png():
    global _EMPTY_PNG
    if _EMPTY_PNG is None:
        buf = io.BytesIO()
        Image.new("RGBA", (256, 256), (0, 0, 0, 0)).save(buf, "PNG")
        _EMPTY_PNG = buf.getvalue()
    return _EMPTY_PNG


def _tile_bounds(z, x, y):
    size = 2 * _ORIGIN / (2 ** z)
    left = -_ORIGIN + x * size
    top = _ORIGIN - y * size
    return left, top - size, left + size, top


def render_tile(job: Job, z: int, x: int, y: int) -> bytes:
    tb = _tile_bounds(z, x, y)
    dst_tr = rasterio.transform.from_bounds(*tb, 256, 256)
    with rasterio.open(job.mosaic) as ds:
        try:
            l, b, r, t = transform_bounds("EPSG:3857", ds.crs, *tb, densify_pts=11)
        except Exception:
            return _empty_png()
        L, B, R, T = ds.bounds
        l, b, r, t = max(l, L), max(b, B), min(r, R), min(t, T)
        if l >= r or b >= t:
            return _empty_png()
        win = rasterio.windows.from_bounds(l, b, r, t, ds.transform)
        c0, r0 = math.floor(win.col_off), math.floor(win.row_off)
        c1 = math.ceil(win.col_off + win.width)
        r1 = math.ceil(win.row_off + win.height)
        c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, ds.width), min(r1, ds.height)
        win = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
        if win.width < 1 or win.height < 1:
            return _empty_png()
        # Read at ~the tile's resolution (GDAL then uses the nearest overview).
        tile_px = (tb[2] - tb[0]) / 256
        src_px_x = (r - l) / win.width
        mpp_tile = tile_px
        mpp_src = (src_px_x * 111_320 * math.cos(math.radians((b + t) / 2))
                   if ds.crs.is_geographic else src_px_x * ds.crs.linear_units_factor[1])
        # Mercator metres are stretched by 1/cos(lat)
        lat = ((b + t) / 2) if ds.crs.is_geographic else 0
        if not ds.crs.is_geographic:
            try:
                lat = transform_bounds(ds.crs, "EPSG:4326", l, b, r, t)[1]
            except Exception:
                lat = 0
        mpp_tile *= math.cos(math.radians(lat))
        f = min(1.0, mpp_src / mpp_tile) if mpp_tile > 0 else 1.0
        ow, oh = max(1, int(math.ceil(win.width * f * 1.5))), max(1, int(math.ceil(win.height * f * 1.5)))
        ow, oh = min(ow, int(win.width)), min(oh, int(win.height))
        data = ds.read(job.rgb, window=win, out_shape=(3, oh, ow), resampling=Resampling.bilinear)
        mask = ds.dataset_mask(window=win, out_shape=(oh, ow))
        src_tr = ds.window_transform(win) * rasterio.Affine.scale(win.width / ow, win.height / oh)
        crs = ds.crs
    if job.stretch:
        out = np.empty_like(data, dtype=np.uint8)
        for k, (lo, hi) in enumerate(job.stretch):
            out[k] = np.clip((data[k].astype("float32") - lo) * 255 / max(hi - lo, 1e-6), 0, 255)
        data = out
    data = data.astype(np.uint8)
    rgba = np.zeros((4, 256, 256), np.uint8)
    for k in range(3):
        reproject(data[k], rgba[k], src_transform=src_tr, src_crs=crs, dst_transform=dst_tr,
                  dst_crs="EPSG:3857", resampling=Resampling.bilinear)
    reproject(mask, rgba[3], src_transform=src_tr, src_crs=crs, dst_transform=dst_tr,
              dst_crs="EPSG:3857", resampling=Resampling.nearest)
    buf = io.BytesIO()
    Image.fromarray(np.moveaxis(rgba, 0, -1)).save(buf, "PNG", compress_level=1)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
def _get_job(job_id: str) -> Job:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "unknown job")
    return job


@app.get("/")
def index():
    return FileResponse(HERE / "index.html")


@app.get("/api/steps")
def steps():
    return [STEP_INFO[k] for k, *_ in STEPS]


def _resolve_paths(text: str, kinds: set) -> List[Path]:
    out = []
    for raw in [t.strip() for t in text.replace(",", "\n").splitlines() if t.strip()]:
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = (REPO / p).resolve()
        if p.is_dir():
            out += sorted(q for q in p.iterdir() if q.suffix.lower() in kinds)
        elif p.exists():
            out.append(p)
        else:
            raise HTTPException(400, f"not found: {raw}")
    return out


@app.post("/api/run")
async def run(
    images: List[UploadFile] = File(default=[]),
    footprints: Optional[UploadFile] = File(default=None),
    image_paths: str = Form(default=""),
    footprint_path: str = Form(default=""),
    max_shift_m: float = Form(default=fa.DEFAULT_MAX_SHIFT_M),
):
    job_id = uuid.uuid4().hex[:10]
    folder = WORK / job_id
    folder.mkdir(parents=True, exist_ok=True)

    img_files: List[Path] = []
    for up in images:
        if not up.filename:
            continue
        if Path(up.filename).suffix.lower() not in IMAGE_EXT:
            raise HTTPException(400, f"not an image file: {up.filename}")
        dest = folder / Path(up.filename).name
        with dest.open("wb") as fh:
            shutil.copyfileobj(up.file, fh, 8 << 20)
        img_files.append(dest)
    img_files += _resolve_paths(image_paths, IMAGE_EXT)

    fp_file: Optional[Path] = None
    if footprints is not None and footprints.filename:
        if Path(footprints.filename).suffix.lower() not in FOOTPRINT_EXT:
            raise HTTPException(400, f"not a footprint file: {footprints.filename}")
        fp_file = folder / Path(footprints.filename).name
        with fp_file.open("wb") as fh:
            shutil.copyfileobj(footprints.file, fh, 8 << 20)
    elif footprint_path.strip():
        found = _resolve_paths(footprint_path, FOOTPRINT_EXT)
        fp_file = found[0] if found else None

    if not img_files:
        raise HTTPException(400, "give at least one imagery file (upload or path)")

    job = Job(job_id, folder)
    with JOBS_LOCK:
        JOBS[job_id] = job
        _evict_old_jobs()
    threading.Thread(target=run_job, args=(job, img_files, fp_file, max_shift_m), daemon=True).start()
    return {"id": job_id}


@app.get("/api/job/{job_id}")
def job_status(job_id: str):
    return _get_job(job_id).as_dict()


@app.get("/api/job/{job_id}/{name}.geojson")
def job_geojson(job_id: str, name: str):
    if name not in {"original", "aligned"}:
        raise HTTPException(404)
    path = _get_job(job_id).folder / f"{name}.geojson"
    if not path.exists():
        raise HTTPException(404, "not ready")
    return FileResponse(path, media_type="application/geo+json")


@app.get("/api/job/{job_id}/aligned.gpkg")
def job_gpkg(job_id: str):
    path = _get_job(job_id).folder / "aligned.gpkg"
    if not path.exists():
        raise HTTPException(404, "not ready")
    return FileResponse(path, filename=f"aligned_{job_id}.gpkg")


@app.get("/tiles/{job_id}/{z}/{x}/{y}.png")
def tile(job_id: str, z: int, x: int, y: int):
    job = _get_job(job_id)
    if job.mosaic is None:
        return Response(_empty_png(), media_type="image/png")
    try:
        png = render_tile(job, z, x, y)
    except Exception:
        traceback.print_exc()
        png = _empty_png()
    return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=3600"})


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    WORK.mkdir(exist_ok=True)
    print(f"GeoTest on http://{args.host}:{args.port}  (work files: {WORK})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
