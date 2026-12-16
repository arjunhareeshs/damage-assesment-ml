#!/usr/bin/env python3
"""Download square blocks of adjacent NOAA 2025 Texas Flood tiles, one block per town.

    python usables/download_noaa_texas_cities.py              # show the plan only
    python usables/download_noaa_texas_cities.py --download   # fetch it (re-run to resume)
"""
import argparse
import csv
import math
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from download_noaa_eri import fetch, list_tiles

EVENT = "2025_Texas_Flood"
TILE_DEG = 45 / 3600  # tiles are 45" x 45"; the filename gives the north-west corner

# Approximate town centres (lat, lon), in priority order. Towns without imagery are skipped.
CITIES = {
    "kerrville": (30.047, -99.140),
    "san_angelo": (31.464, -100.437),
    "georgetown": (30.633, -97.677),
    "leander": (30.579, -97.853),
    "marble_falls": (30.578, -98.273),
    "burnet": (30.758, -98.228),
    "liberty_hill": (30.665, -97.923),
    "ingram": (30.077, -99.240),
    "junction": (30.489, -99.772),
    "llano": (30.759, -98.675),
    "lampasas": (31.064, -98.182),
    "kingsland": (30.658, -98.440),
    "hunt": (30.074, -99.337),
    "center_point": (29.947, -99.035),
    "comfort": (29.968, -98.905),
    "fredericksburg": (30.275, -98.872),
    "bandera": (29.727, -99.073),
    "mason": (30.749, -99.231),
    "menard": (30.918, -99.786),
    "brady": (31.135, -99.335),
}


def cell_of(lat, lon):
    """Grid cell (column, row) of a point; row r spans latitude (r-1, r] * TILE_DEG."""
    return math.floor(lon / TILE_DEG), math.ceil(lat / TILE_DEG)


def best_tiles():
    """One tile per grid cell: the largest file (most real pixels), newest on a tie."""
    cells = {}
    for tile in list_tiles(EVENT):
        cell = round(tile["lon"] / TILE_DEG), round(tile["lat"] / TILE_DEG)
        rank = (tile["size"], tile["flight"])
        if cell not in cells or rank > (cells[cell]["size"], cells[cell]["flight"]):
            cells[cell] = tile
    return cells


def square_block(cells, lat, lon, side_m):
    """The side_m x side_m window holding the town centre that has the most tiles."""
    nx = math.ceil(side_m / (TILE_DEG * 111320 * math.cos(math.radians(lat))))
    ny = math.ceil(side_m / (TILE_DEG * 110900))
    col, row = cell_of(lat, lon)
    # Keep the centre inside the middle half of the window.
    windows = []
    for left in range(col - 3 * nx // 4, col - nx // 4 + 1):
        for bottom in range(row - 3 * ny // 4, row - ny // 4 + 1):
            block = [(x, y) for x in range(left, left + nx)
                     for y in range(bottom, bottom + ny)]
            found = [c for c in block if c in cells]
            offset = abs(left + nx / 2 - col) + abs(bottom + ny / 2 - row)
            windows.append((len(found), -offset, found, len(block)))
    _, _, found, total = max(windows, key=lambda w: w[:2])
    return found, total


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--side-m", type=float, default=8000, help="C: block side in metres")
    parser.add_argument("--budget-gb", type=float, default=115)
    parser.add_argument("--min-coverage", type=float, default=0.8,
                        help="skip a town if less of its square than this has tiles")
    parser.add_argument("--out", type=Path,
                        default=Path("data/data/imagery/noaa_eri_texas"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    cells = best_tiles()
    used, plan, total_bytes = set(), [], 0
    print(f"{'town':16}{'tiles':>7}{'coverage':>10}{'GB':>8}")
    for city, (lat, lon) in CITIES.items():
        found, block_size = square_block(cells, lat, lon, args.side_m)
        coverage = len(found) / block_size
        new = [c for c in found if c not in used]  # neighbouring towns may share tiles
        size = sum(cells[c]["size"] for c in new)
        if coverage < args.min_coverage:
            note = "skipped: not enough imagery"
        elif total_bytes + size > args.budget_gb * 1e9:
            note = "skipped: over budget"
        else:
            note = ""
            used.update(new)
            total_bytes += size
            plan += [(city, cells[c]) for c in new]
        print(f"{city:16}{len(new):7}{coverage:10.0%}{size / 1e9:8.1f}  {note}")
    print(f"TOTAL: {len(plan)} tiles, {total_bytes / 1e9:.1f} GB")

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "plan.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["town", "key", "bytes", "west_lon", "north_lat"])
        for city, tile in plan:
            writer.writerow([city, tile["key"], tile["size"], tile["lon"], tile["lat"]])

    if not args.download:
        print(f"Plan saved to {args.out / 'plan.csv'}. Add --download to fetch.")
        return

    needed = sum(t["size"] for city, t in plan
                 if not (args.out / city / t["key"]).exists())
    if needed > shutil.disk_usage(args.out).free * 0.95:
        sys.exit("Not enough disk space.")

    failed = 0
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(fetch, t, args.out / city, 6): (city, t["key"])
                for city, t in plan}
        for done, job in enumerate(as_completed(jobs), 1):
            city, key = jobs[job]
            try:
                print(f"[{done}/{len(plan)}] {city} {job.result()} {key}", flush=True)
            except Exception as error:
                failed += 1
                print(f"[{done}/{len(plan)}] FAILED {city} {key}: {error}", file=sys.stderr)
    print(f"{failed} failures")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
