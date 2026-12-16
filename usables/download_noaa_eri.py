#!/usr/bin/env python3
"""Download NOAA NGS Emergency Response Imagery (GeoTIFF tiles) from the public S3 bucket.

Resumable and verified: re-run the same command until it reports 0 failures.

    python usables/download_noaa_eri.py --dry-run
    python usables/download_noaa_eri.py --latest --bbox -99.4,29.9,-99.0,30.2
"""
import argparse
import hashlib
import json
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BUCKET = "https://noaa-eri-pds.s3.amazonaws.com/"
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
PART = 8 * 1024 * 1024  # multipart upload part size, used to recompute the ETag
# e.g. 20250710aC0980945w305015n.tif -> flight, longitude DDDMMSS, latitude DDMMSS
NAME = re.compile(r"(\d{8}[a-z])C(\d{3})(\d\d)(\d\d)w(\d\d)(\d\d)(\d\d)n\.tif$")


def list_tiles(event):
    token = None
    while True:
        query = {"list-type": "2", "prefix": event + "/"}
        if token:
            query["continuation-token"] = token
        url = BUCKET + "?" + urllib.parse.urlencode(query)
        with urllib.request.urlopen(url, timeout=60) as response:
            root = ET.fromstring(response.read())
        for item in root.findall(NS + "Contents"):
            key = item.findtext(NS + "Key")
            match = NAME.search(key)
            if not match:
                continue
            flight, d, m, s, d2, m2, s2 = match.groups()
            yield {
                "key": key,
                "size": int(item.findtext(NS + "Size")),
                "etag": item.findtext(NS + "ETag").strip('"'),
                "flight": flight,
                "cell": match.group(0)[len(flight):],
                "lon": -(int(d) + int(m) / 60 + int(s) / 3600),
                "lat": int(d2) + int(m2) / 60 + int(s2) / 3600,
            }
        token = root.findtext(NS + "NextContinuationToken")
        if not token:
            return


def checksum_ok(path, etag):
    digest, _, parts = etag.partition("-")
    whole, chunks = hashlib.md5(), []
    with open(path, "rb") as f:
        while chunk := f.read(PART):
            whole.update(chunk)
            chunks.append(hashlib.md5(chunk).digest())
    if not parts:
        return whole.hexdigest() == digest
    if len(chunks) != int(parts):
        return True  # uploaded with another part size; the size check still applies
    return hashlib.md5(b"".join(chunks)).hexdigest() == digest


def fetch(tile, out, retries):
    dest = out / tile["key"]
    if dest.exists() and dest.stat().st_size == tile["size"]:
        return "skipped"
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    url = BUCKET + urllib.parse.quote(tile["key"])

    for attempt in range(1, retries + 1):
        try:
            have = part.stat().st_size if part.exists() else 0
            if have > tile["size"]:
                part.unlink()
                have = 0
            if have < tile["size"]:
                request = urllib.request.Request(url)
                if have:
                    request.add_header("Range", f"bytes={have}-")
                with urllib.request.urlopen(request, timeout=120) as response:
                    mode = "ab" if response.status == 206 else "wb"
                    with open(part, mode) as f:
                        shutil.copyfileobj(response, f, 1024 * 1024)
            got = part.stat().st_size
            if got != tile["size"]:
                raise IOError(f"incomplete: {got} of {tile['size']} bytes")
            if not checksum_ok(part, tile["etag"]):
                part.unlink()
                raise IOError("checksum mismatch")
            part.replace(dest)
            return "downloaded"
        except Exception as error:  # network errors take many forms; all are retryable
            if attempt == retries:
                raise
            print(f"  retry {attempt} {dest.name}: {error}", file=sys.stderr)
            time.sleep(min(60, 2 ** attempt))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--event", default="2025_Texas_Flood", help="top-level bucket folder")
    parser.add_argument("--bbox", help="min_lon,min_lat,max_lon,max_lat")
    parser.add_argument("--latest", action="store_true",
                        help="keep only the newest flight for each grid cell")
    parser.add_argument("--limit", type=int, help="download at most N tiles (for testing)")
    parser.add_argument("--out", type=Path, default=Path("data/data/imagery/noaa_eri"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retries", type=int, default=6)
    parser.add_argument("--dry-run", action="store_true", help="show count and size only")
    args = parser.parse_args()

    tiles = list(list_tiles(args.event))
    if args.bbox:
        west, south, east, north = map(float, args.bbox.split(","))
        tiles = [t for t in tiles
                 if west <= t["lon"] <= east and south <= t["lat"] <= north]
    if args.latest:
        newest = {}
        for tile in sorted(tiles, key=lambda t: t["flight"]):
            newest[tile["cell"]] = tile
        tiles = list(newest.values())
    tiles.sort(key=lambda t: t["key"])
    tiles = tiles[:args.limit]
    if not tiles:
        sys.exit("No tiles matched. Check --event and --bbox.")

    args.out.mkdir(parents=True, exist_ok=True)
    needed = sum(t["size"] for t in tiles
                 if not (args.out / t["key"]).exists())
    free = shutil.disk_usage(args.out).free
    print(f"{len(tiles)} tiles, {sum(t['size'] for t in tiles) / 1e9:.1f} GB total, "
          f"{needed / 1e9:.1f} GB to fetch, {free / 1e9:.1f} GB free")
    if args.dry_run:
        return
    if needed > free * 0.95:
        sys.exit("Not enough disk space. Narrow with --bbox or use --out on a larger disk.")

    (args.out / f"manifest_{args.event}.json").write_text(json.dumps(tiles, indent=2))

    failed = []
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(fetch, t, args.out, args.retries): t for t in tiles}
        for done, job in enumerate(as_completed(jobs), 1):
            key = jobs[job]["key"]
            try:
                print(f"[{done}/{len(tiles)}] {job.result()} {key}")
            except Exception as error:
                failed.append(key)
                print(f"[{done}/{len(tiles)}] FAILED {key}: {error}", file=sys.stderr)

    print(f"{len(failed)} failures")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
