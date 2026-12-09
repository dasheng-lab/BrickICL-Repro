"""Fetch authorized BrickNet files from the authors' Keeper share."""

import argparse
import json
import lzma
import os
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


DATASET = (
    "val.npz.xz", "captions_val.jsonl.xz", "paths_val.jsonl.xz",
    "sft.npz.xz", "captions_sft.jsonl.xz", "paths_sft.jsonl.xz", "pt.npz.xz",
    "paths_pt.jsonl.xz",
)
MESHES = ("ldraw.tar.xz", "collider.tar.xz", "inset.tar.xz", "watertight.tar.xz", "glb.tar.xz")


def verify_size(path, expected):
    return path.is_file() and path.stat().st_size == expected


def verify_xz(path):
    with lzma.open(path, "rb") as stream:
        while stream.read(4 * 1024 * 1024):
            pass


def download(share, folder, name, size):
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / name
    pending = folder / (name + ".part")
    if verify_size(final, size):
        verify_xz(final)
        print("verified existing", name, size, flush=True)
        return
    if final.exists():
        raise ValueError("existing release file has a different size")
    url = share + "/files/?" + urlencode({"p": "/" + name, "dl": "1"})
    for attempt in range(1, 5):
        offset = pending.stat().st_size if pending.exists() else 0
        if offset == size:
            break
        if offset > size:
            raise ValueError("partial file exceeds the authorized listing size")
        try:
            request = Request(url, headers={"Range": "bytes={}-".format(offset)} if offset else {})
            with urlopen(request, timeout=35) as response:
                continued = offset and response.status == 206
                if continued and not response.headers.get("Content-Range", "").startswith("bytes {}-".format(offset)):
                    raise ValueError("server returned a different partial range")
                with pending.open("ab" if continued else "wb") as stream:
                    shutil.copyfileobj(response, stream, length=1024 * 1024)
        except (OSError, ValueError) as exc:
            print("retry", name, attempt, type(exc).__name__, flush=True)
            time.sleep(attempt * 2)
        if verify_size(pending, size):
            break
    if not verify_size(pending, size):
        raise ValueError("download did not reach the size in the authorized listing")
    verify_xz(pending)
    pending.replace(final)
    print("downloaded and verified", name, size, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--authorized-readme", type=Path, help="Private project file containing the approved share URL")
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("files", nargs="*")
    args = parser.parse_args()
    known = set(DATASET + MESHES + ("brickflow_val.tar.xz",))
    if args.jobs < 1 or set(args.files) - known:
        parser.error("provide known release filenames and at least one download worker")
    share = os.environ.get("BRICKNET_SHARE_URL", "")
    if not share and args.authorized_readme:
        match = re.search(r"https://keeper\.mpdl\.mpg\.de/d/[a-z0-9]+/", args.authorized_readme.read_text(encoding="utf-8"))
        share = match.group() if match else ""
    share = share.rstrip("/")
    match = re.fullmatch(r"https://keeper\.mpdl\.mpg\.de/d/([a-z0-9]+)", share)
    if not match:
        parser.error("provide your authorized Keeper share through BRICKNET_SHARE_URL or --authorized-readme")
    listing = "https://keeper.mpdl.mpg.de/api/v2.1/share-links/{}/dirents/?path=/".format(match[1])
    try:
        with urlopen(listing, timeout=30) as stream:
            sizes = {row["file_name"]: int(row["size"]) for row in json.load(stream)["dirent_list"]}
    except (OSError, ValueError, KeyError) as exc:
        print("Cannot read the authorized file listing:", type(exc).__name__, file=sys.stderr)
        return 1
    files = args.files or (DATASET + MESHES)
    failures = []
    with ThreadPoolExecutor(max_workers=args.jobs) as workers:
        pending = []
        for name in dict.fromkeys(files):
            folder = args.data / ("dataset" if name in DATASET else ".download")
            if name not in sizes:
                failures.append(name)
                continue
            pending.append((name, workers.submit(download, share, folder, name, sizes[name])))
        for name, future in pending:
            try:
                future.result()
            except (OSError, ValueError, lzma.LZMAError) as exc:
                print("failed", name, type(exc).__name__, flush=True)
                failures.append(name)
    if failures:
        print("Incomplete files:", ", ".join(failures), file=sys.stderr)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
