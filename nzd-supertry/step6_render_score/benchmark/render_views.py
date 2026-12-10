"""Step 2 of the benchmark: render 8 views of every exported model with BrickNet's renderer.

Runs exactly the command of the BrickNet README, once per model, several models at a time:

  bricknet-render <model>.ldr <out>/views/<id> --views 8

so the settings are the renderer's defaults (512 x 512, 256 samples, orbit of 8 yaws at pitch -15) unless
options are passed on after "--". Models that already have their 8 images are skipped: the script can be
stopped and started again.

On a machine where Cycles renders on the CPU, give each render a fixed set of cores with --cores: renders
then do not fight over threads, and they run at low priority (nice).

Usage (repo root, the render_score virtualenv from setup_env.sh):
  python nzd-supertry/step6_render_score/benchmark/render_views.py --workers 8 runs/nzd-supertry/render_score
  python .../render_views.py --workers 24 --cores 8 runs/nzd-supertry/render_score -- --device CPU --samples 64

Options of this script go before the directory; everything after "--" goes to bricknet-render.
"""

import argparse
import os
import queue
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

VIEWS = 8


def render(ldr, views_dir, extra, prefix):
    out = views_dir / ldr.stem
    if len(list(out.glob("*.png"))) == VIEWS:
        return None
    tmp = views_dir / f".tmp_{ldr.stem}"
    shutil.rmtree(tmp, ignore_errors=True)
    exe = Path(sys.executable).parent / "bricknet-render"
    done = subprocess.run([*prefix, str(exe), str(ldr), str(tmp), "--views", str(VIEWS), *extra], capture_output=True, text=True)
    if done.returncode or len(list(tmp.glob("*.png"))) != VIEWS:
        return f"{ldr.stem}: {(done.stderr or done.stdout)[-400:]}"
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path, help="the directory export_models.py wrote: reads ldr/, writes views/")
    ap.add_argument("--workers", type=int, default=8, help="renders running at the same time")
    ap.add_argument("--cores", type=int, help="CPU cores pinned to each render (Linux); default: no pinning")
    ap.add_argument("--limit", type=int, help="first N models only")
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="after --, options passed on to bricknet-render")
    args = ap.parse_args()
    extra = [x for x in args.extra if x != "--"]

    views = args.out / "views"
    views.mkdir(exist_ok=True)
    todo = sorted((args.out / "ldr").glob("*.ldr"))[: args.limit]
    print(f"{len(todo)} models, {args.workers} at a time, extra options: {extra or 'none'}", flush=True)
    os.environ.setdefault("BRICKNET_DATA", str(Path("baseline/bricknet/data").resolve()))
    slots = queue.Queue()  # one per worker; with --cores, slot i owns cores [i * cores, (i + 1) * cores)
    for i in range(args.workers):
        slots.put(i)
    cpus = sorted(os.sched_getaffinity(0)) if args.cores else []
    assert len(cpus) >= args.workers * (args.cores or 0), f"{len(cpus)} cores for {args.workers} x {args.cores}"

    def job(ldr):
        slot = slots.get()
        try:
            mine = ",".join(map(str, cpus[slot * args.cores : (slot + 1) * args.cores])) if args.cores else ""
            return render(ldr, views, extra, ["nice", "-n", "10", "taskset", "-c", mine] if mine else [])
        finally:
            slots.put(slot)

    t0, failed, n = time.time(), [], 0
    with ThreadPoolExecutor(args.workers) as pool:
        for err in pool.map(job, todo):
            n += 1
            if err:
                failed.append(err)
            if n % 100 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  {time.time() - t0:.0f} s  failed {len(failed)}", flush=True)
    (args.out / "render_failures.txt").write_text("\n".join(failed))
    if failed:
        sys.exit(f"{len(failed)} models failed to render, see {args.out / 'render_failures.txt'}; first: {failed[0]}")
    print("all models rendered")


if __name__ == "__main__":
    main()
