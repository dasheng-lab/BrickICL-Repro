"""Recover the remaining first-brick metrics for each fixed Full-G checkpoint."""

import argparse
from collections import deque
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from time import sleep


def trials(project):
    with (project / "runs/restored_fresh_results/fullg_grid.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 18
    for row in rows:
        model = row["model"].lower()
        wd, dropout = (round(100 * float(row[key])) for key in ("weight_decay", "dropout"))
        arm = f"{model}_fullg_wd{wd:03d}_do{dropout:03d}"
        checkpoint = Path(row["checkpoint"]).resolve(strict=True)
        adapters = [project / "models/BrickNet-0.6B-PT"] if model == "bricknet" else []
        adapters = [p.resolve(strict=True) for p in [*adapters, checkpoint]]
        assert all((p / "adapter_model.safetensors").stat().st_size > 0 for p in adapters)
        yield arm, adapters


def completed_plans(project):
    output = {}
    for plan_path in sorted((project / "runs/restored_paper_eval").glob("*_dfs_64/plan.json")):
        [model] = json.loads(plan_path.read_text(encoding="utf-8"))["models"]
        directory = plan_path.parent / "results" / model["arm"]
        if (directory / "VERIFIED.json").is_file() and (directory / "metrics.json").is_file():
            adapters = tuple(Path(p).resolve() for p in model["adapters"])
            output[adapters] = directory
    return output


def launch(project, state, pending):
    running = {}
    failures = []
    launcher = Path(__file__).with_name("run_paper_eval.py")
    lanes = project / "runs/recovery_gpu_lanes_20261201"
    while pending or running:
        for gpu, (arm, process, lock) in list(running.items()):
            if (code := process.poll()) is None:
                continue
            print(arm, "finished", code, flush=True)
            if code:
                failures.append(arm)
            del running[gpu]
            lock.close()
        if not pending:
            sleep(5)
            continue
        for gpu in range(8):
            if not pending or gpu in running:
                continue
            lock = (lanes / f"gpu-{gpu}.lock").open("a")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            free = subprocess.check_output(
                ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
            )
            if int(free.strip()) >= 256:
                lock.close()
                continue
            arm, adapters = pending.popleft()
            command = [sys.executable, "-u", str(launcher), "grid_" + arm]
            for path in adapters:
                command.extend(("--adapter", str(path)))
            env = os.environ | {"CUDA_VISIBLE_DEVICES": str(gpu), "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1"}
            with (state / (arm + ".log")).open("ab") as log:
                process = subprocess.Popen(command, cwd=project, env=env, stdout=log, stderr=log)
            running[gpu] = arm, process, lock
            print(arm, "started", gpu, process.pid, flush=True)
        if pending or running:
            sleep(5)
    if failures:
        raise SystemExit(f"Failed sweep evaluations: {', '.join(failures)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    state = project / "runs/restored_rma_grid_20261201/supplemental"
    state.mkdir(exist_ok=True)
    with (state / "launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        available = completed_plans(project)
        pending = deque((arm, paths) for arm, paths in trials(project) if tuple(paths) not in available)
        print(f"{18 - len(pending)}/18 grids already have matching full-protocol results", flush=True)
        if pending and not args.check:
            launch(project, state, pending)


if __name__ == "__main__":
    main()
