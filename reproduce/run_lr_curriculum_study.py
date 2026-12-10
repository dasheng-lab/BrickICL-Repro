"""Run paired learning-rate and supervision-schedule experiments on eight GPUs."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

import train_queue


ROOT = Path(__file__).resolve().parent
PROJECT = Path(os.environ["BRICKICL_PROJECT"])
INPUTS = PROJECT / "runs/repeat_benchmark_audit_20261203/approved/p1_inputs.jsonl"
GRID = PROJECT / "runs/restored_rma_grid_20261201/trials"
STEPS = 500
INDEPENDENT_SAMPLES = 256
SETTINGS = {
    "qwen": {"origin": GRID / "qwen_fullg_wd001_do015", "prior_lr": .0002},
    "bricknet": {"origin": GRID / "bricknet_fullg_wd001_do010", "prior_lr": .0001},
}


def jobs():
    for family, spec in SETTINGS.items():
        common = {"origin": spec["origin"], "end": STEPS}
        for label, factor in (("half", .5), ("double", 2.)):
            yield dict(common, name=f"{family}_fullg_lr_{label}", family=family,
                       lr=spec["prior_lr"] * factor, weight_g=1.)
        yield dict(common, name=f"{family}_mixed_75g_25m", family=family,
                   regime="mixed_3g_1m", weight_g=.75)
        yield dict(common, name=f"{family}_curriculum_g375_m125", family=family,
                   regime="g_then_m", weight_g=.75)


def controls():
    for family, spec in SETTINGS.items():
        yield dict(name=f"{family}_monly_control", family=family, origin=spec["origin"],
                   end=STEPS, weight_g=0.)
        yield dict(name=f"{family}_fullg_center", family=family, origin=spec["origin"],
                   end=STEPS, weight_g=1., frozen=True)


def configure(selected):
    train_queue.ROOT = ROOT
    train_queue.STRUCTURAL = PROJECT / "runs/restored_paper_rma_20261201/runs/structural_20261114"
    train_queue.BG = train_queue.STRUCTURAL / "training/PT_G"
    train_queue.BM = train_queue.STRUCTURAL / "training/PT_M"
    train_queue.REG = PROJECT / "runs/restored_qwen_20261201/source/scripts/train/qwen/baseline"
    train_queue.JOBS = selected


def checkpoint(job):
    if job.get("frozen"):
        return train_queue.checkpoint_path(job["origin"], STEPS)
    trial = ROOT / "trials" / job["name"]
    result = train_queue.read(trial / "completion.json")
    if result["state"] != "completed" or result["step"] != STEPS:
        raise ValueError(f"Unfinished training for {job['name']}")
    return train_queue.checkpoint_path(trial, STEPS)


def evaluate(job):
    arm = job["name"]
    adapters = [PROJECT / "models/BrickNet-0.6B-PT"] if job["family"] == "bricknet" else []
    adapters.append(checkpoint(job))
    command = [sys.executable, "-u", str(ROOT / "run_paper_eval.py"), arm,
               "--inputs", str(INPUTS), "--no-eos-samples", str(INDEPENDENT_SAMPLES),
               "--output-root", str(ROOT / "evaluation")]
    for adapter in adapters:
        command.extend(["--adapter", str(adapter)])
    subprocess.run(command, cwd=PROJECT, check=True)


def preflight(selected):
    audit = Path(os.environ["BRICKICL_RECOVERY"]) / "paper-rma-rebuild.log"
    if "Rebuilt RMA input files and tokenized split statistics match the archived run." not in audit.read_text():
        raise ValueError("The training corpus has not passed archived-split verification")
    if not INPUTS.is_file():
        raise FileNotFoundError(INPUTS)
    for family, setup in SETTINGS.items():
        cfg = train_queue.baseline_config({"origin": setup["origin"]})
        if cfg["lr"] != setup["prior_lr"]:
            raise ValueError(f"Unexpected archived learning rate for {family}")
        if not (train_queue.checkpoint_path(setup["origin"], STEPS) / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(f"Missing matched Full-G control for {family}")
    data, _ = train_queue.verified_inputs()
    train_queue.check_alignment(data)
    arms = [dict(job, training=train_queue.baseline_config(job)) for job in selected]
    train_queue.write(ROOT / "study-plan.json", {
        "step_budget": STEPS, "independent_samples_per_no_eos": INDEPENDENT_SAMPLES,
        "test_inputs": str(INPUTS), "test_digest": train_queue.file_hash(INPUTS), "arms": arms,
    })


def launch(initial, later):
    with (ROOT / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        preflight(initial + later)
        available = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
        ).splitlines()
        lanes = []
        lane_root = PROJECT / "runs/recovery_gpu_lanes_20261201"
        for line in available:
            device, memory, usage = map(int, line.split(","))
            if memory >= 1024 or usage >= 5:
                continue
            ownership = (lane_root / f"gpu-{device}.lock").open("a")
            try:
                fcntl.flock(ownership, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                ownership.close()
                continue
            lanes.append((device, ownership))
        if len(lanes) != 8:
            raise RuntimeError(f"Expected eight free, unlocked H20 cards, found {len(lanes)}")

        pending = queue.Queue()
        for job in initial + later:
            pending.put(("eval" if job.get("frozen") else "train", job))
        failures = []
        (ROOT / "logs").mkdir(exist_ok=True)

        def work(gpu):
            env = os.environ | {"CUDA_VISIBLE_DEVICES": str(gpu), "OMP_NUM_THREADS": "1",
                                "OPENBLAS_NUM_THREADS": "1"}
            while (task := pending.get()) is not None:
                stage, job = task
                arm = job["name"]
                try:
                    for attempt in (1, 2):
                        print(f"GPU {gpu} {stage} {arm} attempt {attempt}", flush=True)
                        with (ROOT / "logs" / f"{arm}.{stage}.log").open("ab") as log:
                            process = subprocess.run(
                                [sys.executable, "-u", __file__, "--stage", stage, "--arm", arm],
                                env=env, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT,
                            )
                        if process.returncode == 0:
                            if stage == "train":
                                pending.put(("eval", job))
                            print(f"GPU {gpu} finished {stage} {arm}", flush=True)
                            break
                        time.sleep(5)
                    else:
                        failures.append(f"{arm}:{stage}")
                        print(f"GPU {gpu} failed {stage} {arm}", flush=True)
                finally:
                    pending.task_done()

        threads = [threading.Thread(target=work, args=(gpu,)) for gpu, _ in lanes]
        for thread in threads:
            thread.start()
        pending.join()
        for _ in threads:
            pending.put(None)
        for thread in threads:
            thread.join()
        for _, ownership in lanes:
            ownership.close()
        train_queue.write(ROOT / "study-finished.json", {
            "state": "failed" if failures else "completed", "failures": failures,
        })
        if failures:
            raise SystemExit(1)


def main():
    initial, later = list(jobs()), list(controls())
    selected = initial + later
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--launch", action="store_true")
    action.add_argument("--stage", choices=("train", "eval"))
    parser.add_argument("--arm", choices=[job["name"] for job in selected])
    args = parser.parse_args()
    configure(selected)
    if args.launch:
        launch(initial, sorted(later, key=lambda job: bool(job.get("frozen"))))
        return
    job = next(job for job in selected if job["name"] == args.arm)
    if args.stage == "train":
        train_queue.train(job, float("inf"), resume=True)
    else:
        evaluate(job)


if __name__ == "__main__":
    main()
