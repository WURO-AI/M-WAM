"""Run evaluation jobs in parallel over GPUs that may be shared with other work.

A job starts on a GPU only when that GPU has ``min_free_gb`` free, at most ``procs_per_gpu`` jobs share a
GPU, and starts on one GPU are ``stagger`` seconds apart so the previous job has claimed its memory. A job
whose results are incomplete when its process ends (crash, out of memory) is queued again; jobs resume
from their own result files, so a retry only runs what is missing.
"""

import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass
class Job:
    key: str
    cmd: list[str]
    log: Path
    done: Callable[[], bool]  # True once the job's results are complete
    attempts: int = 0


def free_mib(gpu: str) -> int:
    out = subprocess.run(["nvidia-smi", "-i", gpu, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True)
    try:
        return int(out.stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
        return 0


def gpu_env(gpu: str) -> dict:
    return dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, MUJOCO_EGL_DEVICE_ID=gpu, MUJOCO_GL="egl",
                PYOPENGL_PLATFORM="egl", TQDM_DISABLE="1", TOKENIZERS_PARALLELISM="false")


def run_jobs(jobs: list[Job], gpus: list[str], procs_per_gpu: int, min_free_gb: float = 12.0,
             stagger: float = 60.0, retries: int = 3, poll: float = 10.0) -> list[str]:
    """Run every unfinished job; returns the keys of jobs still incomplete after ``retries`` retries."""
    pending = [j for j in jobs if not j.done()]
    running: list[tuple[Job, subprocess.Popen, str]] = []
    last_start = {g: 0.0 for g in gpus}
    failed: list[str] = []
    while pending or running:
        for g in gpus:
            if not pending:
                break
            if sum(x == g for _, _, x in running) >= procs_per_gpu or time.time() - last_start[g] < stagger:
                continue
            if free_mib(g) < min_free_gb * 1024:
                continue
            job = pending.pop(0)
            job.attempts += 1
            with open(job.log, "a") as log:
                p = subprocess.Popen(job.cmd, env=gpu_env(g), stdout=log, stderr=subprocess.STDOUT)
            running.append((job, p, g))
            last_start[g] = time.time()
        time.sleep(poll)
        still = []
        for job, p, g in running:
            if p.poll() is None:
                still.append((job, p, g))
            elif not job.done():
                if job.attempts <= retries:
                    print(f"{job.key}: incomplete after attempt {job.attempts} (exit {p.returncode}), queued again", flush=True)
                    pending.append(job)
                else:
                    failed.append(job.key)
        running = still
    if failed:
        print(f"incomplete jobs: {failed}", flush=True)
    return failed
