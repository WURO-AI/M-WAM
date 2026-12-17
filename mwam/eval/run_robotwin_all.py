"""RoboTwin 2.0 evaluation of one checkpoint (Fast-WAM protocol): every task under the Clean
(``demo_clean``) and Randomized (``demo_randomized``) conditions, 100 episodes each with RoboTwin's
own seeds (``seed 0``), "unseen" instructions and task-specific success checks, run with
RoboTwin's ``script/eval_policy.py`` (through :mod:`mwam.eval.robotwin_eval`) and the policy in
:mod:`mwam.eval.robotwin_policy`.

Run inside the RoboTwin environment; ``<RoboTwin>/policy/mwam_policy`` must link to
``mwam/eval/robotwin_policy``::

    python -m mwam.eval.run_robotwin_all --robotwin <RoboTwin> --ckpt <run>/ema/<tag> --out results/rt \
        --gpus 0,1,2,3 --procs-per-gpu 3 -- --normalization ... --gemma ... --seg configs/seg_tracker.json
    python -m mwam.eval.run_robotwin_all --robotwin <RoboTwin> --out results/rt --summarize

Extra ``--key value`` pairs after ``--`` are passed to the policy (see deploy_policy.yml).
"""

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

from .launch import Job, run_jobs

PHASES = {"clean": "demo_clean", "random": "demo_randomized"}


def tasks_of(robotwin: Path) -> list[str]:
    return sorted(p.stem for p in (robotwin / "envs").glob("*.py") if not p.stem.startswith("_"))


def read_rate(path: Path) -> float | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())["rate"]


def summarize(out: Path, tasks: list[str]) -> dict:
    rates = {t: {ph: read_rate(out / f"{t}_{ph}" / "result.json") for ph in PHASES} for t in tasks}
    summary = {"tasks": rates}
    for ph in PHASES:
        v = [r[ph] for r in rates.values() if r[ph] is not None]
        summary[ph] = {"mean": 100 * sum(v) / len(v) if v else None, "tasks_done": len(v)}
    if all(summary[ph]["mean"] is not None for ph in PHASES):
        summary["average"] = (summary["clean"]["mean"] + summary["random"]["mean"]) / 2
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robotwin", required=True, type=Path)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--phases", nargs="+", default=list(PHASES))
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--procs-per-gpu", type=int, default=3)
    ap.add_argument("--min-free-gb", type=float, default=16.0)
    ap.add_argument("--video", action="store_true", help="save RoboTwin's head-camera videos (eval_result/)")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("extra", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    tasks = args.tasks or tasks_of(args.robotwin)
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.summarize:
        extra = [a for a in args.extra if a != "--"]
        pythonpath = os.pathsep.join([str(Path(__file__).resolve().parents[2]), os.environ.get("PYTHONPATH", "")])
        jobs = []
        for t in tasks:
            for ph in args.phases:
                d = args.out / f"{t}_{ph}"
                inner = [sys.executable, "-m", "mwam.eval.robotwin_eval", "--config", "policy/mwam_policy/deploy_policy.yml",
                         "--episodes", str(args.episodes), "--out", str(d), *(["--video"] if args.video else []),
                         "--overrides", "--task_name", t, "--task_config", PHASES[ph], "--ckpt_setting", Path(args.ckpt).name,
                         "--seed", "0", "--policy_name", "mwam_policy", "--ckpt", str(Path(args.ckpt).resolve()), *extra]
                cmd = ["bash", "-c", f"cd {shlex.quote(str(args.robotwin))} && PYTHONPATH={shlex.quote(pythonpath)} "
                       f"PYTHONWARNINGS=ignore::UserWarning exec {shlex.join(inner)}"]
                jobs.append(Job(f"{t}_{ph}", cmd, args.out / f"{t}_{ph}.log",
                                lambda f=d / "result.json": f.exists()))
        run_jobs(jobs, args.gpus.split(","), args.procs_per_gpu, args.min_free_gb)
    print(json.dumps({k: v for k, v in summarize(args.out, tasks).items() if k != "tasks"}, indent=1))


if __name__ == "__main__":
    main()
