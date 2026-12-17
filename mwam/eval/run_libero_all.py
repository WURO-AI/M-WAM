"""Run LIBERO evaluation of one checkpoint over several suites in parallel and aggregate.

python -m mwam.eval.run_libero_all --ckpt runs/libero/ema/step_0050000 --out results/step50k \
    --gpus 4,5 --procs-per-gpu 4 --trials 50 -- --normalization ... --gemma ... --seg configs/seg_tracker.json
Extra arguments after ``--`` are passed to :mod:`mwam.eval.libero_eval`.
"""

import argparse
import json
import sys
from pathlib import Path

from .launch import Job, run_jobs

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--suites", nargs="+", default=SUITES)
    ap.add_argument("--tasks", type=int, nargs="*", default=list(range(10)))
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--procs-per-gpu", type=int, default=3)
    ap.add_argument("--min-free-gb", type=float, default=12.0, help="start a job only on a GPU with this much free memory")
    ap.add_argument("extra", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    extra = [a for a in args.extra if a != "--"]
    args.out.mkdir(parents=True, exist_ok=True)
    # a task is done once its result file exists; finished tasks are skipped, failed ones retried
    jobs = []
    for suite in args.suites:
        for task in args.tasks:
            out = args.out / f"{suite}_task{task:02d}"
            cmd = [sys.executable, "-m", "mwam.eval.libero_eval", "--ckpt", args.ckpt, "--suite", suite,
                   "--tasks", str(task), "--trials", str(args.trials), "--out", str(out), *extra]
            jobs.append(Job(f"{suite}_task{task:02d}", cmd, args.out / f"{suite}_task{task:02d}.log",
                            lambda f=out / f"{suite}_results.json": f.exists()))
    failed = run_jobs(jobs, args.gpus.split(","), args.procs_per_gpu, args.min_free_gb)
    summary = {}
    for suite in args.suites:
        rates = []
        for t in args.tasks:
            f = args.out / f"{suite}_task{t:02d}" / f"{suite}_results.json"
            if f.exists():
                r = json.loads(f.read_text())
                rates += [v["success"] for v in r["tasks"].values()]
        summary[suite] = {"mean": sum(rates) / len(rates) if rates else None, "tasks_done": len(rates)}
    vals = [v["mean"] for v in summary.values() if v["mean"] is not None]
    summary["average"] = sum(vals) / len(vals) if vals else None
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
