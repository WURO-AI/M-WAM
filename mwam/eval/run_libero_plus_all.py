"""Run the full LIBERO-Plus evaluation of one checkpoint in parallel and aggregate by perturbation dimension.

PYTHONPATH=<LIBERO-plus> LIBERO_CONFIG_PATH=~/.libero_plus python -m mwam.eval.run_libero_plus_all \
    --ckpt runs/libero/ema/step_0050000 --out results_plus/step50k --gpus 0,1,2,3 --procs-per-gpu 5 \
    -- --normalization ... --text-cache ... --seg configs/seg_tracker.json

Each suite is split into ``--shards-per-suite`` jobs; a job appends one line per episode to
``<out>/<suite>_shardNN.jsonl`` and skips episodes already there, so a stopped run resumes where it
left off. ``--summarize`` only aggregates what is on disk (usable while the run is in progress).

``--per-cell N`` evaluates a fixed stratified subset instead: N tasks drawn (with ``--subset-seed``) from
every (suite, perturbation dimension) cell of LIBERO-Plus' task classification, 4 x 7 x N tasks in total.
The same seed gives the same subset for every checkpoint; it is written to ``<out>/subset.json``.
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from .launch import Job, run_jobs

SUITES = ["libero_10", "libero_goal", "libero_object", "libero_spatial"]  # longest episodes first
DIMENSIONS = ["Camera Viewpoints", "Robot Initial States", "Language Instructions", "Light Conditions",
              "Background Textures", "Sensor Noise", "Objects Layout"]


def task_categories(suites: list[str]) -> dict[str, dict[int, str]]:
    """Perturbation dimension of every task (0-based index) of each suite, from LIBERO-Plus' classification."""
    from libero.libero import get_libero_path

    classes = json.loads((Path(get_libero_path("benchmark_root")) / "benchmark" / "task_classification.json").read_text())
    return {s: {c["id"] - 1: c["category"] for c in classes[s]} for s in suites}


def stratified_subset(suites: list[str], per_cell: int, seed: int) -> dict[str, list[int]]:
    """Fixed task indices (0-based) per suite: ``per_cell`` from each perturbation dimension."""
    subset = {}
    for suite, cat in task_categories(suites).items():
        cells = defaultdict(list)
        for i, c in cat.items():
            cells[c].append(i)
        rng = random.Random(f"{seed}/{suite}")
        subset[suite] = sorted(i for d in DIMENSIONS for i in rng.sample(sorted(cells[d]), min(per_cell, len(cells[d]))))
    return subset


def finished_ids(path: Path) -> set[int]:
    return {json.loads(l)["task_id"] for l in path.read_text().splitlines()} if path.exists() else set()


def summarize(out: Path) -> dict:
    by_suite, by_dim, by_suite_dim = defaultdict(list), defaultdict(list), defaultdict(list)
    for f in sorted(out.glob("*_shard*.jsonl")):
        suite = f.name.rsplit("_shard", 1)[0]
        for line in f.read_text().splitlines():
            r = json.loads(line)
            ok = float(r["success"])
            by_suite[suite].append(ok)
            by_dim[r["category"]].append(ok)
            by_suite_dim[(suite, r["category"])].append(ok)
    mean = lambda v: round(100 * sum(v) / len(v), 1) if v else None
    every = [x for v in by_suite.values() for x in v]
    return {
        "episodes": len(every),
        "total": mean(every),
        "by_dimension": {d: {"success": mean(by_dim[d]), "n": len(by_dim[d])} for d in DIMENSIONS if by_dim[d]},
        "by_suite": {s: {"success": mean(by_suite[s]), "n": len(by_suite[s])} for s in SUITES if by_suite[s]},
        "by_suite_dimension": {f"{s}/{d}": {"success": mean(v), "n": len(v)} for (s, d), v in sorted(by_suite_dim.items())},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--suites", nargs="+", default=SUITES)
    ap.add_argument("--shards-per-suite", type=int, default=40)
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--procs-per-gpu", type=int, default=5)
    ap.add_argument("--per-cell", type=int, default=None, help="evaluate a stratified subset: N tasks per (suite, dimension)")
    ap.add_argument("--subset-seed", type=int, default=0)
    ap.add_argument("--min-free-gb", type=float, default=12.0, help="start a job only on a GPU with this much free memory")
    ap.add_argument("--summarize", action="store_true", help="only aggregate existing results")
    ap.add_argument("extra", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.summarize:
        extra = [a for a in args.extra if a != "--"]
        n = args.shards_per_suite
        subset = None
        if args.per_cell:
            subset = stratified_subset(args.suites, args.per_cell, args.subset_seed)
            (args.out / "subset.json").write_text(json.dumps({"per_cell": args.per_cell, "seed": args.subset_seed,
                                                              "tasks": subset}))
        tasks = subset if subset is not None else {s: sorted(c) for s, c in task_categories(args.suites).items()}
        jobs = []
        for k in range(n):
            for suite in args.suites:
                ids = tasks[suite][k::n]
                if not ids:
                    continue
                res = args.out / f"{suite}_shard{k:02d}.jsonl"
                cmd = [sys.executable, "-m", "mwam.eval.libero_plus_eval", "--ckpt", args.ckpt, "--suite", suite,
                       "--shard", str(k), "--num-shards", str(n), "--out", str(args.out), *extra,
                       "--ids", *map(str, ids)]
                jobs.append(Job(f"{suite}_shard{k:02d}", cmd, args.out / f"{suite}_shard{k:02d}.log",
                                lambda res=res, ids=ids: set(ids) <= finished_ids(res)))
        failed = run_jobs(jobs, args.gpus.split(","), args.procs_per_gpu, args.min_free_gb)
    summary = summarize(args.out)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    if not args.summarize and failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
