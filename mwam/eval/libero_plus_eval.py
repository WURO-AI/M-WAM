"""LIBERO-Plus evaluation (run inside an environment where LIBERO-Plus replaces LIBERO).

Every perturbed task is rolled out once from its first initial state, as in the
official protocol. Camera, robot-state, lighting, background, layout and language
perturbations live in the simulator / task definition and are seen by our renderer
directly; sensor-noise perturbations, which LIBERO-Plus applies to the returned
agentview image, are re-applied here to our rendered agentview image.

LIBERO_CONFIG_PATH=~/.libero_plus python -m mwam.eval.libero_plus_eval --ckpt ... --suite libero_goal \
    --shard 0 --num-shards 8 --out results_plus/
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from ..data.libero_views import CAMERAS
from ..data.normalize import Normalizer
from ..data.text import normalize_instruction
from ..envs.libero import make_env
from ..envs.mujoco_render import SceneRenderer
from .libero_eval import MAX_STEPS, instruction_features, run_episode
from .policy import MWAMPolicy, PolicyConfig, load_model


def noise_fn(level: int):
    """The LIBERO-Plus image corruption for a given noise code (0 = none)."""
    if level == 0:
        return None
    from PIL import Image
    from libero.libero.envs import env_wrapper as W

    def corrupt(rgb: np.ndarray) -> np.ndarray:
        img = Image.fromarray(np.ascontiguousarray(rgb[::-1]))  # LIBERO-Plus operates on robosuite's image layout
        if level <= 10:
            out = W.motion_blur(img, severity=level)
        elif level <= 20:
            out = W.gaussian_blur(img, severity=level - 10)
        elif level <= 30:
            out = W.zoom_blur(img, severity=level - 20)
        elif level <= 40:
            out = W.fog(img, severity=level - 30)
        else:
            out = W.glass_blur(img, severity=level - 40)
        return np.ascontiguousarray(np.asarray(out).astype(np.uint8)[::-1])

    return corrupt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--normalization", required=True)
    ap.add_argument("--gemma", default=None, help="Gemma-2 path (instructions missing from --text-cache are encoded)")
    ap.add_argument("--text-cache", default=None, help="precomputed instruction features (mwam.data.text)")
    ap.add_argument("--fp32", action="store_true", help="keep fp32 weights (default: bf16 weights)")
    ap.add_argument("--suite", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--ids", type=int, nargs="*", default=None, help="explicit task indices (overrides sharding)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--shift", type=float, default=5.0)
    ap.add_argument("--replan-steps", type=int, default=10)
    ap.add_argument("--wait-steps", type=int, default=30)
    ap.add_argument("--seg", default=None)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    from libero.libero import benchmark, get_libero_path

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, train_cfg = load_model(args.ckpt, dtype=torch.float32 if args.fp32 else torch.bfloat16)
    norm = Normalizer.load(args.normalization)
    seg_views = tuple(train_cfg["data"].get("seg_views", ["agentview"])) if args.seg else ()
    policy = MWAMPolicy(model, norm, PolicyConfig(args.steps, args.shift, seg_views), seed=args.seed)
    tracker = None
    if args.seg:
        from ..seg.tracker import InstanceTracker
        tracker = InstanceTracker(**json.loads(Path(args.seg).read_text()))

    suite = benchmark.get_benchmark_dict()[args.suite]()
    classes = json.loads((Path(get_libero_path("benchmark_root")) / "benchmark" / "task_classification.json").read_text())
    category = {c["id"] - 1: (c["category"], c["difficulty_level"]) for c in classes[args.suite]}
    ids = args.ids if args.ids else [i for i in range(suite.n_tasks) if i % args.num_shards == args.shard]
    feats = dict(zip(ids, instruction_features([normalize_instruction(suite.get_task(i).language) for i in ids],
                                                args.text_cache, args.gemma)))

    res_path = out / f"{args.suite}_shard{args.shard:02d}.jsonl"
    done = {json.loads(l)["task_id"] for l in res_path.read_text().splitlines()} if res_path.exists() else set()
    _load = torch.load
    for i in ids:
        if i in done:
            continue
        task = suite.get_task(i)
        torch.load = lambda *a, **k: _load(*a, **{**k, "weights_only": False})  # official pickled init states
        try:
            init = suite.get_task_init_states(i)[0]
        finally:
            torch.load = _load
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        H = W = model.cfg.image_size[1]
        t0 = time.time()
        env = make_env(bddl, H, W)
        noise = int(getattr(env, "noise", 0))
        env.noise = 0  # robosuite camera observations are off; the corruption is applied to our render below
        env.seed(args.seed)
        renderer = SceneRenderer(env.env.sim, list(CAMERAS), H, W)
        ok, n = run_episode(env, init, feats[i], policy, renderer, tracker, MAX_STEPS[args.suite], args.wait_steps,
                            args.replan_steps, True, None, corrupt=noise_fn(noise))
        env.close()
        cat, diff = category.get(i, ("unknown", -1))
        rec = {"task_id": i, "name": task.name, "category": cat, "difficulty": diff, "noise": noise, "success": ok, "steps": n,
               "seconds": round(time.time() - t0, 1)}
        with open(res_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
