"""Closed-loop LIBERO evaluation of an M-WAM checkpoint.

Each task is rolled out from its fixed benchmark initial states. Inputs are
rendered with the training-time renderer; the agentview segmentation is
tracked online (causally) from the first observation; the policy predicts a
32-step chunk and the first ``replan_steps`` actions are executed.

python -m mwam.eval.libero_eval --ckpt run/step_0100000.pt --suite libero_goal --out results/
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import imageio
import numpy as np
import torch

from ..data.libero_views import CAMERAS
from ..data.normalize import Normalizer
from ..data.text import TextEncoder, normalize_instruction
from ..envs.libero import make_env, proprio_from_obs
from ..envs.mujoco_render import SceneRenderer
from .policy import MWAMPolicy, PolicyConfig, load_model

DUMMY_ACTION = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
MAX_STEPS = {"libero_spatial": 400, "libero_object": 400, "libero_goal": 400, "libero_10": 700}


def instruction_features(instructions: list[str], cache: str | None, gemma: str | None) -> list[torch.Tensor]:
    """Features from the cache where available; the rest are encoded (and the encoder released)."""
    table = dict(torch.load(cache, map_location="cpu", mmap=True)) if cache else {}
    missing = sorted({s for s in instructions if s not in table})
    if missing:
        if gemma is None:
            raise ValueError(f"{len(missing)} instructions are not cached and no --gemma was given")
        enc = TextEncoder(gemma)
        for i in range(0, len(missing), 16):
            for s, f in zip(missing[i:i + 16], enc(missing[i:i + 16]).cpu()):
                table[s] = f
        del enc
        torch.cuda.empty_cache()
    return [table[s] for s in instructions]


def run_episode(env, init_state, instruction_feat, policy: MWAMPolicy, renderer: SceneRenderer, tracker,
                max_steps: int, wait_steps: int, replan_steps: int, binarize_gripper: bool, video: list | None,
                corrupt=None):
    """``corrupt(rgb)`` optionally degrades the agentview image (LIBERO-Plus sensor noise)."""
    env.reset()
    obs = env.set_init_state(init_state)
    renderer.sim = env.env.sim  # a hard reset rebuilds the simulator
    for _ in range(wait_steps):
        obs, _, done, _ = env.step(DUMMY_ACTION)
    if tracker is not None:
        tracker.reset()
    queue: list[np.ndarray] = []
    for t in range(max_steps):
        r = renderer.render()
        if corrupt is not None:
            r["rgb"][CAMERAS.index("agentview")] = corrupt(r["rgb"][CAMERAS.index("agentview")])
        track = tracker.step(r["rgb"][CAMERAS.index("agentview")]) if tracker is not None else None
        if video is not None:
            video.append(np.concatenate(r["rgb"], axis=0))
        if not queue:
            cond = policy.build_condition(r, track)
            chunk = policy.act(cond, instruction_feat, proprio_from_obs(obs))
            queue = list(chunk[:replan_steps])
        a = queue.pop(0).copy()
        if binarize_gripper:
            a[-1] = 1.0 if a[-1] > 0 else -1.0
        obs, _, done, _ = env.step(a)
        if done:
            return True, t + 1
    return False, max_steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--normalization", required=True)
    ap.add_argument("--gemma", default=None, help="Gemma-2 path (instructions missing from --text-cache are encoded)")
    ap.add_argument("--text-cache", default=None, help="precomputed instruction features (mwam.data.text)")
    ap.add_argument("--fp32", action="store_true", help="keep fp32 weights (default: bf16 weights)")
    ap.add_argument("--suite", required=True)
    ap.add_argument("--tasks", type=int, nargs="*", default=None)
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--shift", type=float, default=5.0)
    ap.add_argument("--replan-steps", type=int, default=10)
    ap.add_argument("--wait-steps", type=int, default=30)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--no-binarize-gripper", action="store_true")
    ap.add_argument("--seg", default=None, help="segmentation tracker config json; omit for no segmentation input")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--save-videos", type=int, default=2, help="videos saved per task")
    args = ap.parse_args()

    from libero.libero import benchmark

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
    tasks = args.tasks if args.tasks else list(range(suite.n_tasks))
    feats = instruction_features([normalize_instruction(suite.get_task(t).language) for t in tasks], args.text_cache, args.gemma)
    feats = dict(zip(tasks, feats))
    max_steps = args.max_steps or MAX_STEPS[args.suite]
    results = {}
    for tid in tasks:
        task = suite.get_task(tid)
        from libero.libero import get_libero_path
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        H = W = model.cfg.image_size[1]
        env = make_env(bddl, H, W)
        env.seed(args.seed)
        renderer = SceneRenderer(env.env.sim, list(CAMERAS), H, W)
        feat = feats[tid]
        # official LIBERO init-state files are pickled numpy arrays
        inits = torch.load(os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file),
                           weights_only=False)
        succ = []
        t0 = time.time()
        for k in range(args.trials):
            video = [] if k < args.save_videos else None
            ok, n = run_episode(env, inits[k % len(inits)], feat, policy, renderer, tracker, max_steps,
                                args.wait_steps, args.replan_steps, not args.no_binarize_gripper, video)
            succ.append(ok)
            if video:
                imageio.mimsave(out / f"{args.suite}_task{tid:02d}_trial{k:02d}_{'ok' if ok else 'fail'}.mp4", video, fps=20)
        env.close()
        results[task.name] = {"success": float(np.mean(succ)), "trials": len(succ), "instruction": task.language,
                              "seconds": time.time() - t0}
        print(json.dumps({task.name: results[task.name]}), flush=True)
    summary = {"suite": args.suite, "mean_success": float(np.mean([r["success"] for r in results.values()])),
               "tasks": results, "args": vars(args)}
    (out / f"{args.suite}_results.json").write_text(json.dumps(summary, indent=1))
    print("MEAN", args.suite, summary["mean_success"])


if __name__ == "__main__":
    main()
