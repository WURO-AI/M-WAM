"""RoboTwin 2.0's own evaluation (``script/eval_policy.py``) for one task and condition, with three
practical changes that leave the protocol untouched (seeds from ``100000 * (1 + seed)``, the expert
check that skips unsolvable seeds, the instruction type, the per-task step limits, the success checks):

* ``--episodes N`` instead of the hard-coded 100 (for quick checks; the benchmark number uses 100);
* the result is written to ``--out/result.json`` (success count, rate, per-episode outcome and seed);
* no head-camera video unless ``--video``, and, when the policy renders its own inputs
  (``skip_get_obs: true`` in the policy config), no ``get_obs()`` render before every action.

Run from the RoboTwin checkout, with this repository on ``PYTHONPATH``::

    python -m mwam.eval.robotwin_eval --config policy/mwam_policy/deploy_policy.yml --episodes 100 \
        --out results/rt/beat_block_hammer_clean --overrides --task_name beat_block_hammer \
        --task_config demo_clean --ckpt_setting step_0060000 --seed 0 --ckpt ... --normalization ...
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--overrides", nargs=argparse.REMAINDER, default=[])
    a = ap.parse_args()

    for p in ("./", "./policy", "./description/utils", "./script"):
        sys.path.append(p)
    import eval_policy as ep  # RoboTwin's script/eval_policy.py

    sys.argv = [sys.argv[0], "--config", a.config, "--overrides", *a.overrides]
    usr_args = ep.parse_args_and_config()
    skip_get_obs = bool(usr_args.get("skip_get_obs", False))

    episodes = []
    state = {"rollout": False, "seed": None}
    t0 = time.time()

    get_fn = ep.eval_function_decorator

    def eval_function_decorator(policy_name, model_name):
        fn = get_fn(policy_name, model_name)
        if model_name != "reset_model":
            return fn

        def reset(model):  # called right before the policy rollout of an episode
            state["rollout"] = True
            return fn(model)

        return reset

    ep.eval_function_decorator = eval_function_decorator

    run_eval = ep.eval_policy

    def eval_policy(task_name, TASK_ENV, args, model, st_seed, test_num=100, video_size=None, instruction_type=None):
        if not a.video:
            args.pop("eval_video_save_dir", None)
        get_obs, close_env, setup_demo = TASK_ENV.get_obs, TASK_ENV.close_env, TASK_ENV.setup_demo

        def obs():
            return None if (skip_get_obs and state["rollout"]) else get_obs()

        def setup(*x, **k):
            state["seed"] = k.get("seed")
            return setup_demo(*x, **k)

        def close(*x, **k):
            if state["rollout"]:  # end of a policy rollout (not of an expert check)
                episodes.append({"seed": state["seed"], "success": bool(TASK_ENV.eval_success),
                                 "steps": int(TASK_ENV.take_action_cnt), "time": round(time.time() - t0, 1)})
                state["rollout"] = False
                a.out.mkdir(parents=True, exist_ok=True)
                (a.out / "episodes.json").write_text(json.dumps(episodes, indent=1))
            return close_env(*x, **k)

        TASK_ENV.get_obs, TASK_ENV.close_env, TASK_ENV.setup_demo = obs, close, setup
        return run_eval(task_name, TASK_ENV, args, model, st_seed, test_num=a.episodes,
                        video_size=video_size if a.video else None, instruction_type=instruction_type)

    ep.eval_policy = eval_policy
    ep.main(usr_args)

    n, s = len(episodes), sum(e["success"] for e in episodes)
    res = {"task": usr_args["task_name"], "task_config": usr_args["task_config"], "ckpt": usr_args.get("ckpt"),
           "instruction_type": usr_args.get("instruction_type"), "episodes": n, "success": s,
           "rate": s / n if n else None, "seconds": round(time.time() - t0, 1)}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    os.environ.setdefault("PYTHONWARNINGS", "ignore::UserWarning")
    main()
