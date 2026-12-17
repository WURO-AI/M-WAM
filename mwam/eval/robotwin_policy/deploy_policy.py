"""M-WAM as a RoboTwin 2.0 policy (``get_model`` / ``eval`` / ``reset_model`` for script/eval_policy.py).

At every control step the three cameras are rendered exactly as in the export
(:func:`mwam.envs.robotwin.capture_views`, RGB and depth only), the head-camera instance
segmentation is tracked causally, and when the action queue is empty a 32-step chunk of absolute
joint targets is sampled; its first ``replan_steps`` targets are executed with
``take_action(..., action_type="qpos")``.
"""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from mwam.data.geometry import invert, transform
from mwam.data.normalize import Normalizer, instance_colours
from mwam.data.robotwin_views import CAMERAS, REFERENCE, mosaic, tile_rays
from mwam.data.text import TextEncoder, normalize_instruction
from mwam.eval.policy import MWAMPolicy, PolicyConfig, load_model
from mwam.envs.robotwin import capture_views


class RobotwinPolicy(MWAMPolicy):
    def __init__(self, usr_args: dict):
        dtype = torch.float32 if usr_args.get("fp32") else torch.bfloat16
        model, train_cfg = load_model(usr_args["ckpt"], dtype=dtype)
        norm = Normalizer.load(usr_args["normalization"])
        seg_views = tuple(train_cfg["data"].get("seg_views", [REFERENCE])) if usr_args.get("seg") else ()
        super().__init__(model, norm, PolicyConfig(int(usr_args.get("denoise_steps", 5)),
                                                   float(usr_args.get("shift", 5.0)), seg_views),
                         seed=int(usr_args.get("seed", 0)))
        self.replan = int(usr_args.get("replan_steps", 8))
        self.text_encoder = TextEncoder(usr_args["gemma"])
        self.text_cache: dict[str, torch.Tensor] = {}
        self.tracker = None
        if usr_args.get("seg"):
            from mwam.seg.tracker import InstanceTracker

            # eval_policy.py runs in the RoboTwin checkout: resolve the tracker's relative weight
            # paths (data/weights/...) against the M-WAM checkout instead
            root = Path(__file__).resolve().parents[3]
            cfg = json.loads(Path(usr_args["seg"]).read_text())
            for k in ("gdino", "sam2_ckpt"):
                if k in cfg and not Path(cfg[k]).is_absolute():
                    cfg[k] = str(root / cfg[k])
            self.tracker = InstanceTracker(**cfg)
        self.queue: deque = deque()
        self.timing = {"render": 0.0, "track": 0.0, "model": 0.0, "steps": 0, "calls": 0}

    def text(self, instruction: str) -> torch.Tensor:
        s = normalize_instruction(instruction)
        if s not in self.text_cache:
            self.text_cache[s] = self.text_encoder([s])[0]
        return self.text_cache[s]

    def condition(self, views: dict, track: np.ndarray | None) -> torch.Tensor:
        T_ref_inv = invert(views[REFERENCE]["T_cam"])
        tiles = {}
        for cam in CAMERAS:
            v = views[cam]
            rgb = v["rgb"].astype(np.float32) / 127.5 - 1.0
            rays = tile_rays(v["K"], v["rows"], v["cols"])
            xyz = transform(T_ref_inv, transform(v["T_cam"], rays * v["depth"][..., None])).astype(np.float32)
            if cam in self.cfg.seg_views and track is not None:
                seg = instance_colours(track, self.rng)
            else:
                seg = np.zeros_like(rgb)
            tiles[cam] = np.concatenate([rgb, self.norm.norm("xyz", xyz), seg], axis=-1)
        cond = mosaic(tiles)
        dtype = next(self.model.parameters()).dtype
        return torch.from_numpy(np.ascontiguousarray(cond)).permute(2, 0, 1)[None].to(self.device, dtype)

    def should_request_observation(self) -> bool:
        return False  # inputs are rendered by the policy itself

    def step(self, env):
        t0 = time.time()
        views = capture_views(env, with_seg=False)
        t1 = time.time()
        track = self.tracker.step(views[REFERENCE]["rgb"]) if self.tracker is not None else None
        t2 = time.time()
        if not self.queue:
            qpos = np.asarray(env.robot.get_left_arm_jointState() + env.robot.get_right_arm_jointState(), dtype=np.float32)
            chunk = self.act(self.condition(views, track), self.text(env.get_instruction()), qpos)
            self.queue.extend(chunk[: self.replan])
            self.timing["calls"] += 1
        t3 = time.time()
        self.timing["render"] += t1 - t0
        self.timing["track"] += t2 - t1
        self.timing["model"] += t3 - t2
        self.timing["steps"] += 1
        env.take_action(np.asarray(self.queue.popleft(), dtype=np.float64), action_type="qpos")

    def reset(self):
        if self.timing["steps"]:
            print("policy timing (s): " + json.dumps({k: round(v, 1) for k, v in self.timing.items()}), flush=True)
        self.timing = dict.fromkeys(self.timing, 0)
        self.queue.clear()
        if self.tracker is not None:
            self.tracker.reset()


def encode_obs(observation):
    return observation


def get_model(usr_args):
    return RobotwinPolicy(usr_args)


def eval(TASK_ENV, model, observation):  # noqa: A001 (name required by RoboTwin)
    model.step(TASK_ENV)


def reset_model(model):
    model.reset()
