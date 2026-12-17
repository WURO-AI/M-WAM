"""Causal instance segmentation from RGB: Grounding DINO + SAM 2 (paper Sec. 3.3.3).

All instances are segmented with task-agnostic prompts (MoMaps-style): the
first frame is detected with each prompt separately, boxes are merged by NMS,
and SAM 2 then tracks every instance frame by frame using only past frames.
The same code produces training caches and runs online at deployment, so the
policy sees identically produced masks in both settings.

``step(rgb)`` returns ``track_id`` [H, W] uint8: 0 = background, 1..N instances.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
import torchvision


class InstanceTracker:
    def __init__(
        self,
        gdino: str,
        sam2_ckpt: str,
        sam2_cfg: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
        prompts: tuple[str, ...] = ("object.", "robot arm."),
        box_threshold: float = 0.2,
        text_threshold: float = 0.2,
        nms_iou: float = 0.7,
        max_box_area: float = 0.5,
        max_instances: int = 32,
        detect_size: int = 672,
        memory_frames: int = 16,
        device: str = "cuda",
    ):
        from sam2.build_sam import build_sam2_video_predictor
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = device
        self.proc = AutoProcessor.from_pretrained(gdino)
        self.det = AutoModelForZeroShotObjectDetection.from_pretrained(gdino).to(device).eval()
        self.sam = build_sam2_video_predictor(sam2_cfg, sam2_ckpt, device=device)
        self.prompts = tuple(prompts)
        self.box_threshold, self.text_threshold = box_threshold, text_threshold
        self.nms_iou, self.max_box_area, self.max_instances = nms_iou, max_box_area, max_instances
        self.detect_size = detect_size
        self.memory_frames = memory_frames
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)
        self.state = None

    # ------------------------------------------------------------------
    @torch.no_grad()
    def detect(self, rgb: np.ndarray) -> np.ndarray:
        """Boxes [N, 4] (x0, y0, x1, y1) in pixels of ``rgb``."""
        H, W = rgb.shape[:2]
        s = self.detect_size
        img = F.interpolate(torch.from_numpy(rgb).permute(2, 0, 1)[None].float(), size=(s, s), mode="bicubic",
                            align_corners=False).clamp(0, 255).byte()[0].permute(1, 2, 0).numpy()
        boxes, scores = [], []
        for p in self.prompts:
            inp = self.proc(images=img, text=p, return_tensors="pt").to(self.device)
            out = self.det(**inp)
            r = self.proc.post_process_grounded_object_detection(
                out, inp.input_ids, box_threshold=self.box_threshold, text_threshold=self.text_threshold,
                target_sizes=[(s, s)])[0]
            boxes.append(r["boxes"].float().cpu())
            scores.append(r["scores"].float().cpu())
        b, sc = torch.cat(boxes), torch.cat(scores)
        if len(b) == 0:
            return np.zeros((0, 4), np.float32)
        b = b * torch.tensor([W / s, H / s, W / s, H / s])
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) / (H * W)
        keep = area <= self.max_box_area
        b, sc = b[keep], sc[keep]
        keep = torchvision.ops.nms(b, sc, self.nms_iou)[: self.max_instances]
        return b[keep].numpy()

    # ------------------------------------------------------------------
    def _prep(self, rgb: np.ndarray) -> torch.Tensor:
        s = self.sam.image_size
        x = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).float()[None] / 255.0
        x = F.interpolate(x, size=(s, s), mode="bilinear", align_corners=False)[0]
        return (x - self.mean) / self.std

    def _new_state(self, H: int, W: int) -> dict:
        st = {
            "images": [], "num_frames": 0, "offload_video_to_cpu": False, "offload_state_to_cpu": False,
            "video_height": H, "video_width": W, "device": torch.device(self.device),
            "storage_device": torch.device(self.device), "point_inputs_per_obj": {}, "mask_inputs_per_obj": {},
            "cached_features": {}, "constants": {}, "obj_id_to_idx": OrderedDict(), "obj_idx_to_id": OrderedDict(),
            "obj_ids": [], "output_dict_per_obj": {}, "temp_output_dict_per_obj": {}, "frames_tracked_per_obj": {},
        }
        return st

    def reset(self):
        self.state = None
        self.t = 0

    def _dedup(self, obj_ids, masks, iou: float = 0.6, containment: float = 0.85):
        """Remove first-frame instances whose masks duplicate an earlier (higher-score) one."""
        m = masks[:, 0] > 0
        area = m.flatten(1).sum(1).float()
        keep = []
        for i in range(len(obj_ids)):
            dup = False
            for j in keep:
                inter = (m[i] & m[j]).sum().float()
                union = area[i] + area[j] - inter
                if area[i] == 0 or inter / union.clamp(min=1) > iou or inter / torch.minimum(area[i], area[j]).clamp(min=1) > containment:
                    dup = True
                    break
            if not dup:
                keep.append(i)
        for i in range(len(obj_ids)):
            if i not in keep:
                self.sam.remove_object(self.state, obj_ids[i], need_output=False)
        return [obj_ids[i] for i in keep], masks[keep]

    def _prune(self):
        """Drop memories that the tracker can no longer attend to (keeps the prompted frame)."""
        old = self.t - self.memory_frames
        if old <= 0:
            return
        for out in self.state["output_dict_per_obj"].values():
            out["non_cond_frame_outputs"].pop(old, None)
        if old < len(self.state["images"]):
            self.state["images"][old] = None

    @torch.no_grad()
    def step(self, rgb: np.ndarray) -> np.ndarray:
        H, W = rgb.shape[:2]
        if self.state is None:
            self.state = self._new_state(H, W)
            self.t = 0
            self.boxes = self.detect(rgb)
        st = self.state
        st["images"].append(self._prep(rgb))
        st["num_frames"] = len(st["images"])
        track = np.zeros((H, W), np.uint8)
        if len(self.boxes) == 0:
            self.t += 1
            return track
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if self.t == 0:
                for i, b in enumerate(self.boxes):
                    self.sam.add_new_points_or_box(st, frame_idx=0, obj_id=i + 1, box=b)
            frame_out = None
            for frame_idx, obj_ids, masks in self.sam.propagate_in_video(st, start_frame_idx=self.t, max_frame_num_to_track=0):
                frame_out = (obj_ids, masks)
        obj_ids, masks = frame_out
        if self.t == 0:
            obj_ids, masks = self._dedup(obj_ids, masks)
        logits = masks[:, 0].float()  # [N, H, W]
        best = logits.argmax(0)
        fg = logits.max(0).values > 0
        ids = torch.as_tensor(obj_ids, device=logits.device)[best]
        track = torch.where(fg, ids, torch.zeros_like(ids)).to(torch.uint8).cpu().numpy()
        self.t += 1
        self._prune()
        return track
