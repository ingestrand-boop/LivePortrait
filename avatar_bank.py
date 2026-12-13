# coding: utf-8
"""
Build an image bank of one portrait for the LivePortrait avatar mode.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python avatar_bank.py -s jennifer/jennifer.jpg -o avatar_modus/bank

LivePortrait renders the portrait once in every combination of mouth shape, eye
state and small head pose (with LivePortrait's own retargeting controls), pasted
back into the full picture. At runtime the avatar only picks and shows these
pictures, so it runs at full frame rate without a GPU, torch or LivePortrait.

Writes <out>/*.jpg and <out>/bank.json.
"""

import argparse
import json
import os
import os.path as osp
import time

import cv2
import numpy as np
import torch

from src.config.argument_config import ArgumentConfig
from src.config.crop_config import CropConfig
from src.config.inference_config import InferenceConfig
from src.gradio_pipeline import GradioPipeline
from src.utils.crop import paste_back

# Mouth states: name -> (shape, level 0-1, controls). Controls are the sliders of the
# web UI's retargeting tab: l1 = pursing, l2 = grin, l3 = lip close <-> open, smile.
MOUTHS = {
    "lukket":  ("lukket", 0.0, {}),
    "smil":    ("smil", 0.0, {"smile": 0.4}),
    "a1":      ("a", 0.2, {"l3": 25}),
    "a2":      ("a", 0.4, {"l3": 50}),
    "a3":      ("a", 0.6, {"l3": 75}),
    "a4":      ("a", 0.8, {"l3": 100}),
    "a5":      ("a", 1.0, {"l3": 120}),
    "o1":      ("o", 0.3, {"l1": 12, "l3": 30}),
    "o2":      ("o", 0.6, {"l1": 12, "l3": 55}),
    "o3":      ("o", 0.9, {"l1": 12, "l3": 80}),
    "e1":      ("e", 0.3, {"l2": 5, "l3": 25}),
    "e2":      ("e", 0.6, {"l2": 5, "l3": 50}),
    "e3":      ("e", 0.9, {"l2": 5, "l3": 75}),
    "u":       ("u", 0.1, {"l1": 12}),
}
EYES = {"apne": None, "halv": 0.15, "lukket": 0.0}   # None = the portrait's own eyes
POSES = {"midt": (0, 0, 0), "venstre": (0, -3, -1), "hoyre": (0, 3, 1)}   # pitch, yaw, roll (degrees)


def build(source, out_dir, size, quality, args):
    def part(cls):
        return cls(**{k: v for k, v in args.__dict__.items() if hasattr(cls, k)})

    gp = GradioPipeline(part(InferenceConfig), part(CropConfig), args)
    w = gp.live_portrait_wrapper
    dev = w.device
    eye_src, lip_src = gp.init_retargeting_image(args.scale, 0, 0, source)
    os.makedirs(out_dir, exist_ok=True)
    frames, t0 = [], time.time()
    total = len(POSES) * len(EYES) * len(MOUTHS)

    with torch.no_grad():
        for pose_name, (pitch, yaw, roll) in POSES.items():
            f_s, x_s, R_s, R_d, info, lmk, M_c2o, mask, img_rgb = gp.prepare_retargeting_image(
                source, pitch, yaw, roll, args.scale, flag_do_crop=True)
            f_s, x_s, R_s, R_d = f_s.to(dev), x_s.to(dev), R_s.to(dev), R_d.to(dev)
            x_c_s, scale, t = info["kp"].to(dev), info["scale"].to(dev), info["t"].to(dev)
            R_new = (R_d @ R_s.permute(0, 2, 1)) @ R_s

            for eye_name, eye_ratio in EYES.items():
                eyes_delta = None
                if eye_ratio is not None:
                    ratio = w.calc_combined_eye_ratio([[float(eye_ratio)]], lmk)
                    eyes_delta = w.retarget_eye(x_s, ratio)

                for mouth_name, (shape, level, c) in MOUTHS.items():
                    delta = info["exp"].to(dev).clone()
                    if c.get("smile"):
                        delta = gp.update_delta_new_smile(torch.tensor(c["smile"], device=dev), delta)
                    if c.get("l1"):
                        delta = gp.update_delta_new_lip_variation_one(torch.tensor(c["l1"], device=dev), delta)
                    if c.get("l2"):
                        delta = gp.update_delta_new_lip_variation_two(torch.tensor(c["l2"], device=dev), delta)
                    if c.get("l3"):
                        delta = gp.update_delta_new_lip_variation_three(torch.tensor(c["l3"], device=dev), delta)
                    x_d = scale * (x_c_s @ R_new + delta) + t
                    if eyes_delta is not None:
                        x_d = x_d + eyes_delta
                    x_d = w.stitching(x_s, x_d)
                    out = w.parse_output(w.warp_decode(f_s, x_s, x_d)["out"])[0]
                    full = paste_back(out, M_c2o, img_rgb, mask)
                    full = cv2.resize(full, (size, round(size * full.shape[0] / full.shape[1])), interpolation=cv2.INTER_AREA)
                    name = f"{pose_name}_{eye_name}_{mouth_name}.jpg"
                    cv2.imwrite(osp.join(out_dir, name), full[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
                    frames.append({"file": name, "pose": pose_name, "eyes": eye_name, "mouth": mouth_name,
                                   "shape": shape, "level": level})
                    print(f"{len(frames)}/{total} {name}", flush=True)

    meta = {"source": osp.basename(source), "made": time.strftime("%Y-%m-%d %H:%M"),
            "seconds": round(time.time() - t0), "size": size,
            "poses": list(POSES), "eyes": list(EYES), "mouths": {k: [v[0], v[1]] for k, v in MOUTHS.items()},
            "frames": frames}
    with open(osp.join(out_dir, "bank.json"), "w") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    print(f"Ferdig: {len(frames)} bilder på {meta['seconds']} s i {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--source", default="jennifer/jennifer.jpg")
    ap.add_argument("-o", "--out", default="avatar_modus/liveportrait-jennifer/bank")
    ap.add_argument("--size", type=int, default=1024, help="width of the stored pictures")
    ap.add_argument("--quality", type=int, default=92, help="JPEG quality")
    ap.add_argument("--scale", type=float, default=2.5, help="crop scale around the face")
    a = ap.parse_args()
    args = ArgumentConfig()
    args.flag_use_coreml, args.coreml_warping_precision, args.coreml_compute_units = True, "fp32", "CPU_AND_GPU"
    if not osp.isdir("pretrained_weights/coreml/warping_module_fp32.mlpackage"):
        args.flag_use_coreml = False
    build(a.source, a.out, a.size, a.quality, args)


if __name__ == "__main__":
    main()
