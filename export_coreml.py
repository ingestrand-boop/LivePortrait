# coding: utf-8
"""
Convert LivePortrait's per-frame models to Core ML (.mlpackage), so they can run on the
Apple GPU and Neural Engine instead of PyTorch MPS.

    python export_coreml.py

Writes to pretrained_weights/coreml/:
    warping_module_fp16.mlpackage   feature volume + keypoints -> 256x64x64 feature map
    warping_module_fp32.mlpackage   same, in float32 (slower, more exact)
    spade_generator_fp16.mlpackage  feature map -> 512x512 image

Conversion works on macOS and Linux (coremltools 8 or 9, best with torch 2.7).
Running the models needs macOS 13 or newer.
"""

import argparse
import os
import os.path as osp

os.environ["LP_GRID_SAMPLE_3D"] = "custom"  # gather-based grid_sample that Core ML can express
os.environ.setdefault("LP_CONV3D", "2d")  # 3D convs as 2D convs: much faster in Core ML, and fixes fp16 on the Neural Engine

import numpy as np
import torch
import yaml

from src.config.inference_config import InferenceConfig
from src.utils.helper import load_model


class WarpOnly(torch.nn.Module):
    def __init__(self, warping_module):
        super().__init__()
        self.w = warping_module

    def forward(self, feature_3d, kp_source, kp_driving):
        return self.w(feature_3d, kp_driving=kp_driving, kp_source=kp_source)["out"]


class SpadeOnly(torch.nn.Module):
    def __init__(self, spade):
        super().__init__()
        self.g = spade

    def forward(self, feature):
        return self.g(feature=feature)


def convert(module, example_inputs, input_names, output_name, out_path, precision):
    import coremltools as ct

    module.eval()
    with torch.no_grad():
        traced = torch.jit.trace(module, example_inputs, check_trace=False)
        ref = module(*example_inputs).numpy()
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name=n, shape=x.shape, dtype=np.float32) for n, x in zip(input_names, example_inputs)],
        outputs=[ct.TensorType(name=output_name, dtype=np.float32)],
        convert_to="mlprogram",
        compute_precision=precision,
        compute_units=ct.ComputeUnit.ALL,
        minimum_deployment_target=ct.target.macOS13,
    )
    mlmodel.short_description = f"LivePortrait {osp.basename(out_path)}"
    mlmodel.save(out_path)
    print(f"saved {out_path}")

    # Check the result where Core ML can run (macOS only).
    try:
        pred = mlmodel.predict({n: x.numpy() for n, x in zip(input_names, example_inputs)})[output_name]
        err = float(np.abs(pred - ref).max())
        print(f"  max difference from PyTorch: {err:.4f}")
    except Exception as e:
        print(f"  (could not run Core ML here to check the output: {type(e).__name__})")


def main():
    import coremltools as ct

    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="pretrained_weights/coreml")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    cfg = InferenceConfig()
    model_config = yaml.load(open(cfg.models_config, "r"), Loader=yaml.SafeLoader)
    W = load_model(cfg.checkpoint_W, model_config, "cpu", "warping_module")
    G = load_model(cfg.checkpoint_G, model_config, "cpu", "spade_generator")

    torch.manual_seed(0)
    feature_3d = torch.randn(1, 32, 16, 64, 64) * 0.5
    kp_source = torch.rand(1, 21, 3) * 1.2 - 0.6
    kp_driving = kp_source + 0.02 * torch.randn(1, 21, 3)
    warp = WarpOnly(W)
    with torch.no_grad():
        feature_2d = warp(feature_3d, kp_source, kp_driving)

    for name, precision in [("fp16", ct.precision.FLOAT16), ("fp32", ct.precision.FLOAT32)]:
        convert(warp, (feature_3d, kp_source, kp_driving), ["feature_3d", "kp_source", "kp_driving"], "out",
                osp.join(args.out_dir, f"warping_module_{name}.mlpackage"), precision)
    convert(SpadeOnly(G), (feature_2d,), ["feature"], "image",
            osp.join(args.out_dir, "spade_generator_fp16.mlpackage"), ct.precision.FLOAT16)


if __name__ == "__main__":
    main()
