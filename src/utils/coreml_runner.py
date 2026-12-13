# coding: utf-8

"""
Run LivePortrait's warping module and SPADE generator with Core ML (macOS only).

The .mlpackage files are made once with `python export_coreml.py`.
"""

import os.path as osp
import platform

import numpy as np
import torch

from .rprint import rlog as log
from .timer import Timer


class CoreMLWarpDecode(object):
    def __init__(self, coreml_dir: str, warping_precision: str = "fp16", compute_units: str = "ALL"):
        if platform.system() != "Darwin":
            raise RuntimeError("Core ML models can only run on macOS. Drop --flag_use_coreml.")
        import coremltools as ct

        w_path = osp.join(coreml_dir, f"warping_module_{warping_precision}.mlpackage")
        g_path = osp.join(coreml_dir, "spade_generator_fp16.mlpackage")
        for p in (w_path, g_path):
            if not osp.exists(p):
                raise FileNotFoundError(f"{p} is missing. Run `python export_coreml.py` once to create it.")

        units = getattr(ct.ComputeUnit, compute_units)
        timer = Timer()
        timer.tic()
        self.warping = ct.models.MLModel(w_path, compute_units=units)
        self.spade = ct.models.MLModel(g_path, compute_units=units)
        log(f"Loaded Core ML models ({warping_precision} warping, compute units {compute_units}) in {timer.toc():.1f}s")

    @staticmethod
    def _np(x: torch.Tensor) -> np.ndarray:
        return x.detach().float().cpu().numpy()

    def __call__(self, feature_3d: torch.Tensor, kp_source: torch.Tensor, kp_driving: torch.Tensor) -> torch.Tensor:
        device = feature_3d.device
        outs = []
        for b in range(feature_3d.shape[0]):  # the Core ML models have a fixed batch size of 1
            feat = self.warping.predict({
                "feature_3d": self._np(feature_3d[b:b + 1]),
                "kp_source": self._np(kp_source[b:b + 1]),
                "kp_driving": self._np(kp_driving[b:b + 1]),
            })["out"]
            img = self.spade.predict({"feature": feat})["image"]
            outs.append(torch.from_numpy(np.asarray(img, dtype=np.float32)))
        return torch.cat(outs, dim=0).to(device)
