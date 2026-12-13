# coding: utf-8
"""
Measure how fast LivePortrait renders frames on this machine, and which settings help.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python benchmark_speed.py
    python benchmark_speed.py --device cpu --iters 3

For every combination of settings it times the per-frame work (warping module +
SPADE generator), reports frames per second, and compares the image with the
reference (PyTorch grid_sample, float32, batch 1) so a faster setting that
changes the result is easy to spot. PyTorch ops that fall back to the CPU on
Apple Silicon are listed at the end.
"""

import argparse
import os
import os.path as osp
import platform
import time
import warnings

import cv2
import numpy as np
import torch
import yaml

from src.config.inference_config import InferenceConfig
from src.utils.helper import load_model
from src.modules import grid_sample_3d as gs


def pick_device(name):
    if name != "auto":
        return name
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize()


def psnr(a, b):
    mse = float(((a - b) ** 2).mean())
    return 99.0 if mse == 0 else 10 * np.log10(1.0 / mse)


def flags_for(label, device):
    """Translate a benchmark row label into inference.py flags."""
    if label.startswith("Core ML"):
        prec = label.split("warping=")[1].split()[0]
        units = label.split("enheter=")[1].split()[0]
        return f"--flag_use_coreml --coreml_warping_precision {prec} --coreml_compute_units {units}"
    flags = []
    if "float16" in label:
        flags.append("--flag_mps_half" if device == "mps" else "(float16 er standard på CUDA)")
    if "grid_sample=torch" in label and device == "mps":
        flags.append("(sett LP_GRID_SAMPLE_3D=torch før kommandoen)")
    if "batch=" in label and "batch=1" not in label:
        flags.append("(batch brukes ikke av inference.py ennå)")
    return " ".join(flags) if flags else "(ingen ekstra valg trengs)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    ap.add_argument("--iters", type=int, default=10, help="timed frames per setting")
    ap.add_argument("--batch", type=int, nargs="+", default=[1], help="batch sizes to try (inference.py uses 1)")
    ap.add_argument("--source", default="assets/examples/source/s9.jpg")
    args = ap.parse_args()

    device = pick_device(args.device)
    cfg = InferenceConfig()
    model_config = yaml.load(open(cfg.models_config, "r"), Loader=yaml.SafeLoader)
    print(f"torch {torch.__version__}, device: {device}")

    fallback_ops = set()
    warnings.simplefilter("always")
    orig_showwarning = warnings.showwarning

    def capture(message, category, filename, lineno, file=None, line=None):
        text = str(message)
        if "fall back to run on the CPU" in text or "not currently supported on the MPS backend" in text:
            fallback_ops.add(text.split("'")[1] if "'" in text else text[:80])
        else:
            orig_showwarning(message, category, filename, lineno, file, line)
    warnings.showwarning = capture

    F_net = load_model(cfg.checkpoint_F, model_config, device, "appearance_feature_extractor")
    M_net = load_model(cfg.checkpoint_M, model_config, device, "motion_extractor")
    W32 = load_model(cfg.checkpoint_W, model_config, device, "warping_module")
    G32 = load_model(cfg.checkpoint_G, model_config, device, "spade_generator")

    # Real inputs from a source image: a centre crop is enough for timing.
    img = cv2.imread(args.source)[..., ::-1]
    s = min(img.shape[:2])
    y0, x0 = (img.shape[0] - s) // 2, (img.shape[1] - s) // 2
    img = cv2.resize(np.ascontiguousarray(img[y0:y0 + s, x0:x0 + s]), (256, 256))
    x = torch.from_numpy(img.astype(np.float32) / 255.).permute(2, 0, 1)[None].to(device)
    with torch.no_grad():
        f_s = F_net(x)
        kp = M_net(x)["kp"].reshape(1, -1, 3)
    torch.manual_seed(0)
    kp_d = kp + 0.02 * torch.randn_like(kp)  # a slightly different expression/pose

    W16 = G16 = None

    def get_models(half):
        nonlocal W16, G16
        if not half:
            return W32, G32
        if W16 is None:
            W16 = load_model(cfg.checkpoint_W, model_config, device, "warping_module").half()
            G16 = load_model(cfg.checkpoint_G, model_config, device, "spade_generator").half()
        return W16, G16

    def render(half, batch):
        W, G = get_models(half)
        dt = torch.float16 if half else torch.float32
        fs = f_s.to(dt).expand(batch, -1, -1, -1, -1).contiguous()
        ks = kp.to(dt).expand(batch, -1, -1).contiguous()
        kd = kp_d.to(dt).expand(batch, -1, -1).contiguous()
        with torch.no_grad():
            out = W(fs, kp_source=ks, kp_driving=kd)["out"]
            return G(feature=out)[:1].float()

    settings = []
    for grid in ["torch", "custom"]:
        for half in [False, True]:
            for b in args.batch:
                settings.append((grid, half, b))

    reference = None
    rows = []
    for grid, half, b in settings:
        os.environ["LP_GRID_SAMPLE_3D"] = grid
        label = f"grid_sample={grid:6s} {'float16' if half else 'float32'} batch={b}"
        try:
            render(half, b); sync(device)  # warm-up
            n_calls = max(1, args.iters // b)
            t = time.perf_counter()
            for _ in range(n_calls):
                out = render(half, b)
            sync(device)
            ms_per_frame = (time.perf_counter() - t) * 1000 / (n_calls * b)
            img_out = out.clamp(0, 1).cpu().numpy()
            if reference is None:
                reference = img_out
            q = psnr(reference, img_out)
            nan = bool(np.isnan(img_out).any())
            rows.append((label, ms_per_frame, q, nan))
            print(f"{label}:  {ms_per_frame:7.1f} ms/bilde  {1000 / ms_per_frame:5.1f} fps  "
                  f"kvalitet {q:5.1f} dB{'  NaN!' if nan else ''}", flush=True)
        except Exception as e:  # e.g. float16 not supported on this device
            rows.append((label, None, None, None))
            print(f"{label}:  feilet ({type(e).__name__}: {str(e)[:100]})", flush=True)

    # Core ML (macOS only, after `python export_coreml.py`)
    if platform.system() == "Darwin":
        from src.utils.coreml_runner import CoreMLWarpDecode
        if not osp.exists(osp.join(cfg.coreml_dir, "spade_generator_fp16.mlpackage")):
            print("Core ML: hoppet over. Kjør `python export_coreml.py` først for å teste Core ML.")
        else:
            for prec in ["fp16", "fp32"]:
                for units in ["ALL", "CPU_AND_GPU"]:
                    label = f"Core ML warping={prec} enheter={units}"
                    try:
                        cm = CoreMLWarpDecode(cfg.coreml_dir, prec, units)
                        cm(f_s, kp, kp_d)  # warm-up (first call compiles for the device)
                        t = time.perf_counter()
                        for _ in range(args.iters):
                            out = cm(f_s, kp, kp_d)
                        ms_per_frame = (time.perf_counter() - t) * 1000 / args.iters
                        img_out = out.clamp(0, 1).cpu().numpy()
                        q = psnr(reference, img_out)
                        nan = bool(np.isnan(img_out).any())
                        rows.append((label, ms_per_frame, q, nan))
                        print(f"{label}:  {ms_per_frame:7.1f} ms/bilde  {1000 / ms_per_frame:5.1f} fps  "
                              f"kvalitet {q:5.1f} dB{'  NaN!' if nan else ''}", flush=True)
                    except Exception as e:
                        rows.append((label, None, None, None))
                        print(f"{label}:  feilet ({type(e).__name__}: {str(e)[:100]})", flush=True)

    ok = [r for r in rows if r[1] is not None and not r[3] and r[2] >= 35]
    print("\n=== Oppsummering ===")
    if ok:
        best = min(ok, key=lambda r: r[1])
        base = rows[0][1]
        print(f"Raskeste innstilling med uendret kvalitet: {best[0]}")
        print(f"{best[1]:.1f} ms per bilde = {1000 / best[1]:.1f} fps "
              f"({base / best[1]:.1f}x raskere enn standard)")
        print("Bruk den med inference.py slik:", flags_for(best[0], device))
    print("Kvalitet: 99 dB = identisk, over 40 dB = ikke synlig forskjell.")
    if fallback_ops:
        print("Operasjoner som faller tilbake til CPU:", ", ".join(sorted(fallback_ops)))
    elif device == "mps":
        print("Ingen operasjoner falt tilbake til CPU.")


if __name__ == "__main__":
    main()
