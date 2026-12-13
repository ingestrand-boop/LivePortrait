"""LivePortrait renderer for the live avatar. Runs in LivePortrait's own Python (.venv).

Started by studio_view.py:
    <lp python> -B lp_worker.py <liveportrait dir> <source image> <request fd> <reply fd> [options json]

Requests (plain Python values, no numpy, so the two Python versions never share numpy pickles):
    ("render", key, {"open": 0-1, "shape": "a"/"o"/"e"/"u", "smile": 0-1, "eyes": None/0-0.4,
                     "pitch": deg, "yaw": deg, "roll": deg})
    ("quit", None, None)
Replies:
    ("ready", None, {"width": w, "height": h, "load_seconds": s, "first": jpeg, "mode": text})
    ("frame", key, {"jpeg": bytes, "ms": time from request to picture})
    ("error", None, "text")

Assembly line (default on Apple Silicon): this process moves the face (pose, mouth, eyes,
stitching) and runs the warping model on the GPU; a second process (the "finisher", same
script with --finisher) runs the SPADE generator on the Neural Engine, pastes the face back
into the portrait and makes the JPEG. GPU and Neural Engine work at the same time on
consecutive pictures, so the renderer accepts the next request while the previous one is
being finished. Measured on M1 Pro: about 215 ms (GPU part) and 110 ms (finisher) per picture,
against 445 ms for one picture done in one go.

Options (from liveportrait.json via studio_view.py):
    "pipeline": true          use the assembly line (falls back to one process if it cannot start)
    "warp_precision": "fp16"  Core ML warping model (fp16 or fp32)
    "spade_units": "CPU_AND_NE"   where the finisher runs SPADE (CPU_AND_NE, CPU_AND_GPU, ALL)
"""
from multiprocessing.connection import Connection
import json
import os
import subprocess
import sys
import threading
import time
import traceback

OUT_WIDTH = 900


# ---------------------------------------------------------------- shared picture finishing

class Paster:
    """Paste the 512 px face back into the portrait, directly at output size, and make a JPEG."""

    def __init__(self, img_rgb, mask, M_c2o, out_width=OUT_WIDTH):
        import cv2
        import numpy as np
        self.cv2, self.np = cv2, np
        s = out_width / img_rgb.shape[1]
        self.size = (out_width, round(img_rgb.shape[0] * s))
        M = np.asarray(M_c2o, np.float64)
        if M.shape == (2, 3):
            M = np.vstack([M, [0, 0, 1]])
        self.M = (np.diag([s, s, 1.0]) @ M)[:2]
        img = cv2.resize(img_rgb, self.size, interpolation=cv2.INTER_AREA).astype(np.float32)
        self.mask = cv2.resize(np.asarray(mask, np.float32), self.size, interpolation=cv2.INTER_AREA)
        if self.mask.ndim == 2:
            self.mask = self.mask[..., None]
        self.background = (1.0 - self.mask) * img

    def state(self):
        return {"M": self.M, "mask": self.mask, "background": self.background, "size": self.size}

    @classmethod
    def from_state(cls, st):
        import cv2
        import numpy as np
        self = cls.__new__(cls)
        self.cv2, self.np = cv2, np
        self.M, self.mask, self.background, self.size = st["M"], st["mask"], st["background"], tuple(st["size"])
        return self

    def crop_from_generator(self, image):
        """SPADE output (1x3xHxW, 0-1) -> HxWx3 uint8 RGB, as LivePortrait's parse_output does."""
        np = self.np
        out = np.asarray(image, np.float32)[0].transpose(1, 2, 0)
        return (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)

    def jpeg(self, crop_rgb, quality=90):
        cv2, np = self.cv2, self.np
        warped = cv2.warpAffine(crop_rgb, self.M, self.size, flags=cv2.INTER_LINEAR)
        full = np.clip(self.mask * warped + self.background, 0, 255).astype(np.uint8)
        ok, buf = cv2.imencode(".jpg", full[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes()


# ---------------------------------------------------------------- finisher process

def finisher_main(req_fd, rep_fd):
    """Second process: SPADE (Neural Engine) + paste + JPEG. Talks only to the main worker."""
    requests = Connection(req_fd, readable=True, writable=False)
    replies = Connection(rep_fd, readable=False, writable=True)
    try:
        init = requests.recv()
        import coremltools as ct
        import numpy as np
        model = ct.models.MLModel(init["spade"], compute_units=getattr(ct.ComputeUnit, init["units"]))
        paster = Paster.from_state(init["paster"])
        shape = tuple(init["feature_shape"])
        model.predict({"feature": np.zeros(shape, np.float32)})  # compile before saying ready
        replies.send(("ready", None, None))
        while True:
            item = requests.recv()
            if item is None:
                break
            key, feature, t0 = item
            feat = np.frombuffer(feature, np.float16).reshape(shape).astype(np.float32)
            crop = paster.crop_from_generator(model.predict({"feature": feat})["image"])
            replies.send(("frame", key, (paster.jpeg(crop), t0)))
    except (EOFError, OSError, KeyboardInterrupt):
        pass
    except Exception:
        try:
            replies.send(("error", None, traceback.format_exc()))
        except OSError:
            pass
    finally:
        sys.stderr.flush()
        os._exit(0)


class Finisher:
    def __init__(self, init):
        req_r, req_w = os.pipe()
        rep_r, rep_w = os.pipe()
        self.process = subprocess.Popen(
            [sys.executable, "-B", os.path.abspath(__file__), "--finisher", str(req_r), str(rep_w)],
            pass_fds=(req_r, rep_w), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        os.close(req_r)
        os.close(rep_w)
        self.requests = Connection(req_w, readable=False, writable=True)
        self.replies = Connection(rep_r, readable=True, writable=False)
        self.requests.send(init)
        kind, _, value = self.replies.recv()  # waits until SPADE is compiled
        if kind != "ready":
            raise RuntimeError(f"finisher failed: {value}")

    def stop(self):
        try:
            self.requests.send(None)
        except OSError:
            pass
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()


# ---------------------------------------------------------------- main worker

def main():
    lp_dir, source, req_fd, rep_fd = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    options = json.loads(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] else {}
    requests = Connection(req_fd, readable=True, writable=False)
    replies = Connection(rep_fd, readable=False, writable=True)
    lock = threading.Lock()

    def send(message):
        with lock:
            replies.send(message)

    finisher = None
    try:
        os.chdir(lp_dir)
        sys.path.insert(0, lp_dir)
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        renderer = Renderer(source, options)
        mode = "one process"
        units = options.get("spade_units", "CPU_AND_NE")
        if options.get("pipeline", True) and renderer.coreml:
            try:
                finisher = Finisher(renderer.finisher_init(units))
                mode = f"assembly line (SPADE on {units})"
            except Exception:
                sys.stderr.write("Assembly line did not start, using one process:\n" + traceback.format_exc())
                finisher = None
        send(("ready", None, dict(renderer.ready_info, mode=mode)))

        if finisher is not None:
            def forward(f):
                nonlocal finisher
                try:
                    while True:
                        kind, key, value = f.replies.recv()
                        if kind == "frame":
                            jpeg, t0 = value
                            send(("frame", key, {"jpeg": jpeg, "ms": 1000 * (time.perf_counter() - t0)}))
                        elif kind == "error":
                            send(("error", None, "finisher: " + str(value)))
                            break
                except (EOFError, OSError):
                    pass
                finisher = None  # the main loop falls back to one process
            threading.Thread(target=forward, args=(finisher,), daemon=True).start()

        while True:
            kind, key, value = requests.recv()
            if kind == "quit":
                break
            if kind != "render":
                continue
            t0 = time.perf_counter()
            f = finisher
            if f is not None:
                feature = renderer.warp(renderer.motion(value))
                try:
                    f.requests.send((key, feature.astype("float16").tobytes(), t0))
                    continue
                except OSError:
                    finisher = None
            jpeg = renderer.render(value)
            send(("frame", key, {"jpeg": jpeg, "ms": 1000 * (time.perf_counter() - t0)}))
    except (EOFError, OSError, KeyboardInterrupt):
        pass
    except Exception:
        try:
            send(("error", None, traceback.format_exc()))
        except OSError:
            pass
    finally:
        if finisher is not None:
            finisher.stop()
        sys.stderr.flush()
        os._exit(0)  # skip interpreter teardown (MediaPipe prints a harmless error there)


class Renderer:
    def __init__(self, source, options=None, out_width=OUT_WIDTH):
        options = options or {}
        t0 = time.time()
        import numpy as np
        import torch
        from src.config.argument_config import ArgumentConfig
        from src.config.crop_config import CropConfig
        from src.config.inference_config import InferenceConfig
        from src.gradio_pipeline import GradioPipeline
        from src.utils.camera import get_rotation_matrix
        self.np, self.torch = np, torch
        self.get_rotation_matrix = get_rotation_matrix

        args = ArgumentConfig()
        cdir = "pretrained_weights/coreml"
        precision = options.get("warp_precision", "fp16")
        if not os.path.isdir(f"{cdir}/warping_module_{precision}.mlpackage"):
            precision = "fp32"
        self.coreml = os.path.isdir(f"{cdir}/warping_module_{precision}.mlpackage") and \
            os.path.isdir(f"{cdir}/spade_generator_fp16.mlpackage")
        if self.coreml:
            args.flag_use_coreml, args.coreml_warping_precision, args.coreml_compute_units = True, precision, "CPU_AND_GPU"
        self.spade_path = os.path.abspath(f"{cdir}/spade_generator_fp16.mlpackage")

        def part(cls):
            return cls(**{k: v for k, v in args.__dict__.items() if hasattr(cls, k)})

        self.gp = gp = GradioPipeline(part(InferenceConfig), part(CropConfig), args)
        self.w = w = gp.live_portrait_wrapper
        self.dev = dev = w.device
        gp.init_retargeting_image(2.5, 0, 0, source)
        with torch.no_grad():
            f_s, x_s, R_s, _R_d, info, lmk, M_c2o, mask, img_rgb = gp.prepare_retargeting_image(source, 0, 0, 0, 2.5)
        self.f_s, self.x_s = f_s.to(dev), x_s.to(dev)
        self.info = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in info.items()}
        self.lmk = lmk
        self.paster = Paster(img_rgb, mask, M_c2o, out_width)
        self.eye_cache = {}
        if self.coreml:
            self.f_s_np = self.f_s.detach().float().cpu().numpy()
            self.x_s_np = self.x_s.detach().float().cpu().numpy()
        first = self.render({})  # warm-up (compiles the Core ML models for the device)
        self.ready_info = {"width": self.paster.size[0], "height": self.paster.size[1],
                           "load_seconds": round(time.time() - t0, 1), "first": first}

    def motion(self, p):
        """Driving keypoints for one picture: pose, mouth shape and opening, smile, eyes, stitching."""
        torch, gp, w, dev = self.torch, self.gp, self.w, self.dev
        with torch.no_grad():
            info = self.info
            pitch = info["pitch"] + float(p.get("pitch", 0.0))
            yaw = info["yaw"] + float(p.get("yaw", 0.0))
            roll = info["roll"] + float(p.get("roll", 0.0))
            R_d = self.get_rotation_matrix(pitch, yaw, roll).to(dev)
            delta = info["exp"].clone()
            opening, shape = float(p.get("open", 0.0)), p.get("shape", "a")
            smile = float(p.get("smile", 0.0))
            if smile > 0.01:
                delta = gp.update_delta_new_smile(torch.tensor(0.4 * smile, device=dev), delta)
            if opening > 0.01:
                if shape == "o":
                    delta = gp.update_delta_new_lip_variation_one(torch.tensor(12.0, device=dev), delta)
                    l3 = 85.0 * opening
                elif shape == "e":
                    delta = gp.update_delta_new_lip_variation_two(torch.tensor(5.0, device=dev), delta)
                    l3 = 80.0 * opening
                else:
                    l3 = 115.0 * opening
                delta = gp.update_delta_new_lip_variation_three(torch.tensor(l3, device=dev), delta)
            elif shape == "u":
                delta = gp.update_delta_new_lip_variation_one(torch.tensor(12.0, device=dev), delta)
            x_d = info["scale"] * (info["kp"] @ R_d + delta) + info["t"]
            eyes = p.get("eyes")
            if eyes is not None:
                k = round(float(eyes), 2)
                if k not in self.eye_cache:
                    ratio = w.calc_combined_eye_ratio([[k]], self.lmk)
                    self.eye_cache[k] = w.retarget_eye(self.x_s, ratio)
                x_d = x_d + self.eye_cache[k]
            return w.stitching(self.x_s, x_d)

    def warp(self, x_d):
        """Core ML warping model (GPU): the moved 3D feature volume, as float32 numpy."""
        out = self.w.coreml.warping.predict({
            "feature_3d": self.f_s_np, "kp_source": self.x_s_np,
            "kp_driving": x_d.detach().float().cpu().numpy()})["out"]
        return self.np.asarray(out, self.np.float32)

    def finisher_init(self, units):
        shape = self.warp(self.motion({})).shape
        return {"spade": self.spade_path, "units": units, "paster": self.paster.state(), "feature_shape": shape}

    def render(self, p):
        """One picture in this process (warm-up, and fallback when the assembly line is off)."""
        x_d = self.motion(p)
        if self.coreml:
            crop = self.paster.crop_from_generator(self.w.coreml.spade.predict({"feature": self.warp(x_d)})["image"])
        else:
            with self.torch.no_grad():
                crop = self.w.parse_output(self.w.warp_decode(self.f_s, self.x_s, x_d)["out"])[0]
        return self.paster.jpeg(crop)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--finisher":
        finisher_main(int(sys.argv[2]), int(sys.argv[3]))
    else:
        main()
