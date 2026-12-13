# coding: utf-8
"""
Live test: animate a portrait with your webcam (or a video file) as the driving face.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python live_webcam.py -s jennifer/jennifer.jpg --flag_use_coreml

Shows the camera and the animated portrait side by side, with frames per second.
Keys:  r = recalibrate (look straight, neutral face, press r)   q / Esc = quit

The per-frame motion is the same as inference.py with a source image and a driving
video (relative motion, "expression-friendly", stitching), without paste-back: the
output is the 512x512 face crop. The driving crop box is fixed at calibration, like
inference.py's averaged box for a driving video.

--driving video.mp4 replays a video instead of the camera; with --no_window and
--max_frames it only measures speed.
"""

import argparse
import os
import os.path as osp
import threading
import time

import cv2
import numpy as np
import torch

from src.config.crop_config import CropConfig
from src.config.inference_config import InferenceConfig
from src.live_portrait_wrapper import LivePortraitWrapper
from src.utils.camera import get_rotation_matrix
from src.utils.crop import crop_image_by_bbox, parse_bbox_from_landmark
from src.utils.cropper import Cropper
from src.utils.helper import calc_motion_multiplier


class FrameSource:
    """Latest frame from a camera (in a thread, dropping old frames) or frames from a video."""

    def __init__(self, driving, camera_index):
        self.is_camera = driving is None
        if self.is_camera:
            self.cap = self._open_camera(camera_index)
        else:
            self.cap = cv2.VideoCapture(driving)
            if not self.cap.isOpened():
                raise RuntimeError(f"Kunne ikke åpne {driving}")
        if self.is_camera:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.frame, self.lock, self.running = None, threading.Lock(), True
            threading.Thread(target=self._loop, daemon=True).start()

    @staticmethod
    def _open_camera(camera_index):
        """Use the requested camera, or try 0-3 and take the first that delivers a picture
        (virtual camera drivers, e.g. Blackmagic, can sit before the built-in camera)."""
        indices = [camera_index] if camera_index >= 0 else [0, 1, 2, 3]
        for attempt in range(2):  # macOS may need a moment the first time access is granted
            for i in indices:
                cap = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
                if cap.isOpened():
                    for _ in range(30):
                        ok, f = cap.read()
                        if ok and f is not None and f.mean() > 2:  # not just a black frame
                            print(f"Bruker kamera nr. {i} ({f.shape[1]}x{f.shape[0]})")
                            return cap
                        time.sleep(0.05)
                cap.release()
            time.sleep(1.5)
        raise RuntimeError("Fant ikke noe kamera som gir bilde. Sjekk at Terminal har lov til å bruke kameraet "
                           "(Systeminnstillinger > Personvern og sikkerhet > Kamera), avslutt Terminal helt "
                           "(Cmd+Q) og prøv igjen, og lukk andre programmer som bruker kameraet.")

    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = cv2.flip(f, 1)  # mirror, like a selfie view

    def read(self):
        if not self.is_camera:
            ok, f = self.cap.read()
            return f if ok else None
        for _ in range(500):  # wait up to ~5 s for the first frame
            with self.lock:
                if self.frame is not None:
                    return self.frame.copy()
            time.sleep(0.01)
        return None

    def close(self):
        if self.is_camera:
            self.running = False
        self.cap.release()


class LiveAnimator:
    def __init__(self, source_path, inf_cfg, crop_cfg):
        self.w = LivePortraitWrapper(inference_cfg=inf_cfg)
        self.cropper = Cropper(crop_cfg=crop_cfg)
        self.crop_cfg = crop_cfg
        self.device = self.w.device

        img_rgb = cv2.imread(source_path)[..., ::-1]
        info = self.cropper.crop_source_image(np.ascontiguousarray(img_rgb), crop_cfg)
        if info is None:
            raise RuntimeError("Fant ikke noe ansikt i bildet.")
        I_s = self.w.prepare_source(info["img_crop_256x256"])
        self.x_s_info = self.w.get_kp_info(I_s)
        self.R_s = get_rotation_matrix(self.x_s_info["pitch"], self.x_s_info["yaw"], self.x_s_info["roll"])
        self.f_s = self.w.extract_feature_3d(I_s)
        self.x_s = self.w.transform_keypoint(self.x_s_info)
        self.source_crop = cv2.resize(info["img_crop_256x256"], (512, 512))[..., ::-1]
        self.bbox = None
        self.ref = None

    def calibrate(self, frame_bgr):
        """Find the face, fix the crop box, and use this frame as the neutral reference."""
        faces = self.cropper.face_analysis_wrapper.get(frame_bgr, direction="large-small")
        if len(faces) == 0:
            return False
        frame_rgb = np.ascontiguousarray(frame_bgr[..., ::-1])
        lmk = self.cropper.human_landmark_runner.run(frame_rgb, faces[0].landmark_2d_68)
        b = parse_bbox_from_landmark(lmk, scale=self.crop_cfg.scale_crop_driving_video,
                                     vx_ratio_crop_driving_video=self.crop_cfg.vx_ratio_crop_driving_video,
                                     vy_ratio=self.crop_cfg.vy_ratio_crop_driving_video)["bbox"]
        self.bbox = [b[0, 0], b[0, 1], b[2, 0], b[2, 1]]
        self.ref = None
        return True

    def crop(self, frame_bgr):
        frame_rgb = np.ascontiguousarray(frame_bgr[..., ::-1])
        c = crop_image_by_bbox(frame_rgb, self.bbox, dsize=256, flag_rot=False, borderValue=(0, 0, 0))
        return c["img_crop"]

    @torch.no_grad()
    def animate(self, frame_bgr):
        crop256 = self.crop(frame_bgr)
        I_d = self.w.prepare_source(crop256)
        d = self.w.get_kp_info(I_d)
        R_d = get_rotation_matrix(d["pitch"], d["yaw"], d["roll"])
        s = self.x_s_info
        if self.ref is None:
            self.ref = {"info": d, "R": R_d}
        d0, R_d0 = self.ref["info"], self.ref["R"]

        R_new = (R_d @ R_d0.permute(0, 2, 1)) @ self.R_s
        delta_new = s["exp"] + (d["exp"] - d0["exp"])
        scale_new = s["scale"] * (d["scale"] / d0["scale"])
        t_new = s["t"] + (d["t"] - d0["t"])
        t_new[..., 2].fill_(0)
        x_d_new = scale_new * (s["kp"] @ R_new + delta_new) + t_new

        if "x_d0_new" not in self.ref:  # expression-friendly: first frame is the reference
            self.ref["x_d0_new"] = x_d_new
            self.ref["mult"] = calc_motion_multiplier(self.x_s, x_d_new)
        x_d_new = (x_d_new - self.ref["x_d0_new"]) * self.ref["mult"] + self.x_s
        x_d_new = self.w.stitching(self.x_s, x_d_new)

        out = self.w.warp_decode(self.f_s, self.x_s, x_d_new)
        img = self.w.parse_output(out["out"])[0]
        return img[..., ::-1], crop256[..., ::-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--source", default="jennifer/jennifer.jpg")
    ap.add_argument("-d", "--driving", default=None, help="video file instead of the camera")
    ap.add_argument("--camera", type=int, default=-1, help="camera number; -1 = try 0-3")
    ap.add_argument("--flag_use_coreml", action="store_true")
    ap.add_argument("--coreml_warping_precision", default="fp32", choices=["fp16", "fp32"])
    ap.add_argument("--coreml_compute_units", default="CPU_AND_GPU", choices=["ALL", "CPU_AND_GPU", "CPU_AND_NE"])
    ap.add_argument("--no_window", action="store_true", help="no window, print speed only")
    ap.add_argument("--max_frames", type=int, default=0)
    args = ap.parse_args()

    inf_cfg = InferenceConfig()
    inf_cfg.flag_use_coreml = args.flag_use_coreml
    inf_cfg.coreml_warping_precision = args.coreml_warping_precision
    inf_cfg.coreml_compute_units = args.coreml_compute_units
    crop_cfg = CropConfig()

    print("Laster modellene ...")
    anim = LiveAnimator(args.source, inf_cfg, crop_cfg)
    src = FrameSource(args.driving, args.camera)

    win = "Jennifer live  (r = kalibrer, q = avslutt)"
    times, n, status = [], 0, "Se rett fram med noytralt ansikt"
    try:
        while True:
            frame = src.read()
            if frame is None:
                break
            if anim.bbox is None:
                if not anim.calibrate(frame):
                    status = "Finner ikke ansiktet ditt"
                    if not args.no_window:
                        cv2.imshow(win, frame)
                        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                            break
                    continue
                status = ""
            t = time.perf_counter()
            out, cam_crop = anim.animate(frame)
            times.append(time.perf_counter() - t)
            n += 1
            fps = len(times[-10:]) / sum(times[-10:])
            if args.no_window:
                if n % 10 == 0:
                    print(f"{n} bilder, {fps:.1f} bilder/s ({1000 / fps:.0f} ms per bilde)", flush=True)
            else:
                view = np.hstack([cv2.resize(cam_crop, (512, 512)), out])
                cv2.putText(view, f"{fps:.1f} bilder/s", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                if status:
                    cv2.putText(view, status, (12, 500), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
                cv2.imshow(win, view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    anim.bbox = None
            if args.max_frames and n >= args.max_frames:
                break
    finally:
        src.close()
        cv2.destroyAllWindows()
    if times:
        warm = times[3:] or times
        avg = sum(warm) / len(warm)
        print(f"Snitt: {1000 * avg:.0f} ms per bilde = {1 / avg:.1f} bilder/s ({len(times)} bilder)")


if __name__ == "__main__":
    main()
