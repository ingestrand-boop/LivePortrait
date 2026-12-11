# coding: utf-8

"""
Face detection and coarse landmarks using Google MediaPipe Face Landmarker (Apache 2.0).

Drop-in replacement for the InsightFace-based FaceAnalysisDIY. In LivePortrait the
detector is only used to find the face and give a coarse landmark initialisation;
the final 203 landmarks come from LivePortrait's own landmark model
(HumanLandmark / landmark.onnx). MediaPipe's 478-point mesh is mapped to the
classic 68-point (iBUG/dlib) layout, which crop.py already understands.
"""

import os
import os.path as osp
import urllib.request

import numpy as np

from .rprint import rlog as log
from .timer import Timer

MEDIAPIPE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)

# MediaPipe face-mesh index for each of the 68 iBUG/dlib landmarks.
MP_TO_68 = np.array([
    # jaw line (0-16)
    162, 234, 93, 58, 172, 136, 149, 148, 152, 377, 378, 365, 397, 288, 323, 454, 389,
    # eyebrows (17-21, 22-26)
    71, 63, 105, 66, 107,
    336, 296, 334, 293, 301,
    # nose bridge (27-30) and lower nose (31-35)
    168, 197, 5, 4,
    75, 97, 2, 326, 305,
    # eyes (36-41, 42-47)
    33, 160, 158, 133, 153, 144,
    362, 385, 387, 263, 373, 380,
    # outer lip (48-59) and inner lip (60-67)
    61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181,
    78, 82, 13, 312, 308, 317, 14, 87,
], dtype=np.int64)
assert MP_TO_68.shape[0] == 68


class Face(dict):
    """Minimal stand-in for insightface's Face: a dict with attribute access."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e


def sort_by_direction(faces, direction: str = 'large-small', face_center=None):
    if len(faces) <= 0:
        return faces

    def area(face):
        return (face['bbox'][2] - face['bbox'][0]) * (face['bbox'][3] - face['bbox'][1])

    if direction == 'left-right':
        return sorted(faces, key=lambda face: face['bbox'][0])
    if direction == 'right-left':
        return sorted(faces, key=lambda face: face['bbox'][0], reverse=True)
    if direction == 'top-bottom':
        return sorted(faces, key=lambda face: face['bbox'][1])
    if direction == 'bottom-top':
        return sorted(faces, key=lambda face: face['bbox'][1], reverse=True)
    if direction == 'small-large':
        return sorted(faces, key=area)
    if direction == 'large-small':
        return sorted(faces, key=area, reverse=True)
    if direction == 'distance-from-retarget-face':
        return sorted(faces, key=lambda face: (((face['bbox'][2]+face['bbox'][0])/2-face_center[0])**2+((face['bbox'][3]+face['bbox'][1])/2-face_center[1])**2)**0.5)
    return faces


def ensure_model(model_path: str) -> str:
    if not osp.exists(model_path):
        os.makedirs(osp.dirname(model_path), exist_ok=True)
        log(f"Downloading MediaPipe face landmarker to {model_path}")
        tmp_path = model_path + ".part"
        urllib.request.urlretrieve(MEDIAPIPE_MODEL_URL, tmp_path)
        os.replace(tmp_path, model_path)
    return model_path


class FaceAnalysisMediaPipe(object):
    def __init__(self, model_path: str, det_thresh: float = 0.15, max_faces: int = 5, **kwargs):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

        self._mp = mp
        self.timer = Timer()
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=ensure_model(model_path)),
            running_mode=RunningMode.IMAGE,
            num_faces=max_faces,
            min_face_detection_confidence=det_thresh,
            min_face_presence_confidence=det_thresh,
        )
        self.landmarker = FaceLandmarker.create_from_options(options)

    def get(self, img_bgr, **kwargs):
        """Detect faces in a BGR image.

        Returns a list of Face objects with `bbox` (x1, y1, x2, y2), `kps` (5 points),
        `landmark_2d_68` (68x2) and `landmark_478` (478x2), all in pixel coordinates,
        sorted by `direction` and limited to `max_face_num` (0 = no limit).
        """
        max_num = kwargs.get('max_face_num', 0)
        direction = kwargs.get('direction', 'large-small')

        h, w = img_bgr.shape[:2]
        img_rgb = np.ascontiguousarray(img_bgr[..., ::-1])
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=img_rgb)
        result = self.landmarker.detect(mp_image)

        ret = []
        for face_lmks in result.face_landmarks:
            pts = np.array([[p.x * w, p.y * h] for p in face_lmks], dtype=np.float32)
            lmk68 = pts[MP_TO_68]
            x1, y1 = pts.min(axis=0)
            x2, y2 = pts.max(axis=0)
            kps = np.stack([
                lmk68[36:42].mean(axis=0),  # right eye (image left)
                lmk68[42:48].mean(axis=0),  # left eye (image right)
                lmk68[30],                  # nose tip
                lmk68[48],                  # mouth corner (image left)
                lmk68[54],                  # mouth corner (image right)
            ], axis=0)
            ret.append(Face(
                bbox=np.array([x1, y1, x2, y2], dtype=np.float32),
                kps=kps,
                det_score=1.0,
                landmark_2d_68=lmk68,
                landmark_478=pts,
            ))

        ret = sort_by_direction(ret, direction)
        if max_num > 0:
            ret = ret[:max_num]
        return ret

    def warmup(self):
        self.timer.tic()
        self.get(np.zeros((512, 512, 3), dtype=np.uint8))
        elapse = self.timer.toc()
        log(f'FaceAnalysisMediaPipe warmup time: {elapse:.3f}s')
