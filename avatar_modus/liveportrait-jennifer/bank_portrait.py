"""Jennifer from a LivePortrait image bank: mouth from the speech audio, blinks and small head moves.

No torch, GPU or LivePortrait at runtime: the pictures were rendered beforehand by
avatar_bank.py. Needs only numpy and OpenCV, and runs in the Jennifer app's Python.
"""
from collections import deque
import json
from pathlib import Path
import random

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent


class Speech:
    """One utterance: the synthesized samples (they arrive ahead of playback) and a loudness profile."""
    HOP = 0.010  # seconds per analysis step

    def __init__(self, text, rate, gesture=None):
        self.text, self.rate, self.gesture = text, int(rate), gesture
        self.parts, self.samples = [], 0
        self.audio = np.zeros(0, np.float32)
        self.rms = np.zeros(0, np.float32)
        self.ref = 1e-3
        self.complete = self.retired = False

    def feed(self, block):
        block = np.asarray(block, dtype=np.float32).reshape(-1)
        self.parts.append(block)
        self.samples += len(block)

    def _update(self):
        if len(self.parts) > 0:
            self.audio = np.concatenate([self.audio] + self.parts)
            self.parts = []
            hop = max(1, int(self.rate * self.HOP))
            n = len(self.audio) // hop
            if n > len(self.rms):
                frames = self.audio[:n * hop].reshape(n, hop)
                self.rms = np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1)).astype(np.float32)
                loud = self.rms[self.rms > 1e-4]
                if len(loud):
                    self.ref = max(1e-3, float(np.percentile(loud, 90)))

    def features(self, seconds, lead=0.04):
        """Mouth opening 0-1 and vowel shape ('a', 'o' or 'e') at a playback time."""
        self._update()
        t = seconds + lead  # the mouth moves slightly before the sound is heard
        i = int(t / self.HOP)
        if i < 0 or i >= len(self.rms):
            return 0.0, "a"
        r = float(self.rms[max(0, i - 1):i + 2].mean())
        opening = float(np.clip((r / self.ref - 0.10) / 0.85, 0.0, 1.0)) ** 0.8
        if opening < 0.05:
            return 0.0, "a"
        c = int(t * self.rate)
        win = self.audio[max(0, c - 512):c + 512]
        if len(win) < 256:
            return opening, "a"
        spec = np.abs(np.fft.rfft(win * np.hanning(len(win))))
        freq = np.fft.rfftfreq(len(win), 1.0 / self.rate)
        low = spec[(freq >= 250) & (freq < 1000)].sum()
        high = spec[(freq >= 1800) & (freq < 4000)].sum()
        ratio = high / (low + 1e-9)
        shape = "o" if ratio < 0.12 else ("e" if ratio > 0.55 else "a")
        return opening, shape


class Timeline:
    """Which utterance is audible now, from the app's output clock (same messages as the app's own avatars)."""

    def __init__(self):
        self.speech, self.blocks = {}, deque()

    def receive(self, message):
        kind, ident, value = message
        if kind == "reset":
            self.speech.clear()
            self.blocks.clear()
        elif kind == "begin":
            self.speech[ident] = Speech(*value)
        elif kind == "begin_gesture":
            name, rate = value
            self.speech[ident] = Speech("", rate, gesture=name)
        elif ident in self.speech:
            s = self.speech[ident]
            if kind == "pcm":
                s.feed(value)
            elif kind == "clock":
                start, first, count = value
                self.blocks.append((start, start + count / s.rate, ident, first))
            elif kind == "complete":
                s.complete = True
            elif kind == "retire":
                s.retired = True

    def playing(self, now):
        while self.blocks and self.blocks[0][1] <= now:
            self.blocks.popleft()
        active = {b[2] for b in self.blocks}
        for ident, s in list(self.speech.items()):
            if s.retired and ident not in active:
                del self.speech[ident]
        if self.blocks:
            start, end, ident, first = self.blocks[0]
            if start <= now < end and ident in self.speech:
                s = self.speech[ident]
                return s, first + (now - start) * s.rate
        return None, 0.0


class BankPortrait:
    def __init__(self, bank_dir=None, max_side=900, seed=None):
        bank_dir = Path(bank_dir or HERE / "bank")
        meta = json.loads((bank_dir / "bank.json").read_text(encoding="utf-8"))
        self.poses = meta["poses"]
        self.levels = {}  # shape -> [(level, mouth name)]
        for name, (shape, level) in meta["mouths"].items():
            self.levels.setdefault(shape, []).append((level, name))
        for v in self.levels.values():
            v.sort()
        self.images = {}
        for f in meta["frames"]:
            img = cv2.imread(str(bank_dir / f["file"]), cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(bank_dir / f["file"])
            s = max_side / max(img.shape[:2])
            if s < 1:
                img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
            self.images[(f["pose"], f["eyes"], f["mouth"])] = img
        self.rng = random.Random(seed)
        self.opening, self.shape = 0.0, "a"
        self.pose, self.pose_from, self.pose_start = "midt", "midt", -10.0
        self.next_pose = self.next_blink = None
        self.blink_start = -10.0
        self.smile_until = -1.0
        self.was_speaking = False

    # Events the app sends besides speech; only a few matter for a picture bank.
    def event(self, kind, ident=None, value=None):
        if kind in ("ended", "hearing"):
            pass
        elif kind in ("silent_gesture", "expression"):
            self.smile_until = self._now + 1.5 if hasattr(self, "_now") else -1.0

    def _eyes(self, now):
        if self.next_blink is None:
            self.next_blink = now + self.rng.uniform(1.5, 4.0)
        if now >= self.next_blink:
            self.blink_start, self.next_blink = now, now + self.rng.uniform(2.5, 6.0)
        t = now - self.blink_start
        if t < 0.05 or 0.12 <= t < 0.18:
            return "halv"
        if t < 0.12:
            return "lukket"
        return "apne"

    def _pose(self, now, speaking):
        if self.next_pose is None:
            self.next_pose = now + self.rng.uniform(2.0, 5.0)
        if now >= self.next_pose:
            choices = [p for p in self.poses if p != self.pose]
            weights = [3.0 if p == "midt" else 1.0 for p in choices]
            self.pose_from, self.pose = self.pose, self.rng.choices(choices, weights)[0]
            self.pose_start = now
            self.next_pose = now + (self.rng.uniform(1.5, 3.5) if speaking else self.rng.uniform(3.0, 7.0))
        return self.pose_from, self.pose, min(1.0, (now - self.pose_start) / 0.6)

    def _mouth(self, now, speech, seconds):
        if speech is None:
            target, shape = 0.0, self.shape
        elif speech.gesture:
            self.smile_until = now + 0.8
            target, shape = 0.0, "a"
        else:
            target, shape = speech.features(seconds)
        rate = 0.65 if target > self.opening else 0.40  # open quickly, close a little slower
        self.opening += (target - self.opening) * rate
        if target > 0.05:
            self.shape = shape
        if self.opening < 0.08:
            if speech is not None and not speech.gesture and self.shape == "o":
                return "u"
            return "smil" if now < self.smile_until else "lukket"
        levels = self.levels.get(self.shape) or self.levels["a"]
        return min(levels, key=lambda lv: abs(lv[0] - self.opening))[1]

    def frame(self, now, speech=None, seconds=0.0):
        self._now = now
        speaking = speech is not None and not speech.gesture
        if self.was_speaking and not speaking:
            self.smile_until = now + 1.2  # a small smile after she has spoken
        self.was_speaking = speaking
        eyes = self._eyes(now)
        mouth = self._mouth(now, speech, seconds)
        p0, p1, mix = self._pose(now, speaking)
        img = self.images[(p1, eyes, mouth)]
        if mix < 1.0 and p0 != p1:
            mix = mix * mix * (3 - 2 * mix)  # smooth step
            img = cv2.addWeighted(self.images[(p0, eyes, mouth)], 1.0 - mix, img, mix, 0)
        return img

    def close(self):
        pass
