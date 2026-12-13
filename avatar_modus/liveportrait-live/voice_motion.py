"""Speech timing and voice features for Jennifer's avatar (same messages as the app's own avatars).

Speech: the synthesized samples (they arrive ahead of playback), loudness and vowel shape.
Timeline: which utterance is audible now, from the app's output clock.
Needs only numpy.
"""
from collections import deque

import numpy as np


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

    def ahead(self, t):
        """Which utterance will be audible at a future time t, and its sample position.

        The app announces playback in short clock blocks (about 80 ms) just before they play,
        while a LivePortrait picture is ordered about half a second ahead. The speech samples
        themselves arrive well before playback, so when no block covers t yet, the position is
        carried forward from the latest block. Nothing is removed here; playing(now) does that.
        """
        best = None
        for start, end, ident, first in self.blocks:
            if ident not in self.speech:
                continue
            if start <= t < end:
                s = self.speech[ident]
                return s, first + (t - start) * s.rate
            if start <= t and (best is None or start >= best[0]):
                best = (start, end, ident, first)
        if best is None:
            return None, 0.0
        start, end, ident, first = best
        s = self.speech[ident]
        sample = first + (t - start) * s.rate
        if sample >= s.samples and (s.complete or s.retired):
            return None, 0.0  # the utterance will have finished by then
        if sample >= s.samples + 0.3 * s.rate:
            return None, 0.0  # far past the audio we have; do not guess
        return s, sample

