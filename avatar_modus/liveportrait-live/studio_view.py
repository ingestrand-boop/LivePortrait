"""Live LivePortrait avatar for the Jennifer app: LivePortrait renders every picture, driven by her voice.

Same contract as the app's other avatar folders (vis_avatar.py imports StudioWindow and cv2).
LivePortrait needs torch and Core ML, which the app's Python does not have, so this window
starts lp_worker.py in LivePortrait's own Python (paths in liveportrait.json) and talks to it
over two pipes. Only plain values and JPEG bytes cross between the two Pythons.

LivePortrait renders about 2 pictures/s on an M1 Pro. Each picture is ordered for the moment it
will be shown (speech audio arrives ahead of playback), so mouth and sound stay in step;
the window holds each picture until the next one is due.
"""
from multiprocessing.connection import Connection
import json
import math
import os
from pathlib import Path
import queue
import random
import subprocess
import sys
import threading
import time
import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from voice_motion import Timeline

FPS = 25


def load_config():
    cfg = {}
    path = HERE / "liveportrait.json"
    if path.is_file():
        cfg = json.loads(path.read_text(encoding="utf-8"))
    lp = Path(cfg.get("liveportrait") or HERE.parent.parent)  # default: this folder lives in LivePortrait/avatar_modus
    return {
        "liveportrait": str(lp),
        "python": cfg.get("python") or str(lp / ".venv" / "bin" / "python"),
        "source": cfg.get("source") or "jennifer/jennifer.jpg",
        # Renderer settings (see lp_worker.py); left out = the worker's defaults.
        "options": {k: cfg[k] for k in ("pipeline", "warp_precision", "spade_units") if k in cfg},
        "in_flight": int(cfg.get("in_flight", 2)),
    }


class Motion:
    """What Jennifer's face should do at a given moment: mouth from the voice, blinks, head, smile."""

    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.next_blink = None
        self.smile_until = -1.0
        self.was_speaking = False

    def at(self, t, speech, seconds, period):
        p = {}
        speaking = speech is not None and not speech.gesture
        if speaking:
            # Average over the time this picture will be on screen, so a picture is not
            # decided by one instant between two syllables.
            span = max(0.04, min(0.25, period / 2))
            samples = [speech.features(seconds + d) for d in np.linspace(-span, span, 5)]
            opening = float(np.mean([s[0] for s in samples]))
            shapes = [s[1] for s in samples if s[0] > 0.05]
            p["open"] = opening
            p["shape"] = max(set(shapes), key=shapes.count) if shapes else "a"
            if opening < 0.06 and p["shape"] == "o":
                p["shape"] = "u"
        elif speech is not None and speech.gesture:
            self.smile_until = t + 1.0
        if self.was_speaking and not speaking:
            self.smile_until = t + 1.5
        self.was_speaking = speaking
        if t < self.smile_until:
            p["smile"] = min(1.0, (self.smile_until - t) / 0.6)
        # Blinks: at a few pictures per second a short blink would be missed, so the
        # first picture after a blink is due shows closed eyes.
        if self.next_blink is None:
            self.next_blink = t + self.rng.uniform(1.5, 3.5)
        if t >= self.next_blink:
            p["eyes"] = 0.0
            self.next_blink = t + self.rng.uniform(2.5, 6.0)
        # Slow, calm head movement; a little livelier while speaking.
        k = 1.4 if speaking else 1.0
        p["yaw"] = k * (2.2 * math.sin(2 * math.pi * t / 6.3) + 0.8 * math.sin(2 * math.pi * t / 2.9 + 1.0))
        p["pitch"] = k * 1.0 * math.sin(2 * math.pi * t / 4.7 + 0.5) + (0.8 * p.get("open", 0.0))
        p["roll"] = 0.9 * math.sin(2 * math.pi * t / 8.1 + 2.0)
        return p


class Worker:
    def __init__(self, cfg):
        req_r, self.req_w = os.pipe()
        self.rep_r, rep_w = os.pipe()
        env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1", PYTHONDONTWRITEBYTECODE="1")
        self.process = subprocess.Popen(
            [cfg["python"], "-B", str(HERE / "lp_worker.py"), cfg["liveportrait"], cfg["source"], str(req_r), str(rep_w),
             json.dumps(cfg.get("options", {}))],
            pass_fds=(req_r, rep_w), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, env=env)
        os.close(req_r)
        os.close(rep_w)
        self.requests = Connection(self.req_w, readable=False, writable=True)
        self.replies = Connection(self.rep_r, readable=True, writable=False)
        self.inbox = queue.SimpleQueue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            while True:
                self.inbox.put(self.replies.recv())
        except (EOFError, OSError):
            self.inbox.put(("stopped", None, None))

    def render(self, key, params):
        try:
            self.requests.send(("render", key, params))
            return True
        except OSError:
            return False

    def stop(self):
        try:
            self.requests.send(("quit", None, None))
        except OSError:
            pass
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()


def due_to_speech(view):
    """True while she is speaking (a normal frame change), False when settling to rest."""
    return bool(view.motion.was_speaking)


class StudioWindow:
    def __init__(self, root, pipe, geometry, portrait_options=None):
        self.root = root
        self.pipe = pipe
        self.failed = False
        self.inbox = queue.SimpleQueue()
        self.timeline = Timeline()
        self.motion = Motion()
        self.root.title('Jennifer · LivePortrait live')
        self.root.geometry(geometry)
        self.root.minsize(230, 230)
        self.canvas = tk.Canvas(root, bg='#15191e', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.image_id = self.canvas.create_image(0, 0, anchor='center')
        self.photo = None
        self.drawn = None

        cfg = load_config()
        src = Path(cfg["source"])
        src = src if src.is_absolute() else Path(cfg["liveportrait"]) / src
        still = cv2.imread(str(src))
        self.current = self._fit(still) if still is not None else np.zeros((512, 512, 3), np.uint8)
        self.rest = self.current  # resting face; becomes LivePortrait's own once it is ready
        self.shown_key = None
        self.fade_from = None     # picture faded from, start time and length of the fade
        self.fade_start = 0.0
        self.fade_len = 0.0
        self.cutoff = 0.0         # frames ordered before this (an interruption) are dropped
        self.frames = []          # (time to show, picture)
        self.busy = False         # True while as many pictures as allowed are being made
        self.ready = False
        self.ordered = {}         # key (time to show) -> time ordered, for pictures being made
        self.in_flight = max(1, cfg.get("in_flight", 2))  # 2 lets the renderer's assembly line overlap
        self.gap = 0.5            # time between finished pictures, learned as it runs
        self.last_arrival = None
        self.render_s = 0.6       # estimated time from order to picture, learned as it runs
        self.order_time = 0.0
        self.worker = Worker(cfg)

        threading.Thread(target=self.read, daemon=True).start()
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        self.root.report_callback_exception = self.render_error
        self.deadline = time.monotonic()
        self.root.after_idle(self.tick)

    @staticmethod
    def _fit(img, width=900):
        return cv2.resize(img, (width, round(width * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)

    def read(self):
        try:
            while True:
                self.inbox.put(self.pipe.recv())
        except (OSError, EOFError):
            self.inbox.put(None)

    def draw(self, image):
        self.drawn = image
        width, height = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        scale = min(width / image.shape[1], height / image.shape[0])
        size = (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale)))
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        rgb = cv2.cvtColor(cv2.resize(image, size, interpolation=interp), cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.coords(self.image_id, width / 2, height / 2)
        self.canvas.itemconfigure(self.image_id, image=self.photo)

    def handle_worker(self):
        while True:
            try:
                kind, key, value = self.worker.inbox.get_nowait()
            except queue.Empty:
                return
            if kind == "ready":
                self.ready = True
                rest = cv2.imdecode(np.frombuffer(value["first"], np.uint8), cv2.IMREAD_COLOR)
                if rest is not None and rest.shape == self.current.shape:
                    # Make the still LivePortrait's own resting picture (same colours and crop as
                    # the rendered frames). Updated in place, so anyone holding the still sees it too.
                    old = self.current.copy()
                    np.copyto(self.current, rest)
                    self.start_fade(old, 0.5)
                sys.stderr.write(f"LivePortrait klar etter {value['load_seconds']} s ({value.get('mode', '')})\n")
            elif kind == "frame":
                now = time.monotonic()
                ordered = self.ordered.pop(key, None)
                if ordered is not None:
                    self.render_s = 0.7 * self.render_s + 0.3 * (now - ordered)
                if self.last_arrival is not None:
                    self.gap = 0.8 * self.gap + 0.2 * min(2.0, now - self.last_arrival)
                self.last_arrival = now
                self.busy = len(self.ordered) >= self.in_flight
                if ordered is not None and ordered >= self.cutoff:
                    img = cv2.imdecode(np.frombuffer(value["jpeg"], np.uint8), cv2.IMREAD_COLOR)
                    self.frames.append((key, img))
            elif kind == "error":
                sys.stderr.write("LivePortrait-feil:\n" + str(value) + "\n")
                if not str(value).startswith("finisher:"):  # the renderer carries on without its finisher
                    self.ready = False
            elif kind == "stopped":
                self.ready = False

    def order_next(self):
        now = time.monotonic()
        for key, ordered in list(self.ordered.items()):
            if now - ordered > 3.0:  # lost (e.g. the finisher stopped); do not wait for it forever
                del self.ordered[key]
        self.busy = len(self.ordered) >= self.in_flight
        if not self.ready or self.busy:
            return
        show_at = now + self.render_s + 0.03
        segment, sample = self.timeline.ahead(show_at)
        seconds = sample / segment.rate if segment is not None else 0.0
        params = self.motion.at(show_at, segment, seconds, self.gap)
        self.order_time = now
        if self.worker.render(show_at, params):
            self.ordered[show_at] = now
        self.busy = len(self.ordered) >= self.in_flight

    def tick(self):
        try:
            while True:
                message = self.inbox.get_nowait()
                if message is None:
                    self.close()
                    return
                if isinstance(message, tuple) and len(message) == 3:
                    self.timeline.receive(message)
                    if message[0] == 'reset':
                        self.interrupted()
        except queue.Empty:
            pass
        self.handle_worker()
        self.order_next()
        now = time.monotonic()
        due = [f for f in self.frames if f[0] <= now]
        if due:
            key, img = due[-1]
            self.frames = [f for f in self.frames if f[0] > now]
            self.current = img
        self.show(now)
        self.root.update_idletasks()
        self.timeline.playing(time.monotonic())  # drops finished utterances
        period = 1. / FPS
        self.deadline += period
        now = time.monotonic()
        if now - self.deadline >= period:
            self.deadline = now
        self.root.after(max(1, round(1000 * (self.deadline - now))), self.tick)

    def interrupted(self):
        """Speech was stopped: drop pictures made for it and settle back to the resting face."""
        self.cutoff = time.monotonic()
        self.frames.clear()
        self.motion.was_speaking = False
        self.current = self.rest  # show() tones over to it

    def start_fade(self, picture, length):
        self.fade_from = picture
        self.fade_start = time.monotonic()
        self.fade_len = length

    def show(self, now):
        """Show self.current, toning over from the previous picture instead of jumping.

        LivePortrait makes about 2 pictures/s; a short cross-fade makes that read as movement.
        Whoever changes self.current (a new frame, an interruption, the app) gets the fade.
        """
        if self.current is not self.shown_key:
            if self.shown_key is not None and self.shown_key.shape == self.current.shape:
                # Fade from what is on screen now (it may itself be mid-fade).
                on_screen = self.blend(now) if self.fade_from is not None else self.shown_key
                length = min(0.30, max(0.08, 0.6 * self.gap))
                if not due_to_speech(self):
                    length = 0.35
                self.start_fade(on_screen, length)
            self.shown_key = self.current
        if self.fade_from is not None:
            if self.fade_from.shape != self.current.shape:
                self.fade_from = None
            else:
                image = self.blend(now)
                if now - self.fade_start >= self.fade_len:
                    self.fade_from = None
                self.draw(image)
                return
        if self.drawn is not self.current:
            self.draw(self.current)

    def blend(self, now):
        x = min(1.0, max(0.0, (now - self.fade_start) / max(1e-3, self.fade_len)))
        x = x * x * (3 - 2 * x)
        if x >= 1.0:
            return self.current
        return cv2.addWeighted(self.fade_from, 1.0 - x, self.current, x, 0)

    def close(self):
        self.worker.stop()
        self.root.destroy()

    def render_error(self, _kind, _error, _traceback):
        import traceback
        traceback.print_exception(_kind, _error, _traceback)
        self.failed = True
        self.close()


if __name__ == '__main__':
    window = tk.Tk()
    view = StudioWindow(window, Connection(0, readable=True, writable=False), sys.argv[1] if len(sys.argv) > 1 else '640x640')
    window.mainloop()
    sys.exit(int(view.failed))
