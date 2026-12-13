"""LivePortrait avatar for the Jennifer app: shows Jennifer from a pre-rendered LivePortrait image bank.

Same contract as the app's other avatar folders: vis_avatar.py imports StudioWindow and cv2
from here, passes the pipe with the app's messages (begin, pcm, clock, complete, retire,
reset, ...), and wraps draw() to signal the first frame. Reads only the files in this
folder; needs no network, GPU, torch or LivePortrait.
"""
from multiprocessing.connection import Connection
from pathlib import Path
import queue
import sys
import threading
import time
import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bank_portrait import BankPortrait, Timeline

FPS = 25


class StudioWindow:
    def __init__(self, root, pipe, geometry, portrait_options=None):
        self.root = root
        self.pipe = pipe
        self.failed = False
        self.options = portrait_options or {}
        self.inbox = queue.SimpleQueue()
        self.timeline = Timeline()
        self.root.title('Jennifer · LivePortrait')
        self.root.geometry(geometry)
        self.root.minsize(230, 230)
        self.canvas = tk.Canvas(root, bg='#15191e', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.image_id = self.canvas.create_image(0, 0, anchor='center')
        self.photo = None
        self.portrait = BankPortrait()
        self.cost = .010
        self.deadline = time.monotonic()
        threading.Thread(target=self.read, daemon=True).start()
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        self.root.report_callback_exception = self.render_error
        self.root.after_idle(self.tick)

    def read(self):
        try:
            while True:
                self.inbox.put(self.pipe.recv())
        except (OSError, EOFError):
            self.inbox.put(None)

    def draw(self, image):
        width, height = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        scale = min(width / image.shape[1], height / image.shape[0])
        size = (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale)))
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        rgb = cv2.cvtColor(cv2.resize(image, size, interpolation=interp), cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.coords(self.image_id, width / 2, height / 2)
        self.canvas.itemconfigure(self.image_id, image=self.photo)

    def tick(self):
        try:
            while True:
                message = self.inbox.get_nowait()
                if message is None:
                    self.close()
                    return
                if isinstance(message, tuple) and len(message) == 3:
                    if message[0] in ('hearing', 'expression', 'ended', 'reset', 'silent_gesture'):
                        self.portrait.event(*message)
                    self.timeline.receive(message)
        except queue.Empty:
            pass
        before = time.monotonic()
        target = before + self.cost
        segment, sample = self.timeline.playing(target)
        seconds = sample / segment.rate if segment is not None else 0.0
        self.draw(self.portrait.frame(target, segment, seconds))
        self.root.update_idletasks()
        now = time.monotonic()
        self.cost = min(.040, .82 * self.cost + .18 * (now - before))
        period = 1. / FPS
        self.deadline += period
        if now - self.deadline >= period:
            self.deadline = now
        self.root.after(max(1, round(1000 * (self.deadline - now))), self.tick)

    def close(self):
        self.portrait.close()
        self.root.destroy()

    def render_error(self, _kind, _error, _traceback):
        import traceback
        traceback.print_exception(_kind, _error, _traceback)
        self.failed = True
        self.close()


if __name__ == '__main__':
    cv2.setNumThreads(3)
    window = tk.Tk()
    view = StudioWindow(window, Connection(0, readable=True, writable=False), sys.argv[1] if len(sys.argv) > 1 else '640x640')
    window.mainloop()
    sys.exit(int(view.failed))
