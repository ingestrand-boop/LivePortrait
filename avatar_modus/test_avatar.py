"""Try the LivePortrait avatar the way the Jennifer app drives it, without the app.

    python avatar_modus/test_avatar.py --video test.mp4        # render a video with sound to judge
    python avatar_modus/test_avatar.py --vindu                 # window + sound, like in the app

Speech is made with macOS `say` and sent with the app's messages
(begin / pcm / clock / complete / retire). The window test starts the avatar the
same way the app's vis_avatar.py does.
"""
import argparse
from multiprocessing import Pipe
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import wave

import numpy as np

HERE = Path(__file__).resolve().parent
AVATAR = HERE / "liveportrait-jennifer"
TEXT = ("Hi! I'm Jennifer. It's so nice to finally see you. "
        "Tell me, how was your day? I hope you had some time to relax, "
        "because I've been looking forward to our little chat.")


def ffmpeg():
    local = HERE.parent / "tools" / "ffmpeg" / "ffmpeg"
    return str(local) if local.exists() else (shutil.which("ffmpeg") or "ffmpeg")


def speech(text, voice, rate=24000):
    tmp = Path(tempfile.mkdtemp())
    aiff, wav = tmp / "s.aiff", tmp / "s.wav"
    cmd = ["say", "-o", str(aiff)] + (["-v", voice] if voice else []) + [text]
    subprocess.run(cmd, check=True)
    subprocess.run([ffmpeg(), "-v", "error", "-y", "-i", str(aiff), "-ac", "1", "-ar", str(rate),
                    "-sample_fmt", "s16", str(wav)], check=True)
    with wave.open(str(wav)) as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0
    return pcm, rate, wav


def render_video(out, text, voice, pause=1.5):
    sys.path.insert(0, str(AVATAR))
    import cv2
    from bank_portrait import BankPortrait, Timeline
    pcm, rate, wav = speech(text, voice)
    portrait, timeline = BankPortrait(seed=1), Timeline()
    fps, ident = 25, 1
    t0 = pause  # speech starts after a short pause, like after the user stops talking
    timeline.receive(("begin", ident, (text, rate)))
    for i in range(0, len(pcm), 4800):  # synthesis blocks, all ahead of playback
        timeline.receive(("pcm", ident, pcm[i:i + 4800]))
    timeline.receive(("clock", ident, (t0, 0, len(pcm))))
    timeline.receive(("complete", ident, None))
    timeline.receive(("retire", ident, None))
    total = t0 + len(pcm) / rate + 2.0
    tmp_video = Path(tempfile.mkdtemp()) / "v.mp4"
    first = portrait.frame(0.0)
    h, w = first.shape[:2]
    vw = cv2.VideoWriter(str(tmp_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for k in range(int(total * fps)):
        now = k / fps
        seg, sample = timeline.playing(now)
        vw.write(portrait.frame(now, seg, sample / seg.rate if seg else 0.0))
    vw.release()
    subprocess.run([ffmpeg(), "-v", "error", "-y", "-i", str(tmp_video), "-itsoffset", str(t0), "-i", str(wav),
                    "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                    "-c:a", "aac", str(out)], check=True)
    print(f"Video: {out}")


def window_test(text, voice, python, avatar=AVATAR, wait=2.0, geometry="640x640+80+80"):
    pcm, rate, wav = speech(text, voice)
    reader, pipe = Pipe(duplex=False)
    ready, signal = os.pipe()
    launcher = HERE / "vis_avatar_test.py"
    proc = subprocess.Popen([python, "-B", str(launcher), str(avatar), geometry, str(signal)],
                            stdin=reader.fileno(), pass_fds=(signal,))
    os.close(signal)
    reader.close()
    print("Venter på første bilde ...")
    os.read(ready, 1)
    os.close(ready)
    print(f"Avataren vises. Tale starter om {wait:.0f} sekunder.")
    time.sleep(wait)
    for n in range(2):
        ident = time.monotonic_ns()
        pipe.send(("begin", ident, (text, rate)))
        for i in range(0, len(pcm), 4800):
            pipe.send(("pcm", ident, pcm[i:i + 4800]))
        pipe.send(("complete", ident, None))
        start = time.monotonic() + 0.25
        time.sleep(max(0.0, start - time.monotonic()))
        player = subprocess.Popen(["afplay", str(wav)])
        block = int(0.08 * rate)  # the app announces playback in 80 ms clock blocks, just before each plays
        for first in range(0, len(pcm), block):
            at = start + first / rate
            time.sleep(max(0.0, at - 0.04 - time.monotonic()))
            pipe.send(("clock", ident, (at, first, min(block, len(pcm) - first))))
        player.wait()
        pipe.send(("retire", ident, None))
        time.sleep(2.5)
    pipe.close()
    proc.wait(timeout=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="write a test video with sound here")
    ap.add_argument("--vindu", action="store_true", help="show the avatar in a window with sound")
    ap.add_argument("--tekst", default=TEXT)
    ap.add_argument("--stemme", default="Samantha", help="macOS voice (say -v '?')")
    ap.add_argument("--python", default=sys.executable, help="Python to run the avatar with (e.g. the app's)")
    ap.add_argument("--avatar", default="liveportrait-jennifer", help="avatar folder in avatar_modus (liveportrait-jennifer or liveportrait-live)")
    ap.add_argument("--vent", type=float, default=None, help="seconds before she starts talking")
    a = ap.parse_args()
    if a.video:
        render_video(a.video, a.tekst, a.stemme)
    if a.vindu:
        folder = HERE / a.avatar
        wait = a.vent if a.vent is not None else (25.0 if a.avatar == "liveportrait-live" else 2.0)
        window_test(a.tekst, a.stemme, a.python, folder, wait)
    if not a.video and not a.vindu:
        ap.print_help()


if __name__ == "__main__":
    main()
