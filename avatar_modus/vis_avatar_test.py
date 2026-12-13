"""Start an avatar folder the way the Jennifer app's vis_avatar.py does (for testing outside the app)."""
from multiprocessing.connection import Connection
import json
import os
from pathlib import Path
import sys
import tkinter as tk


def main():
    directory, geometry, ready_fd = sys.argv[1:4]
    sys.path.insert(0, str(Path(directory).resolve(strict=True)))
    from studio_view import StudioWindow, cv2
    cv2.setNumThreads(3)
    root = tk.Tk()
    if '--skjult-test' in sys.argv:
        root.withdraw()
    options = {}
    if '--motor-options' in sys.argv:
        options['portrait_options'] = json.loads(sys.argv[sys.argv.index('--motor-options') + 1])
    view = StudioWindow(root, Connection(0, readable=True, writable=False), geometry, **options)
    draw_frame = view.draw

    def first_draw(image):
        draw_frame(image)
        view.draw = draw_frame
        fd = int(ready_fd)
        try:
            os.write(fd, b'1')
        finally:
            os.close(fd)

    view.draw = first_draw
    root.mainloop()
    return int(view.failed)


if __name__ == '__main__':
    sys.exit(main())
