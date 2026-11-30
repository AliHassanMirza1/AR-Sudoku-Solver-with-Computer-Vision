# Pictures for the surface tracking slide, made from the synthetic test
# scenes (no photos needed). Run from the repo root: python3 slides/make_ar_figures.py

import os
import sys

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "app", "py"), os.path.join(ROOT, "tests")]

from synthetic import scene  # noqa: E402
from track import SurfaceTracker, transform  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
BLUE = (200, 90, 20)
SPOT = (40, 220, 255)
BOARD = np.float32([[210, 150], [410, 160], [420, 350], [200, 340]])


def save(name, img):
    cv2.imwrite(os.path.join(OUT, name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])


def draw_board(img, corners):
    """A virtual board: a 9 x 9 grid bent onto its corners."""
    h = cv2.getPerspectiveTransform(np.float32([[0, 0], [9, 0], [9, 9], [0, 9]]), np.float32(corners))
    for i in range(10):
        width = 3 if i % 3 == 0 else 1
        for line in ([[i, 0], [i, 9]], [[0, i], [9, i]]):
            a, b = transform(line, h)
            cv2.line(img, tuple(np.int32(a)), tuple(np.int32(b)), BLUE, width, cv2.LINE_AA)


def draw_spots(img, points):
    for x, y in np.float32(points).reshape(-1, 2):
        cv2.circle(img, (int(x), int(y)), 6, SPOT, -1, cv2.LINE_AA)
        cv2.circle(img, (int(x), int(y)), 6, (0, 0, 0), 2, cv2.LINE_AA)


def camera(step, steps):
    """The camera moves and turns a little each frame, and ends up tilted."""
    t = step / steps
    src = np.float32([[0, 0], [640, 0], [640, 480], [0, 480]])
    dst = src + t * np.float32([[90, 60], [30, 20], [-20, -40], [70, -10]])
    rot = np.vstack([cv2.getRotationMatrix2D((320, 240), 25 * t, 1.0), [0, 0, 1]])
    return rot @ cv2.getPerspectiveTransform(src, dst)


def tracking():
    frame = scene(None, seed=3)
    tracker = SurfaceTracker(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), BOARD)
    before = frame.copy()
    draw_board(before, BOARD)
    draw_spots(before, tracker.ref_points)

    steps = 40
    for step in range(1, steps + 1):
        moved = cv2.warpPerspective(frame, camera(step, steps), (640, 480), borderMode=cv2.BORDER_REFLECT)
        tracker.update(cv2.cvtColor(moved, cv2.COLOR_BGR2GRAY))
    after = moved.copy()
    draw_board(after, tracker.corners)
    draw_spots(after, tracker.points)
    save("track_before.jpg", before)
    save("track_after.jpg", after)
    print("tracking:", tracker.state)


if __name__ == "__main__":
    tracking()
