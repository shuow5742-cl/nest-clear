"""用于实时画面的灰色针尖保持标记。"""

import cv2

from .tip_display import HOLD_TEXT


def held_marker(image, uv, labels, *, radius=34, size=26):
    """Draw a dashed box and cross at the last displayed tip."""
    x, y = map(round, uv)
    gray = (112, 112, 112)
    def dashed(a, b):
        dx, dy = (b[0] - a[0], b[1] - a[1])
        length = max(abs(dx), abs(dy))
        for start in range(0, length, 14):
            stop = min(start + 8, length)
            p, q = [(round(a[0] + n * dx / length), round(a[1] + n * dy / length)) for n in (start, stop)]
            cv2.line(image, p, q, (248, 248, 248), 4)
            cv2.line(image, p, q, gray, 2)
    corners = ((x-radius, y-radius), (x+radius, y-radius), (x+radius, y+radius), (x-radius, y+radius))
    for a, b in zip(corners, corners[1:] + corners[:1]):
        dashed(a, b)
    dashed((x-radius//2, y), (x+radius//2, y))
    dashed((x, y-radius//2), (x, y+radius//2))
    labels.append(((max(0, min(image.shape[1] - 5*size, x+radius+8)), max(0, y-radius)),
                   HOLD_TEXT, 'Tip temporarily lost', gray, size))
