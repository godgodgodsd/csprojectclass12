"""
Brush Engine
Supports:
- Round brush
- Square brush
- Spray brush
- Eraser

"""

import cv2
import numpy as np


class BrushEngine:

    def __init__(self):
        self.brush_type = "round"
        self.color = (0, 0, 255)
        self.base_size = 8

    def set_brush(self, brush_type):
        self.brush_type = brush_type

    def set_color(self, color):
        self.color = color

    def set_size(self, size):
        self.base_size = size

    def draw(self, canvas, point, prev_point=None, velocity=0):
        size = self.base_size
        color = (*self.color, 255)
        thickness = max(1, size * 2)

        if self.brush_type == "round":
            if prev_point is not None and prev_point != point:
                cv2.line(canvas, prev_point, point, color, thickness, cv2.LINE_AA)
                cv2.circle(canvas, point, size, color, -1, cv2.LINE_AA)
            else:
                cv2.circle(canvas, point, size, color, -1, cv2.LINE_AA)

        elif self.brush_type == "square":
            if prev_point is not None and prev_point != point:
                dx = point[0] - prev_point[0]
                dy = point[1] - prev_point[1]
                dist = (dx * dx + dy * dy) ** 0.5
                step = max(1, size // 2)
                steps = max(1, int(dist / step))
                for s in range(steps + 1):
                    t = s / steps
                    ix = int(round(prev_point[0] + t * dx))
                    iy = int(round(prev_point[1] + t * dy))
                    cv2.rectangle(
                        canvas,
                        (ix - size, iy - size),
                        (ix + size, iy + size),
                        color,
                        -1
                    )
            else:
                x, y = point
                cv2.rectangle(
                    canvas,
                    (x - size, y - size),
                    (x + size, y + size),
                    color,
                    -1
                )

        elif self.brush_type == "spray":
            h, w = canvas.shape[:2]
            if prev_point is not None and prev_point != point:
                dx = point[0] - prev_point[0]
                dy = point[1] - prev_point[1]
                dist = (dx * dx + dy * dy) ** 0.5
                step = max(2, size)
                steps = max(1, int(dist / step))
                count_per_step = max(2, size * 2)
                for s in range(steps + 1):
                    t = s / steps
                    cx = int(round(prev_point[0] + t * dx))
                    cy = int(round(prev_point[1] + t * dy))
                    offsets = np.random.randint(-size, size + 1, size=(count_per_step, 2), dtype=np.int32)
                    pts = offsets + np.array([cx, cy], dtype=np.int32)
                    valid = (
                        (pts[:, 0] >= 0) & (pts[:, 0] < w) &
                        (pts[:, 1] >= 0) & (pts[:, 1] < h)
                    )
                    valid_pts = pts[valid]
                    if valid_pts.size:
                        canvas[valid_pts[:, 1], valid_pts[:, 0]] = color
            else:
                count = max(1, size * 3)
                offsets = np.random.randint(-size, size + 1, size=(count, 2), dtype=np.int32)
                pts = offsets + np.array([point[0], point[1]], dtype=np.int32)
                valid = (
                    (pts[:, 0] >= 0) & (pts[:, 0] < w) &
                    (pts[:, 1] >= 0) & (pts[:, 1] < h)
                )
                valid_pts = pts[valid]
                if valid_pts.size:
                    canvas[valid_pts[:, 1], valid_pts[:, 0]] = color

        elif self.brush_type == "eraser":
            eraser_color = (0, 0, 0, 0)
            if prev_point is not None and prev_point != point:
                cv2.line(canvas, prev_point, point, eraser_color, thickness, cv2.LINE_AA)
                cv2.circle(canvas, point, size, eraser_color, -1, cv2.LINE_AA)
            else:
                cv2.circle(canvas, point, size, eraser_color, -1, cv2.LINE_AA)

        else:
            # Fallback to round brush for unknown brush ids.
            if prev_point is not None and prev_point != point:
                cv2.line(canvas, prev_point, point, color, thickness, cv2.LINE_AA)
                cv2.circle(canvas, point, size, color, -1, cv2.LINE_AA)
            else:
                cv2.circle(canvas, point, size, color, -1, cv2.LINE_AA)
