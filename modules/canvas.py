
import cv2
import numpy as np


class DrawingCanvas:

    def __init__(self, width=640, height=480):

        self.width = width
        self.height = height

        self.canvas = np.zeros(
            (height, width, 3),
            dtype=np.uint8
        )

        self.glow_layer = np.zeros_like(self.canvas)

        self.colors = {
            "pink": (255, 20, 147),
            "cyan": (255, 220, 0),
            "purple": (220, 80, 255),
            "green": (80, 255, 100),
            "yellow": (0, 220, 255),
            "white": (255, 255, 255)
        }

        self.current_color = self.colors["pink"]
        self.brush_size = 3
        self.eraser = False

    def set_color(self, name):
        if name in self.colors:
            self.current_color = self.colors[name]
            self.eraser = False

    def set_brush_size(self, size):
        self.brush_size = max(1, min(15, int(size)))

    def toggle_eraser(self):
        self.eraser = not self.eraser

    def reset_stroke(self):
        pass

    def clear(self):
        self.canvas[:] = 0
        self.glow_layer[:] = 0

    def draw_segment(self, start, end):

        if start is None or end is None:
            return

        x1, y1 = map(int, start)
        x2, y2 = map(int, end)

        if self.eraser:

            cv2.line(
                self.canvas,
                (x1, y1),
                (x2, y2),
                (0, 0, 0),
                28,
                cv2.LINE_AA
            )

            cv2.line(
                self.glow_layer,
                (x1, y1),
                (x2, y2),
                (0, 0, 0),
                40,
                cv2.LINE_AA
            )

            return

        cv2.line(
            self.canvas,
            (x1, y1),
            (x2, y2),
            self.current_color,
            self.brush_size * 2,
            cv2.LINE_AA
        )

        cv2.circle(
            self.canvas,
            (x2, y2),
            self.brush_size,
            self.current_color,
            -1,
            cv2.LINE_AA
        )

        cv2.line(
            self.glow_layer,
            (x1, y1),
            (x2, y2),
            self.current_color,
            self.brush_size * 5,
            cv2.LINE_AA
        )

    def get_image(self):

        if self.eraser:
            return self.canvas.copy()

        glow = cv2.GaussianBlur(
            self.glow_layer,
            (0, 0),
            sigmaX=5,
            sigmaY=5
        )

        result = cv2.addWeighted(
            self.canvas,
            1.0,
            glow,
            0.25,
            0
        )

        return result

    def save(self, path):
        return cv2.imwrite(path, self.get_image())
