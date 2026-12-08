
"""
AI VIRTUAL PAINTING - CREATIVE STUDIO

Index finger only       -> Draw
Index + middle finger   -> Move without drawing
Fingertip on top bar    -> Select colour or eraser
D                       -> Pen lock
+ / -                   -> Brush size
C                       -> Clear
S                       -> Save
H                       -> Hide help
Q                       -> Quit
"""

import math
import os
import sys
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/"
    "hand_landmarker.task"
)

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "hand_landmarker.task"
)

W, H = 1280, 720
HEADER = 120
SELECT_ZONE = HEADER + 20

DWELL = 0.15
LOST_GRACE = 0.6
START_FRAMES = 2
STOP_FRAMES = 2
MAX_JUMP = 350

BRUSH, ERASER = 18, 80

# BGR colours
BAR = (35, 29, 44)

COLOURS = [
    (212, 0, 255),
    (236, 170, 30),
    (40, 196, 150),
    None
]

CENTRES = [75, 453, 830, 1200]

EDGES = [
    (CENTRES[i] + CENTRES[i + 1]) // 2
    for i in range(len(CENTRES) - 1)
]

BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19),
    (19, 20)
]


# ============================================================
# CREATIVE STUDIO UI SETTINGS
# ============================================================

TOPBAR = 64
PANEL_W = 320

APP_W = W + PANEL_W
APP_H = H + TOPBAR

BG = (23, 20, 30)
PANEL = (34, 28, 43)
PANEL_CARD = (46, 38, 58)

ACCENT = (220, 80, 255)
CYAN = (255, 210, 80)
WHITE = (245, 240, 250)
MUTED = (165, 150, 180)

SUCCESS = (90, 220, 140)


# ============================================================
# ORIGINAL TOOLBAR LOGIC
# ============================================================

def tool_at(x):
    return sum(x >= edge for edge in EDGES)


def make_toolbar(selected):

    img = np.full(
        (HEADER, W, 3),
        BAR,
        np.uint8
    )

    cy = HEADER // 2

    # Selected tool background
    cv2.circle(
        img,
        (CENTRES[selected], cy),
        48,
        (76, 58, 94),
        -1,
        cv2.LINE_AA
    )

    for i, (cx, colour) in enumerate(zip(CENTRES, COLOURS)):

        if colour is None:

            # Eraser icon
            points = np.array([
                [cx - 30, cy + 5],
                [cx - 4, cy - 27],
                [cx + 32, cy - 8],
                [cx + 6, cy + 27]
            ], np.int32)

            cv2.fillPoly(
                img,
                [points],
                (155, 115, 220)
            )

            cv2.polylines(
                img,
                [points],
                True,
                WHITE,
                3,
                cv2.LINE_AA
            )

            cv2.line(
                img,
                (cx - 8, cy + 20),
                (cx + 23, cy - 15),
                WHITE,
                2,
                cv2.LINE_AA
            )

        else:

            cv2.circle(
                img,
                (cx, cy),
                22,
                colour,
                -1,
                cv2.LINE_AA
            )

            cv2.circle(
                img,
                (cx, cy),
                22,
                WHITE,
                2,
                cv2.LINE_AA
            )

        if i == selected:

            cv2.circle(
                img,
                (cx, cy),
                36,
                ACCENT,
                2,
                cv2.LINE_AA
            )

    labels = ["PINK", "CYAN", "GREEN", "ERASER"]

    for cx, label in zip(CENTRES, labels):

        size = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            1
        )[0]

        cv2.putText(
            img,
            label,
            (cx - size[0] // 2, HEADER - 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            MUTED,
            1,
            cv2.LINE_AA
        )

    return img


# ============================================================
# ORIGINAL ONE EURO FILTER
# ============================================================

class OneEuro:

    def __init__(self, min_cutoff=1.4, beta=0.02):

        self.min_cutoff = min_cutoff
        self.beta = beta

        self.reset()

    def reset(self):

        self.x = None
        self.dx = np.zeros(2)
        self.t = 0.0

    @staticmethod
    def _alpha(cutoff, dt):

        return 1.0 / (
            1.0 + 1.0 / (
                2 * math.pi * cutoff * dt
            )
        )

    def __call__(self, point, t):

        point = np.array(point, float)

        if self.x is None:

            self.x = point
            self.t = t

            return point

        dt = max(t - self.t, 1e-3)

        a = self._alpha(1.0, dt)

        self.dx = (
            a * (point - self.x) / dt
            + (1 - a) * self.dx
        )

        a = self._alpha(
            self.min_cutoff
            + self.beta * np.linalg.norm(self.dx),
            dt
        )

        self.x = (
            a * point
            + (1 - a) * self.x
        )

        self.t = t

        return self.x


# ============================================================
# ORIGINAL 3D FINGER GESTURE RECOGNITION
# ============================================================

def bend(world, mcp, pip, tip):

    a = np.subtract(world[pip], world[mcp])
    b = np.subtract(world[tip], world[pip])

    cos = np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b) + 1e-9
    )

    return math.degrees(
        math.acos(float(np.clip(cos, -1, 1)))
    )


# ============================================================
# ORIGINAL PAINTING ENGINE
# ============================================================

class Painter:

    def __init__(self):

        self.layer = np.zeros(
            (H, W, 3),
            np.uint8
        )

        self.alpha = np.zeros(
            (H, W),
            np.uint8
        )

        self.brush = BRUSH
        self.filter = OneEuro()

        self.locked = False
        self.hover = None

        self.select(0)
        self.end_stroke()

    def select(self, tool):

        self.tool = tool
        self.bar = make_toolbar(tool)

    def size(self):

        return (
            ERASER
            if COLOURS[self.tool] is None
            else self.brush
        )

    def resize_brush(self, step):

        self.brush = min(
            max(self.brush + step, 6),
            60
        )

    def clear(self):

        self.end_stroke()

        self.layer[:] = 0
        self.alpha[:] = 0

    def _stamp(self, points):

        mask = np.zeros(
            (H, W),
            np.uint8
        )

        pts = np.round(
            np.array(points) * 16
        ).astype(np.int32)

        cv2.polylines(
            mask,
            [pts],
            False,
            255,
            self.size(),
            cv2.LINE_AA,
            shift=4
        )

        x, y, w, h = cv2.boundingRect(mask)

        if not w:
            return

        roi = (
            slice(y, y + h),
            slice(x, x + w)
        )

        m = (
            mask[roi].astype(np.float32)[..., None]
            / 255
        )

        colour = COLOURS[self.tool]

        paint = np.array(
            colour or (0, 0, 0),
            np.float32
        )

        solid = 0.0 if colour is None else 255.0

        self.layer[roi] = np.rint(
            self.layer[roi] * (1 - m)
            + paint * m
        )

        self.alpha[roi] = np.rint(
            self.alpha[roi] * (1 - m[..., 0])
            + solid * m[..., 0]
        )

    def add_point(self, p):

        if self.last is None:

            self.last = self.mid = p

            self._stamp([p, p])

        elif np.linalg.norm(p - self.last) >= 2:

            mid = (self.last + p) / 2

            t = np.linspace(
                0, 1, 12
            )[:, None]

            self._stamp(
                (1 - t) ** 2 * self.mid
                + 2 * (1 - t) * t * self.last
                + t ** 2 * mid
            )

            self.last, self.mid = p, mid

    def end_stroke(self):

        if getattr(self, "last", None) is not None:

            self._stamp([
                self.mid,
                self.last
            ])

        self.last = self.mid = None

        self.pending = []
        self.starting = []

        self.stops = 0
        self.seen = 0.0

        self.filter.reset()

    @staticmethod
    def gesture(world):

        index = bend(world, 5, 6, 8)
        middle = bend(world, 9, 10, 12)

        wrist = np.array(world[0])

        two = (
            index < 50
            and middle < 35
            and np.linalg.norm(
                np.subtract(world[12], wrist)
            )
            > 0.9 * np.linalg.norm(
                np.subtract(world[8], wrist)
            )
        )

        fist = index > 95 and not two

        return index < 55 and not two, two or fist

    def update(self, pts, world, now):

        drawing = self.last is not None

        if pts is None:

            self.hover = None
            self.starting = []

            if drawing and now - self.seen > LOST_GRACE:
                self.end_stroke()

            return "NO HAND"

        if pts[8][1] < (
            HEADER - 30 if drawing else SELECT_ZONE
        ):

            self.end_stroke()

            tool = tool_at(pts[8][0])

            if self.hover is None or self.hover[0] != tool:

                self.hover = (tool, now)

            elif (
                now - self.hover[1] >= DWELL
                and tool != self.tool
            ):

                self.select(tool)

            return "SELECT"

        self.hover = None

        pointing, stop = self.gesture(world)

        if self.locked:

            pointing, stop = True, False

        if drawing and (
            now - self.seen > LOST_GRACE
            or np.linalg.norm(
                np.subtract(pts[8], self.seen_at)
            ) > MAX_JUMP
        ):

            self.end_stroke()
            drawing = False

        mode = (
            "ERASE"
            if COLOURS[self.tool] is None
            else "DRAW"
        )

        if drawing:

            self.seen = now
            self.seen_at = pts[8]

            point = self.filter(
                pts[8],
                now
            )

            if stop:

                self.pending.append(point)
                self.stops += 1

                if self.stops >= STOP_FRAMES:

                    self.end_stroke()

                    return "MOVE"

            else:

                for q in self.pending + [point]:
                    self.add_point(q)

                self.pending = []
                self.stops = 0

            return mode

        if not pointing:

            if self.starting:

                self.starting = []
                self.filter.reset()

            return "MOVE" if stop else "PAUSE"

        self.starting.append(
            self.filter(pts[8], now)
        )

        if len(self.starting) >= START_FRAMES:

            self.seen = now
            self.seen_at = pts[8]

            for q in self.starting:
                self.add_point(q)

            self.starting = []

        return mode

    def render(
        self,
        frame,
        pts,
        mode,
        help_on=True,
        fps=0
    ):

        keep = cv2.cvtColor(
            255 - self.alpha,
            cv2.COLOR_GRAY2BGR
        )

        out = cv2.add(
            cv2.multiply(
                frame,
                keep,
                scale=1 / 255
            ),
            self.layer
        )

        if pts:

            for a, b in BONES:

                cv2.line(
                    out,
                    pts[a],
                    pts[b],
                    (60, 255, 150),
                    2,
                    cv2.LINE_AA
                )

            for p in pts:

                cv2.circle(
                    out,
                    p,
                    3,
                    (0, 240, 255),
                    -1,
                    cv2.LINE_AA
                )

            cv2.circle(
                out,
                pts[8],
                self.size() // 2 + 3,
                COLOURS[self.tool] or (255, 255, 255),
                2,
                cv2.LINE_AA
            )

        out[:HEADER] = self.bar

        return out


# ============================================================
# CAMERA AND MODEL
# ============================================================

def download_model():

    if os.path.exists(MODEL_PATH):
        return

    print("Downloading hand tracking model...")

    tmp = MODEL_PATH + ".part"

    urllib.request.urlretrieve(
        MODEL_URL,
        tmp
    )

    os.replace(tmp, MODEL_PATH)


def open_camera():

    backends = (
        [cv2.CAP_DSHOW, cv2.CAP_ANY]
        if sys.platform == "win32"
        else [cv2.CAP_ANY]
    )

    for backend in backends:

        cam = cv2.VideoCapture(
            0,
            backend
        )

        cam.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*"MJPG")
        )

        cam.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        cam.set(cv2.CAP_PROP_FPS, 30)

        if cam.isOpened() and cam.read()[0]:
            return cam

        cam.release()

    raise SystemExit(
        "Camera not found. Close other apps using it."
    )


def fit(frame):

    h, w = frame.shape[:2]

    if w * H > h * W:

        cut = (w - h * W // H) // 2

        frame = frame[:, cut:w - cut]

    else:

        cut = (h - w * H // W) // 2

        frame = frame[cut:h - cut]

    return cv2.resize(
        frame,
        (W, H)
    )


# ============================================================
# UI DRAWING HELPERS
# ============================================================

def ui_text(
    img,
    text,
    x,
    y,
    size=0.5,
    colour=WHITE,
    thickness=1
):

    cv2.putText(
        img,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        size,
        colour,
        thickness,
        cv2.LINE_AA
    )


def ui_button(
    img,
    x,
    y,
    w,
    h,
    label,
    active=False
):

    colour = (
        (80, 48, 105)
        if active
        else PANEL_CARD
    )

    cv2.rectangle(
        img,
        (x, y),
        (x + w, y + h),
        colour,
        -1,
        cv2.LINE_AA
    )

    cv2.rectangle(
        img,
        (x, y),
        (x + w, y + h),
        ACCENT if active else (75, 63, 88),
        1,
        cv2.LINE_AA
    )

    text_size = cv2.getTextSize(
        label,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        1
    )[0]

    tx = x + (w - text_size[0]) // 2
    ty = y + (h + text_size[1]) // 2

    ui_text(
        img,
        label,
        tx,
        ty,
        0.45
    )


# ============================================================
# CAMERA PREVIEW
# ============================================================

def camera_preview(frame, pts):

    preview_w = 280
    preview_h = 158

    preview = cv2.resize(
        frame,
        (preview_w, preview_h),
        interpolation=cv2.INTER_AREA
    )

    if pts is not None:

        scaled = [
            (
                int(p[0] * preview_w / W),
                int(p[1] * preview_h / H)
            )
            for p in pts
        ]

        for a, b in BONES:

            cv2.line(
                preview,
                scaled[a],
                scaled[b],
                (70, 255, 150),
                2,
                cv2.LINE_AA
            )

        for p in scaled:

            cv2.circle(
                preview,
                p,
                2,
                (0, 240, 255),
                -1
            )

        cv2.circle(
            preview,
            scaled[8],
            6,
            (255, 0, 255),
            -1,
            cv2.LINE_AA
        )

    return preview


# ============================================================
# CREATIVE STUDIO COMPOSITOR
# ============================================================

def draw_studio(
    frame,
    painter,
    pts,
    mode,
    fps,
    help_on
):

    screen = np.full(
        (APP_H, APP_W, 3),
        BG,
        dtype=np.uint8
    )

    # ---------------- TOP BAR

    cv2.rectangle(
        screen,
        (0, 0),
        (APP_W, TOPBAR),
        PANEL,
        -1
    )

    ui_text(
        screen,
        "AI VIRTUAL PAINTING",
        24,
        40,
        0.72,
        WHITE,
        2
    )

    ui_text(
        screen,
        "CREATIVE STUDIO",
        340,
        39,
        0.42,
        ACCENT
    )

    tracking_colour = (
        SUCCESS
        if pts is not None
        else CYAN
    )

    tracking_text = (
        "HAND TRACKING ACTIVE"
        if pts is not None
        else "SEARCHING FOR HAND"
    )

    cv2.circle(
        screen,
        (APP_W - 245, 32),
        5,
        tracking_colour,
        -1
    )

    ui_text(
        screen,
        tracking_text,
        APP_W - 230,
        38,
        0.40,
        WHITE
    )

    # ---------------- CANVAS

    canvas_bg = np.full(
        (H, W, 3),
        (22, 19, 29),
        dtype=np.uint8
    )

    canvas_view = painter.render(
        canvas_bg,
        None,
        mode,
        False,
        fps
    )

    screen[
        TOPBAR:TOPBAR + H,
        0:W
    ] = canvas_view

    # ---------------- SIDE PANEL

    panel_x = W

    cv2.rectangle(
        screen,
        (panel_x, TOPBAR),
        (APP_W, APP_H),
        PANEL,
        -1
    )

    # Camera title
    ui_text(
        screen,
        "LIVE CAMERA",
        panel_x + 20,
        TOPBAR + 34,
        0.52,
        WHITE
    )

    # Camera image
    preview = camera_preview(
        frame,
        pts
    )

    px = panel_x + 20
    py = TOPBAR + 48

    screen[
        py:py + 158,
        px:px + 280
    ] = preview

    cv2.rectangle(
        screen,
        (px, py),
        (px + 280, py + 158),
        ACCENT,
        1
    )

    # Tracking status
    cv2.rectangle(
        screen,
        (panel_x + 20, TOPBAR + 222),
        (panel_x + 300, TOPBAR + 282),
        PANEL_CARD,
        -1
    )

    ui_text(
        screen,
        "CURRENT MODE",
        panel_x + 34,
        TOPBAR + 245,
        0.35,
        MUTED
    )

    ui_text(
        screen,
        mode,
        panel_x + 34,
        TOPBAR + 270,
        0.55,
        ACCENT,
        2
    )

    ui_text(
        screen,
        f"{fps:.0f} FPS",
        panel_x + 225,
        TOPBAR + 265,
        0.38,
        WHITE
    )

    # Colour section
    ui_text(
        screen,
        "COLOURS & TOOLS",
        panel_x + 20,
        TOPBAR + 315,
        0.46,
        WHITE
    )

    for i, colour in enumerate(COLOURS):

        bx = panel_x + 20 + i * 70
        by = TOPBAR + 330

        cv2.rectangle(
            screen,
            (bx, by),
            (bx + 48, by + 40),
            PANEL_CARD,
            -1
        )

        if colour is None:

            ui_text(
                screen,
                "ERASE",
                bx + 4,
                by + 24,
                0.31,
                WHITE
            )

        else:

            cv2.circle(
                screen,
                (bx + 24, by + 20),
                12,
                colour,
                -1,
                cv2.LINE_AA
            )

        if painter.tool == i:

            cv2.rectangle(
                screen,
                (bx, by),
                (bx + 48, by + 40),
                ACCENT,
                2
            )

    # Brush size
    ui_text(
        screen,
        "BRUSH SIZE",
        panel_x + 20,
        TOPBAR + 410,
        0.45,
        WHITE
    )

    ui_button(
        screen,
        panel_x + 20,
        TOPBAR + 420,
        60,
        38,
        "-"
    )

    ui_text(
        screen,
        f"{painter.brush} PX",
        panel_x + 125,
        TOPBAR + 445,
        0.45,
        WHITE
    )

    ui_button(
        screen,
        panel_x + 220,
        TOPBAR + 420,
        60,
        38,
        "+"
    )

    # Save and clear
    ui_button(
        screen,
        panel_x + 20,
        TOPBAR + 480,
        130,
        40,
        "SAVE ARTWORK"
    )

    ui_button(
        screen,
        panel_x + 160,
        TOPBAR + 480,
        140,
        40,
        "CLEAR CANVAS"
    )

    # Pen lock
    ui_button(
        screen,
        panel_x + 20,
        TOPBAR + 535,
        280,
        40,
        (
            "PEN LOCK: ON"
            if painter.locked
            else "PEN LOCK: OFF"
        ),
        painter.locked
    )

    # Gesture guide
    if help_on:

        ui_text(
            screen,
            "GESTURE GUIDE",
            panel_x + 20,
            TOPBAR + 610,
            0.42,
            ACCENT
        )

        ui_text(
            screen,
            "Index finger: Draw",
            panel_x + 20,
            TOPBAR + 635,
            0.36,
            MUTED
        )

        ui_text(
            screen,
            "Index + middle: Move",
            panel_x + 20,
            TOPBAR + 660,
            0.36,
            MUTED
        )

        ui_text(
            screen,
            "D: Lock   H: Help   Q: Quit",
            panel_x + 20,
            TOPBAR + 690,
            0.34,
            MUTED
        )

    return screen


# ============================================================
# SAVE ARTWORK
# ============================================================

def save_artwork(painter):

    painter.end_stroke()

    name = (
        f"painting_{int(time.time())}.png"
    )

    artwork_h = H - HEADER

    background = np.full(
        (artwork_h, W, 3),
        (22, 19, 29),
        dtype=np.uint8
    )

    alpha = painter.alpha[HEADER:, :]
    layer = painter.layer[HEADER:, :, :]

    keep = cv2.cvtColor(
        255 - alpha,
        cv2.COLOR_GRAY2BGR
    )

    artwork = cv2.add(
        cv2.multiply(
            background,
            keep,
            scale=1 / 255
        ),
        layer
    )

    if cv2.imwrite(name, artwork):

        print("Saved:", name)

    else:

        print("Could not save artwork.")


# ============================================================
# MOUSE CONTROLS
# ============================================================

def create_mouse_handler(painter):

    def on_mouse(event, x, y, flags, param):

        if event != cv2.EVENT_LBUTTONDOWN:
            return

        # Canvas toolbar selection
        if x < W:

            local_y = y - TOPBAR

            if 0 <= local_y < HEADER:

                painter.end_stroke()
                painter.select(tool_at(x))

            return

        local_x = x - W
        local_y = y - TOPBAR

        # Sidebar colours and eraser
        if 330 <= local_y <= 370:

            for i in range(4):

                left = 20 + i * 70

                if left <= local_x <= left + 48:

                    painter.end_stroke()
                    painter.select(i)

                    return

        # Brush controls
        if 420 <= local_y <= 458:

            if 20 <= local_x <= 80:

                painter.resize_brush(-4)

            elif 220 <= local_x <= 280:

                painter.resize_brush(4)

        # Save and clear
        if 480 <= local_y <= 520:

            if 20 <= local_x <= 150:

                save_artwork(painter)

            elif 160 <= local_x <= 300:

                painter.clear()

        # Pen lock
        if 535 <= local_y <= 575:

            if 20 <= local_x <= 300:

                painter.end_stroke()
                painter.locked = not painter.locked

    return on_mouse


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():

    download_model()

    with open(MODEL_PATH, "rb") as f:
        model = f.read()

    options = mp.tasks.vision.HandLandmarkerOptions(

        base_options=mp.tasks.BaseOptions(
            model_asset_buffer=model
        ),

        running_mode=mp.tasks.vision.RunningMode.VIDEO,

        num_hands=1,

        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3
    )

    cam = open_camera()

    painter = Painter()

    title = "AI Virtual Painting - Creative Studio"

    cv2.namedWindow(
        title,
        cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO
    )

    cv2.resizeWindow(
        title,
        APP_W,
        APP_H
    )

    cv2.setMouseCallback(
        title,
        create_mouse_handler(painter)
    )

    start = time.monotonic()
    previous = start

    last_ts = -1

    fps = 0.0
    help_on = True

    try:

        with mp.tasks.vision.HandLandmarker.create_from_options(
            options
        ) as detector:

            while True:

                ok, frame = cam.read()

                if not ok:
                    print("Camera frame unavailable.")
                    break

                frame = cv2.flip(
                    fit(frame),
                    1
                )

                now = time.monotonic()

                fps = (
                    0.9 * fps
                    + 0.1 / max(now - previous, 1e-3)
                )

                previous = now

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                last_ts = max(
                    int((now - start) * 1000),
                    last_ts + 1
                )

                result = detector.detect_for_video(
                    image,
                    last_ts
                )

                pts = None
                world = None

                if result.hand_landmarks:

                    pts = [
                        (
                            int(p.x * W),
                            int(p.y * H)
                        )
                        for p in result.hand_landmarks[0]
                    ]

                    world = [
                        (
                            p.x,
                            p.y,
                            p.z
                        )
                        for p in result.hand_world_landmarks[0]
                    ]

                mode = painter.update(
                    pts,
                    world,
                    now
                )

                screen = draw_studio(
                    frame,
                    painter,
                    pts,
                    mode,
                    fps,
                    help_on
                )

                cv2.imshow(
                    title,
                    screen
                )

                key = cv2.waitKey(1) & 0xFF

                if (
                    key == ord("q")
                    or cv2.getWindowProperty(
                        title,
                        cv2.WND_PROP_VISIBLE
                    ) < 1
                ):
                    break

                if key in (
                    ord("1"),
                    ord("2"),
                    ord("3"),
                    ord("4")
                ):

                    painter.end_stroke()

                    painter.select(
                        key - ord("1")
                    )

                elif key in (
                    ord("+"),
                    ord("=")
                ):

                    painter.resize_brush(4)

                elif key == ord("-"):

                    painter.resize_brush(-4)

                elif key == ord("c"):

                    painter.clear()

                elif key == ord("d"):

                    painter.end_stroke()

                    painter.locked = not painter.locked

                elif key == ord("h"):

                    help_on = not help_on

                elif key == ord("s"):

                    save_artwork(painter)

    finally:

        cam.release()

        cv2.destroyAllWindows()

        print("AI Virtual Painting closed.")


if __name__ == "__main__":
    main()
