"""Draws the warehouse as images (Pillow), for GIFs and for the live viewer.

Copyright (c) 2026 Muhammad Zeeshan Younas
"""
from __future__ import annotations

import shutil
import subprocess
from typing import List, Optional

from PIL import Image, ImageDraw, ImageFont

from .env import IDLE, PICKING, RETURNING, SHELF, STATION, TO_SHELF, TO_STATION, WarehouseEnv

BG = (247, 247, 245)
AISLE = (236, 236, 232)
EXIT_LANE = (226, 232, 238)
GRID = (222, 222, 217)
SHELF_HOME = (214, 212, 205)
SHELF_FILL = (139, 115, 85)
SHELF_EDGE = (96, 78, 56)
STATION_FILL = (46, 139, 87)
TEXT = (40, 40, 40)
MUTED = (110, 110, 110)
ROBOT = {
    IDLE: (150, 150, 150),
    TO_SHELF: (52, 120, 200),
    TO_STATION: (230, 126, 34),
    PICKING: (46, 139, 87),
    RETURNING: (142, 98, 190),
}
STUCK = (200, 40, 40)
LEGEND = [("to shelf", ROBOT[TO_SHELF]), ("to station", ROBOT[TO_STATION]),
          ("picking", ROBOT[PICKING]), ("returning", ROBOT[RETURNING]), ("stuck", STUCK)]


def _font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        try:
            return ImageFont.truetype("arial.ttf", size)
        except OSError:
            return ImageFont.load_default()


def draw_frame(env: WarehouseEnv, cell: int = 28, title: Optional[str] = None) -> Image.Image:
    """Return one RGB image of the current state of the warehouse."""
    top, bottom = 44, 30
    W, H = env.width * cell, env.height * cell
    img = Image.new("RGB", (W, H + top + bottom), BG)
    d = ImageDraw.Draw(img)
    f_big, f_small = _font(16), _font(12)

    m = env.metrics()
    d.text((8, 4), title or "Warehouse robots", fill=TEXT, font=f_big)
    hud = (f"step {env.t}   robots {env.n_robots}   delivered {env.delivered}   "
           f"per 1000 steps {m['throughput_per_1000']:.0f}   stuck {m['stuck_now']}")
    d.text((8, 25), hud, fill=MUTED, font=f_small)

    for r in range(env.height):
        for c in range(env.width):
            x, y = c * cell, top + r * cell
            kind = env.grid[r][c]
            fill = EXIT_LANE if r == env.height - 1 else AISLE
            if kind == SHELF:
                fill = SHELF_HOME
            d.rectangle([x, y, x + cell - 1, y + cell - 1], fill=fill, outline=GRID)
            if kind == STATION:
                d.rectangle([x + 2, y + 2, x + cell - 3, y + cell - 3], outline=STATION_FILL, width=3)
            if kind == SHELF and env.shelf_present[(r, c)]:
                d.rectangle([x + 4, y + 4, x + cell - 5, y + cell - 5], fill=SHELF_FILL, outline=SHELF_EDGE)

    for rb in env.robots:
        x, y = rb.pos[1] * cell, top + rb.pos[0] * cell
        if rb.carrying:   # the shelf rides on the robot
            d.rectangle([x + 3, y + 3, x + cell - 4, y + cell - 4], fill=SHELF_FILL, outline=SHELF_EDGE)
        pad = 7
        d.ellipse([x + pad, y + pad, x + cell - pad - 1, y + cell - pad - 1],
                  fill=ROBOT[rb.state], outline=(255, 255, 255), width=1)
        if rb.wait >= env.stuck_after:
            d.ellipse([x + 2, y + 2, x + cell - 3, y + cell - 3], outline=STUCK, width=3)

    x = 8
    y = top + H + 8
    for name, color in LEGEND:
        if name == "stuck":
            d.ellipse([x, y, x + 12, y + 12], outline=color, width=3)
        else:
            d.ellipse([x, y, x + 12, y + 12], fill=color)
        d.text((x + 18, y - 1), name, fill=MUTED, font=f_small)
        x += 30 + int(d.textlength(name, font=f_small))
    d.rectangle([x, y, x + 12, y + 12], fill=SHELF_FILL, outline=SHELF_EDGE)
    d.text((x + 18, y - 1), "shelf", fill=MUTED, font=f_small)
    x += 30 + int(d.textlength("shelf", font=f_small))
    d.rectangle([x, y, x + 12, y + 12], outline=STATION_FILL, width=3)
    d.text((x + 18, y - 1), "packing station", fill=MUTED, font=f_small)
    return img


def save_gif(frames: List[Image.Image], path: str, fps: int = 10) -> None:
    """Save frames as an animated GIF with one shared colour palette."""
    base = frames[0].quantize(colors=64, method=Image.Quantize.MEDIANCUT)
    pal = [f.quantize(palette=base, dither=Image.Dither.NONE) for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=int(1000 / fps),
                loop=0, optimize=True)


def side_by_side(left: Image.Image, right: Image.Image, gap: int = 16) -> Image.Image:
    """Join two frames into one image."""
    out = Image.new("RGB", (left.width + gap + right.width, max(left.height, right.height)), BG)
    out.paste(left, (0, 0))
    out.paste(right, (left.width + gap, 0))
    return out


def save_mp4(frames: List[Image.Image], path: str, fps: int = 10) -> bool:
    """Save frames as an MP4 video. Needs ffmpeg on the PATH; returns False without it."""
    if shutil.which("ffmpeg") is None:
        return False
    w, h = frames[0].size
    w2, h2 = w - w % 2, h - h % 2
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-vf", f"crop={w2}:{h2}:0:0",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    return proc.wait() == 0
