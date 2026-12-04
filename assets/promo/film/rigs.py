"""New poses cut and bent out of the approved sprite atlas.

Every rig returns a native-resolution RGBA drawing plus the anchor (the pixel
that touches the ground, or the thorax for the flying moth). Arguments are
quantised by the callers' helpers so drawings are cached between frames.
"""

from __future__ import annotations

import json
from functools import lru_cache
from math import pi, sin
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
INK = (45, 14, 40, 255)


@lru_cache(maxsize=1)
def atlas() -> tuple[Image.Image, dict]:
    return Image.open(HERE / "cast.png").convert("RGBA"), json.loads(
        (HERE / "cast.json").read_text()
    )


@lru_cache(maxsize=32)
def cell_of(name: str) -> Image.Image:
    image, boxes = atlas()
    return image.crop(boxes[name])


def q(value: float, steps: float = 12) -> float:
    """Quantise a pose parameter so the cache can hit."""
    return round(value * steps) / steps


def warp(image: Image.Image, shift, mesh: int = 9) -> Image.Image:
    """Bend a drawing without cutting it: output(x, y) samples (x-dx, y-dy)."""
    quads = []
    w, h = image.size
    for top in range(0, h, mesh):
        for left in range(0, w, mesh):
            right, bottom = min(w, left + mesh), min(h, top + mesh)
            corners = ((left, top), (left, bottom), (right, bottom), (right, top))
            flat = []
            for x, y in corners:
                dx, dy = shift(x, y)
                flat.extend((x - dx, y - dy))
            quads.append(((left, top, right, bottom), flat))
    return (
        image.convert("RGBa")
        .transform(image.size, Image.Transform.MESH, quads, Image.Resampling.BICUBIC)
        .convert("RGBA")
    )


def paint_on(image: Image.Image, draw_fn, factor: int = 3) -> Image.Image:
    """Draw antialiased retouching on a copy, never outside the silhouette."""
    over = Image.new("RGBA", (image.width * factor, image.height * factor))
    draw_fn(ImageDraw.Draw(over), factor)
    over = over.resize(image.size, Image.Resampling.LANCZOS)
    out = image.copy()
    keep = image.getchannel("A").point(lambda a: 255 if a > 40 else 0)
    over.putalpha(ImageChops.multiply(over.getchannel("A"), keep))
    out.alpha_composite(over)
    return out


def _s(values, factor):
    return [round(v * factor) for v in values]


def _ellipse(d, f, cx, cy, rx, ry, fill, outline=None, width=0):
    d.ellipse(
        _s((cx - rx, cy - ry, cx + rx, cy + ry), f),
        fill=fill,
        outline=outline,
        width=round(width * f),
    )


def _line(d, f, points, fill, width):
    d.line(
        [tuple(_s(p, f)) for p in points],
        fill=fill,
        width=round(width * f),
        joint="curve",
    )


# --- bug ------------------------------------------------------------------

BUG_ANCHOR = (122.0, 224.0)
BUG_EYES = ((156, 124.5, 22.5, 23.5), (221, 115, 14.5, 21))


@lru_cache(maxsize=2048)
def bug(
    legs: float = 0.0,
    step: float = 0.0,
    antenna: float = 0.0,
    blink: bool = False,
    look: tuple[float, float] = (0.6, -0.4),
    mouth: str = "smile",
):
    """legs: stride phase 0..1. step: stride size 0..1. antenna: sway -1..1."""
    image = cell_of("bug")

    def eyes(d, f):
        for cx, cy, rx, ry in BUG_EYES:
            if blink:
                _ellipse(d, f, cx, cy, rx + 1, ry + 1, (240, 84, 142, 255))
                _line(d, f, ((cx - rx, cy), (cx, cy + 8), (cx + rx, cy)), INK, 5)
                continue
            _ellipse(d, f, cx, cy, rx - 1.5, ry - 1.5, (250, 231, 202, 255))
            px = cx + look[0] * rx * 0.42
            py = cy + look[1] * ry * 0.40
            pr = rx * (0.50 if mouth != "o" else 0.40)
            _ellipse(d, f, px, py, pr, pr * 1.18, INK)
            _ellipse(
                d,
                f,
                px + pr * 0.28,
                py - pr * 0.45,
                pr * 0.3,
                pr * 0.3,
                (255, 246, 226, 255),
            )

    image = paint_on(image, eyes)
    if mouth != "smile":

        def lips(d, f):
            _ellipse(d, f, 196, 157, 21, 17, (242, 87, 143, 255))
            if mouth == "o":
                _ellipse(d, f, 196, 158, 9, 11, INK)
                _ellipse(d, f, 196, 163, 5, 4, (230, 80, 130, 255))
            elif mouth == "worry":
                _line(d, f, ((183, 164), (196, 154), (209, 164)), INK, 5)
            else:  # grin
                d.chord(_s((176, 138, 216, 172), f), 5, 175, fill=INK)

        image = paint_on(image, lips)

    def bend(x, y):
        dx = dy = 0.0
        if y < 84:  # antennae trail behind the body
            weight = min(1.0, (84 - y) / 70) ** 1.5
            dx += antenna * 17 * weight
        if y > 162:  # legs scurry in alternating groups
            weight = min(1.0, (y - 162) / 52)
            wave = sin(2 * pi * legs + x / 17.0)
            dx += step * 13 * weight * wave
            dy -= step * 9 * weight * max(0.0, wave)
        return dx, dy

    return warp(image, bend), BUG_ANCHOR


# --- wizard ---------------------------------------------------------------

# anchor x of the feet, eye boxes (inside the spectacles), scarf tail reach
WIZARD = {
    "idle": ((101.0, 224.0), ((91, 69, 108, 77), (119.5, 67, 132, 75.5)), 66),
    "shock": ((101.0, 224.0), (), 66),
    "proud": ((100.0, 224.0), (), 62),
    "strike": ((120.0, 224.0), ((141, 92, 157, 102), (174, 96, 183, 106)), 80),
    "run_a": ((125.0, 222.0), (), 92),
    "run_b": ((118.0, 222.0), (), 92),
    "jump": ((112.0, 222.0), (), 66),
}
SKIN = (186, 103, 50, 255)


def _startle(d, f):
    """Redraw the idle face: wide eyes, raised brows, open mouth."""
    for cx, cy, rx in ((99.0, 72.5, 9.0), (125.5, 71.0, 6.5)):
        _ellipse(d, f, cx, cy, rx, 8.0, (250, 236, 214, 255), INK, 1.4)
        _ellipse(d, f, cx + 1.5, cy + 0.5, 2.7, 3.2, INK)
    # Brows lift off the spectacles.
    _line(d, f, ((88, 58), (97, 54), (108, 57)), INK, 3.6)
    _line(d, f, ((118, 56), (126, 52), (134, 56)), INK, 3.6)
    d.rectangle(_s((99, 83, 121, 93), f), fill=SKIN)
    _ellipse(d, f, 112, 89, 5.6, 6.4, INK)
    _ellipse(d, f, 112, 92, 3.4, 2.4, (204, 86, 82, 255))


@lru_cache(maxsize=1024)
def wizard(
    pose: str = "idle", flutter: float = 0.0, blink: bool = False, wind: float = 0.4
):
    """flutter: scarf phase 0..1. wind: how hard the scarf and hat tip move."""
    anchor, eyes, reach = WIZARD[pose]
    image = cell_of("wizard_idle" if pose == "shock" else "wizard_" + pose)
    if pose == "shock":
        image = paint_on(image, _startle)
    if blink and eyes:

        def lids(d, f):
            for x0, y0, x1, y1 in eyes:
                d.rectangle(_s((x0, y0 - 1, x1, y1 + 1), f), fill=SKIN)
                _line(
                    d,
                    f,
                    ((x0, y1 - 3), ((x0 + x1) / 2, y1 - 1), (x1, y1 - 3)),
                    INK,
                    2.4,
                )

        image = paint_on(image, lids)

    def cloth(x, y):
        dx = dy = 0.0
        if x < reach and 40 < y < 175:
            weight = ((reach - x) / reach) ** 1.3
            edge = min(1.0, (y - 40) / 25, (175 - y) / 25)
            dy = wind * 11 * weight * edge * sin(x * 0.11 + 2 * pi * flutter)
            dx = wind * 4 * weight * edge * sin(x * 0.07 + 2 * pi * flutter + 1.4)
        return dx, dy

    return warp(image, cloth), anchor


# --- printer --------------------------------------------------------------

PRINTER_ANCHOR = (122.0, 226.0)
PRINTER_SLOT = (128.0, 169.0)
BLUE = (56, 112, 228, 255)
NAVY = (14, 16, 60, 255)


@lru_cache(maxsize=256)
def printer(
    face: str = "smug", blink: bool = False, look: float = 0.0, lamp: bool = False
):
    image = cell_of("printer_" + face)
    boxes = {
        "smug": ((79, 70, 134, 99), (138, 66, 184, 97)),
        "alarm": ((76, 55, 128, 105), (132, 55, 180, 105)),
        "calm": ((80, 68, 132, 100), (138, 68, 182, 98)),
    }[face]

    def eyes(d, f):
        if blink:
            for x0, y0, x1, y1 in boxes:
                d.ellipse(_s((x0, y0, x1, y1), f), fill=BLUE)
                mid = (y0 + y1) / 2
                _line(
                    d,
                    f,
                    ((x0 + 3, mid), ((x0 + x1) / 2, mid + 7), (x1 - 3, mid)),
                    NAVY,
                    5,
                )
        elif face == "smug" and abs(look) > 0.05:
            # Slide the pupils under the heavy lids to follow the suspect.
            for cx, cy, x0 in ((107, 84, 83), (160, 80, 138)):
                d.ellipse(
                    _s((x0 + 4, cy - 7, x0 + 44, cy + 9), f), fill=(250, 233, 183, 255)
                )
                px = cx + look * 15
                d.pieslice(_s((px - 7, cy - 14, px + 7, cy + 6), f), 0, 180, fill=NAVY)
        if lamp:
            d.rectangle(_s((104, 4, 127, 12), f), fill=(255, 216, 120, 255))

    return paint_on(image, eyes), PRINTER_ANCHOR


# --- CRT computer ---------------------------------------------------------

COMPUTER_ANCHOR = (100.0, 224.0)
SCREEN = ((79, 26), (169, 40), (161, 114), (72, 104))
CYAN = (100, 236, 224, 255)
DEEP = (27, 33, 70, 255)


@lru_cache(maxsize=512)
def computer(face: str = "smile", look: float = 0.5, phase: float = 0.0):
    """The tube is redrawn from scratch: smile, blink, scan, focus, found, wow."""
    image = cell_of("computer")

    def screen(d, f):
        d.polygon([tuple(_s(p, f)) for p in SCREEN], fill=DEEP)
        lx, ly, rx, ry = 106 + look * 5, 68.0, 146 + look * 5, 74.0
        if face == "scan":
            cx, cy = 120, 70
            for r in (13, 25, 37):
                _ellipse(d, f, cx, cy, r, r * 0.92, None, (60, 150, 160, 255), 2)
            a = 2 * pi * phase
            from math import cos

            _line(d, f, ((cx, cy), (cx + 37 * cos(a), cy + 34 * sin(a))), CYAN, 4)
            for k in range(1, 5):
                b = a - k * 0.22
                shade = (100 - k * 12, 236 - k * 36, 224 - k * 30, 255)
                _line(d, f, ((cx, cy), (cx + 36 * cos(b), cy + 33 * sin(b))), shade, 3)
            _ellipse(d, f, cx + 20, cy - 9 + 3 * sin(a), 5, 5, (255, 196, 120, 255))
            return
        if face == "blink":
            for x, y in ((lx, ly), (rx, ry)):
                _line(d, f, ((x - 12, y), (x, y + 5), (x + 12, y)), CYAN, 5)
        elif face == "found":
            for x, y in ((lx, ly), (rx, ry)):
                _line(d, f, ((x - 12, y + 6), (x, y - 9), (x + 12, y + 6)), CYAN, 6)
        else:
            tall = {"focus": 9, "wow": 23}.get(face, 19)
            for x, y, wide in ((lx, ly, 13), (rx, ry, 11)):
                _ellipse(d, f, x, y, wide, tall, CYAN)
                pr = min(7.5, tall - 2)
                _ellipse(d, f, x + look * 5, y + 1, pr, pr * 1.1, DEEP)
                _ellipse(d, f, x + look * 5 + 2, y - 3, 2.5, 2.5, (235, 255, 250, 255))
            for x, y in ((lx, ly), (rx, ry)):
                lift = {"focus": 15, "wow": 31}.get(face, 28)
                tilt = 4 if face == "focus" else -3
                _line(d, f, ((x - 11, y - lift), (x + 11, y - lift + tilt)), CYAN, 4)
        if face == "wow":
            _ellipse(d, f, 122, 101, 6, 7, CYAN)
        elif face == "focus":
            _line(d, f, ((112, 98), (136, 100)), CYAN, 5)
        else:
            d.chord(_s((108, 84, 138, 108), f), 8, 172, fill=CYAN)

    image = paint_on(image, screen)
    return image, COMPUTER_ANCHOR


# --- glial cell -----------------------------------------------------------

CELL_ANCHOR = (92.0, 222.0)


@lru_cache(maxsize=256)
def cell(wave: float = 0.0, blink: bool = False):
    image = cell_of("cell")
    if blink:

        def lids(d, f):
            for cx, cy, rx, ry in ((95, 130, 18, 21), (136, 114, 15, 19)):
                _ellipse(d, f, cx, cy, rx, ry, (52, 200, 180, 255))
                _line(
                    d,
                    f,
                    ((cx - rx + 3, cy), (cx, cy + 7), (cx + rx - 3, cy)),
                    (6, 62, 66, 255),
                    4,
                )

        image = paint_on(image, lids)

    def dendrite(x, y):
        if x > 150 and y < 130:
            weight = min(1.0, (130 - y) / 100) * min(1.0, (x - 150) / 40)
            return 11 * weight * sin(2 * pi * wave), 4 * weight * sin(
                2 * pi * wave + 1.6
            )
        return 0.0, 0.0

    return warp(image, dendrite), CELL_ANCHOR


# --- moth -----------------------------------------------------------------

MOTH_SIZE = (320, 280)
MOTH_ANCHOR = (190.0, 165.0)  # thorax, shared by every wing pose


def _on_stage(image: Image.Image, body: tuple[float, float]) -> Image.Image:
    sheet = Image.new("RGBA", MOTH_SIZE)
    sheet.alpha_composite(
        image, (round(MOTH_ANCHOR[0] - body[0]), round(MOTH_ANCHOR[1] - body[1]))
    )
    return sheet


@lru_cache(maxsize=32)
def moth(phase: int = 0, blink: bool = False):
    """Four-beat wing cycle: up, folding, down, recovering."""
    name, body, eyes = (
        ("moth_up", (180.0, 170.0), ((190, 148), (218, 148)))
        if phase in (0, 1)
        else ("moth_down", (190.0, 108.0), ((208, 72), (238, 71)))
    )
    image = cell_of(name)
    if blink:

        def lids(d, f):
            for x, y in eyes:
                _ellipse(d, f, x, y, 7.5, 9.5, (246, 228, 204, 255))
                _line(
                    d, f, ((x - 6, y), (x, y + 4), (x + 6, y)), (32, 28, 80, 255), 2.6
                )

        image = paint_on(image, lids)
    if phase in (1, 3):
        # Foreshorten the wings about the thorax; the head keeps its shape.
        squeeze = 0.17 if phase == 1 else -0.11

        def fold(x, y):
            away = min(1.0, max(0.0, (body[0] - 12 - x) / 90)) + min(
                1.0, max(0.0, (x - body[0] - 42) / 40)
            )
            return 0.0, (body[1] - y) * squeeze * min(1.0, away)

        # The stretched downstroke reaches below the cell, so make room first
        # or the wing tips are sliced off flat.
        roomy = Image.new("RGBA", (image.width, image.height + 24))
        roomy.paste(image, (0, 0))
        image = warp(roomy, fold)
    return _on_stage(image, body), MOTH_ANCHOR


# --- moonflower -----------------------------------------------------------

FLOWER_ANCHOR = (92.0, 224.0)
FLOWER_HEART = (98.0, 96.0)


@lru_cache(maxsize=96)
def flower(opening: float = 1.0, sway: float = 0.0):
    """0 is wilted: head hung, petals furled and drained of colour."""
    image = cell_of("flower")
    wide = Image.new("RGBA", (300, 250))
    wide.alpha_composite(image, (50, 16))
    closed = 1.0 - opening

    def droop(x, y):
        lx, ly = x - 50, y - 16
        height = min(1.0, max(0.0, (178 - ly) / 150))
        dx = closed * 56 * height**2 + sway * 6 * height
        dy = closed * 58 * height**2.4
        if ly < 150:  # petals furl toward the throat
            blend = min(1.0, (150 - ly) / 40)
            narrow = 1 - closed * 0.46 * blend
            moved = (lx - FLOWER_HEART[0]) * (narrow - 1)
            dx += moved
        return dx, dy

    bent = warp(wide, droop, 8)
    if closed > 0.02:
        grey = bent.convert("L").point(lambda v: round(v * 0.74))
        dull = Image.merge(
            "RGBA",
            (
                grey.point(lambda v: round(v * 0.86)),
                grey.point(lambda v: round(v * 0.9)),
                grey.point(lambda v: min(255, round(v * 1.24))),
                bent.getchannel("A"),
            ),
        )
        bent = Image.blend(bent, dull, closed * 0.74)
    return bent, (FLOWER_ANCHOR[0] + 50, FLOWER_ANCHOR[1] + 16)


def rim(image: Image.Image, direction: tuple[int, int], width: int) -> Image.Image:
    """Mask of the silhouette edge that faces `direction` (screen vector)."""
    alpha = image.getchannel("A")
    dx, dy = direction[0] * width, direction[1] * width
    moved = Image.new("L", alpha.size, 0)
    moved.paste(alpha, (-dx, -dy))
    edge = ImageChops.subtract(alpha, moved)
    return ImageChops.multiply(edge.filter(ImageFilter.GaussianBlur(0.6)), alpha)
