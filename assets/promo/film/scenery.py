"""The two sets, built as separate layers standing at real depths."""

from __future__ import annotations

from functools import lru_cache
from itertools import pairwise
from math import ceil, cos, floor, pi, radians, sin
from pathlib import Path
from random import Random

from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter

from engine import BLEED, HEIGHT, NEAR_CLIP, WIDTH, Camera, Element

HERE = Path(__file__).resolve().parent

# Depths (Z) of the fixed architecture.
WALL_Z = 420.0
GARDEN_FAR_Z = 3600.0
CHANNEL = (1250.0, 1580.0)

# The casement: a tall pair of glazed doors in the back wall.
DOOR_LEFT, DOOR_RIGHT = 940.0, 1300.0
DOOR_HEAD, DOOR_ARCH = 300.0, 372.0

WALL_TEXEL = 1.4
WALL_BASE_ROW = 326
WALL_EXTRA = 210
WALL_X0 = 60 - 675 * WALL_TEXEL - 1040 * WALL_TEXEL
GARDEN_TEXEL = 4.0
GARDEN_BASE_ROW = 262
GARDEN_SKY = 170
GARDEN_X0 = 1150 - 999 * GARDEN_TEXEL


def _mirrored_triptych(art: Image.Image) -> Image.Image:
    flipped = art.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    wide = Image.new("RGB", (art.width * 3, art.height))
    for index, tile in enumerate((flipped, art, flipped)):
        wide.paste(tile, (art.width * index, 0))
    return wide


def _vertical_ramp(width: int, height: int, stops) -> Image.Image:
    """A one-channel ramp from (position 0..1, value 0..255) stops."""
    column = Image.new("L", (1, height))
    for y in range(height):
        u = y / max(1, height - 1)
        value = stops[-1][1]
        for (a, left), (b, right) in pairwise(stops):
            if u <= b:
                value = left + (right - left) * max(0.0, (u - a) / max(1e-6, b - a))
                break
        column.putpixel((0, y), round(value))
    return column.resize((width, height), Image.Resampling.NEAREST)


def casement_outline(steps: int = 18) -> list[tuple[float, float]]:
    """World (X, Y) of the opening: jambs plus a shallow arch."""
    mid, half = (DOOR_LEFT + DOOR_RIGHT) / 2, (DOOR_RIGHT - DOOR_LEFT) / 2
    points = [(DOOR_LEFT, 0.0), (DOOR_LEFT, DOOR_HEAD)]
    for i in range(1, steps):
        a = pi - pi * i / steps
        points.append(
            (mid + half * cos(a), DOOR_HEAD + (DOOR_ARCH - DOOR_HEAD) * sin(a))
        )
    points += [(DOOR_RIGHT, DOOR_HEAD), (DOOR_RIGHT, 0.0)]
    return points


@lru_cache(maxsize=1)
def wall_texture() -> Image.Image:
    plate = Image.open(HERE / "workshop.webp").convert("RGB")
    art = plate.crop((0, 0, plate.width, WALL_BASE_ROW))
    tall = Image.new("RGB", (art.width, WALL_BASE_ROW + WALL_EXTRA), "#130b22")
    tall.paste(art, (0, WALL_EXTRA))
    upper = art.crop((0, 0, art.width, WALL_EXTRA)).transpose(
        Image.Transpose.FLIP_TOP_BOTTOM
    )
    tall.paste(upper, (0, 0))
    wide = _mirrored_triptych(tall)
    # Aerial perspective: the wall sits back, cooler and quieter than the cast.
    wide = ImageEnhance.Color(wide).enhance(0.78)
    wide = Image.blend(wide, Image.new("RGB", wide.size, "#241c4a"), 0.22)
    # Fall off into darkness toward the ceiling and along the skirting.
    shade = _vertical_ramp(
        wide.width,
        wide.height,
        ((0, 205), (0.34, 120), (0.52, 0), (0.9, 0), (1.0, 110)),
    )
    wide.paste("#0d0719", (0, 0), shade)
    result = wide.convert("RGBA")
    hole = Image.new("L", (wide.width * 2, wide.height * 2), 255)
    draw = ImageDraw.Draw(hole)
    draw.polygon(
        [
            (
                (x - WALL_X0) / WALL_TEXEL * 2,
                (wide.height - y / WALL_TEXEL) * 2,
            )
            for x, y in casement_outline(40)
        ],
        fill=0,
    )
    draw.rectangle(
        (
            (DOOR_LEFT - WALL_X0) / WALL_TEXEL * 2,
            wide.height * 2 - 6,
            (DOOR_RIGHT - WALL_X0) / WALL_TEXEL * 2,
            wide.height * 2,
        ),
        fill=0,
    )
    result.putalpha(hole.resize(wide.size, Image.Resampling.LANCZOS))
    return result


@lru_cache(maxsize=1)
def garden_texture() -> Image.Image:
    plate = Image.open(HERE / "garden.webp").convert("RGB")
    art = plate.crop((0, 0, plate.width, GARDEN_BASE_ROW + 26))
    wide = _mirrored_triptych(art)
    sky = Image.new("RGB", (wide.width, GARDEN_SKY + wide.height), "#151138")
    sky.paste(wide, (0, GARDEN_SKY))
    top = wide.crop((0, 0, wide.width, GARDEN_SKY)).transpose(
        Image.Transpose.FLIP_TOP_BOTTOM
    )
    sky.paste(top, (0, 0))
    fade = _vertical_ramp(
        sky.width, sky.height, ((0, 240), (GARDEN_SKY / sky.height + 0.16, 0), (1, 0))
    )
    sky.paste("#120e30", (0, 0), fade)
    return sky.convert("RGBA")


def vertical_plane(
    texture: Image.Image,
    camera: Camera,
    x0: float,
    y_top: float,
    z: float,
    texel: float,
) -> Element | None:
    """Project a flat wall facing the lens, resampled only where visible."""
    if camera.depth(z) < NEAR_CLIP:
        return None
    s = camera.scale(z)
    m = s * texel
    u0, v0 = camera.project(x0, y_top, z)
    # Overshoot the frame so that defocus never fades the picture's own edges.
    left, top = max(-BLEED, floor(u0)), max(-BLEED, floor(v0))
    right = min(WIDTH + BLEED, ceil(u0 + texture.width * m))
    bottom = min(HEIGHT + BLEED, ceil(v0 + texture.height * m))
    if right <= left or bottom <= top:
        return None
    box = (
        max(0.0, (left - u0) / m),
        max(0.0, (top - v0) / m),
        min(float(texture.width), (right - u0) / m),
        min(float(texture.height), (bottom - v0) / m),
    )
    image = texture.resize(
        (right - left, bottom - top), Image.Resampling.BICUBIC, box=box
    )
    return Element("plane", image, left, top)


# --- floors ---------------------------------------------------------------

FLOOR_TEXEL = 2.5
WORKSHOP_FLOOR = (-2300.0, -1500.0, 2100.0, WALL_Z)  # x0, z0, x1, z1
GARDEN_FLOOR = (-1400.0, WALL_Z - 6, 3700.0, GARDEN_FAR_Z + 40)


def _floor_canvas(bounds, color):
    x0, z0, x1, z1 = bounds
    size = (round((x1 - x0) / FLOOR_TEXEL), round((z1 - z0) / FLOOR_TEXEL))
    image = Image.new("RGBA", size, color)
    return image, ImageDraw.Draw(image), size


@lru_cache(maxsize=1)
def workshop_floor() -> Image.Image:
    image, d, (w, h) = _floor_canvas(WORKSHOP_FLOOR, (62, 34, 58, 255))
    rng = Random(7)
    tones = ((74, 40, 62), (65, 35, 60), (84, 46, 64), (58, 31, 55), (78, 43, 70))
    plank = 22
    for row in range(0, h, plank):
        x = -rng.randrange(90)
        while x < w:
            length = rng.randrange(90, 230)
            tone = tones[rng.randrange(len(tones))]
            d.rectangle((x, row, x + length, row + plank), fill=tone + (255,))
            d.line((x, row, x, row + plank), fill=(33, 16, 36, 255), width=2)
            for _ in range(5):
                gx = x + rng.randrange(max(1, length - 30))
                gy = row + rng.randrange(4, plank - 3)
                lift = rng.randrange(10, 26)
                d.line(
                    (gx, gy, gx + rng.randrange(14, 44), gy),
                    fill=(
                        tone[0] + lift,
                        tone[1] + lift // 2,
                        tone[2] + lift // 3,
                        255,
                    ),
                    width=1,
                )
            d.rectangle((x + 5, row + 5, x + 8, row + 8), fill=(40, 22, 40, 255))
            x += length
        d.line((0, row, w, row), fill=(30, 14, 34, 255), width=2)
        d.line((0, row + 2, w, row + 2), fill=(112, 66, 82, 255), width=1)
    # Contact darkness where the floor meets the wall.
    shade = _vertical_ramp(w, h, ((0, 0), (0.88, 0), (1.0, 170)))
    image.paste((18, 9, 32, 255), (0, 0), shade)
    return image


@lru_cache(maxsize=1)
def garden_floor() -> Image.Image:
    image, d, (w, h) = _floor_canvas(GARDEN_FLOOR, (30, 30, 66, 255))
    z0 = GARDEN_FLOOR[1]
    rng = Random(11)
    tones = ((50, 43, 90), (44, 40, 84), (58, 49, 98), (40, 42, 80), (52, 50, 96))
    row, index = 0, 0
    while row < h:
        depth = rng.randrange(30, 52)
        x = -rng.randrange(60)
        while x < w:
            length = rng.randrange(34, 82)
            tone = tones[rng.randrange(len(tones))]
            d.rounded_rectangle(
                (x + 2, row + 2, x + length - 2, row + depth - 2), 5, tone + (255,)
            )
            d.line(
                (x + 6, row + 3, x + length - 7, row + 3),
                fill=(tone[0] + 22, tone[1] + 24, tone[2] + 30, 255),
                width=2,
            )
            if rng.random() < 0.18:
                for _ in range(26):
                    mx = x + rng.randrange(length)
                    my = row + depth - rng.randrange(1, 8)
                    d.rectangle((mx, my, mx + 3, my + 2), fill=(38, 92, 102, 255))
            x += length
        row += depth
        index += 1

    def at(z):
        return round((z - z0) / FLOOR_TEXEL)

    near, far = at(CHANNEL[0]), at(CHANNEL[1])
    d.rectangle((0, near, w, far), fill=(18, 52, 92, 255))
    d.rectangle((0, near + 10, w, near + 34), fill=(26, 78, 116, 255))
    for _ in range(760):
        px, py = rng.randrange(w), rng.randrange(near + 6, far - 4)
        length = rng.randrange(10, 44)
        d.line(
            (px, py, px + length, py),
            fill=((44, 118, 150, 255), (108, 204, 208, 255), (14, 40, 78, 255))[
                rng.randrange(3)
            ],
            width=2,
        )
    for edge, lip in ((near, -1), (far, 1)):
        for px in range(0, w, 38):
            jag = rng.randrange(-2, 3)
            d.rounded_rectangle(
                (
                    px + 1,
                    edge + jag - (9 if lip < 0 else 3),
                    px + 36,
                    edge + jag + (3 if lip < 0 else 9),
                ),
                3,
                (92, 80, 132, 255),
            )
            d.line(
                (
                    px + 4,
                    edge + jag - (8 if lip < 0 else 2),
                    px + 32,
                    edge + jag - (8 if lip < 0 else 2),
                ),
                fill=(140, 134, 186, 255),
                width=2,
            )
    # Mist swallows the paving as it nears the ruins.
    haze = _vertical_ramp(w, h, ((0, 0), (0.36, 25), (0.7, 150), (1.0, 235)))
    image.paste((48, 48, 112, 255), (0, 0), haze)
    return image


# --- the casement ---------------------------------------------------------


class Brush:
    """Supersampled drawing in screen space for crisp, antialiased shapes."""

    def __init__(self, factor: int = 2, size=(WIDTH, HEIGHT), origin=(0, 0)):
        self.factor = factor
        self.size = size
        self.origin = origin
        self.image = Image.new("RGBA", (size[0] * factor, size[1] * factor))
        self.draw = ImageDraw.Draw(self.image)

    def _p(self, point):
        return (
            (point[0] - self.origin[0]) * self.factor,
            (point[1] - self.origin[1]) * self.factor,
        )

    def poly(self, points, color):
        self.draw.polygon([self._p(p) for p in points], fill=color)

    def line(self, points, color, width):
        self.draw.line(
            [self._p(p) for p in points],
            fill=color,
            width=max(1, round(width * self.factor)),
            joint="curve",
        )

    def oval(self, centre, rx, ry, color=None, outline=None, width=1):
        x, y = self._p(centre)
        rx, ry = rx * self.factor, ry * self.factor
        if rx < 0.5 or ry < 0.5:
            return
        self.draw.ellipse(
            (x - rx, y - ry, x + rx, y + ry),
            fill=color,
            outline=outline,
            width=max(1, round(width * self.factor)),
        )

    def done(self) -> Image.Image:
        return (
            self.image.convert("RGBa")
            .resize(self.size, Image.Resampling.BOX)
            .convert("RGBA")
        )


def casement_surround(camera: Camera, brush: Brush, warm: float) -> None:
    """The carved stone and copper surround, drawn at screen resolution."""
    s = camera.scale(WALL_Z)
    points = [camera.project(x, y, WALL_Z) for x, y in casement_outline()]
    brush.line(points, (24, 12, 34, 255), 34 * s)
    brush.line(points, (104, 70, 104, 255), 24 * s)
    brush.line(points, (156, 104, 118, 255), 9 * s)
    brush.line(points, (214, 148 + round(30 * warm), 128, 255), max(1.0, 2.6 * s))
    for x, y in casement_outline()[1:-1:3]:
        brush.oval(
            camera.project(x, y, WALL_Z),
            7 * s,
            7 * s,
            (226, 156, 122, 255),
            (50, 24, 44, 255),
            2 * s,
        )
    for x in (DOOR_LEFT, DOOR_RIGHT):
        brush.poly(
            [
                camera.project(x + dx, y, WALL_Z)
                for dx, y in ((-27, 0), (27, 0), (21, 34), (-21, 34))
            ],
            (70, 44, 78, 255),
        )
        brush.line(
            [camera.project(x - 21, 34, WALL_Z), camera.project(x + 21, 34, WALL_Z)],
            (190, 130, 124, 255),
            max(1, 3 * s),
        )


def door_leaves(camera: Camera, angle: float) -> Element | None:
    """Two glazed leaves hinged on the jambs, swinging out into the garden."""
    if camera.depth(WALL_Z) < NEAR_CLIP:
        return None
    brush = Brush(size=(WIDTH + 2 * BLEED, HEIGHT + 2 * BLEED), origin=(-BLEED, -BLEED))
    a = radians(angle)
    width = (DOOR_RIGHT - DOOR_LEFT) / 2 - 3
    for hinge, side in ((DOOR_LEFT + 6, 1), (DOOR_RIGHT - 6, -1)):

        def at(u, y, hinge=hinge, side=side):
            return camera.project(
                hinge + side * u * width * cos(a), y, WALL_Z + u * width * sin(a)
            )

        def band(u0, u1, y0, y1, color):
            brush.poly([at(u0, y0), at(u1, y0), at(u1, y1), at(u0, y1)], color)

        top = DOOR_HEAD + 8
        # Cool glass with two diagonal glints; mostly see-through.
        band(0.02, 0.98, 4, top, (118, 164, 232, 34))
        brush.poly(
            [at(0.16, 70), at(0.3, 70), at(0.72, 262), at(0.58, 262)],
            (206, 232, 255, 36),
        )
        brush.poly(
            [at(0.4, 60), at(0.45, 60), at(0.86, 244), at(0.81, 244)],
            (206, 232, 255, 30),
        )
        wood, edge, glint = (84, 52, 86, 255), (30, 14, 38, 255), (196, 134, 128, 255)
        for u0, u1, y0, y1 in (
            (0.0, 0.075, 0, top),
            (0.925, 1.0, 0, top),
            (0.0, 1.0, 0, 30),
            (0.0, 1.0, top - 14, top),
        ):
            band(u0, u1, y0, y1, wood)
            brush.line(
                [at(u0, y0), at(u1, y0), at(u1, y1), at(u0, y1), at(u0, y0)],
                edge,
                max(1, 1.6 * camera.scale(WALL_Z)),
            )
        brush.line(
            [at(0.075, 30), at(0.075, top - 14)],
            glint,
            max(1, 1.5 * camera.scale(WALL_Z)),
        )
        brush.line(
            [at(0.0, 31), at(1.0, 31)], glint, max(1, 1.5 * camera.scale(WALL_Z))
        )
        # Handle on the meeting stile.
        hx, hy = at(0.95, 128)
        r = 6 * camera.scale(WALL_Z)
        brush.oval((hx, hy), r, r, (255, 200, 128, 255), edge, 1.4)
    return Element("casement", brush.done(), -BLEED, -BLEED)


def wall_life(camera: Camera, brush: Brush, t: float, power: float) -> None:
    """Gears, a swinging counterweight and the power line stay in motion."""
    s = camera.scale(WALL_Z)

    def p(x, y):
        return camera.project(x, y, WALL_Z)

    def seen(x, y, reach):
        u, v = p(x, y)
        return -reach < u < WIDTH + reach and -reach < v < HEIGHT + reach

    for x, y, r, speed, teeth in (
        (-245, 318, 46, 0.7, 10),
        (-176, 276, 29, -1.1, 8),
        (610, 340, 54, -0.55, 11),
        (690, 296, 30, 1.0, 8),
    ):
        if not seen(x, y, 90 * s):
            continue
        centre = p(x, y)
        turn = t * speed
        for i in range(teeth):
            a = turn + 2 * pi * i / teeth
            brush.line(
                [
                    (
                        centre[0] + r * 0.55 * s * cos(a),
                        centre[1] + r * 0.55 * s * sin(a),
                    ),
                    (
                        centre[0] + r * 1.18 * s * cos(a),
                        centre[1] + r * 1.18 * s * sin(a),
                    ),
                ],
                (112, 70, 104, 255),
                r * 0.24 * s,
            )
        brush.oval(centre, r * s, r * s, None, (132, 82, 112, 255), r * 0.22 * s)
        brush.oval(centre, r * 0.28 * s, r * 0.28 * s, (198, 134, 118, 255))
    swing = sin(t * 2.1) * 34
    if seen(330 + swing, 330, 60 * s):
        brush.line(
            [p(330, 520), p(330 + swing, 322)], (168, 110, 112, 255), max(1, 2.6 * s)
        )
        brush.oval(
            p(330 + swing, 312),
            15 * s,
            17 * s,
            (104, 62, 94, 255),
            (234, 164, 124, 255),
            3 * s,
        )
    run = [
        (-420, 392),
        (-150, 392),
        (-110, 420),
        (420, 420),
        (460, 396),
        (860, 396),
        (905, 420),
    ]
    brush.line([p(*point) for point in run], (34, 20, 46, 255), 11 * s)
    brush.line([p(*point) for point in run], (100, 62, 104, 255), 5 * s)
    for i in range(30):
        x = -110 + i * 33
        y = 420 if x < 420 else 396
        if 400 < x < 470 or not seen(x, y, 20):
            continue
        glow = (0.5 + 0.5 * cos(i * 0.9 - t * 6)) * (0.18 + 0.82 * power)
        color = (
            round(104 + 150 * glow),
            round(70 + 116 * glow),
            round(112 + 4 * glow),
            255,
        )
        brush.oval(p(x, y), 5 * s, 3.4 * s, color)


# --- furniture and set pieces (drawn once, placed as billboards) -----------

ART = 2  # texture pixels per world unit


def _sheet(width: float, height: float):
    brush = Brush(factor=ART * 2, size=(round(width * ART), round(height * ART)))
    brush.factor = ART * 2
    brush.image = Image.new("RGBA", (round(width * ART) * 2, round(height * ART) * 2))
    brush.draw = ImageDraw.Draw(brush.image)
    brush.factor = ART * 2
    return brush


@lru_cache(maxsize=1)
def bench() -> tuple[Image.Image, tuple[float, float], float]:
    """(texture, anchor, world units per pixel); bench top sits at Y = 92."""
    b = _sheet(300, 108)
    ink = (28, 12, 34, 255)
    b.poly(((6, 12), (294, 12), (300, 30), (0, 30)), (158, 96, 92, 255))
    b.line(((8, 14), (292, 14)), (236, 168, 132, 255), 3)
    b.poly(((0, 30), (300, 30), (300, 44), (0, 44)), (96, 52, 74, 255))
    b.line(((0, 30), (300, 30)), ink, 2)
    for x in (22, 260):
        b.poly(((x, 44), (x + 18, 44), (x + 15, 108), (x + 3, 108)), (84, 48, 74, 255))
        b.line(((x + 3, 46), (x + 5, 106)), (146, 90, 96, 255), 2)
    b.poly(((42, 44), (258, 44), (258, 52), (42, 52)), (58, 30, 58, 255))
    b.poly(((38, 44), (128, 44), (128, 74), (38, 74)), (104, 62, 86, 255))
    b.line(((38, 44), (128, 44), (128, 74), (38, 74), (38, 44)), ink, 2)
    b.line(((72, 59), (94, 59)), (236, 176, 128, 255), 4)
    b.line(((40, 92), (262, 92)), (72, 42, 66, 255), 7)
    # A few honest tools on the top, kept low so they frame the lamp.
    b.poly(((24, 2), (44, 2), (46, 12), (22, 12)), (66, 108, 108, 255))
    b.line(((26, 3), (42, 3)), (130, 196, 180, 255), 2)
    b.line(((238, 9), (272, 5)), (196, 190, 204, 255), 4)
    b.oval((274, 5), 5, 5, None, (196, 190, 204, 255), 3)
    return b.done(), (150 * ART, 108 * ART), 1 / ART


@lru_cache(maxsize=24)
def lamp(power: float) -> tuple[Image.Image, tuple[float, float], float]:
    """Anglepoise standing on the bench; anchor is its foot."""
    b = _sheet(150, 170)
    arm = ((106, 168), (132, 108), (104, 42), (70, 36))
    b.line(arm, (30, 14, 36, 255), 11)
    b.line(arm, (186, 120, 112, 255), 6)
    for point in arm[1:3]:
        b.oval(point, 8, 8, (222, 152, 118, 255), (40, 18, 40, 255), 3)
    b.poly(((86, 158), (128, 158), (134, 170), (80, 170)), (150, 94, 106, 255))
    shade = ((36, 20), (84, 20), (108, 58), (12, 58))
    b.poly(shade, (150, 82, 110, 255))
    b.line(shade + shade[:1], (36, 16, 40, 255), 3)
    b.line(((40, 25), (24, 52)), (212, 134, 140, 255), 4)
    glow = (
        round(86 + 169 * power),
        round(60 + 168 * power),
        round(86 + 74 * power),
        255,
    )
    b.oval((60, 59), 44, 9, glow, (60, 30, 44, 255), 2)
    return b.done(), (106 * ART, 170 * ART), 1 / ART


def _rim_light(
    image: Image.Image, color, dx: int, dy: int, strength: float
) -> Image.Image:
    alpha = image.getchannel("A")
    moved = Image.new("L", alpha.size, 0)
    moved.paste(alpha, (-dx, -dy))
    edge = ImageChops.subtract(alpha, moved).filter(ImageFilter.GaussianBlur(3))
    edge = ImageChops.multiply(edge, alpha).point(
        lambda a: min(255, round(a * strength))
    )
    out = image.copy()
    out.paste(Image.new("RGB", image.size, color), (0, 0), edge)
    out.putalpha(alpha)
    return out


def support(b: Brush, kind: str, size, down: int, up: int, dark, mid) -> None:
    """What holds a near piece up, drawn past its old edges.

    Composed shots never see it (it lies outside their frame), but every other
    angle does, and a shelf with no legs reads as a sticker.
    """
    height = size[1]

    def column(x: float, top: float, bottom: float, width: float) -> None:
        b.line(((x, top), (x, bottom)), dark, width)
        b.line(((x - width * 0.18, top), (x - width * 0.18, bottom)), mid, width * 0.3)

    if kind == "post":
        for top, bottom in ((-up, 4), (height - 4, height + down)):
            if bottom - top > 8:
                column(75, top, bottom, 76)
    elif kind == "pipe":
        if up:
            column(250, -up, 0, 100)
        if down:
            column(76, height - 4, height + down, 106)
        for y in (-up * 0.5, height + down * 0.5):
            if -up < y < height + down:
                x = 250 if y < 0 else 76
                b.line(((x - 70, y), (x + 70, y)), dark, 38)
    elif kind == "bottles" and down:
        for x in (46, 504):
            column(x, 330, 360 + down - 40, 30)
        b.line(((46, 360 + down * 0.45), (504, 360 + down * 0.45)), dark, 18)
    elif kind == "chains" and up:
        for x in (62, 150):
            for y in range(-48, -up, -38):
                b.oval((x, y + 20), 13, 25, None, dark, 10)
                b.line(((x, y + 30), (x, y + 50)), dark, 11)
    elif kind == "gearwheel":
        column(230, -up, 100, 34)
    elif kind == "vines" and up:
        for x in (70, 170, 270, 28):
            path = [(x + 26 * sin(y * 0.016 + x), y) for y in range(-up, 4, 22)]
            if len(path) > 1:
                b.line(path, mid, 9)


@lru_cache(maxsize=32)
def foreground_piece(kind: str, down: int = 0, up: int = 0) -> Image.Image:
    """Near-lens silhouettes with a thin rim of set light.

    ``down`` and ``up`` extend the canvas with the piece's support: legs, shaft
    or hanging line, so that it is joined to the floor or the ceiling.
    """
    size = {
        "chains": (240, 600),
        "bottles": (560, 360),
        "pipe": (300, 600),
        "post": (150, 600),
        "fern": (560, 460),
        "vines": (360, 600),
        "reeds": (520, 420),
        "gearwheel": (460, 460),
    }[kind]
    b = Brush(factor=2, size=(size[0], size[1] + up + down), origin=(0, -up))
    dark, mid = (20, 9, 28, 255), (46, 22, 48, 255)
    if kind == "vines":
        support(b, kind, size, down, up, (14, 14, 42, 255), (26, 28, 64, 255))
    else:
        support(b, kind, size, down, up, dark, mid)
    rng = Random(sum(map(ord, kind)))
    rim_color = (255, 168, 112)
    if kind == "chains":
        for x, length in ((62, 380), (150, 250)):
            for y in range(-10, length, 38):
                b.oval((x, y + 20), 13, 25, None, dark, 10)
                b.line(((x, y + 30), (x, y + 50)), dark, 11)
        b.line(((62, 372), (62, 430), (96, 464), (128, 440)), dark, 22)
        b.oval((150, 280), 44, 44, mid, dark, 14)
        for i in range(6):
            a = i * pi / 3
            b.line(((150, 280), (150 + 40 * cos(a), 280 + 40 * sin(a))), dark, 9)
    elif kind == "bottles":
        b.poly(((0, 300), (560, 322), (560, 360), (0, 360)), dark)
        x = 14
        while x < 470:
            w, h = rng.randrange(42, 92), rng.randrange(80, 215)
            base = 301 + x * 22 / 560
            b.poly(
                (
                    (x, base),
                    (x, base - h * 0.62),
                    (x + w * 0.32, base - h * 0.78),
                    (x + w * 0.32, base - h),
                    (x + w * 0.68, base - h),
                    (x + w * 0.68, base - h * 0.78),
                    (x + w, base - h * 0.62),
                    (x + w, base),
                ),
                mid,
            )
            b.line(
                ((x + w * 0.16, base - h * 0.56), (x + w * 0.16, base - 12)),
                (96, 66, 112, 255),
                6,
            )
            x += w + rng.randrange(8, 40)
    elif kind == "pipe":
        path = ((250, -20), (170, 150), (100, 330), (76, 620))
        b.line(path, dark, 112)
        b.line(path, mid, 74)
        b.line(((226, -20), (146, 150), (78, 330), (54, 620)), (92, 52, 78, 255), 10)
        for x, y in ((178, 132), (105, 316)):
            b.line(((x - 66, y - 24), (x + 66, y + 28)), dark, 38)
            for dx in (-42, 0, 42):
                b.oval((x + dx, y + dx * 0.4), 7, 7, (116, 72, 94, 255))
    elif kind == "post":
        b.poly(((38, 0), (112, 0), (120, 600), (30, 600)), dark)
        b.line(((54, 0), (48, 600)), mid, 18)
        for y in range(40, 600, 130):
            b.poly(((24, y), (126, y + 6), (126, y + 30), (24, y + 24)), mid)
            b.oval((48, y + 14), 6, 6, (130, 84, 100, 255))
        b.line(((112, 190), (148, 250), (108, 330)), dark, 9)
    elif kind == "gearwheel":
        c = (230, 230)
        for i in range(14):
            a = i * 2 * pi / 14
            b.line(
                (
                    (c[0] + 150 * cos(a), c[1] + 150 * sin(a)),
                    (c[0] + 224 * cos(a), c[1] + 224 * sin(a)),
                ),
                dark,
                50,
            )
        b.oval(c, 178, 178, None, dark, 56)
        for i in range(6):
            a = i * pi / 3
            b.line((c, (c[0] + 150 * cos(a), c[1] + 150 * sin(a))), mid, 30)
        b.oval(c, 52, 52, dark, mid, 12)
    elif kind in ("fern", "reeds"):
        rim_color = (96, 214, 204)
        dark, mid = (9, 22, 44, 255), (16, 40, 62, 255)
        base = size[1] - 14
        if kind == "fern":
            for i, (tx, ty) in enumerate(
                (
                    (14, 190),
                    (110, 40),
                    (268, 12),
                    (420, 70),
                    (548, 220),
                    (200, 130),
                    (360, 160),
                )
            ):
                sx = 280 + (i - 3) * 12
                cx, cy = (sx + tx) / 2, min(ty, base) - 70
                spine = [
                    (
                        (1 - u) ** 2 * sx + 2 * u * (1 - u) * cx + u * u * tx,
                        (1 - u) ** 2 * base + 2 * u * (1 - u) * cy + u * u * ty,
                    )
                    for u in (j / 22 for j in range(23))
                ]
                b.line(spine, mid, 9)
                for j in range(3, 22):
                    (x0, y0), (x1, y1) = spine[j - 1], spine[j]
                    nx, ny = -(y1 - y0), x1 - x0
                    n = max(1.0, (nx * nx + ny * ny) ** 0.5)
                    reach = 52 * (1 - j / 24)
                    for side in (-1, 1):
                        tip = (
                            x1 + side * nx / n * reach + (x1 - x0) * 1.4,
                            y1 + side * ny / n * reach + (y1 - y0) * 1.4,
                        )
                        b.poly(
                            (spine[j - 1], tip, spine[j + 1]), dark if side > 0 else mid
                        )
        else:
            for _ in range(48):
                x = rng.randrange(0, 520)
                h = rng.randrange(120, 400)
                sway = rng.randrange(-60, 61)
                b.poly(
                    (
                        (x - 12, base),
                        (x + sway * 0.3 - 4, base - h * 0.6),
                        (x + sway, base - h),
                        (x + sway * 0.3 + 6, base - h * 0.6),
                        (x + 12, base),
                    ),
                    dark if rng.random() < 0.5 else mid,
                )
    else:  # vines
        rim_color = (130, 168, 226)
        dark, mid = (14, 14, 42, 255), (26, 28, 64, 255)
        for x, length in ((70, 470), (170, 590), (270, 340), (28, 250)):
            path = [(x + 26 * sin(y * 0.016 + x), y) for y in range(-10, length, 22)]
            b.line(path, mid, 9)
            for i, (px, py) in enumerate(path[1:]):
                side = -1 if i % 2 else 1
                b.poly(
                    [
                        (px, py),
                        (px + side * 14, py - 9),
                        (px + side * 34, py - 6),
                        (px + side * 50, py + 8),
                        (px + side * 56, py + 24),
                        (px + side * 38, py + 24),
                        (px + side * 18, py + 18),
                        (px + side * 6, py + 9),
                    ],
                    dark if i % 3 else mid,
                )
    if kind in ("fern", "reeds"):
        # A soil tuft rounds off the root line, which would otherwise be a ruler edge.
        wide = 250 if kind == "reeds" else 96
        b.oval((size[0] / 2, size[1] - 17), wide, 16, dark)
        for step in range(-8, 9):
            x = size[0] / 2 + step * wide / 8.5
            lean = 14 * sin(step * 2.3)
            b.poly(
                (
                    (x - 15, size[1] - 14),
                    (x + lean, size[1] - 44 - 20 * abs(sin(step * 1.7))),
                    (x + 15, size[1] - 14),
                ),
                mid if step % 2 else dark,
            )
    image = b.done()
    lit = _rim_light(image, rim_color, 15, -10, 1.25)
    return _rim_light(lit, (124, 168, 255), -9, -5, 0.8)


@lru_cache(maxsize=8)
def garden_plant(variant: int) -> Image.Image:
    """Mid-garden fern clumps lit from below, 300 x 240."""
    b = Brush(factor=2, size=(300, 240))
    rng = Random(40 + variant)
    palette = (
        ((24, 92, 108, 255), (64, 176, 176, 255)),
        ((34, 62, 110, 255), (96, 138, 200, 255)),
        ((72, 50, 112, 255), (164, 126, 204, 255)),
    )[variant % 3]
    for _ in range(11):
        sx = 150 + rng.randrange(-24, 25)
        tx = rng.randrange(8, 292)
        ty = rng.randrange(20, 190)
        cx, cy = (sx + tx) / 2, ty - 56
        spine = [
            (
                (1 - u) ** 2 * sx + 2 * u * (1 - u) * cx + u * u * tx,
                (1 - u) ** 2 * 244 + 2 * u * (1 - u) * cy + u * u * ty,
            )
            for u in (j / 14 for j in range(15))
        ]
        for j in range(2, 14):
            (x0, y0), (x1, y1) = spine[j - 1], spine[j]
            nx, ny = -(y1 - y0), x1 - x0
            n = max(1.0, (nx * nx + ny * ny) ** 0.5)
            reach = 22 * (1 - j / 15)
            for side in (-1, 1):
                b.poly(
                    (
                        spine[j - 1],
                        (
                            x1 + side * nx / n * reach + x1 - x0,
                            y1 + side * ny / n * reach + y1 - y0,
                        ),
                        spine[j + 1],
                    ),
                    palette[0],
                )
        b.line(spine, palette[1], 2.6)
    return b.done()


@lru_cache(maxsize=1)
def paper_stamp() -> Image.Image:
    """The printer's verdict. The same sheet later becomes the bridge."""
    image = Image.new("RGBA", (300, 168))
    d = ImageDraw.Draw(image)
    d.rounded_rectangle(
        (4, 4, 295, 163), 12, (255, 242, 214, 255), (38, 20, 50, 255), 7
    )
    for y in range(18, 160, 20):
        d.ellipse((14, y, 22, y + 8), fill=(150, 124, 134, 255))
        d.ellipse((278, y, 286, y + 8), fill=(150, 124, 134, 255))
    d.rounded_rectangle((40, 28, 260, 140), 10, None, (206, 64, 72, 255), 9)
    return image
