"""Things that happen: the stolen light, paper, trace, sparks, petals, dust."""

from __future__ import annotations

from functools import lru_cache
from math import cos, pi, sin
from random import Random

from PIL import Image, ImageDraw, ImageFilter

import scenery
import story
from engine import (
    HEIGHT,
    NEAR_CLIP,
    WIDTH,
    Element,
    ease,
    glow_map,
    ground_plane,
    lerp,
    pose_transform,
    pulse,
    spring,
)
from look import WALL_Z, Frame, actor_position, billboard, font, lightmap, mixed, shade


def light_orb(f: Frame) -> tuple[Element | None, float]:
    """The stolen light: a small hard core inside the glow."""
    t = f.t
    x, y, z = f.light
    camera = f.camera
    if z - camera.z < NEAR_CLIP:
        return None, z
    s = camera.scale(z)
    u, v = camera.project(x, y, z)
    r = (9.5 + 1.6 * abs(sin(t * 5.5)) + 5 * ease(t, 36.9, 37.5)) * s
    size = int(r * 3.6) + 4
    if u < -size or u > WIDTH + size or v < -size or v > HEIGHT + size:
        return None, z
    origin = (int(u) - size // 2, int(v) - size // 2)
    brush = scenery.Brush(3, (size, size), origin)
    turn = 0.25 * sin(t * 2.2)
    for reach, color in (
        (1.55, (255, 150, 92, 150)),
        (1.0, (255, 200, 112, 255)),
        (0.55, (255, 246, 190, 255)),
    ):
        points = []
        for i in range(8):
            a = turn + i * pi / 4
            k = r * reach * (1.0 if i % 2 == 0 else 0.46)
            points.append((u + k * cos(a), v + k * sin(a)))
        brush.poly(points, color)
    brush.oval((u, v), r * 0.3, r * 0.3, (255, 255, 238, 255))
    return Element("light", brush.done(), *origin), z


def light_halo(f: Frame) -> None:
    t = f.t
    x, y, z = f.light
    camera = f.camera
    if z - camera.z < NEAR_CLIP:
        return
    s = camera.scale(z)
    u, v = camera.project(x, y, z)
    breathe = 1 + 0.08 * sin(t * 7)
    spots = [
        (u, v, 30 * s * breathe, 30 * s * breathe, (255, 190, 110), 0.52),
        (u, v, 112 * s, 112 * s, (230, 120, 70), 0.17),
    ]
    f.add(
        glow_map((WIDTH, HEIGHT), spots, 0.25).resize(
            (WIDTH, HEIGHT), Image.Resampling.BILINEAR
        )
    )


BURSTS = (
    # (world, seconds, colour, rays, spread, length)
    ((62, 168, 152), 2.62, (255, 196, 108), 10, 84, 0.7),
    ((700, 4, 12), 6.9, (255, 176, 150), 12, 150, 0.7),
    ((1100, 84, 380), 14.98, (255, 214, 150), 7, 46, 0.45),
    ((1100, 84, 380), 18.58, (255, 214, 150), 7, 46, 0.45),
    ((1120, 128, 419), 23.0, (186, 240, 255), 11, 120, 0.7),
    ((1186, 150, 1846), 37.35, (255, 232, 168), 16, 230, 1.5),
)


def bursts(f: Frame) -> list[tuple[float, Element]]:
    found = []
    for (x, y, z), at, color, count, spread, length in BURSTS:
        phase = (f.t - at) / length
        if not 0 <= phase <= 1 or z - f.camera.z < NEAR_CLIP:
            continue
        s = f.camera.scale(z)
        u, v = f.camera.project(x, y, z)
        brush = scenery.Brush()
        reach = (10 + spread * (1 - (1 - phase) ** 2)) * s
        for i in range(count):
            a = 2 * pi * i / count + 0.3
            tail = reach - 15 * s * (1 - phase)
            brush.line(
                [
                    (u + tail * cos(a), v + tail * sin(a)),
                    (u + reach * cos(a), v + reach * sin(a)),
                ],
                (*color, round(255 * (1 - phase))),
                max(1.0, 4 * s * (1 - phase)),
            )
        found.append((float(z), Element("sparks", brush.done(), 0, 0)))
    return found


def dust_puffs(f: Frame) -> None:
    """Footfalls and landings kick up grit that stays where it was raised."""
    t = f.t
    events = [
        (3.76, "bug"),
        (4.0, "wizard"),
        (4.57, "wizard"),
        (5.14, "wizard"),
        (5.71, "wizard"),
        (6.38, "wizard"),
        (6.9, "printer"),
        (22.98, "wizard"),
        (3.44, "wizard"),
        (38.86, "wizard"),
    ]
    brush = scenery.Brush()
    used = False
    for at, name in events:
        age = (t - at) / 0.62
        if not 0 <= age <= 1:
            continue
        x, _, z = actor_position(name, at)
        if z - f.camera.z < NEAR_CLIP:
            continue
        s = f.camera.scale(z)
        rng = Random(int(at * 100))
        for _ in range(9):
            side = rng.choice((-1, 1))
            dx = side * (18 + rng.random() * 66) * (0.35 + age)
            u, v = f.camera.project(x + dx, 5 + rng.random() * 18 * age, z + 3)
            r = (3 + rng.random() * 8) * s * (0.5 + age * 0.7)
            brush.oval((u, v), r, r * 0.7, (190, 150, 170, round(96 * (1 - age))))
            used = True
    if used:
        f.over(f.blurred(Element("dust", brush.done(), 0, 0), 4.0))


@lru_cache(maxsize=1)
def verdict_tag() -> Image.Image:
    image = scenery.paper_stamp().copy()
    draw = ImageDraw.Draw(image)
    draw.text((150, 82), "BUG!", (190, 48, 64, 255), font("title", 92), "mm")
    return image


def verdict(f: Frame) -> list[tuple[float, Element]]:
    """The printed accusation: unfurls, flutters to the Wizard, is carried."""
    t = f.t
    camera = f.camera
    found = []
    if 6.86 <= t < 10.7:
        out = ease(t, 6.86, 7.34)
        home = (700.0, 122.0, 14.0)
        shown = (858.0, 150.0 + spring(t, 7.34, 1.0, 18, 4) + 3 * sin(t * 3), 8.0)
        x, y, z = (lerp(a, b, out) for a, b in zip(home, shown))
        drift = ease(t, 9.4, 10.7)
        wx, _, wz = story.where("wizard", 10.7)
        x, y, z = (
            lerp(x, wx + 74, drift),
            lerp(y, 78, drift) + 70 * sin(pi * drift),
            lerp(z, wz + 4, drift),
        )
        if z - camera.z > NEAR_CLIP:
            s = camera.scale(z)
            if out > 0.1 and drift < 0.15:
                brush = scenery.Brush()
                start = camera.project(704, 112, 16)
                bend = camera.project(780, 214 * out, 12)
                end = camera.project(x - 40, y, z + 1)
                curve = [
                    tuple(
                        (1 - u) ** 2 * a + 2 * u * (1 - u) * b + u * u * c
                        for a, b, c in zip(start, bend, end)
                    )
                    for u in (i / 20 for i in range(21))
                ]
                brush.line(curve, (52, 28, 62, 255), 25 * s)
                brush.line(curve, (246, 228, 200, 255), 19 * s)
                # Printed rows run down the tape so it reads as a receipt.
                for k in range(1, len(curve) - 1, 2):
                    (ax, ay), (bx, by) = curve[k - 1], curve[k + 1]
                    length = max(1e-3, ((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5)
                    nx, ny = -(by - ay) / length * 6 * s, (bx - ax) / length * 6 * s
                    px_, py_ = curve[k]
                    brush.line(
                        [(px_ - nx, py_ - ny), (px_ + nx, py_ + ny)],
                        (150, 112, 138, 255),
                        2.2 * s,
                    )
                found.append((z + 2, Element("tape", brush.done(), 0, 0)))
            art = verdict_tag()
            art, anchor = pose_transform(
                art,
                (150, 84),
                (1.0, 1.0),
                -7 + spring(t, 7.34, 1.2, 12, 4) + 30 * sin(pi * drift),
            )
            units = lerp(0.14 + 0.28 * out, 0.17, drift)
            element = billboard(f, "slip", art, anchor, (x, y, z), units)
            if element:
                found.append((z, element))
    elif 10.7 <= t < 11.1 or 26.7 <= t < 27.2:
        # Tucked into the jacket after the catch; out again at the water.
        x, y, z = story.where("wizard", t)
        size = 1 - ease(t, 10.7, 11.1) if t < 20 else ease(t, 26.7, 26.95)
        art, anchor = pose_transform(
            verdict_tag(), (150, 84), (1.0, 1.0), 12 + 5 * sin(t * 2.2)
        )
        element = billboard(
            f, "slip", art, anchor, (x + 86, 80, z + 4), 0.02 + 0.17 * size
        )
        if element:
            found.append((z + 4, element))
    elif 27.2 <= t < 27.5:
        u = ease(t, 27.2, 27.5)
        x = lerp(1082, 1146, u)
        z = lerp(1184, scenery.CHANNEL[0] - 8, u)
        y = lerp(80, 4, u) + 60 * sin(pi * u)
        art, anchor = pose_transform(
            verdict_tag(), (150, 84), (1.0, lerp(1.0, 0.4, u)), 12 - 200 * u
        )
        element = billboard(f, "slip", art, anchor, (x, y, z), 0.2)
        if element:
            found.append((z, element))
    return found


BRIDGE_X = (1092.0, 1204.0)


BRIDGE_Z = (scenery.CHANNEL[0] - 38, scenery.CHANNEL[1] + 40)


@lru_cache(maxsize=1)
def bridge_texture() -> Image.Image:
    w, h = 112, round(BRIDGE_Z[1] - BRIDGE_Z[0])
    image = Image.new("RGBA", (w, h), (252, 232, 200, 255))
    d = ImageDraw.Draw(image)
    d.rectangle((0, 0, 5, h), fill=(80, 44, 74, 255))
    d.rectangle((w - 6, 0, w, h), fill=(80, 44, 74, 255))
    for y in range(8, h, 22):
        d.ellipse((10, y, 17, y + 9), fill=(150, 120, 140, 255))
        d.ellipse((w - 17, y, w - 10, y + 9), fill=(150, 120, 140, 255))
    # Printed item rows, so any stretch of it still reads as a receipt.
    for y in range(150, h - 20, 26):
        short = 12 if (y // 26) % 3 == 0 else 0
        d.rectangle((24, y, w - 25 - short, y + 4), fill=(176, 138, 140, 255))
    # The old verdict, stamped near our end: texture rows run away from us.
    stamp = verdict_tag().resize((92, 112), Image.Resampling.LANCZOS)
    image.alpha_composite(stamp.transpose(Image.Transpose.FLIP_TOP_BOTTOM), (10, 22))
    return image


def torn_end(texture: Image.Image) -> Image.Image:
    """Bite sawtooth teeth out of the far end: where the sheet left the roll."""
    torn = texture.copy()
    d = ImageDraw.Draw(torn)
    w, h = torn.size
    tooth, depth = 16, 11
    edge = []
    for x in range(0, w, tooth):
        d.polygon(
            [(x, h), (x + tooth // 2, h - depth), (x + tooth, h)], fill=(0, 0, 0, 0)
        )
        edge += [(x, h - 1), (x + tooth // 2, h - depth - 1)]
    d.line([*edge, (w, h - 1)], fill=(80, 44, 74, 255), width=3)
    return torn


def paper_roll(brush, left, right, radius: float) -> None:
    """The unspent receipt as a lit cylinder with coiled ends."""
    (x0, y0), (x1, y1) = left, right

    def band(top: float, bottom: float, color) -> None:
        brush.poly(
            [
                (x0, y0 + top * radius),
                (x1, y1 + top * radius),
                (x1, y1 + bottom * radius),
                (x0, y0 + bottom * radius),
            ],
            color,
        )

    band(-1.12, 1.12, (66, 36, 66, 255))
    band(-1.0, 1.0, (236, 210, 182, 255))
    band(-0.72, -0.12, (255, 246, 222, 255))
    band(0.38, 1.0, (184, 146, 154, 255))
    for step in range(1, 8):
        x, y = lerp(x0, x1, step / 8), lerp(y0, y1, step / 8)
        brush.oval((x, y + 0.14 * radius), radius * 0.09, radius * 0.09, "#96788c")
    for x, y in (left, right):
        brush.oval((x, y), radius * 0.56, radius * 1.12, (66, 36, 66, 255))
        brush.oval((x, y), radius * 0.46, radius * 1.0, (255, 238, 212, 255))
        for ring in (0.7, 0.42):
            brush.oval(
                (x, y),
                radius * 0.46 * ring,
                radius * ring,
                outline=(170, 128, 138, 255),
                width=max(1.0, radius * 0.07),
            )
        brush.oval((x, y), radius * 0.09, radius * 0.18, (66, 36, 66, 255))


def bridge(f: Frame) -> None:
    extent = story.bridge_extent(f.t)
    if extent < 0.02:
        return
    length = BRIDGE_Z[1] - BRIDGE_Z[0]
    reach = BRIDGE_Z[0] + length * extent
    texture = bridge_texture().crop((0, 0, 112, max(2, round(length * extent))))
    rolling = extent < 0.985
    if not rolling:
        texture = torn_end(texture)
    padded = Image.new("RGBA", (texture.width + 8, texture.height + 8))
    padded.paste(texture, (4, 4))
    layer = ground_plane(
        padded,
        f.camera,
        BRIDGE_X[0] - 4,
        BRIDGE_Z[0] - 4,
        1.0,
        (BRIDGE_Z[0] - 4, reach + 4),
    )
    if layer is None:
        return
    light = lightmap(
        f, layer.image.size, (0, layer.y), floor=True, ambient=(168, 160, 188)
    )
    layer = shade(layer, light)
    layer.name = "bridge"
    f.over(layer)
    camera = f.camera
    if rolling and reach - camera.z > NEAR_CLIP:
        # The roll still travelling, shrinking as it pays out.
        roll = 11 * (1 - extent) + 4
        brush = scenery.Brush()
        paper_roll(
            brush,
            camera.project(BRIDGE_X[0], roll, reach),
            camera.project(BRIDGE_X[1], roll, reach),
            roll * camera.scale(reach),
        )
        f.over(Element("bridge_roll", brush.done(), 0, 0))


def trail(f: Frame) -> None:
    """The computer's trace: the bug's own prints, running off into depth."""
    t = f.t
    fade = 1 - ease(t, 19.0, 21.0)
    if t < 10.3 or fade <= 0.01:
        return
    path = (
        (1006, -118),
        (1034, -62),
        (1056, 0),
        (1072, 68),
        (1083, 136),
        (1090, 204),
        (1095, 262),
        (1098, 314),
    )
    camera = f.camera
    brush = scenery.Brush()
    glow = []
    for index, (x, z) in enumerate(path):
        born = 10.45 + index * 0.24
        grow = ease(t, born, born + 0.28)
        if grow <= 0 or z - camera.z < NEAR_CLIP:
            continue
        s = camera.scale(z)
        flat = min(0.6, max(0.14, camera.y / (z - camera.z)))
        flash = 1 + 0.9 * pulse(t, born, 0.5)
        wave = 0.75 + 0.25 * sin(t * 6 - index * 0.9)
        for side in (-1, 1):
            u, v = camera.project(x + side * 15, 1, z + side * 9)
            r = 9.5 * s * grow * flash
            brush.oval(
                (u, v), r, r * flat * 1.5, (118, 250, 232, round(235 * fade * wave))
            )
            brush.oval(
                (u, v), r * 0.45, r * flat * 0.7, (230, 255, 250, round(235 * fade))
            )
        u, v = camera.project(x, 1, z)
        glow.append(
            (
                u,
                v,
                42 * s,
                42 * s * flat * 1.7,
                (70, 210, 205),
                0.4 * fade * grow * wave,
            )
        )
    f.over(Element("trail", brush.done(), 0, 0))
    if glow:
        f.add(
            glow_map((WIDTH, HEIGHT), glow, 0.5).resize(
                (WIDTH, HEIGHT), Image.Resampling.BILINEAR
            )
        )


def scan_beam(f: Frame) -> None:
    t = f.t
    power = ease(t, 10.2, 10.5) * (1 - ease(t, 11.7, 12.2))
    if power <= 0.01:
        return
    camera = f.camera
    x, _, z = story.where("computer", t)
    mask = Image.new("L", (WIDTH // 2, HEIGHT // 2), 0)
    start = camera.project(x + 22, 112, z + 4)
    sweep = ease(t, 10.3, 11.7)
    tx, tz = lerp(1000, 1098, sweep), lerp(-110, 314, sweep)
    a = camera.project(tx - 30, 0, tz)
    b = camera.project(tx + 30, 0, tz)
    ImageDraw.Draw(mask).polygon(
        [(p[0] / 2, p[1] / 2) for p in (start, a, b)], fill=round(62 * power)
    )
    mask = mask.filter(ImageFilter.GaussianBlur(3)).resize(
        (WIDTH, HEIGHT), Image.Resampling.BILINEAR
    )
    beam = Image.merge(
        "RGB", [mask.point(lambda v, k=k: round(v * k)) for k in (0.15, 1.0, 0.9)]
    )
    f.add(beam)


def moonrays(f: Frame) -> None:
    open_amount = ease(f.t, 23.0, 24.6)
    camera = f.camera
    if open_amount <= 0.01 or camera.depth(WALL_Z) < 260:
        return
    fade = ease(camera.depth(WALL_Z), 260, 700)
    mask = Image.new("L", (WIDTH // 4, HEIGHT // 4), 0)
    draw = ImageDraw.Draw(mask)
    near = max(camera.z + 240, WALL_Z - 520 * open_amount)
    for left, right, top, spread, value in (
        (960, 1080, 300, -190, 56),
        (1130, 1240, 340, -40, 44),
        (990, 1290, 4, 30, 40),
    ):
        points = [
            camera.project(left, top, WALL_Z),
            camera.project(right, top, WALL_Z),
            camera.project(right + spread + 90, 0, near),
            camera.project(left + spread - 120, 0, near),
        ]
        draw.polygon(
            [(u / 4, v / 4) for u, v in points], fill=round(value * open_amount * fade)
        )
    mask = mask.filter(ImageFilter.GaussianBlur(3.5)).resize(
        (WIDTH, HEIGHT), Image.Resampling.BILINEAR
    )
    f.add(
        Image.merge(
            "RGB", [mask.point(lambda v, k=k: round(v * k)) for k in (0.5, 0.78, 1.0)]
        )
    )


def bloom_waves(f: Frame) -> None:
    t = f.t
    if not story.LAND_LIGHT + 0.3 <= t < 40.6:
        return
    camera = f.camera
    fx, _, fz = story.FLOWER_FOOT
    brush = scenery.Brush()
    wave = ease(t, story.LAND_LIGHT + 0.3, 40.5)
    for i in range(3):
        radius = 80 + 1000 * wave - 130 * i
        if radius < 60:
            continue
        points = []
        for k in range(73):
            a = 2 * pi * k / 72
            z = fz + radius * sin(a) * 0.8
            if (
                z - camera.z < NEAR_CLIP * 2
                or scenery.CHANNEL[0] < z < scenery.CHANNEL[1]
            ):
                if len(points) > 1:
                    brush.line(
                        points, (255, 222, 160, round(170 * (1 - wave))), 3.2 - i * 0.7
                    )
                points = []
                continue
            points.append(camera.project(fx + radius * cos(a), 2, z))
        if len(points) > 1:
            brush.line(points, (255, 222, 160, round(170 * (1 - wave))), 3.2 - i * 0.7)
    f.over(Element("bloom_wave", brush.done(), 0, 0))


def petals(f: Frame) -> None:
    t = f.t
    if t < 37.1:
        return
    camera = f.camera
    bx, by, bz = story.BLOOM
    brush = scenery.Brush()
    used = False
    rng = Random(5)
    for i in range(26):
        start = 37.1 + i * 0.07
        angle, reach, rise = (
            rng.random() * 2 * pi,
            60 + rng.random() * 250,
            rng.random(),
        )
        age = (t - start) / 3.6
        age = age % 1.35 if t > 40 else age
        if not 0 <= age < 1:
            continue
        x = bx + reach * age * cos(angle + age * 1.8)
        y = by + (200 * rise + 40) * age - 60 * age * age
        z = bz - 40 + reach * age * sin(angle + age * 1.8) * 0.7
        if z - camera.z < NEAR_CLIP:
            continue
        s = camera.scale(z)
        u, v = camera.project(x, y, z)
        r = (4 + 4 * rng.random()) * s * (1 - age * 0.5)
        color = ((255, 226, 150), (255, 158, 194), (164, 236, 224))[i % 3]
        brush.poly(
            [(u, v - r * 1.4), (u + r * 0.8, v), (u, v + r * 1.4), (u - r * 0.8, v)],
            (*color, round(235 * (1 - age))),
        )
        used = True
    if used:
        f.over(Element("petals", brush.done(), 0, 0))


@lru_cache(maxsize=1)
def mote_field() -> tuple:
    rng = Random(91)
    room = tuple(
        (
            rng.uniform(-700, 1700),
            rng.uniform(10, 420),
            rng.uniform(-560, 400),
            rng.random() * 2 * pi,
        )
        for _ in range(170)
    )
    night = tuple(
        (
            rng.uniform(300, 2100),
            rng.uniform(14, 330),
            rng.uniform(460, 2700),
            rng.random() * 2 * pi,
        )
        for _ in range(190)
    )
    return room, night


def motes(f: Frame) -> None:
    """Dust indoors, fireflies outside: depth you can feel as the lens moves."""
    t = f.t
    camera = f.camera
    room, night = mote_field()
    sharp, soft = scenery.Brush(), scenery.Brush()
    counts = [0, 0]
    for garden, field in ((False, room), (True, night)):
        if not garden and camera.depth(WALL_Z) < NEAR_CLIP:
            continue
        if garden and camera.depth(WALL_Z) > 900 and f.moon < 0.05:
            continue
        for x, y, z, phase in field:
            if z - camera.z < NEAR_CLIP:
                continue
            s = camera.scale(z)
            u, v = camera.project(
                x + 22 * sin(t * 0.31 + phase) + 6 * t * (1 if garden else 0.6),
                y + 14 * sin(t * 0.53 + phase * 2),
                z,
            )
            if not (-8 < u < WIDTH + 8 and -8 < v < HEIGHT + 8):
                continue
            if garden and camera.depth(WALL_Z) > NEAR_CLIP:
                continue
            pulse_ = 0.55 + 0.45 * sin(t * 2.3 + phase * 3)
            if garden:
                color = mixed((150, 220, 214), (255, 232, 160), f.bloom)
                alpha = round((120 + 120 * f.bloom) * pulse_)
                r = (2.0 + 1.2 * f.bloom) * s
            else:
                color, alpha, r = (255, 196, 150), round(104 * pulse_), 1.5 * s
            near = z - camera.z < 420
            counts[near] += 1
            (soft if near else sharp).oval(
                (u, v),
                min(7.0, max(0.7, r)),
                min(7.0, max(0.7, r)),
                (*color, min(alpha, 126)),
            )
    if counts[0]:
        f.over(Element("motes", sharp.done(), 0, 0))
    if counts[1]:
        f.over(f.blurred(Element("near_motes", soft.done(), 0, 0), 2.6))
