"""The garden, the workshop and the near-lens pieces, as layers at depth."""

from __future__ import annotations

from functools import lru_cache
from math import pi, sin
from random import Random

from PIL import Image

import rigs
import scenery
import story
from actors import shadows
from effects import bloom_waves, bridge, trail
from engine import (
    BLEED,
    FOCAL,
    HEIGHT,
    NEAR_CLIP,
    WIDTH,
    Element,
    ease,
    ground_plane,
    lerp,
    place,
    pose_transform,
    spring,
)
from look import (
    FAR_Z,
    WALL_Z,
    Frame,
    billboard,
    defocus,
    grade,
    lightmap,
    mixed,
    room_tint,
    shade,
)
from story import camera_at

# --- the garden -------------------------------------------------------------

# (X, Z, height, variant). Kept clear of the lines of sight to the leads.
PLANTS = (
    (640, 620, 150, 0),
    (1560, 640, 170, 1),
    (520, 1000, 190, 2),
    (1620, 1040, 160, 0),
    (760, 1180, 90, 1),
    (1450, 1200, 110, 2),
    (700, 1640, 210, 1),
    (1900, 1700, 230, 0),
    (880, 2000, 220, 2),
    (1860, 2080, 240, 1),
    (560, 2300, 300, 0),
    (1820, 2360, 320, 2),
    (1050, 2500, 190, 0),
    (1340, 2650, 210, 1),
    (300, 2700, 360, 2),
    (2150, 2750, 340, 0),
)


def channel_water(f: Frame) -> None:
    camera = f.camera
    near, far = scenery.CHANNEL
    if far - camera.z < NEAR_CLIP:
        return
    brush = scenery.Brush()
    top = camera.project(0, 0, far)[1]
    bottom = camera.project(0, -46, far)[1]
    if near - camera.z > NEAR_CLIP:
        bottom = min(bottom, camera.project(0, 0, near)[1])
    if bottom > top + 0.5 and top < HEIGHT:
        brush.poly(
            [(0, top), (WIDTH, top), (WIDTH, bottom), (0, bottom)], (30, 26, 66, 255)
        )
        brush.line([(0, top + 1), (WIDTH, top + 1)], (118, 112, 170, 255), 2)
        s = camera.scale(far)
        for x in range(-600, 3000, 74):
            u = camera.project(x, 0, far)[0]
            if 0 <= u <= WIDTH:
                brush.line(
                    [(u, top + 2), (u, bottom)], (14, 12, 40, 255), max(1.0, 2 * s)
                )
    rng = Random(23)
    t = f.t
    for i in range(70):
        x = rng.uniform(500, 1800)
        z = rng.uniform(near + 24, far - 24)
        phase = rng.random() * 2 * pi
        if z - camera.z < NEAR_CLIP:
            continue
        s = camera.scale(z)
        u, v = camera.project(x + 16 * sin(t * 1.3 + phase), -18, z)
        length = (14 + 20 * rng.random()) * s * (0.6 + 0.4 * sin(t * 2.4 + phase))
        shimmer = 0.5 + 0.5 * sin(t * 3 + phase * 2)
        if near - camera.z > NEAR_CLIP and v > camera.project(x, 0, near)[1]:
            continue
        color = mixed(
            (46, 110, 150), (190, 240, 232), shimmer * (0.35 + 0.65 * f.bloom)
        )
        brush.line(
            [(u - length / 2, v), (u + length / 2, v)], (*color, 230), max(1.0, 1.8 * s)
        )
    f.over(Element("water", brush.done(), 0, 0))


def moonflower(f: Frame) -> Element | None:
    t = f.t
    opening = story.bloom_amount(t)
    sway = sin(t * 1.4) + spring(t, 37.3, 1.8, 2.6, 4)
    art, anchor = rigs.flower(rigs.q(opening, 36), rigs.q(sway, 6))
    lit = 0.9 + 0.16 * opening
    fx, fy, fz = story.FLOWER_FOOT
    camera = f.camera
    if fz - camera.z < NEAR_CLIP:
        return None
    u, v = camera.project(fx, fy, fz)
    scale = camera.scale(fz) * 262 / 228
    patch, px, py = place(art, anchor, (u, v), scale, clip=60)
    patch = grade(patch, (lit * 1.02, lit * 0.98, lit * 1.04))
    edge = rigs.rim(patch, (-1, -1), max(1, round(2 * camera.scale(fz))))
    glow = Image.new(
        "RGB", patch.size, mixed((120, 168, 240), (255, 236, 190), opening)
    )
    patch.paste(glow, (0, 0), edge.point(lambda a: round(a * (0.65 + 0.3 * opening))))
    element = Element("flower", patch, px, py)
    return f.blurred(
        element,
        min(defocus(camera, f.focus_z, fz, 3.4), 3.4 - 2.4 * ease(t, 32.8, 34.5)),
    )


def garden_layers(f: Frame) -> None:
    camera = f.camera
    bloom = f.bloom
    far = scenery.vertical_plane(
        scenery.garden_texture(),
        camera,
        scenery.GARDEN_X0,
        (scenery.GARDEN_BASE_ROW + scenery.GARDEN_SKY) * scenery.GARDEN_TEXEL,
        FAR_Z,
        scenery.GARDEN_TEXEL,
    )
    if far:
        ambient = mixed((136, 142, 168), (178, 164, 182), bloom)
        far = shade(
            far,
            lightmap(
                f, far.image.size, (far.x, far.y), plane_z=FAR_Z - 1500, ambient=ambient
            ),
        )
        far.name = "garden_far"
        f.over(f.blurred(far, min(2.0, defocus(camera, f.focus_z, FAR_Z, 3.0))))
    x0, z0, _, z1 = scenery.GARDEN_FLOOR
    ground = ground_plane(
        scenery.garden_floor(), camera, x0, z0, scenery.FLOOR_TEXEL, (z0, z1)
    )
    if ground:
        ambient = mixed((150, 156, 188), (182, 170, 188), bloom)
        ground = shade(
            ground,
            lightmap(f, ground.image.size, (0, ground.y), floor=True, ambient=ambient),
        )
        ground.name = "garden_floor"
        f.over(ground)
    channel_water(f)
    bridge(f)
    f.over(shadows(f, garden=True))
    bloom_waves(f)


def garden_things(f: Frame) -> list[tuple[float, Element]]:
    t = f.t
    found = []
    for index, (x, z, height, variant) in enumerate(PLANTS):
        art = scenery.garden_plant(variant)
        sway = sin(t * 1.2 + index) * 1.8 + spring(
            t, 37.0 + (z - 1800) / 2400, 1.6, 5, 4
        )
        art, anchor = pose_transform(art, (150, 240), (1.0, 1.0), sway)
        if index % 2:
            art = art.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            anchor = (art.width - anchor[0], anchor[1])
        depth_fade = ease(z, 900, 2800)
        tint = (
            lerp(0.92, 0.66, depth_fade) + 0.35 * f.bloom,
            lerp(0.96, 0.68, depth_fade) + 0.2 * f.bloom,
            lerp(1.0, 0.92, depth_fade) + 0.1 * f.bloom,
        )
        element = billboard(
            f, "plant", art, anchor, (x, -4, z), height / 240, cap=3.2, light=tint
        )
        if element:
            found.append((z, element))
    flower = moonflower(f)
    if flower:
        found.append((story.FLOWER_FOOT[2], flower))
    return found


# --- the workshop -----------------------------------------------------------


def wall_layers(f: Frame) -> None:
    camera = f.camera
    depth = camera.depth(WALL_Z)
    if depth < NEAR_CLIP:
        return
    texture = scenery.wall_texture()
    plane = scenery.vertical_plane(
        texture,
        camera,
        scenery.WALL_X0,
        texture.height * scenery.WALL_TEXEL,
        WALL_Z,
        scenery.WALL_TEXEL,
    )
    size = (WIDTH + 2 * BLEED, HEIGHT + 2 * BLEED)
    canvas = Image.new("RGBA", size)
    if plane:
        dark = 1 - f.lamp
        ambient = mixed((150, 134, 156), (116, 116, 172), dark)
        light = lightmap(
            f, plane.image.size, (plane.x, plane.y), plane_z=WALL_Z, ambient=ambient
        )
        plane = shade(plane, light)
        canvas.paste(plane.image, (plane.x + BLEED, plane.y + BLEED))
    brush = scenery.Brush(size=size, origin=(-BLEED, -BLEED))
    scenery.wall_life(camera, brush, f.t, max(f.lamp, f.bloom))
    scenery.casement_surround(camera, brush, f.bloom)
    detail = brush.done()
    if f.lamp < 1:
        detail = grade(
            detail,
            (lerp(0.72, 1, f.lamp), lerp(0.72, 1, f.lamp), lerp(0.94, 1, f.lamp)),
        )
    canvas.alpha_composite(detail)
    element = Element("wall", canvas, -BLEED, -BLEED)
    radius = min(2.6 if depth > 520 else 7.0, defocus(camera, f.focus_z, WALL_Z, 9.0))
    if depth < 520:
        radius = max(radius, 5.0 * (1 - ease(depth, 260, 520)) + 1.5)
    f.over(f.blurred(element, radius))
    leaves = scenery.door_leaves(camera, story.door_angle(f.t))
    if leaves:
        f.over(f.blurred(leaves, min(1.6, defocus(camera, f.focus_z, WALL_Z, 5.0))))
    x0, z0, _, z1 = scenery.WORKSHOP_FLOOR
    ground = ground_plane(
        scenery.workshop_floor(), camera, x0, z0, scenery.FLOOR_TEXEL, (z0, z1)
    )
    if ground:
        dark = 1 - f.lamp
        ambient = mixed((142, 122, 138), (108, 108, 164), dark)
        light = lightmap(
            f, ground.image.size, (0, ground.y), floor=True, ambient=ambient
        )
        ground = shade(ground, light)
        ground.name = "floor"
        f.over(ground)
    trail(f)
    f.over(shadows(f, garden=False))


def workshop_things(f: Frame) -> list[tuple[float, Element]]:
    found = []
    if f.camera.depth(WALL_Z) < NEAR_CLIP:
        return found
    art, anchor, units = scenery.bench()
    element = billboard(
        f, "bench", art, anchor, (10, 0, 140), units, light=room_tint(f)
    )
    if element:
        found.append((140.0, element))
    art, anchor, units = scenery.lamp(rigs.q(f.lamp, 10))
    tint = room_tint(f)
    element = billboard(
        f, "lamp", art, anchor, (108, story.BENCH_TOP, 156), units, light=tint
    )
    if element:
        found.append((139.0, element))
    return found


# --- foreground and air ------------------------------------------------------

# (kind, composed at, screen u, screen v, screen height, Z, anchor, from, until)
# A piece belongs to its shot; it eases in and out at the edges of its window.
NEAR_SET = (
    # The opening is framed like a shelf we are peering past.
    ("post", 1.1, 34, 440, 560, -400, "bottom", -1, 2.9),
    ("chains", 1.2, 118, -40, 250, -360, "top", -1, 3.1),
    ("bottles", 1.2, 790, 440, 190, -420, "bottom", -1, 2.8),
    ("gearwheel", 1.2, 872, 128, 230, -380, "bottom", -1, 3.0),
    # The chase: low clutter and hanging hooks whip past above and below.
    ("bottles", 4.1, 170, 446, 96, -300, "bottom", 3.0, 6.7),
    ("chains", 4.5, 210, -50, 134, -330, "top", 2.6, 7.2),
    ("gearwheel", 5.2, 700, 60, 136, -300, "bottom", 3.6, 7.2),
    ("bottles", 5.5, 790, 446, 92, -280, "bottom", 3.9, 7.3),
    ("chains", 6.0, 800, -40, 126, -310, "top", 4.4, 7.2),
    ("pipe", 7.9, 150, 430, 520, -250, "bottom", 5.2, 10.2),
    ("bottles", 11.2, 806, 436, 128, -460, "bottom", 9.4, 14.0),
    ("chains", 11.8, 660, -80, 220, -360, "top", 9.4, 14.1),
    ("post", 13.1, 690, 440, 560, -330, "bottom", 9.4, 14.1),
    ("chains", 17.5, 830, -50, 250, 60, "top", 9.2, 26.0),
    ("pipe", 22.4, 868, 440, 500, 40, "bottom", 9.2, 26.0),
    ("vines", 27.8, 812, -40, 270, 860, "top", -1, 31.4),
    ("fern", 28.2, 2, 544, 292, 880, "bottom", -1, 31.4),
    ("reeds", 29.4, 846, 529, 241, 1010, "bottom", -1, 31.4),
    ("fern", 31.9, 40, 503, 247, 1440, "bottom", -1, 34.0),
    ("vines", 32.0, 836, -30, 210, 1470, "top", 25.8, 34.0),
    ("reeds", 34.4, 70, 766, 480, 1560, "bottom", -1, 99),
    ("fern", 36.2, 848, 712, 456, 1650, "bottom", -1, 99),
    ("vines", 37.6, 50, -40, 220, 1670, "top", 32.4, 99),
)


# Pieces propped up from the floor, and how far above the lens a support reaches.
STANDS = ("post", "pipe", "bottles")
# Plants grow from the soil: their depth is solved so the root is at height 0.
ROOTED = ("fern", "reeds")
CEILING = 300.0
HUNG = ("post", "pipe", "chains", "vines", "gearwheel")


@lru_cache(maxsize=1)
def near_set() -> tuple:
    """Solve each near piece's world spot from where it was composed.

    Each entry also carries how far its art must be extended so the piece
    meets the floor (or hangs from the ceiling) from every other angle.
    """
    placed = []
    for kind, when, u, v, tall, z, hang, since, until in NEAR_SET:
        camera, _ = camera_at(when)
        if kind in ROOTED:
            z = camera.z + FOCAL * camera.y / (v - camera.horizon)
        s = camera.scale(z)
        art = scenery.foreground_piece(kind)
        x = camera.x + (u - WIDTH / 2) / s
        y = 0.0 if kind in ROOTED else camera.y - (v - camera.horizon) / s
        units = tall / s / art.height
        base = y if hang == "bottom" else y - tall / s
        top = base + tall / s
        down = round(max(0.0, base) / units) if kind in STANDS else 0
        up = round(max(0.0, CEILING - top) / units) if kind in HUNG else 0
        anchor = (art.width / 2, up if hang == "top" else up + art.height)
        placed.append((kind, (x, y, z), units, anchor, (since, until), (down, up)))
    return tuple(placed)


def near_presence(window, t: float) -> float:
    since, until = window
    return ease(t, since, since + 0.5) * (1 - ease(t, until - 0.5, until))


# The two plants that frame the bloom close-up. A pull-back would draw them in
# over the cast, so they part sideways (world units) as the lens leaves.
PARTING = {"reeds": -270.0, "fern": 210.0}


def parting(kind: str, window, t: float) -> float:
    if window != (-1, 99):
        return 0.0
    return PARTING.get(kind, 0.0) * ease(t, 39.4, 41.2)


def near_things(f: Frame) -> list[tuple[float, Element]]:
    """Near-lens silhouettes, returned with their depth so they sort honestly."""
    camera = f.camera
    found = []
    for kind, (x, y, z), units, anchor, window, supports in near_set():
        presence = near_presence(window, f.t)
        x += parting(kind, window, f.t)
        depth = z - camera.z
        if presence <= 0.01 or depth < NEAR_CLIP + 30 or (z < WALL_Z < camera.z):
            continue
        art = scenery.foreground_piece(kind, *supports)
        if kind in ("chains", "vines"):
            art, anchor = pose_transform(
                art, anchor, (1.0, 1.0), 1.6 * sin(f.t * 1.4 + x)
            )
        elif kind in ("fern", "reeds"):
            art, anchor = pose_transform(
                art, anchor, (1.0, 1.0), 2.2 * sin(f.t * 1.2 + x)
            )
        element = billboard(
            f, "near_" + kind, art, anchor, (x, y, z), units, cap=3.4, extra=1.8
        )
        if element is None:
            continue
        if presence < 0.999:
            element.image.putalpha(
                element.image.getchannel("A").point(lambda a, k=presence: round(a * k))
            )
            element.area = None
        found.append((z, element))
    return found
