"""The cast: rigged drawing, key and rim light, focus and contact shadows."""

from __future__ import annotations

from functools import lru_cache

from PIL import Image, ImageChops, ImageDraw, ImageFilter

import rigs
import scenery
import story
from engine import HEIGHT, NEAR_CLIP, WIDTH, Element, ease, lerp, place, pose_transform
from look import STATURE, WALL_Z, Frame, actor_position, defocus, grade

FOOTPRINT = {
    "wizard": 112.0,
    "bug": 74.0,
    "moth": 80.0,
    "printer": 150.0,
    "computer": 118.0,
    "cell": 82.0,
}


def drawing(name: str, t: float):
    """The rigged pose for this instant: (image, anchor, act)."""
    q = rigs.q
    if name == "wizard":
        act = story.wizard_act(t)
        image, anchor = rigs.wizard(
            act["pose"], q(act["flutter"]), act["blink"], q(act["wind"], 5)
        )
    elif name == "bug":
        act = story.bug_act(t)
        image, anchor = rigs.bug(
            q(act["legs"], 10),
            q(act["step"], 5),
            q(act["antenna"], 6),
            act["blink"],
            (q(act["look"][0], 5), q(act["look"][1], 5)),
            act["mouth"],
        )
    elif name == "moth":
        act = story.moth_act(t)
        image, anchor = rigs.moth(act["phase"], act["blink"])
    elif name == "printer":
        act = story.printer_act(t)
        image, anchor = rigs.printer(
            act["face"], act["blink"], q(act["look"], 5), act["lamp"]
        )
    elif name == "computer":
        act = story.computer_act(t)
        image, anchor = rigs.computer(
            act["face"],
            q(act["look"], 4),
            q(act["phase"], 16) if act["face"] == "scan" else 0.0,
        )
    else:
        act = story.cell_act(t)
        image, anchor = rigs.cell(q(act["wave"], 10), act["blink"])
    return image, anchor, act


def character_light(f: Frame, name: str, x: float, y: float, z: float, attn: float):
    """Colour multiplier, rim colour, rim screen direction, rim strength."""
    t = f.t
    garden = ease(z, WALL_Z - 60, WALL_Z + 60)
    dark = 1 - f.lamp
    ambient = [
        lerp(lerp(1.0, 0.68, dark), lerp(0.70, 0.98, f.bloom), garden),
        lerp(lerp(0.93, 0.68, dark), lerp(0.74, 0.88, f.bloom), garden),
        lerp(lerp(0.92, 0.90, dark), lerp(0.98, 1.0, f.bloom), garden),
    ]
    lx, ly, lz = f.light
    distance = ((lx - x) ** 2 + (ly - y - 50) ** 2 + (lz - z) ** 2) ** 0.5
    key = (1.0 if t >= story.TAKE_LIGHT else 0.0) / (1 + (distance / 190) ** 2)
    lamp_key = f.lamp / (1 + (((x - 62) ** 2 + (z - 140) ** 2) ** 0.5 / 260) ** 2)
    warm = key + lamp_key
    tint = [
        ambient[0] + 0.26 * warm + 0.12 * attn,
        ambient[1] + 0.15 * warm + 0.11 * attn,
        ambient[2] + 0.06 * warm + 0.10 * attn,
    ]
    camera = f.camera
    here = camera.project(x, y, z)[0]
    if warm > 0.2:
        source = camera.project(*((lx, ly, lz) if key > lamp_key else (62, 204, 140)))[
            0
        ]
        color = (255, 208, 132)
        strength = min(1.0, 0.42 + warm * 0.6)
    else:
        source = camera.project(1120, 300, max(WALL_Z, z + 200))[0]
        color = (150, 206, 255)
        strength = 0.55 + 0.3 * f.moon
    side = 1 if source >= here else -1
    return tint, color, (side, -1), strength * (0.35 + 0.65 * attn)


def actor(f: Frame, name: str) -> Element | None:
    t = f.t
    x, y, z = actor_position(name, t)
    camera = f.camera
    if z - camera.z < NEAR_CLIP + 60:
        return None
    image, anchor, act = drawing(name, t)
    if act.get("flip"):
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        anchor = (image.width - anchor[0], anchor[1])
    image, anchor = pose_transform(image, anchor, act["stretch"], act["lean"])
    scale = camera.scale(z) * STATURE[name] / 228.0
    u, v = camera.project(x, y + act.get("lift", 0.0), z)
    reach = max(image.width, image.height) * scale * 1.2
    if u < -reach or u > WIDTH + reach or v < -reach or v > HEIGHT + reach:
        return None
    patch, px, py = place(image, anchor, (u, v), scale)
    attn = story.attention(name, t)
    tint, rim_color, rim_side, rim_strength = character_light(f, name, x, y, z, attn)
    patch = grade(patch, tint)
    alpha = patch.getchannel("A")
    edge = rigs.rim(patch, rim_side, max(1, round(1.5 * camera.scale(z))))
    glow = Image.new("RGB", patch.size, rim_color)
    patch.paste(glow, (0, 0), edge.point(lambda a: round(a * rim_strength)))
    if attn < 0.999:
        haze = (34, 28, 70) if z < WALL_Z else (48, 52, 110)
        patch = Image.blend(
            patch.convert("RGB"), Image.new("RGB", patch.size, haze), 0.38 * (1 - attn)
        ).convert("RGBA")
    patch.putalpha(alpha)
    element = Element(name, patch, px, py)
    element.area = element.full_area()
    optics = defocus(camera, f.focus_z, z, 7.0)
    radius = lerp(max(2.5, optics), min(0.8, optics), attn)
    return f.blurred(element, radius)


def shadows(f: Frame, garden: bool) -> Element | None:
    """Soft contact shadows on whatever each character is standing on."""
    camera = f.camera
    layer = Image.new("L", (WIDTH, HEIGHT), 0)
    base = _shadow_blob()
    used = False
    casters = []
    for name in STATURE:
        x, y, z = actor_position(name, f.t)
        if (z > WALL_Z) != garden:
            continue
        ground = 0.0
        if name == "bug" and y >= story.BENCH_TOP - 8 and f.t < 3.2:
            ground = story.BENCH_TOP
        height = y - ground
        if name == "moth":
            height = max(0.0, y - 40)
        if name in ("wizard", "computer", "printer", "cell"):
            height += story_lift(name, f.t)
        casters.append((x, ground, z, FOOTPRINT[name], height))
    if not garden:
        casters.append((10, 0, 140, 330, 0))
    else:
        casters.append((story.FLOWER_FOOT[0] - 8, 0, story.FLOWER_FOOT[2], 150, 0))
    for x, ground, z, width, height in casters:
        if z - camera.z < NEAR_CLIP:
            continue
        if scenery.CHANNEL[0] < z < scenery.CHANNEL[1] and f.t < 28.0:
            continue
        s = camera.scale(z)
        u, v = camera.project(x, ground, z)
        spread = 1 + height / 260
        rx = width * s * 0.62 * spread
        ry = rx * min(0.34, max(0.11, (camera.y - ground) / (z - camera.z)))
        strength = 0.92 / (1 + height / 95)
        w, h = max(2, round(rx * 2)), max(2, round(ry * 2))
        if u + rx < 0 or u - rx > WIDTH or v - ry > HEIGHT or w > 3000:
            continue
        blob = base.resize((w, h), Image.Resampling.BILINEAR).point(
            lambda a, k=strength: round(a * k)
        )
        spot = (round(u - rx), round(v - ry))
        region = layer.crop((spot[0], spot[1], spot[0] + w, spot[1] + h))
        layer.paste(ImageChops.lighter(region, blob), spot)
        used = True
    if not used:
        return None
    image = Image.new("RGBA", (WIDTH, HEIGHT), (7, 2, 18, 0))
    image.putalpha(layer.point(lambda a: min(a, 128)))
    return Element("shadows", image, 0, 0)


def story_lift(name: str, t: float) -> float:
    act = {
        "wizard": story.wizard_act,
        "computer": story.computer_act,
        "printer": story.printer_act,
        "cell": story.cell_act,
    }[name](t)
    return act.get("lift", 0.0)


@lru_cache(maxsize=1)
def _shadow_blob() -> Image.Image:
    blob = Image.new("L", (96, 96), 0)
    ImageDraw.Draw(blob).ellipse((16, 16, 80, 80), fill=235)
    return blob.filter(ImageFilter.GaussianBlur(9))
