"""Optics and light: defocus, lightmaps, grading and the per-frame state."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageChops, ImageFont

import scenery
import story
from engine import (
    HEIGHT,
    NEAR_CLIP,
    WIDTH,
    Camera,
    Element,
    ease,
    glow_map,
    lerp,
    place,
    soften,
)
from story import camera_at

CREAM = "#fff1d6"
INK = "#201737"
WALL_Z = scenery.WALL_Z
FAR_Z = scenery.GARDEN_FAR_Z


# World height of 228 atlas pixels for each character.
STATURE = {
    "wizard": 180.0,
    "bug": 66.0,
    "moth": 106.0,
    "printer": 156.0,
    "computer": 150.0,
    "cell": 92.0,
}


@lru_cache(maxsize=96)
def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    mac_name, index, fallback = {
        "title": ("Avenir Next Condensed.ttc", 8, "DejaVuSansCondensed-Bold.ttf"),
        "body": ("Avenir Next.ttc", 2, "DejaVuSans.ttf"),
        "mono": ("Menlo.ttc", 1, "DejaVuSansMono-Bold.ttf"),
    }[kind]
    mac_path = Path("/System/Library/Fonts") / mac_name
    if mac_path.exists():
        return ImageFont.truetype(str(mac_path), size, index=index)
    return ImageFont.truetype(fallback, size)


def defocus(camera: Camera, focus_z: float, z: float, cap: float) -> float:
    """Circle of confusion in output pixels for something standing at Z."""
    focus = max(NEAR_CLIP * 2, focus_z - camera.z)
    depth = max(NEAR_CLIP, z - camera.z)
    return min(cap, 3300.0 * abs(1 / focus - 1 / depth))


class Frame:
    """Shared state while one frame's layers are built."""

    def __init__(self, t: float):
        self.t = t
        self.camera, self.focus_z = camera_at(t)
        self.light = story.light_at(t)
        self.lamp = story.lamp_power(t)
        self.moon = ease(t, 23.0, 24.4)
        self.bloom = story.bloom_amount(t)
        self.layers: list[tuple[str, Element]] = []

    def over(self, element: Element | None) -> None:
        if element is not None:
            self.layers.append(("over", element))

    def add(self, image: Image.Image, x: int = 0, y: int = 0) -> None:
        self.layers.append(("add", Element("light_fx", image, x, y)))

    def blurred(self, element: Element | None, radius: float) -> Element | None:
        if element is None or radius < 0.3:
            return element
        if element.image.mode == "RGBA" and element.image.getextrema()[3][1] == 0:
            return element
        image, pad = soften(element.image, radius)
        return Element(
            element.name,
            image,
            element.x - pad,
            element.y - pad,
            radius,
            element.area,
        )


# --- lighting --------------------------------------------------------------


def lights(f: Frame) -> list[tuple[float, float, float, float, tuple, float]]:
    """(X, Y, Z, radius, colour, strength) of everything that glows."""
    t = f.t
    lx, ly, lz = f.light
    carried = 1.0 if t >= story.TAKE_LIGHT else 0.25
    found = [
        (62.0, 204.0, 140.0, 330.0, (255, 164, 92), f.lamp),
        (
            lx,
            ly,
            lz,
            200.0 if t < story.LAND_LIGHT else 330.0,
            (255, 184, 104),
            0.78 * carried,
        ),
    ]
    # A key pool follows whoever the lens is on, so the eye finds them first.
    for name in STATURE:
        attn = story.attention(name, t)
        if attn > 0.02:
            x, _, z = actor_position(name, t)
            color = (196, 170, 255) if z > WALL_Z else (255, 196, 150)
            found.append((x, 0.0, z, 190.0, color, 0.34 * attn))
    if f.bloom > 0.01:
        bx, by, bz = story.BLOOM
        found.append((bx, by, bz, 340 + 900 * f.bloom, (255, 150, 188), 0.8 * f.bloom))
    return found


def lightmap(
    f: Frame, size, origin, plane_z=None, floor=False, ambient=(150, 140, 190)
):
    """Ambient plus pools of light for one wall or floor layer."""
    camera = f.camera
    spots = []
    for x, y, z, radius, color, strength in lights(f):
        if floor:
            if z - camera.z < NEAR_CLIP:
                continue
            u, v = camera.project(x, 0, z)
            s = camera.scale(z)
            fall = 1 / (1 + (y / 330) ** 2)
            ry = radius * s * min(0.55, max(0.1, camera.y / (z - camera.z)))
            spots.append(
                (u - origin[0], v - origin[1], radius * s, ry, color, strength * fall)
            )
        else:
            if plane_z - camera.z < NEAR_CLIP:
                continue
            u, v = camera.project(x, y, plane_z)
            s = camera.scale(plane_z)
            fall = 1 / (1 + (abs(plane_z - z) / 420) ** 2)
            reach = radius * s * 1.25
            spots.append(
                (u - origin[0], v - origin[1], reach, reach, color, strength * fall)
            )
    base = glow_map(size, spots, 0.25)
    base = ImageChops.add(base, Image.new("RGB", base.size, ambient))
    return base.resize(size, Image.Resampling.BILINEAR)


def shade(element: Element | None, light: Image.Image) -> Element | None:
    """Multiply a layer by its lightmap, where 160 leaves a colour unchanged."""
    if element is None:
        return None
    image = element.image
    rgb = image.convert("RGB")
    lit = ImageChops.multiply(rgb, light)
    gain = ImageChops.multiply(lit, Image.new("RGB", rgb.size, (150, 150, 150)))
    lit = ImageChops.add(lit, gain)
    if image.mode == "RGBA":
        lit = lit.convert("RGBA")
        lit.putalpha(image.getchannel("A"))
    return Element(element.name, lit, element.x, element.y, element.blur, element.area)


def mixed(a, b, amount):
    return tuple(round(lerp(x, y, amount)) for x, y in zip(a, b))


# --- characters -------------------------------------------------------------


def actor_position(name: str, t: float) -> tuple[float, float, float]:
    if name == "bug":
        return story.bug_feet(t)
    if name == "moth":
        return story.moth_body(t)
    return story.where(name, t)


def grade(image: Image.Image, tint) -> Image.Image:
    bands = image.split()
    graded = [
        band.point(lambda v, m=m: min(255, round(v * m)))
        for band, m in zip(bands, tint)
    ]
    return Image.merge("RGBA", (*graded, bands[3]))


# --- props ------------------------------------------------------------------


def billboard(
    f: Frame,
    name: str,
    art: Image.Image,
    anchor,
    world,
    units: float,
    cap: float = 5.0,
    extra: float = 0.0,
    light=None,
) -> Element | None:
    x, y, z = world
    camera = f.camera
    if z - camera.z < NEAR_CLIP:
        return None
    u, v = camera.project(x, y, z)
    scale = camera.scale(z) * units
    reach = max(art.width, art.height) * scale
    if u < -reach or u > WIDTH + reach or v < -reach or v > HEIGHT + reach:
        return None
    patch, px, py = place(art, anchor, (u, v), scale, clip=48)
    if light:
        patch = grade(patch, light)
    element = Element(name, patch, px, py)
    return f.blurred(element, max(extra, defocus(camera, f.focus_z, z, cap)))


def room_tint(f: Frame):
    dark = 1 - f.lamp
    return (lerp(1.05, 0.62, dark), lerp(0.96, 0.62, dark), lerp(0.94, 0.86, dark))
