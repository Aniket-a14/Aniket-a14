"""A small multiplane engine: one pinhole camera, flat layers at real depths.

World axes: X to the right, Y up from the floor, Z away from the lens.
Everything on screen comes from Camera.project, so parallax, scale and the
amount of defocus all follow from where a thing actually stands.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import ceil, cos, floor, pi, radians, sin

from PIL import Image, ImageChops, ImageDraw, ImageFilter

WIDTH, HEIGHT = 880, 392
FOCAL = 880.0
NEAR_CLIP = 90.0
SHARP = 1.2  # a character softer than this no longer competes for the eye
BLEED = 16  # full-frame layers are built this far past the edges, then blurred


def limit(value: float) -> float:
    return min(1.0, max(0.0, value))


def ease(t: float, start: float, end: float) -> float:
    u = limit((t - start) / (end - start))
    return u * u * (3 - 2 * u)


def lerp(a: float, b: float, amount: float) -> float:
    return a + (b - a) * amount


def beat(t: float, start: float, end: float, edge: float = 0.14) -> float:
    return ease(t, start, start + edge) * (1 - ease(t, end - edge, end))


def pulse(t: float, start: float, length: float) -> float:
    """A single rounded hump: 0, up to 1 at the middle, back to 0."""
    u = (t - start) / length
    return sin(pi * u) if 0 <= u <= 1 else 0.0


def spring(
    t: float, at: float, tail: float, strength: float, frequency: float
) -> float:
    """Damped overshoot, for follow-through after an action."""
    u = (t - at) / tail
    return strength * sin(u * frequency * pi) * (1 - u) ** 2 if 0 <= u <= 1 else 0.0


def _slope(before: float, after: float) -> float:
    return 2 * before * after / (before + after) if before * after > 0 else 0.0


def spline(keys, t: float) -> tuple[float, ...]:
    """Monotone cubic through (time, v1, v2, ...) keys. No overshoot, no cuts."""
    if t <= keys[0][0]:
        return tuple(keys[0][1:])
    last = len(keys) - 1
    for index in range(last):
        left, right = keys[index], keys[index + 1]
        if t > right[0]:
            continue
        dt = right[0] - left[0]
        u = (t - left[0]) / dt
        past = keys[max(0, index - 1)]
        future = keys[min(last, index + 2)]
        h00 = 2 * u**3 - 3 * u**2 + 1
        h01 = -2 * u**3 + 3 * u**2
        h10 = u**3 - 2 * u**2 + u
        h11 = u**3 - u**2
        values = []
        for axis in range(1, len(left)):
            speed = (right[axis] - left[axis]) / dt
            incoming = (left[axis] - past[axis]) / (left[0] - past[0]) if index else 0.0
            outgoing = (
                (future[axis] - right[axis]) / (future[0] - right[0])
                if future is not right
                else 0.0
            )
            values.append(
                h00 * left[axis]
                + h01 * right[axis]
                + dt * h10 * _slope(incoming, speed)
                + dt * h11 * _slope(speed, outgoing)
            )
        return tuple(values)
    return tuple(keys[-1][1:])


@dataclass(frozen=True)
class Camera:
    x: float
    y: float  # lens height above the floor
    z: float
    horizon: float  # screen row of the horizon (a shift lens, no keystone)

    def depth(self, z: float) -> float:
        return z - self.z

    def scale(self, z: float) -> float:
        return FOCAL / max(1.0, z - self.z)

    def project(self, x: float, y: float, z: float) -> tuple[float, float]:
        s = self.scale(z)
        return WIDTH / 2 + (x - self.x) * s, self.horizon + (self.y - y) * s


@dataclass
class Element:
    """One thing in painter order. The same alpha draws and scores it."""

    name: str
    image: Image.Image
    x: int
    y: int
    blur: float = 0.0
    area: int | None = None

    def screen_mask(self) -> Image.Image:
        mask = Image.new("L", (WIDTH, HEIGHT), 0)
        alpha = self.image.getchannel("A") if "A" in self.image.getbands() else None
        if alpha is None:
            alpha = Image.new("L", self.image.size, 255)
        mask.paste(alpha, (self.x, self.y))
        return mask

    def full_area(self) -> int:
        if self.area is not None:
            return self.area
        if "A" not in self.image.getbands():
            return self.image.width * self.image.height
        histogram = self.image.getchannel("A").histogram()
        return sum(histogram[129:])

    def composite(self, canvas: Image.Image) -> None:
        if "A" in self.image.getbands():
            canvas.paste(self.image, (self.x, self.y), self.image)
        else:
            canvas.paste(self.image, (self.x, self.y))


def soften(image: Image.Image, radius: float) -> tuple[Image.Image, int]:
    """Gaussian defocus in premultiplied space, so edges never grow dark halos.

    Returns the blurred image and the padding added on every side.
    """
    if radius < 0.25:
        return image, 0
    pad = ceil(radius * 2.5)
    if image.mode != "RGBA":
        return image.filter(ImageFilter.GaussianBlur(radius)), 0
    wide = Image.new("RGBA", (image.width + pad * 2, image.height + pad * 2))
    wide.paste(image, (pad, pad))
    return (
        wide.convert("RGBa").filter(ImageFilter.GaussianBlur(radius)).convert("RGBA"),
        pad,
    )


def pose_transform(
    source: Image.Image,
    anchor: tuple[float, float],
    stretch: tuple[float, float] = (1.0, 1.0),
    lean: float = 0.0,
) -> tuple[Image.Image, tuple[float, float]]:
    """Squash/stretch then rotate a sprite about its anchor (degrees, ccw)."""
    sx, sy = stretch
    if abs(sx - 1) < 0.004 and abs(sy - 1) < 0.004 and abs(lean) < 0.15:
        return source, anchor
    ax, ay = anchor
    a = radians(lean)
    c, s = cos(a), sin(a)

    def forward(px, py):
        dx, dy = (px - ax) * sx, (py - ay) * sy
        return dx * c + dy * s, -dx * s + dy * c

    corners = [
        forward(px, py)
        for px, py in ((0, 0), (source.width, 0), (0, source.height), source.size)
    ]
    left = floor(min(x for x, _ in corners)) - 1
    top = floor(min(y for _, y in corners)) - 1
    right = ceil(max(x for x, _ in corners)) + 1
    bottom = ceil(max(y for _, y in corners)) + 1
    # Inverse map: output pixel -> source pixel.
    matrix = (
        c / sx,
        -s / sx,
        (c * left - s * top) / sx + ax,
        s / sy,
        c / sy,
        (s * left + c * top) / sy + ay,
    )
    out = source.convert("RGBa").transform(
        (right - left, bottom - top),
        Image.Transform.AFFINE,
        matrix,
        Image.Resampling.BICUBIC,
    )
    return out.convert("RGBA"), (-left, -top)


def place(
    source: Image.Image,
    anchor: tuple[float, float],
    at: tuple[float, float],
    scale: float,
    clip: int | None = None,
) -> tuple[Image.Image, int, int]:
    """Resample a sprite so that `anchor` lands on screen point `at`, subpixel true.

    With `clip` set, only the part within that margin of the frame is produced,
    which keeps very close set pieces cheap.
    """
    ax, ay = anchor
    u0, v0 = at[0] - ax * scale, at[1] - ay * scale
    u1, v1 = u0 + source.width * scale, v0 + source.height * scale
    left, top, right, bottom = floor(u0), floor(v0), ceil(u1), ceil(v1)
    if clip is not None:
        left, top = max(left, -clip), max(top, -clip)
        right, bottom = min(right, WIDTH + clip), min(bottom, HEIGHT + clip)
    if right <= left or bottom <= top:
        return Image.new("RGBA", (1, 1)), -10, -10
    # Pillow rejects boxes outside the source, so sample from a padded copy.
    pad = ceil(2 / scale) + 4
    wide = _padded(source, pad)
    box = (
        pad + (left - u0) / scale,
        pad + (top - v0) / scale,
        pad + (right - u0) / scale,
        pad + (bottom - v0) / scale,
    )
    box = (
        max(0.0, box[0]),
        max(0.0, box[1]),
        min(float(wide.width), box[2]),
        min(float(wide.height), box[3]),
    )
    method = Image.Resampling.LANCZOS if scale < 1 else Image.Resampling.BICUBIC
    out = wide.resize((right - left, bottom - top), method, box=box)
    return out, left, top


def _padded(source: Image.Image, pad: int) -> Image.Image:
    wide = Image.new("RGBA", (source.width + pad * 2, source.height + pad * 2))
    wide.paste(source, (pad, pad))
    return wide


def solid_count(image: Image.Image) -> int:
    return sum(image.getchannel("A").histogram()[129:])


def ground_plane(
    texture: Image.Image,
    camera: Camera,
    x0: float,
    z0: float,
    texel: float,
    z_range: tuple[float, float],
    supersample: int = 2,
) -> Element | None:
    """Perspective-project a top-down texture lying on the floor (Y = 0).

    `x0, z0` is the world position of texture pixel (0, 0); `texel` is world
    units per texture pixel. Rows of the texture run away from the lens.
    """
    near, far = z_range
    far_depth = far - camera.z
    if far_depth <= NEAR_CLIP or camera.y <= 1:
        return None
    top = camera.horizon + FOCAL * camera.y / far_depth
    near_depth = max(NEAR_CLIP, near - camera.z)
    bottom = min(HEIGHT, camera.horizon + FOCAL * camera.y / near_depth)
    top_row, bottom_row = max(0, floor(top)), ceil(bottom)
    if bottom_row <= top_row:
        return None
    n = supersample
    size = (WIDTH * n, (bottom_row - top_row) * n)
    horizon = (camera.horizon - top_row) * n
    focal, height = FOCAL * n, camera.y
    if abs(horizon) < 1e-3:
        horizon = -1e-3
    # (v - horizon) is the shared denominator of the two projective rows.
    k = -horizon * texel
    cx, cz = camera.x - x0, camera.z - z0
    coefficients = (
        height / k,
        cx / k,
        (-cx * horizon - size[0] / 2 * height) / k,
        0.0,
        cz / k,
        (-cz * horizon + focal * height) / k,
        0.0,
        -1.0 / horizon,
    )
    layer = texture.transform(
        size,
        Image.Transform.PERSPECTIVE,
        coefficients,
        Image.Resampling.BILINEAR,
    )
    layer = layer.resize((WIDTH, bottom_row - top_row), Image.Resampling.BOX)
    # Trim rows beyond the far edge with a hard, antialiased cut.
    if top > top_row:
        cut = Image.new("L", layer.size, 255)
        ImageDraw.Draw(cut).rectangle(
            (0, 0, WIDTH, 0), fill=round(255 * (1 - (top - top_row)))
        )
        layer.putalpha(ImageChops.multiply(layer.getchannel("A"), cut))
    return Element("ground", layer, 0, top_row)


@lru_cache(maxsize=1)
def _falloff() -> Image.Image:
    size = 128
    data = []
    mid = (size - 1) / 2
    for y in range(size):
        for x in range(size):
            r = ((x - mid) ** 2 + (y - mid) ** 2) ** 0.5 / mid
            data.append(round(255 * max(0.0, 1 - r) ** 1.6))
    image = Image.new("L", (size, size))
    image.putdata(data)
    return image


def glow_map(size, lights, scale: float = 1.0) -> Image.Image:
    """Additive radial lights, drawn at `scale` resolution of `size`.

    `lights` is an iterable of (u, v, radius_x, radius_y, (r, g, b), strength).
    """
    w, h = max(1, round(size[0] * scale)), max(1, round(size[1] * scale))
    total = Image.new("RGB", (w, h))
    base = _falloff()
    for u, v, rx, ry, color, strength in lights:
        if strength <= 0.004 or rx < 1 or ry < 1:
            continue
        box = (
            round((u - rx) * scale),
            round((v - ry) * scale),
            round((u + rx) * scale),
            round((v + ry) * scale),
        )
        if box[2] <= 0 or box[3] <= 0 or box[0] >= w or box[1] >= h:
            continue
        bw, bh = max(1, box[2] - box[0]), max(1, box[3] - box[1])
        # Resample only the visible part; radii can be many screens wide.
        vx0, vy0 = max(0, box[0]), max(0, box[1])
        vx1, vy1 = min(w, box[2]), min(h, box[3])
        source = (
            (vx0 - box[0]) / bw * base.width,
            (vy0 - box[1]) / bh * base.height,
            (vx1 - box[0]) / bw * base.width,
            (vy1 - box[1]) / bh * base.height,
        )
        spot = base.resize(
            (vx1 - vx0, vy1 - vy0), Image.Resampling.BILINEAR, box=source
        )
        tint = Image.merge(
            "RGB",
            [
                spot.point(
                    lambda a, c=channel, k=strength: round(a * min(255, c * k) / 255)
                )
                for channel in color
            ],
        )
        region = total.crop((vx0, vy0, vx1, vy1))
        total.paste(ImageChops.add(region, tint), (vx0, vy0))
    return total
