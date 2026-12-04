#!/usr/bin/env python3
"""Render The Light Thief as one continuous multiplane camera take.

Each frame is a list of layers in painter order, every one standing at a real
depth. The same list is composited into the picture and reported by stage(),
so the staging masks are exactly what the viewer sees.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

import story
from actors import actor
from effects import (
    bursts,
    dust_puffs,
    light_halo,
    light_orb,
    moonrays,
    motes,
    petals,
    scan_beam,
    verdict,
)
from engine import HEIGHT, NEAR_CLIP, WIDTH, Element, ease
from look import CREAM, FAR_Z, STATURE, WALL_Z, Frame, actor_position, font
from sets import (
    garden_layers,
    garden_things,
    near_things,
    wall_layers,
    workshop_things,
)
from story import DIALOGUE, FPS, TOTAL, camera_at

HERE = Path(__file__).resolve().parent


PROMO = HERE.parent
WEBP_SIZE = (600, 268)


WEBP_DELAY = 100
WEBP_QUALITY = 66
POSTER_SECONDS = 14


# --- screen space -----------------------------------------------------------


def caption(index: int, t: float) -> Element:
    start, end, line, color = DIALOGUE[index]
    opacity = ease(t, start, start + 0.18) * (1 - ease(t, end - 0.18, end))
    rise = round(8 * (1 - ease(t, start, start + 0.28)))
    width = round(font("body", 38).getlength(line)) + 58
    image = Image.new("RGBA", (width, 55))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle(
        (0, 1, width - 1, 54), 14, (20, 13, 36, 238), (122, 84, 124, 255), 2
    )
    draw.rounded_rectangle((15, 23, 23, 31), 3, color)
    draw.text((width / 2 + 7, 27), line, CREAM, font("body", 38), "mm")
    if opacity < 1:
        image.putalpha(image.getchannel("A").point(lambda a: round(a * opacity)))
    u, v = story.CAPTIONS[index]
    return Element("caption", image, u - width // 2, v - 27 + rise)


@lru_cache(maxsize=2)
def name_tag(which: str) -> Element:
    if which == "name":
        # Size and centre the box on the letters themselves: the font's line box
        # sits low, and the fallback font has different metrics again.
        face = font("title", 23)
        left, top, right, bottom = face.getbbox("ANIKET SAHA")
        width = 23 + right + 10
        image = Image.new("RGBA", (width, 30))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((0, 0, width - 1, 29), 4, "#24172f", "#694763", 1)
        draw.rounded_rectangle((9, 12, 15, 18), 1, "#ffc686")
        origin = (23, (30 - (bottom - top)) // 2 - top)
        draw.text(origin, "ANIKET SAHA", CREAM, face)
        return Element("name_tag", image, 15, 10)
    image = Image.new("RGBA", (171, 30))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, 170, 29), 4, "#211a34", "#67506d", 1)
    draw.text((159, 8), "THE LIGHT THIEF", "#edccbf", font("mono", 17), "rt")
    return Element("title_tag", image, 694, 10)


def overlays(t: float) -> list[Element]:
    found = [name_tag("name")]
    if t < 2.28 or t > 43.3:
        found.append(name_tag("title"))
    for index, (start, end, _, _) in enumerate(DIALOGUE):
        if start <= t < end:
            found.append(caption(index, t))
            break
    return found


@lru_cache(maxsize=1)
def vignette() -> Image.Image:
    small = Image.new("L", (220, 98))
    small.putdata(
        [
            round(
                255
                - 112
                * min(
                    1.0,
                    max(0.0, (((x - 109.5) / 118) ** 2 + ((y - 46) / 56) ** 2) - 0.28),
                )
                ** 1.1
            )
            for y in range(98)
            for x in range(220)
        ]
    )
    return small.resize((WIDTH, HEIGHT), Image.Resampling.BICUBIC).convert("RGB")


# --- assembly -----------------------------------------------------------------


def build(frame: int) -> tuple[list[tuple[str, Element]], list[Element]]:
    """Every layer of one frame: the world in painter order, then the overlays."""
    t = max(0, min(TOTAL - 1, frame)) / FPS
    f = Frame(t)
    garden_layers(f)
    outside: list[tuple[float, Element]] = garden_things(f)
    inside: list[tuple[float, Element]] = workshop_things(f)
    for name in STATURE:
        element = actor(f, name)
        if element is None:
            continue
        z = actor_position(name, t)[2]
        (outside if z > WALL_Z else inside).append((z, element))
    orb, z = light_orb(f)
    if orb:
        # The light rides behind whoever carries it, so it never masks a face.
        (outside if z > WALL_Z else inside).append((z, orb))
    for z, element in verdict(f) + near_things(f) + bursts(f):
        (outside if z > WALL_Z else inside).append((z, element))
    for _, element in sorted(outside, key=lambda item: -item[0]):
        f.over(element)
    wall_layers(f)
    for _, element in sorted(inside, key=lambda item: -item[0]):
        f.over(element)
    moonrays(f)
    scan_beam(f)
    light_halo(f)
    dust_puffs(f)
    petals(f)
    motes(f)
    return f.layers, overlays(t)


def compose(layers, over) -> Image.Image:
    canvas = Image.new("RGB", (WIDTH, HEIGHT), "#100b22")
    for mode, element in layers:
        if mode == "over":
            element.composite(canvas)
        else:
            canvas = ImageChops.add(canvas, element.image)
    canvas = ImageChops.multiply(canvas, vignette())
    for element in over:
        element.composite(canvas)
    return canvas


def render_frame(frame: int) -> Image.Image:
    return compose(*build(frame))


def stage(frame: int) -> list[dict]:
    """Screen-space alpha of every layer, back to front (see the scorer)."""
    layers, over = build(frame)
    found = []
    for element in [e for mode, e in layers if mode == "over"] + over:
        found.append(
            {
                "name": element.name,
                "mask": element.screen_mask(),
                "area": element.full_area(),
                "blur": element.blur,
            }
        )
    return found


def layer_offsets(frame: int) -> dict:
    """Screen x of a fixed world column on the farthest and nearest layers.

    The far layer is the workshop wall (a conservative stand-in: the garden
    behind it moves even less), or the garden backdrop once the lens is
    through the casement. The near layer is the closest near-set piece that is
    actually visible in this frame. With none on screen it falls back to the
    plane the cast is standing in, which can only lower the measured ratio.
    """
    t = max(0, min(TOTAL - 1, frame)) / FPS
    camera, focus_z = camera_at(t)
    far_z = WALL_Z if camera.depth(WALL_Z) > NEAR_CLIP else FAR_Z
    screen = (0, 0, WIDTH, HEIGHT)
    visible = [
        z
        for z, element in near_things(Frame(t))
        if element.screen_mask().crop(screen).getextrema()[1] > 128
    ]
    near_z = min(visible) if visible else focus_z
    return {
        "far": camera.project(700, 0, far_z)[0],
        "near": camera.project(700, 0, near_z)[0],
    }


# --- export -----------------------------------------------------------------


def check_target(path: Path) -> Path:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _render_job(job) -> int:
    frame, small, full = job
    still = render_frame(frame)
    if small:
        still.resize(WEBP_SIZE, Image.Resampling.LANCZOS).save(small, compress_level=1)
    if full:
        still.save(full, compress_level=1)
    return frame


def render_film(
    webp: Path, poster: Path, video: Path | None, jobs: int | None = None
) -> None:
    # Render beside the target, so a failed encode can't replace a working export.
    webp = check_target(webp)
    poster = check_target(poster)
    video = check_target(video) if video else None
    with tempfile.TemporaryDirectory(prefix=".film-", dir=webp.parent) as working:
        workspace = Path(working)
        # Encode a lighter 10 fps README asset from the 20 fps source.
        count = TOTAL * 1000 // (FPS * WEBP_DELAY)
        sampled = {round(i * WEBP_DELAY * FPS / 1000): i for i in range(count)}
        frames = [f"web-{i:04d}.png" for i in range(count)]
        work = [
            (
                frame,
                workspace / frames[sampled[frame]] if frame in sampled else None,
                workspace / f"{frame:04d}.png" if video else None,
            )
            for frame in (range(TOTAL) if video else sampled)
        ]
        with ProcessPoolExecutor(max_workers=jobs or os.cpu_count()) as pool:
            for _ in pool.map(_render_job, work, chunksize=4):
                pass
        subprocess.run(
            [
                "img2webp",
                "-loop",
                "1",
                "-kmin",
                "40",
                "-kmax",
                "60",
                "-lossy",
                "-q",
                str(WEBP_QUALITY),
                "-m",
                "5",
                "-d",
                str(WEBP_DELAY),
                *frames,
                "-o",
                "film.webp",
            ],
            cwd=workspace,
            check=True,
        )
        if video:
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-framerate",
                    str(FPS),
                    "-i",
                    "%04d.png",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    "preview.mp4",
                ],
                cwd=workspace,
                check=True,
            )
        render_frame(POSTER_SECONDS * FPS).save(workspace / "poster.png", optimize=True)
        (workspace / "film.webp").replace(webp)
        shutil.move(workspace / "poster.png", poster)
        if video:
            # The optional preview may live on another volume.
            shutil.move(workspace / "preview.mp4", video)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--webp", type=Path, default=PROMO / "aniket-film.webp")
    parser.add_argument("--poster", type=Path, default=PROMO / "aniket-film.png")
    parser.add_argument("--video", type=Path)
    parser.add_argument(
        "--jobs", type=int, help="render processes (default: all cores)"
    )
    parser.add_argument(
        "--frame", type=int, help="write one frame to --poster for art review"
    )
    args = parser.parse_args()
    if args.frame is not None:
        render_frame(args.frame).save(check_target(args.poster))
    else:
        render_film(args.webp, args.poster, args.video, args.jobs)


if __name__ == "__main__":
    main()
