#!/usr/bin/env python3
"""Check the encoded profile film and its poster before linking the export."""

import argparse
from html.parser import HTMLParser
from pathlib import Path

from PIL import Image, ImageChops
from render import FPS, HEIGHT, PROMO, TOTAL, WEBP_SIZE, WIDTH


class HeroParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.assets = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "img":
            assert values["alt"].strip(), "Profile image needs alt text"
            self.assets.append(values["src"])
        if tag == "source" and "srcset" in values:
            self.assets.append(values["srcset"])


def fraction_changed(a, b, threshold):
    histogram = ImageChops.difference(a, b).histogram()
    return sum(histogram[threshold:]) / (a.width * a.height)


def inspect_export(webp, poster):
    with Image.open(webp) as film, Image.open(poster) as still:
        assert film.is_animated and film.info["loop"] == 1
        assert film.size == WEBP_SIZE and still.size == (WIDTH, HEIGHT)
        poster_frame = still.resize(WEBP_SIZE, Image.Resampling.LANCZOS).convert("L")
        elapsed = maximum_change = 0
        first_motion = None
        previous = first = None
        for index in range(film.n_frames):
            film.seek(index)
            frame = film.convert("L")
            delay = film.info["duration"]
            if first is None:
                first = frame
            if elapsed <= 14_000 < elapsed + delay:
                assert fraction_changed(frame, poster_frame, 25) < 0.035
            if previous is not None:
                maximum_change = max(
                    maximum_change, fraction_changed(previous, frame, 90)
                )
                if first_motion is None and fraction_changed(first, frame, 30) > 0.004:
                    first_motion = elapsed
            elapsed += delay
            previous = frame
        assert elapsed == TOTAL * 1000 // FPS >= 40_000
        assert first_motion is not None and first_motion <= 700
        assert maximum_change < 0.14
        assert fraction_changed(first, previous, 35) > 0.06
        size = webp.stat().st_size / 1024**2
        print(f"{elapsed / 1000:.2f} s, {film.n_frames} encoded frames, {size:.2f} MiB")
        print(
            f"First visible motion {first_motion} ms, peak large adjacent luminance change {100 * maximum_change:.2f}%"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--webp", type=Path, default=PROMO / "aniket-film.webp")
    parser.add_argument("--poster", type=Path, default=PROMO / "aniket-film.png")
    args = parser.parse_args()
    inspect_export(args.webp, args.poster)

    readme = PROMO.parents[1] / "README.md"
    hero = HeroParser()
    hero.feed(readme.read_text())
    assert hero.assets == [
        "assets/promo/aniket-film.png",
        "assets/promo/aniket-film.webp",
    ]
    assert all((readme.parent / asset).is_file() for asset in hero.assets)
    print("README animation and reduced-motion poster resolve in the checkout.")


if __name__ == "__main__":
    main()
