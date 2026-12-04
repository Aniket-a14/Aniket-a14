# The Light Thief

A 46-second Debug Wizard story, told in one continuous take. A pink bug takes the light from the workbench lamp. The Wizard chases it, the printer declares it a bug, and the computer traces where it went. The Wizard sees that the bug is carrying the light to a moth, opens the casement, and unrolls the printer's verdict slip into a bridge. The moth takes the light to a wilted moonflower, which blooms. The film plays once and holds on the whole cast.

The story draws on evidence-backed analysis in [Wizard](https://github.com/Wizard-AIA/Wizard-w2) and the caution about missing evidence in [the glioma MRI study](https://github.com/Aniket-a14/glioma-idh-selective-prediction). The moth and moonflower come from [Mothlight: Last Bloom](https://github.com/Aniket-a14/mothlight-last-bloom). The sprite atlas (`cast.png`) and the two background plates were made with ImageGen; every other pose, prop and effect is drawn by this code.

## How the staging works

- **One camera, real depth.** `engine.py` is a pinhole camera over flat layers that each stand at a world depth. Parallax, size and defocus all follow from where a thing is.
- **One subject at a time.** `story.SUBJECT` says who the lens is on. Everyone else is thrown soft and hazed. `story.rack` moves focus to the Wizard at "Wait. It's helping."
- **The ending has three planes.** Near: the Wizard and the bug. Middle: the moonflower and moth. Far, small and soft: computer, brain cell and printer. `sets.parting` slides the two framing plants out of the way as the lens pulls back.
- **Masks match pixels.** `render.stage(frame)` reports the alpha of every layer from the same list that draws the frame, so tests can measure who covers whom.

## Where things live

| File | What it holds |
|---|---|
| `story.py` | Staging sheet, camera marks, blocking tracks, acting, dialogue |
| `engine.py` | Projection, easing, splines, layer placement |
| `rigs.py` | New poses and faces built from the atlas |
| `look.py`, `actors.py` | Lighting, focus, contact shadows, drawing the cast |
| `scenery.py`, `sets.py`, `effects.py` | Walls, garden, foreground pieces, light and particles |
| `render.py` | Frame assembly and export |

## Re-render

Use Python 3.10 or later with Pillow and WebP's `img2webp`. The optional MP4 needs FFmpeg with H.264. The renderer uses macOS Avenir and Menlo when present and falls back to DejaVu elsewhere. Fetch Git LFS objects if the atlas is a pointer after checkout.

Run from the repository root.

```sh
python3 assets/promo/film/render.py
python3 -m unittest discover -s assets/promo/film -p 'test_*.py'
python3 assets/promo/film/verify_export.py
```

The README WebP is a 600 × 268, 10 fps copy of the 880 × 392, 20 fps source. Pass `--video /path/to/preview.mp4` for a seekable full-size copy. Pass `--frame 100 --poster /path/to/frame.png` to inspect one frame. Rendering uses every core; `--jobs` limits it.
