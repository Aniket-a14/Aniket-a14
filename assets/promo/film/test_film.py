"""Gate tests for the film: story contract, camera, depth, staging and rigs."""

import unittest
from itertools import pairwise
from math import dist, hypot
from multiprocessing import Pool
from statistics import median

from PIL import Image, ImageChops

import rigs
import scenery
import sets
import story
from effects import bridge_texture, torn_end
from engine import FOCAL, SHARP, Camera, Element, place, soften
from look import WALL_Z, font
from render import (
    HEIGHT,
    TOTAL,
    WIDTH,
    build,
    compose,
    layer_offsets,
    name_tag,
    render_frame,
    stage,
)
from scenery import Brush, wall_life
from story import (
    BLOOM,
    DIALOGUE,
    FPS,
    LAND_LIGHT,
    RECEIVE_LIGHT,
    SOCKET,
    TAKE_LIGHT,
    bug_feet,
    camera_at,
    light_at,
    moth_body,
)

CAST = {"wizard", "bug", "moth", "printer", "computer", "cell"}
BACKGROUND = {"garden_far", "garden_floor", "wall", "floor"}
# Who the story asks us to watch, beat by beat.
BEATS = (
    (0.0, 6.4, ("wizard", "bug")),
    (6.9, 9.4, ("printer",)),
    (10.2, 13.0, ("computer",)),
    (14.2, 20.4, ("bug", "moth")),
    (21.2, 24.4, ("wizard",)),
    (24.9, 30.6, ("wizard", "bug")),
    (31.2, 32.4, ("bug", "moth")),
    (33.0, 40.0, ("moth",)),
)


def solid(mask):
    return mask.point(lambda a: 255 if a > 128 else 0)


def pixels(mask):
    return mask.histogram()[255]


def survey(frame):
    """Per frame: sharp cast, how clear each lead is, and screen coverage."""
    t = frame / FPS
    layers = stage(frame)
    masks = [solid(item["mask"]) for item in layers]
    sharp = [
        item["name"]
        for item, mask in zip(layers, masks, strict=True)
        if item["name"] in CAST and item["blur"] < SHARP and pixels(mask) > 1500
    ]
    covered = Image.new("L", (WIDTH, HEIGHT))
    for item in layers:
        if item["name"] in BACKGROUND:
            covered = ImageChops.lighter(covered, item["mask"])
    leads = next((who for a, b, who in BEATS if a <= t < b), ())
    found = {}
    for lead in leads:
        index = next((i for i, item in enumerate(layers) if item["name"] == lead), None)
        if index is None:
            found[lead] = (0.0, 1.0, 0)
            continue
        total = max(1, pixels(masks[index]))
        union = Image.new("L", (WIDTH, HEIGHT))
        for item, mask in zip(layers[index + 1 :], masks[index + 1 :], strict=True):
            if item["name"] not in leads:
                union = ImageChops.lighter(union, mask)
        hidden = pixels(ImageChops.multiply(masks[index], union)) / total
        box = masks[index].getbbox()
        tall = box[3] - box[1] if box else 0
        found[lead] = (
            pixels(masks[index]) / max(1, layers[index]["area"]),
            hidden,
            tall,
        )
    void = covered.histogram()
    return t, sharp, found, sum(void[250:]) / (WIDTH * HEIGHT), len(leads)


class StoryContractTest(unittest.TestCase):
    def test_minimum_running_time(self):
        self.assertGreaterEqual(TOTAL, 40 * FPS)
        self.assertEqual(TOTAL / FPS, 46)

    def test_dialogue_fits_without_overlapping_beats(self):
        self.assertEqual(len(DIALOGUE), 5)
        self.assertEqual(len(story.CAPTIONS), len(DIALOGUE))
        for index, (start, end, line, _) in enumerate(DIALOGUE):
            self.assertGreaterEqual(end - start, 2)
            self.assertLess(font("body", 38).getlength(line) + 58, WIDTH * 0.80)
            if index:
                self.assertGreater(start, DIALOGUE[index - 1][1])

    def test_no_new_words_were_written(self):
        lines = [line for _, _, line, _ in DIALOGUE]
        self.assertEqual(
            lines,
            [
                "Hey, my light!",
                "Case closed.",
                "Wait. It’s helping.",
                "I’ll open it.",
                "There you go.",
            ],
        )

    def test_the_last_line_is_said_by_someone_on_screen(self):
        start = DIALOGUE[-1][0]
        names = [item["name"] for item in stage(round((start + 0.3) * FPS))]
        self.assertIn("wizard", names)

    def test_same_light_passes_from_socket_to_bug_to_moth_to_flower(self):
        self.assertEqual(light_at(TAKE_LIGHT), SOCKET)
        carried = light_at(TAKE_LIGHT + 0.7)
        self.assertAlmostEqual(dist(carried, bug_feet(TAKE_LIGHT + 0.7)), 82, delta=14)
        held = light_at(RECEIVE_LIGHT + 1)
        self.assertEqual(held, story.light_carried_by_moth(RECEIVE_LIGHT + 1))
        self.assertAlmostEqual(dist(held, moth_body(RECEIVE_LIGHT + 1)), 56, delta=9)
        self.assertEqual(light_at(LAND_LIGHT + 1), BLOOM)
        self.assertEqual(light_at(TOTAL / FPS), BLOOM)

    def test_the_light_never_teleports(self):
        path = [light_at(frame / FPS) for frame in range(TOTAL)]
        self.assertLess(max(dist(a, b) for a, b in pairwise(path)), 40)

    def test_title_stays_fixed_and_resolved_ending_holds(self):
        title = (21, 15, 161, 36)
        opening = render_frame(0)
        finale = render_frame(TOTAL - 1)
        self.assertEqual(finale.size, (WIDTH, HEIGHT))
        self.assertIsNone(
            ImageChops.difference(opening.crop(title), finale.crop(title)).getbbox()
        )
        self.assertIsNotNone(ImageChops.difference(opening, finale).getbbox())
        self.assertIsNone(ImageChops.difference(finale, render_frame(TOTAL)).getbbox())

    def test_atlas_cells_fit_with_no_blank_sprite(self):
        image, cells = rigs.atlas()
        for name, (left, top, right, bottom) in cells.items():
            with self.subTest(sprite=name):
                self.assertTrue(0 <= left < right <= image.width)
                self.assertTrue(0 <= top < bottom <= image.height)
                self.assertIsNotNone(
                    image.crop((left, top, right, bottom)).getchannel("A").getbbox()
                )


class CameraTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = [camera_at(frame / FPS) for frame in range(TOTAL)]

    def test_camera_tracks_continuously_and_stays_on_the_set(self):
        # No cuts: whatever is in focus never jumps far between two frames.
        moves = []
        for (a, focus), (b, _) in pairwise(self.path):
            point = (a.x, 100.0, focus)
            self.assertGreater(a.y, 20)
            self.assertGreater(focus - a.z, 200)
            moves.append(dist(a.project(*point), b.project(*point)))
        self.assertLess(max(moves), 36)
        xs = [camera.x for camera, _ in self.path]
        self.assertGreater(max(xs) - min(xs), 850)
        sizes = [camera.scale(focus) for camera, focus in self.path]
        self.assertGreater(max(sizes) / min(sizes), 2.1)

    def test_the_lens_really_travels_in_depth(self):
        zs = [camera.z for camera, _ in self.path]
        self.assertGreater(max(zs) - min(zs), 1500)
        # It starts in the workshop, goes through the casement, and stays out.
        self.assertLess(zs[0], WALL_Z)
        self.assertGreater(max(zs), WALL_Z + 400)
        self.assertGreater(zs[-1], WALL_Z)

    def test_close_ups_follow_the_evidence(self):
        for moment in (2.76, 15.8, 31.75, 36.95):
            with self.subTest(seconds=moment):
                camera, focus = camera_at(moment)
                x, y, z = light_at(moment)
                u, v = camera.project(x, y, z)
                self.assertLess(abs(u - WIDTH / 2), 220)
                self.assertTrue(0 < u < WIDTH and 0 < v < HEIGHT)
                self.assertLess(abs(focus - z), 120)
        camera, focus = camera_at(31.75)
        self.assertGreater(camera.z, WALL_Z)
        self.assertGreater(camera.scale(focus), FOCAL / 435)

    def test_pan_moves_near_things_more_than_far_things(self):
        before, after = Camera(0, 100, -880, 200), Camera(60, 100, -880, 200)

        def shift(z):
            return abs(after.project(0, 0, z)[0] - before.project(0, 0, z)[0])

        self.assertGreater(shift(-400), 2 * shift(420))
        self.assertGreater(shift(420), 2 * shift(3600))

    def test_dolly_scales_layers_at_different_rates(self):
        wide, close = Camera(0, 100, -880, 200), Camera(0, 100, -440, 200)
        self.assertGreater(close.scale(0) / wide.scale(0), 1.9)
        self.assertLess(close.scale(WALL_Z) / wide.scale(WALL_Z), 1.6)
        self.assertLess(close.scale(3600) / wide.scale(3600), 1.15)

    def test_measured_parallax_over_the_film(self):
        ratios = []
        for frame in range(0, TOTAL - 5, 5):
            a, b = layer_offsets(frame), layer_offsets(frame + 5)
            far, near = abs(b["far"] - a["far"]), abs(b["near"] - a["near"])
            if near > 6:
                ratios.append(near / max(far, 0.01))
        self.assertGreater(len(ratios), 60)
        self.assertGreaterEqual(median(ratios), 2.0)

    def test_background_moves_without_changing_the_camera(self):
        camera, _ = camera_at(0.5)
        drawings = []
        for time in (0.5, 1.0):
            brush = Brush()
            wall_life(camera, brush, time, 1.0)
            drawings.append(brush.done())
        self.assertIsNotNone(ImageChops.difference(*drawings).getbbox())


class StagingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with Pool() as pool:
            cls.rows = pool.map(survey, range(0, TOTAL, 8))

    def test_at_most_two_sharp_characters_before_the_finale(self):
        rows = [row for row in self.rows if row[0] < 40]
        good = sum(len(row[1]) <= 2 for row in rows)
        self.assertGreaterEqual(good / len(rows), 0.98)

    def test_supporting_cast_is_thrown_out_of_focus(self):
        # During the trace only the computer competes for the eye.
        sharp = [row[1] for row in self.rows if 10.4 <= row[0] < 12.8]
        self.assertTrue(sharp)
        for names in sharp:
            self.assertEqual(names, ["computer"])

    def test_leads_are_clear_and_inside_the_frame(self):
        total = clear = inside = 0
        for _, _, found, _, _ in self.rows:
            for seen, hidden, _ in found.values():
                total += 1
                clear += hidden <= 0.05
                inside += seen >= 0.85
        self.assertGreaterEqual(clear / total, 0.98)
        self.assertGreaterEqual(inside / total, 0.98)

    def test_a_lead_is_always_big_enough_to_read_on_a_phone(self):
        # At 360 px wide the picture is scaled by 0.41.
        for t, _, found, _, expected in self.rows:
            if expected:
                with self.subTest(seconds=t):
                    self.assertEqual(len(found), expected)
                    self.assertGreater(max(tall for _, _, tall in found.values()), 95)

    def test_the_set_always_fills_the_frame(self):
        for t, _, _, coverage, _ in self.rows:
            with self.subTest(seconds=t):
                self.assertGreater(coverage, 0.995)

    def test_masks_come_from_the_pixels_that_are_drawn(self):
        subjects = (
            (30, "wizard"),
            (160, "printer"),
            (350, "bug"),
            (590, "wizard"),
            (760, "moth"),
        )
        for frame, name in subjects:
            layers, over = build(frame)
            with self.subTest(frame=frame, name=name):
                element = next(e for _, e in layers if e.name == name)
                without = [(m, e) for m, e in layers if e is not element]
                changed = ImageChops.difference(
                    compose(layers, over), compose(without, over)
                ).convert("L")
                box = changed.point(lambda v: 255 if v else 0).getbbox()
                bound = element.screen_mask().getbbox()
                self.assertIsNotNone(box)
                self.assertTrue(box[0] >= bound[0] and box[1] >= bound[1])
                self.assertTrue(box[2] <= bound[2] and box[3] <= bound[3])

    def test_grounded_characters_stand_on_the_floor(self):
        moments = (
            (1.0, "wizard"),
            (8.0, "printer"),
            (12.8, "computer"),
            (29.5, "wizard"),
        )
        for seconds, name in moments:
            with self.subTest(seconds=seconds, name=name):
                camera, _ = camera_at(seconds)
                x, y, z = story.where(name, seconds)
                self.assertEqual(y, 0)
                floor_row = camera.project(x, 0, z)[1]
                item = next(i for i in stage(round(seconds * FPS)) if i["name"] == name)
                self.assertAlmostEqual(
                    solid(item["mask"]).getbbox()[3], floor_row, delta=9
                )

    def test_defocus_keeps_edges_clean(self):
        art = Image.new("RGBA", (40, 40))
        art.paste((255, 220, 40, 255), (10, 10, 30, 30))
        blurred, pad = soften(art, 3)
        red, _, _, alpha = blurred.getpixel((pad + 9, pad + 20))
        self.assertTrue(0 < alpha < 255)
        self.assertGreater(red, 245)  # no dark halo bleeding in from transparency

    def test_placement_is_subpixel_and_keeps_its_anchor(self):
        art = Image.new("RGBA", (20, 20), (255, 255, 255, 255))
        masks = []
        for u in (100.0, 100.5):
            patch, x, y = place(art, (10, 20), (u, 200.0), 1.0)
            mask = Element("a", patch, x, y).screen_mask()
            self.assertAlmostEqual(mask.getbbox()[3], 200, delta=1)
            masks.append(mask)
        self.assertIsNotNone(ImageChops.difference(*masks).getbbox())


class NameTagTest(unittest.TestCase):
    def test_the_name_sits_centred_inside_its_box(self):
        image = name_tag("name").image
        # Cream lettering only: skip the amber dot and the dim border.
        letters = Image.new("L", image.size)
        letters.putdata(
            [
                255 if r > 200 and g > 200 and b > 170 else 0
                for r, g, b, _ in image.getdata()
            ]
        )
        left, top, right, bottom = letters.getbbox()
        above, below = top, image.height - bottom
        self.assertGreaterEqual(above, 5)
        self.assertGreaterEqual(below, 5)
        self.assertLessEqual(abs(above - below), 2)
        self.assertGreaterEqual(left, 20)
        self.assertGreaterEqual(image.width - right, 8)


class EndingAndFocusTest(unittest.TestCase):
    FRIENDS = ("printer", "computer", "cell")

    def test_the_held_ending_shows_everyone_with_nobody_overlapping(self):
        names = CAST | {"flower"}
        for seconds in (43.0, 44.0, 45.0, 45.95):
            items = {
                i["name"]: i
                for i in stage(round(seconds * FPS))
                if i["name"] in names
            }
            with self.subTest(seconds=seconds):
                self.assertEqual(set(items), names)
            masks = {name: solid(item["mask"]) for name, item in items.items()}
            for name, item in items.items():
                with self.subTest(seconds=seconds, who=name):
                    self.assertGreaterEqual(pixels(masks[name]) / item["area"], 0.97)
            ordered = sorted(masks)
            for index, a in enumerate(ordered):
                for b in ordered[index + 1 :]:
                    shared = pixels(ImageChops.multiply(masks[a], masks[b]))
                    smaller = min(pixels(masks[a]), pixels(masks[b]))
                    with self.subTest(seconds=seconds, pair=(a, b)):
                        # The moth hovers at the bloom it just fed.
                        limit = 0.35 if {a, b} == {"flower", "moth"} else 0.02
                        self.assertLessEqual(shared / smaller, limit)

    def test_nothing_stands_in_front_of_anyone_in_the_held_ending(self):
        for seconds in (43.0, 44.5, 45.95):
            layers = stage(round(seconds * FPS))
            for index, item in enumerate(layers):
                if item["name"] not in CAST:
                    continue
                body = solid(item["mask"])
                front = Image.new("L", (WIDTH, HEIGHT))
                for other in layers[index + 1 :]:
                    front = ImageChops.lighter(front, solid(other["mask"]))
                with self.subTest(seconds=seconds, who=item["name"]):
                    hidden = pixels(ImageChops.multiply(body, front))
                    self.assertLessEqual(hidden / pixels(body), 0.05)

    def test_friends_cross_to_the_far_bank_unseen(self):
        for frame in range(round(31.0 * FPS), round(39.4 * FPS), 4):
            seen = {item["name"] for item in stage(frame)}
            with self.subTest(seconds=frame / FPS):
                self.assertFalse(seen & set(self.FRIENDS))

    def test_the_framing_plants_part_only_for_the_pull_back(self):
        self.assertEqual(sets.parting("reeds", (-1, 99), 36.0), 0.0)
        self.assertLess(sets.parting("reeds", (-1, 99), 43.0), -200)
        self.assertGreater(sets.parting("fern", (-1, 99), 43.0), 150)
        self.assertEqual(sets.parting("fern", (-1, 31.4), 43.0), 0.0)

    def test_the_ending_has_a_near_and_a_far_plane(self):
        items = {i["name"]: i for i in stage(TOTAL - 1)}
        height = {
            name: solid(items[name]["mask"]).getbbox()[3]
            - solid(items[name]["mask"]).getbbox()[1]
            for name in ("wizard", *self.FRIENDS)
        }
        for friend in self.FRIENDS:
            with self.subTest(who=friend):
                self.assertGreater(height["wizard"], 1.6 * height[friend])
                self.assertGreater(items[friend]["blur"], items["wizard"]["blur"])

    def test_nobody_fills_the_lens_on_the_way_out(self):
        for frame in range(round(39.4 * FPS), TOTAL, 4):
            for item in stage(frame):
                if item["name"] not in CAST:
                    continue
                with self.subTest(seconds=frame / FPS, who=item["name"]):
                    self.assertLess(pixels(solid(item["mask"])), 0.14 * WIDTH * HEIGHT)

    def test_focus_racks_to_the_wizard_and_back(self):
        def blur(seconds):
            return {
                i["name"]: i["blur"]
                for i in stage(round(seconds * FPS))
                if i["name"] in ("wizard", "bug")
            }

        before, during, after = blur(16.0), blur(18.0), blur(20.2)
        self.assertLess(before["bug"], SHARP)
        self.assertGreater(before["wizard"], SHARP)
        self.assertLess(during["wizard"], SHARP)
        self.assertGreater(during["bug"], SHARP)
        self.assertLess(after["bug"], SHARP)
        self.assertEqual(story.wizard_act(17.3)["pose"], "shock")


class PropTest(unittest.TestCase):
    def test_captions_never_cover_anyone_being_watched(self):
        for start, end, line, _ in DIALOGUE:
            for t in (start + 0.2, (start + end) / 2, end - 0.2):
                layers = stage(round(t * FPS))
                caption = solid(
                    next(i for i in layers if i["name"] == "caption")["mask"]
                )
                for item in layers:
                    if item["name"] not in CAST | {"flower"} or item["blur"] >= SHARP:
                        continue
                    body = solid(item["mask"])
                    with self.subTest(line=line, seconds=t, who=item["name"]):
                        covered = pixels(ImageChops.multiply(body, caption))
                        self.assertLessEqual(covered, 0.02 * max(1, pixels(body)))

    def test_near_pieces_only_fade_while_out_of_frame(self):
        # A prop that dissolves in view reads as a ghost, not an object.
        for kind, (x, y, z), units, _, window, supports in sets.near_set():
            art = scenery.foreground_piece(kind)
            tall, wide = art.height * units, art.width * units
            hung = kind in ("chains", "vines")
            for frame in range(0, TOTAL, 2):
                t = frame / FPS
                if not 0.03 < sets.near_presence(window, t) < 0.97:
                    continue
                camera, _ = camera_at(t)
                if camera.depth(z) < 120 or z < WALL_Z < camera.z:
                    continue
                s = camera.scale(z)
                u, v = camera.project(x, y, z)
                top = v if hung else v - tall * s
                across = min(u + wide * s / 2, WIDTH) - max(u - wide * s / 2, 0)
                down = min(top + tall * s, HEIGHT) - max(top, 0)
                with self.subTest(kind=kind, seconds=t):
                    self.assertLess(max(0, across) * max(0, down), 1500)

    def test_near_pieces_are_held_up_by_something(self):
        for kind, (_, y, _), units, anchor, _, (down, up) in sets.near_set():
            art = scenery.foreground_piece(kind)
            with self.subTest(kind=kind, height=round(y)):
                if kind in sets.ROOTED:
                    self.assertEqual(y, 0.0)
                if kind in sets.STANDS:
                    base = (
                        y if kind not in ("chains", "vines") else y - art.height * units
                    )
                    self.assertLessEqual(base - down * units, 1.0)
                if kind in sets.HUNG:
                    extended = scenery.foreground_piece(kind, down, up)
                    self.assertEqual(extended.height, art.height + down + up)
                    top = y + anchor[1] * units
                    self.assertGreaterEqual(top, sets.CEILING - 1.0)

    def test_a_support_joins_its_piece_without_a_gap(self):
        for kind, down, up in (
            ("post", 120, 120),
            ("pipe", 120, 120),
            ("chains", 0, 190),
        ):
            alpha = scenery.foreground_piece(kind, down, up).getchannel("A")
            for row in range(up + 4 if up else 4, alpha.height - 4, 3):
                if kind == "chains" and row >= up:
                    break
                with self.subTest(kind=kind, row=row):
                    strip = alpha.crop((0, row, alpha.width, row + 1))
                    self.assertGreater(strip.getextrema()[1], 128)

    def test_the_receipt_pays_out_from_a_roll_and_ends_torn(self):
        names = lambda frame: {item["name"] for item in stage(frame)}
        self.assertTrue({"bridge", "bridge_roll"} <= names(round(28.0 * FPS)))
        settled = names(round(30.0 * FPS))
        self.assertIn("bridge", settled)
        self.assertNotIn("bridge_roll", settled)
        whole = bridge_texture()
        torn = torn_end(whole)
        self.assertEqual(whole.getpixel((8, whole.height - 2))[3], 255)
        self.assertEqual(torn.getpixel((8, torn.height - 4))[3], 0)


class RigTest(unittest.TestCase):
    def changed(self, a, b):
        self.assertEqual(a.size, b.size)
        bands = ImageChops.difference(a.convert("RGBA"), b.convert("RGBA")).split()
        merged = bands[0]
        for band in bands[1:]:
            merged = ImageChops.lighter(merged, band)
        return merged.point(lambda v: 255 if v > 24 else 0).getbbox()

    def assert_inside(self, box, region):
        self.assertIsNotNone(box)
        self.assertTrue(box[0] >= region[0] and box[1] >= region[1], (box, region))
        self.assertTrue(box[2] <= region[2] and box[3] <= region[3], (box, region))

    def test_bug_blinks_and_changes_its_mouth_in_the_face_only(self):
        still = rigs.bug()[0]
        self.assert_inside(
            self.changed(still, rigs.bug(blink=True)[0]), (128, 85, 245, 160)
        )
        self.assert_inside(
            self.changed(still, rigs.bug(mouth="o")[0]), (128, 85, 245, 180)
        )

    def test_bug_legs_stride_while_the_face_holds_still(self):
        box = self.changed(rigs.bug(0.0, 1.0)[0], rigs.bug(0.5, 1.0)[0])
        self.assertIsNotNone(box)
        self.assertGreaterEqual(box[1], 150)

    def test_antennae_trail_without_moving_the_body_below(self):
        box = self.changed(rigs.bug(antenna=0.0)[0], rigs.bug(antenna=-1.0)[0])
        self.assertIsNotNone(box)
        self.assertLessEqual(box[3], 92)

    def test_wizard_startle_redraws_only_his_face(self):
        calm, shock = rigs.wizard("idle", 0.0)[0], rigs.wizard("shock", 0.0)[0]
        self.assert_inside(self.changed(calm, shock), (80, 45, 142, 100))

    def test_wizard_scarf_flutters_and_feet_stay_planted(self):
        box = self.changed(rigs.wizard("idle", 0.0)[0], rigs.wizard("idle", 0.5)[0])
        self.assert_inside(box, (0, 36, 75, 178))

    def test_computer_faces_are_redrawn_inside_the_tube(self):
        base = rigs.computer("smile")[0]
        for face in ("blink", "scan", "focus", "found", "wow"):
            with self.subTest(face=face):
                box = self.changed(base, rigs.computer(face, phase=0.25)[0])
                self.assert_inside(box, (66, 24, 172, 118))

    def test_printer_and_cell_blink(self):
        for face in ("smug", "alarm", "calm"):
            with self.subTest(face=face):
                box = self.changed(
                    rigs.printer(face)[0], rigs.printer(face, blink=True)[0]
                )
                self.assert_inside(box, (70, 50, 192, 112))
        box = self.changed(rigs.cell()[0], rigs.cell(blink=True)[0])
        self.assert_inside(box, (70, 90, 160, 155))

    def test_moth_has_four_wing_beats_on_one_thorax(self):
        drawings = [rigs.moth(phase) for phase in range(4)]
        self.assertEqual({anchor for _, anchor in drawings}, {rigs.MOTH_ANCHOR})
        for (a, _), (b, _) in pairwise(drawings + drawings[:1]):
            self.assertIsNotNone(self.changed(a, b))

    def test_no_wing_beat_slices_the_wing_tips_off_flat(self):
        def lowest_row(art):
            alpha = art.getchannel("A")
            bottom = alpha.point(lambda a: 255 if a > 128 else 0).getbbox()[3]
            return bottom, alpha

        down, _ = lowest_row(rigs.moth(2)[0])
        stretched, alpha = lowest_row(rigs.moth(3)[0])
        # The overshoot pose must reach further down than the pose it stretches,
        self.assertGreater(stretched, down + 4)
        # and end in a scalloped tip rather than a long straight cut.
        row = alpha.crop((0, stretched - 1, alpha.width, stretched))
        self.assertLess(row.histogram()[255], 30)

    def test_wilted_moonflower_hangs_low_and_drained_then_opens(self):
        wilted, opened = rigs.flower(0.0)[0], rigs.flower(1.0)[0]
        self.assertGreater(
            wilted.getchannel("A").getbbox()[1],
            opened.getchannel("A").getbbox()[1] + 20,
        )

        def vividness(art):
            colour = art.convert("HSV")
            levels = ImageChops.multiply(colour.getchannel("S"), colour.getchannel("V"))
            histogram = levels.histogram(
                art.getchannel("A").point(lambda a: 255 if a > 200 else 0)
            )
            return sum(i * n for i, n in enumerate(histogram)) / max(1, sum(histogram))

        self.assertLess(vividness(wilted), vividness(opened) * 0.9)

    def test_characters_anticipate_before_they_act(self):
        # Bug crouches before the grab; printer rears back before the verdict;
        # the Wizard coils before the strike.
        self.assertLess(story.bug_act(2.3)["stretch"][1], 0.9)
        self.assertGreater(story.bug_act(2.64)["stretch"][1], 1.1)
        self.assertGreater(story.printer_act(6.6)["lean"], 4)
        self.assertLess(story.printer_act(7.0)["lean"], 0)
        self.assertGreater(story.wizard_act(22.6)["lean"], 8)
        self.assertEqual(story.wizard_act(22.9)["pose"], "strike")

    def test_nobody_only_slides(self):
        # Every character changes drawing or shape within any given second.
        for name in sorted(CAST):
            act = getattr(story, f"{name}_act")
            for second in range(0, 45, 3):
                with self.subTest(name=name, seconds=second):
                    states = {repr(act(second + i / 10)) for i in range(10)}
                    self.assertGreater(len(states), 3)


class MotionTest(unittest.TestCase):
    def test_walkers_do_not_jump(self):
        for name, track in story.TRACKS.items():
            with self.subTest(name=name, keys=len(track)):
                path = [story.where(name, f / FPS) for f in range(TOTAL)]
                steps = [hypot(b[0] - a[0], b[2] - a[2]) for a, b in pairwise(path)]
                self.assertLess(max(steps), 40)


if __name__ == "__main__":
    unittest.main()
