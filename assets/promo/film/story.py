"""The staging sheet as data: where everyone stands, and where the lens looks.

STAGING SHEET (subject / foreground / middle / background / camera / out)

 1  0.0- 2.6  THE LAMP. Bug creeps to the lamp beside the Wizard. Chains and
    bottles near the lens; bench; wall. Slow push-in to a two-shot.
    Out: printer, computer, cell, moth.
 2  2.6- 6.4  THEFT AND CHASE. The lamp dies; the stolen light is now the only
    warm key. Bug drops toward the lens, Wizard runs in from depth. Low truck.
 3  6.4- 9.4  ACCUSATION. Printer alone, seen from the floor, filling the
    frame. Verdict slip unfurls behind it. Crash-in, then creep. Wizard soft.
 4  9.5-13.2  TRACE. Computer on the left third, high angle; its trail of
    prints runs away from the lens to the casement. Out: everyone else sharp.
 5 13.4-20.6  THE REASON. Dolly down the trail. Bug lifts the light to the
    glass; the moth answers from the cold side. The Wizard walks into the near
    foreground, soft, and we watch over his shoulder. Slow push.
    At 16.9 the focus racks to him as he understands, then returns.
 6 20.8-24.4  THE LATCH. Low hero angle on the Wizard. Wind-up, strike, the
    leaves swing away from the lens, moonlight floods the floor.
 7 24.6-30.6  THE BRIDGE. The lens follows them through the casement. High
    angle over the water; the verdict slip unrolls away from us into a bridge.
 8 30.8-32.6  THE HAND-OVER. Push across the water to the far bank.
 9 32.8-39.4  FLIGHT AND BLOOM. The moth flies away into the garden; the lens
    rises with it; the moonflower opens and lights the ruins.
10 39.4-46.0  THE GATHERING. The lens stays in the garden and eases back. Near:
    the Wizard walks in beside the bug. Middle: moonflower and moth. Far, small
    and soft, one clear gap each: computer, cell, printer.
"""

from __future__ import annotations

from math import cos, pi, sin

from engine import FOCAL, WIDTH, Camera, beat, ease, lerp, pulse, spline, spring

FPS = 20
TOTAL = 46 * FPS

TAKE_LIGHT, RECEIVE_LIGHT, LAND_LIGHT = 2.62, 31.45, 36.8
BENCH_TOP = 92.0
SOCKET = (62.0, 187.0, 150.0)
BLOOM = (1186.0, 150.0, 1842.0)
FLOWER_FOOT = (1190.0, 0.0, 1850.0)

# --- camera ----------------------------------------------------------------
# (seconds, target X, Y, Z, target screen u, v, magnification, lens height,
#  focus Z). The camera is solved so the target lands on (u, v) at that scale.
SHOTS = (
    (0.0, 10, 0, 120, 430, 335, 0.97, 168, 110),
    (1.0, 24, 0, 125, 436, 344, 1.16, 152, 112),
    (2.35, 34, 0, 120, 436, 368, 1.62, 128, 118),
    (3.15, 40, 0, 100, 430, 362, 1.46, 106, 105),
    (4.2, 200, 0, -40, 452, 342, 1.46, 66, -50),
    (5.25, 358, 0, -50, 440, 346, 1.52, 56, -45),
    (6.1, 480, 0, -20, 430, 350, 1.42, 58, -20),
    (6.95, 700, 0, 0, 372, 374, 1.90, 34, 0),
    (9.15, 704, 0, 0, 384, 378, 2.13, 32, 0),
    (10.55, 960, 0, -140, 262, 362, 1.72, 224, -140),
    (12.3, 976, 0, -136, 258, 366, 1.78, 212, -130),
    (13.0, 984, 0, -128, 262, 366, 1.80, 206, -110),
    (14.15, 1112, 0, 330, 478, 360, 1.74, 112, 372),
    (16.6, 1112, 0, 330, 482, 362, 1.84, 106, 370),
    (20.4, 1116, 0, 330, 494, 362, 1.96, 96, 370),
    (21.45, 1020, 0, 270, 372, 366, 1.72, 44, 272),
    (22.7, 1016, 0, 280, 366, 370, 1.82, 40, 282),
    (23.55, 1052, 0, 320, 380, 362, 1.58, 62, 320),
    (24.55, 1096, 0, 420, 420, 338, 1.34, 108, 500),
    (25.7, 1110, 0, 760, 440, 322, 1.30, 150, 760),
    (26.9, 1108, 0, 1200, 450, 318, 1.34, 244, 1180),
    (28.4, 1114, 0, 1250, 442, 320, 1.28, 262, 1250),
    (30.55, 1126, 0, 1350, 440, 314, 1.30, 232, 1360),
    (31.45, 1170, 0, 1650, 442, 374, 2.07, 96, 1648),
    (32.45, 1172, 0, 1650, 440, 376, 2.12, 94, 1652),
    (33.8, 1066, 214, 1700, 420, 190, 1.62, 156, 1700),
    (35.25, 1214, 270, 1760, 446, 182, 1.58, 196, 1760),
    (36.75, 1174, 214, 1836, 438, 190, 1.46, 172, 1836),
    (38.1, 1176, 200, 1836, 440, 220, 1.28, 168, 1830),
    (39.4, 1170, 196, 1820, 440, 220, 1.14, 166, 1810),
    (41.4, 1122, 40, 1838, 440, 312, 1.06, 156, 1740),
    (43.2, 1110, 0, 1850, 440, 345, 1.00, 150, 1725),
    (46.0, 1110, 0, 1850, 440, 346, 1.015, 148, 1725),
)


def _camera_keys():
    keys = []
    for t, x, y, z, u, v, s, lens, focus in SHOTS:
        cz = z - FOCAL / s
        cx = x - (u - WIDTH / 2) / s
        horizon = v - (lens - y) * s
        keys.append((t, cx, lens, cz, horizon, focus))
    return tuple(keys)


CAMERA = _camera_keys()
IMPACTS = ((2.66, 0.5, 5.0), (6.92, 0.5, 7.0), (22.96, 0.7, 8.0), (36.84, 0.9, 5.0))


def camera_at(t: float) -> tuple[Camera, float]:
    """The lens for this instant plus the world depth it is focused on."""
    cx, lens, cz, horizon, focus = spline(CAMERA, t)
    shake = sum(spring(t, at, tail, power, 5) for at, tail, power in IMPACTS)
    # A breath of handheld drift keeps the holds alive without queasiness.
    sway = 2.4 * sin(t * 1.13) + 1.3 * sin(t * 2.31 + 1.0)
    bob = 1.5 * sin(t * 1.71 + 0.6)
    focus = lerp(focus, where("wizard", t)[2], rack(t))
    return Camera(cx + sway, lens + bob + shake, cz, horizon + shake * 0.35), focus


def rack(t: float) -> float:
    """1 while focus sits on the Wizard as he sees what the bug is doing."""
    return ease(t, 16.75, 17.2) * (1 - ease(t, 19.2, 19.65))


# --- dialogue --------------------------------------------------------------

DIALOGUE = (
    (3.25, 5.52, "Hey, my light!", "#f8a479"),
    (7.12, 9.31, "Case closed.", "#9dbbfc"),
    (16.90, 19.56, "Wait. It’s helping.", "#f8a479"),
    (22.04, 24.48, "I’ll open it.", "#f8a479"),
    (42.15, 44.60, "There you go.", "#f8a479"),
)
# Screen position of each line's centre, chosen so it never covers a lead.
CAPTIONS = ((440, 40), (440, 36), (668, 352), (666, 66), (206, 104))


# --- who the lens is on ----------------------------------------------------
# Intervals when a character is a subject. Outside them it is thrown soft.
SUBJECT = {
    "wizard": ((-1.0, 6.35), (17.05, 19.2), (20.95, 30.75), (40.4, 99.0)),
    "bug": ((-1.0, 6.5), (13.35, 16.8), (19.6, 20.65), (24.7, 32.75), (40.4, 99.0)),
    "moth": ((13.55, 16.8), (19.6, 20.65), (30.9, 99.0)),
    "printer": ((6.72, 9.45),),
    "computer": ((9.75, 13.3),),
    "cell": (),
}


def attention(name: str, t: float) -> float:
    """1 while the character is a subject, easing to 0 outside it."""
    found = max(
        (ease(t, a - 0.3, a) * (1 - ease(t, b, b + 0.3)) for a, b in SUBJECT[name]),
        default=0.0,
    )
    # In the closing frame the friends stay a half step soft behind the eye.
    if name in ("printer", "computer", "cell"):
        found = max(found, 0.55 * ease(t, 40.0, 41.0))
    return found


# --- blocking --------------------------------------------------------------
# (seconds, X, height, Z). Heights are feet above the floor, except the moth,
# whose height is its thorax.

BUG = (
    (0.0, 188, BENCH_TOP, 118),
    (0.9, 160, BENCH_TOP, 120),
    (1.6, 130, BENCH_TOP, 122),
    (2.3, 134, BENCH_TOP, 122),
    (2.66, 106, 126, 124),
    (2.98, 118, BENCH_TOP, 118),
    (3.3, 148, BENCH_TOP, 100),
    (3.75, 218, 0, -66),
    (4.2, 262, 0, -88),
    (4.8, 372, 0, -112),
    (5.5, 498, 0, -94),
    (6.1, 604, 0, -70),
    (6.5, 700, 0, -92),
    (7.0, 880, 0, -40),
    (8.4, 1010, 0, 140),
    (10.0, 1088, 0, 296),
    (13.0, 1102, 0, 326),
    (14.4, 1096, 0, 330),
    (16.0, 1074, 0, 330),
    (17.6, 1098, 0, 332),
    (19.0, 1080, 0, 330),
    (20.8, 1098, 0, 330),
    (21.6, 1196, 0, 330),
    (24.4, 1204, 0, 334),
    (25.3, 1180, 0, 520),
    (26.2, 1158, 0, 920),
    (27.0, 1234, 0, 1214),
    (28.35, 1240, 0, 1214),
    (28.75, 1150, 4, 1262),
    (29.45, 1142, 4, 1402),
    (30.45, 1150, 0, 1622),
    (31.0, 1160, 0, 1648),
    (32.4, 1160, 0, 1648),
    (34.0, 1056, 0, 1690),
    (39.5, 1036, 0, 1780),
    (41.0, 1026, 0, 1760),
    (46.0, 1026, 0, 1760),
)

WIZARD = (
    (0.0, -92, 0, 108),
    (2.5, -92, 0, 108),
    (3.1, -104, 0, 112),
    (3.5, -80, 0, 100),
    (4.2, 66, 0, 30),
    (4.8, 190, 0, -6),
    (5.5, 324, 0, 14),
    (6.1, 412, 0, 40),
    (6.7, 450, 0, 120),
    (7.5, 470, 0, 240),
    (9.6, 500, 0, 262),
    (11.5, 640, 0, 300),
    (13.2, 800, 0, 268),
    (14.8, 944, 0, 222),
    (16.4, 990, 0, 216),
    (20.3, 992, 0, 218),
    (21.35, 1000, 0, 262),
    (22.6, 1004, 0, 274),
    (22.95, 1050, 0, 300),
    (23.6, 1036, 0, 296),
    (24.5, 1040, 0, 300),
    (25.4, 1060, 0, 560),
    (26.15, 1042, 0, 900),
    (26.9, 1008, 0, 1180),
    (31.5, 1008, 0, 1180),
    (33.2, 520, 0, 1180),
    (35.4, 480, 0, 1700),
    (39.7, 560, 0, 1700),
    (42.0, 918, 0, 1700),
    (46.0, 922, 0, 1700),
)

MOTH = (
    (0.0, 1230, 168, 520),
    (12.6, 1222, 164, 512),
    (14.2, 1186, 112, 468),
    (15.6, 1166, 134, 462),
    (16.4, 1196, 128, 462),
    (17.8, 1180, 96, 458),
    (19.2, 1188, 128, 458),
    (20.7, 1190, 124, 462),
    (21.8, 1224, 168, 480),
    (23.4, 1232, 196, 560),
    (24.8, 1236, 230, 860),
    (27.2, 1258, 214, 1590),
    (29.2, 1236, 236, 1676),
    (30.7, 1222, 168, 1658),
    (31.45, 1200, 98, 1642),
    (32.4, 1198, 102, 1642),
    (33.7, 1064, 214, 1700),
    (35.25, 1220, 292, 1760),
    (36.75, 1160, 258, 1826),
    (38.1, 1118, 266, 1822),
    (39.6, 1136, 262, 1818),
    (42.0, 1168, 248, 1818),
    (46.0, 1150, 242, 1818),
)

PRINTER = (
    (0.0, 700, 0, 0),
    (28.0, 700, 0, 0),
    (31.5, 2400, 0, 300),
    (37.5, 2400, 0, 2150),
    (40.2, 2300, 0, 2150),
    (43.0, 1584, 0, 2150),
    (46.0, 1580, 0, 2150),
)

COMPUTER = (
    (0.0, 1090, 0, -140),
    (9.2, 1090, 0, -140),
    (10.2, 960, 0, -140),
    (24.0, 960, 0, -140),
    (28.0, 960, 0, -140),
    (31.5, -200, 0, 300),
    (37.5, -200, 0, 2150),
    (40.0, -100, 0, 2150),
    (42.6, 626, 0, 2150),
    (46.0, 630, 0, 2150),
)

CELL = (
    (0.0, 1560, 0, 250),
    (28.0, 1560, 0, 250),
    (31.5, 2200, 0, 300),
    (37.5, 2200, 0, 2150),
    (39.8, 2080, 0, 2150),
    (42.4, 1428, 0, 2150),
    (46.0, 1422, 0, 2150),
)

TRACKS = {
    "bug": BUG,
    "wizard": WIZARD,
    "moth": MOTH,
    "printer": PRINTER,
    "computer": COMPUTER,
    "cell": CELL,
}


def where(name: str, t: float) -> tuple[float, float, float]:
    return spline(TRACKS[name], t)


def speed(name: str, t: float) -> float:
    ax, _, az = where(name, t - 0.1)
    bx, _, bz = where(name, t + 0.1)
    return ((bx - ax) ** 2 + (bz - az) ** 2) ** 0.5 / 0.2


def bug_feet(t: float) -> tuple[float, float, float]:
    x, y, z = where("bug", t)
    run = min(1.0, speed("bug", t) / 150)
    hop = abs(sin(t * 11.0)) * 9 * run
    # Two eager hops at the glass.
    hop += 34 * pulse(t, 14.75, 0.46) + 30 * pulse(t, 18.35, 0.46)
    hop += 46 * pulse(t, 28.38, 0.42)  # up onto the paper
    return x, y + hop, z


def moth_body(t: float) -> tuple[float, float, float]:
    x, y, z = where("moth", t)
    weak = 1 - ease(t, 31.4, 32.4)
    flutter = 7 * sin(t * 7.3) - 5 * weak * pulse((t * 0.62) % 1, 0.0, 0.6)
    return x + 3 * sin(t * 3.1), y + flutter, z


def facing(name: str, t: float) -> int:
    """1 faces right (as drawn), -1 faces left."""
    if name == "bug":
        left = t < 2.95 or 21.3 <= t < 24.6 or 32.9 <= t < 36.0
        return -1 if left else 1
    if name == "moth":
        turned = t < 23.0 or 27.4 <= t < 33.7 or 35.2 <= t < 36.9 or t >= 40.0
        return -1 if turned else 1
    if name == "cell":
        return -1 if t > 33.5 else 1
    return 1


def light_carried_by_bug(t: float):
    x, y, z = bug_feet(t)
    side = facing("bug", t)
    lift = 20 * ease(t, 13.8, 14.6) + 18 * ease(t, 30.9, 31.35)
    # Offered to the glass, to the moth: held up high on its back.
    return x - side * 12 + 3 * sin(t * 8), y + 80 + lift, z + 6


def light_carried_by_moth(t: float):
    x, y, z = moth_body(t)
    return x + facing("moth", t) * 14, y - 54 + 3 * sin(t * 9), z + 4


def light_at(t: float) -> tuple[float, float, float]:
    """One light, one continuous path: lamp, bug, moth, moonflower."""

    def between(a, b, amount):
        return tuple(lerp(p, r, amount) for p, r in zip(a, b))

    if t < TAKE_LIGHT:
        return SOCKET
    if t < TAKE_LIGHT + 0.55:
        return between(
            SOCKET, light_carried_by_bug(t), ease(t, TAKE_LIGHT, TAKE_LIGHT + 0.55)
        )
    if t < RECEIVE_LIGHT:
        return light_carried_by_bug(t)
    if t < RECEIVE_LIGHT + 0.6:
        return between(
            light_carried_by_bug(t),
            light_carried_by_moth(t),
            ease(t, RECEIVE_LIGHT, RECEIVE_LIGHT + 0.6),
        )
    if t < LAND_LIGHT:
        return light_carried_by_moth(t)
    return between(
        light_carried_by_moth(t), BLOOM, ease(t, LAND_LIGHT, LAND_LIGHT + 0.7)
    )


# --- set states ------------------------------------------------------------


def lamp_power(t: float) -> float:
    flicker = 1 - 0.3 * beat(t, 2.36, 2.62, 0.06)
    return (1 - ease(t, 2.66, 3.1)) * flicker


def door_angle(t: float) -> float:
    swing = 108 * ease(t, 22.95, 24.25)
    return swing + spring(t, 24.2, 0.8, 5, 3)


def bloom_amount(t: float) -> float:
    return ease(t, LAND_LIGHT + 0.3, 39.2)


def bridge_extent(t: float) -> float:
    return ease(t, 27.45, 28.55)


# --- acting ----------------------------------------------------------------


def blinking(t: float, offset: float) -> bool:
    cycle = (t + offset) % 3.1
    return cycle < 0.11 or 1.52 < cycle < 1.6 and int((t + offset) / 3.1) % 2 == 0


def wizard_act(t: float) -> dict:
    """pose, squash/stretch, lean (degrees, ccw), lift, wind in the scarf."""
    pose, sx, sy, lean, lift, wind = "idle", 1.0, 1.0, 0.0, 0.0, 0.4
    breathe = 0.012 * sin(t * 2.6)
    sy += breathe
    sx -= breathe * 0.6
    moving = speed("wizard", t)

    def run(rate):
        nonlocal pose, lift, lean, wind
        phase = t * rate
        pose = "run_a" if int(phase * 2) % 2 == 0 else "run_b"
        lift += 15 * abs(sin(phase * 2 * pi))
        lean -= 4.0
        wind = 1.0

    crouch = pulse(t, 2.56, 0.2)
    if 2.68 <= t < 3.55:  # startled hop, eyes wide
        pose, wind = "shock", 1.0
        lift += 40 * pulse(t, 2.74, 0.6)
        lean += 11 * pulse(t, 2.7, 0.8)
    elif 3.55 <= t < 6.35:
        run(1.75)
    elif 6.35 <= t < 13.3 and moving > 45:
        run(1.25)
    elif 13.3 <= t < 15.9 and moving > 40:
        run(1.15)
    elif 20.4 <= t < 21.35:
        run(1.3)
    elif 21.35 <= t < 22.7:  # wind-up: coil back before the blow
        pose = "proud" if t < 21.8 else "idle"
        coil = ease(t, 21.8, 22.65)
        lean += 12 * coil
        crouch = max(crouch, 0.8 * coil)
        wind = 0.4 + 0.6 * coil
    elif 22.7 <= t < 23.55:  # strike and hold
        pose, wind = "strike", 1.0
        lean += spring(t, 22.9, 0.65, -9, 3)
    elif 24.55 <= t < 26.9:
        run(1.3)
    elif 27.05 <= t < 27.25:  # wind-up
        lean += 11 * ease(t, 27.05, 27.25)
        crouch = max(crouch, 0.6 * ease(t, 27.05, 27.25))
    elif 27.25 <= t < 27.75:  # fling the slip out over the water
        pose, wind = "run_a", 1.0
        lean += -13 * (1 - ease(t, 27.55, 27.75))
    elif 39.2 <= t < 41.9:
        run(1.2)
    elif 17.0 <= t < 17.75:  # it dawns on him
        pose = "shock"
        lean += spring(t, 17.0, 0.6, 5, 2)
    elif 18.45 <= t < 20.4 or 23.55 <= t < 24.55 or t >= 41.9:
        pose = "proud"
    joy = pulse(t, 38.15, 0.7)
    if joy > 0.05:
        pose, wind = "jump", 1.0
        lift += 54 * joy
    for at in (3.55, 6.35, 22.7, 27.75, 38.85, 41.9):  # land and settle
        settle = spring(t, at, 0.45, 0.09, 3)
        sy -= settle
        sx += settle
    sy -= 0.12 * crouch
    sx += 0.09 * crouch
    if pose == "run_a" or pose == "run_b":
        wind = 1.0
    return {
        "pose": pose,
        "stretch": (sx, sy),
        "lean": lean,
        "lift": lift,
        "wind": wind,
        "flutter": (t * (2.6 if wind > 0.8 else 0.85)) % 1,
        "blink": blinking(t, 0.9),
        "flip": False,
    }


def bug_act(t: float) -> dict:
    moving = speed("bug", t)
    run = min(1.0, moving / 130)
    sx = sy = 1.0
    lean = 0.0
    crouch = (
        beat(t, 1.7, 2.46, 0.3)
        + 0.8 * beat(t, 3.28, 3.55, 0.12)
        + beat(t, 28.3, 28.55, 0.1)
    )
    reach = pulse(t, 2.44, 0.42)
    sx += 0.2 * crouch - 0.14 * reach
    sy += -0.22 * crouch + 0.24 * reach
    lean += 16 * reach * (1 if facing("bug", t) < 0 else -1)
    for at in (2.98, 3.75, 15.21, 18.81, 27.0, 30.45):
        settle = spring(t, at, 0.5, 0.17, 4)
        sy -= settle
        sx += settle
    breathe = 0.018 * sin(t * 4.2)
    sy += breathe
    sx -= breathe * 0.5
    look = (0.7, -0.55)
    mouth = "smile"
    if t < 2.6:
        look = (0.85, -0.2)
    elif t < 3.0:
        mouth = "o"
    elif t < 6.4:
        look, mouth = (0.7, -0.2), "grin"
    elif 13.4 <= t < 20.6:
        look = (0.8, -0.75)
        mouth = "worry" if t < 15.0 or 17.4 < t < 18.3 else "smile"
    elif 20.6 <= t < 24.5:
        look, mouth = (0.6, -0.8), "o" if t > 23.0 else "smile"
    elif 27.0 <= t < 28.4:
        look, mouth = (0.7, 0.7), "worry"
    elif 31.0 <= t < 33.0:
        look, mouth = (0.7, -0.85), "grin"
    elif t >= 36.8:
        look, mouth = (0.4, -0.8), "o" if t < 38.4 else "grin"
    return {
        "stretch": (sx, sy),
        "lean": lean,
        "legs": (t * (3.4 if run > 0.3 else 0.5)) % 1,
        "step": max(run, 0.08),
        "antenna": 0.35 * sin(t * 5.1) - 0.8 * run + spring(t, 2.98, 0.8, 1.0, 4),
        "blink": blinking(t, 0.2) and t > 3.1,
        "look": look,
        "mouth": mouth,
        "flip": facing("bug", t) < 0,
    }


def moth_act(t: float) -> dict:
    if t < 31.4:
        rate = 5.2 + 3.0 * beat(t, 21.6, 27.0, 0.6)
    elif t < 36.9:
        rate = 9.0
    else:
        rate = 7.0
    tilt = 7 * sin(t * 2.6) + 12 * beat(t, 32.6, 36.4, 0.5) * facing("moth", t)
    return {
        "phase": int(t * rate * 1.0) % 4,
        "lean": tilt,
        "blink": blinking(t, 1.7),
        "flip": facing("moth", t) < 0,
        "stretch": (1.0, 1.0),
    }


def printer_act(t: float) -> dict:
    wind = beat(t, 6.35, 6.86, 0.2)
    face = "smug" if t < 12.9 else "alarm" if t < 19.5 else "calm"
    sx = (
        1
        + 0.12 * wind
        + spring(t, 6.86, 0.75, -0.14, 4)
        + spring(t, 8.55, 0.6, 0.05, 3)
    )
    sy = (
        1 - 0.13 * wind + spring(t, 6.86, 0.75, 0.16, 4) - spring(t, 8.55, 0.6, 0.05, 3)
    )
    breathe = 0.01 * sin(t * 3.3)
    return {
        "face": face,
        "stretch": (sx - breathe, sy + breathe),
        "lean": 7 * wind + spring(t, 6.86, 0.85, -9, 3),
        "lift": 24 * pulse(t, 6.86, 0.34) + 14 * pulse(t, 40.5, 0.45),
        "blink": blinking(t, 2.2) and not 6.9 < t < 7.8,
        "look": sin(t * 1.9) * 0.4 if t < 6.9 else -0.9 + 0.5 * ease(t, 8.2, 8.7),
        "lamp": int(t * 6) % 2 == 0 and 6.9 < t < 9.4,
        "flip": False,
    }


def computer_act(t: float) -> dict:
    face, look, lean = "smile", 0.5, 0.0
    if 9.9 <= t < 10.15:
        face = "blink"
    elif 10.15 <= t < 11.35:
        face = "scan"
    elif 11.35 <= t < 12.25:
        face, look = "focus", 1.0
    elif 12.25 <= t < 13.6:
        face, look = "found", 1.0
    elif 36.9 <= t < 39.5:
        face = "wow"
    elif blinking(t, 0.5):
        face = "blink"
    coil = beat(t, 11.9, 12.3, 0.2)
    point = ease(t, 12.2, 12.55) * (1 - ease(t, 13.3, 13.9))
    sx = 1 + 0.08 * coil + spring(t, 12.3, 0.6, -0.07, 3)
    sy = 1 - 0.09 * coil + spring(t, 12.3, 0.6, 0.09, 3)
    breathe = 0.011 * sin(t * 3.0 + 1)
    lean = 5 * coil - 8 * point + 2.5 * sin(t * 7) * beat(t, 10.15, 11.35, 0.2)
    return {
        "face": face,
        "look": look,
        "phase": (t * 1.5) % 1,
        "stretch": (sx - breathe, sy + breathe),
        "lean": lean,
        "lift": 20 * pulse(t, 12.28, 0.3),
        "flip": facing("computer", t) < 0,
    }


def cell_act(t: float) -> dict:
    bob = 0.03 * sin(t * 4.6)
    return {
        "wave": (t * 0.9) % 1,
        "blink": blinking(t, 1.1),
        "stretch": (1 - bob, 1 + bob),
        "lean": 5 * cos(t * 2.2),
        "lift": 22 * pulse(t, 40.9, 0.4) + 6 * abs(sin(t * 3)),
        "flip": facing("cell", t) < 0,
    }
