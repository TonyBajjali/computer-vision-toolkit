"""Synthetic images with exact ground truth.

Every scene is a pure function of (split, category, index), so the data set can
be rebuilt anywhere and no image files need to be shared. The splits use
different seeds but share this generator. "eval" was the first test; its failures
were then used to improve the detector. "final" was the second test and adds two
backgrounds and three distractor shapes. Two of those shapes (pentagon, half
disc) were also in unit tests before the final run; the cross was not.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .imageio import write_image

WIDTH, HEIGHT = 1280, 720
SPLITS = {"dev": 11, "eval": 29, "final": 53}
MIN_VISIBLE = 0.5  # circles hidden more than this are not scored

# Muted colours (BGR), close to painted discs under ordinary room light.
BASE_COLOURS = {
    "red": (45, 45, 110),
    "green": (80, 105, 70),
    "blue": (90, 60, 45),
    "black": (42, 42, 42),
}
BASE_BACKGROUND = (175, 180, 185)


@dataclass
class TrueCircle:
    x: float
    y: float
    radius: float
    colour: str
    visible: float = 1.0
    circle_id: int = 0
    paint: tuple[int, int, int] | None = None

    @property
    def scored(self) -> bool:
        return self.visible >= MIN_VISIBLE


@dataclass
class Scene:
    name: str
    image: np.ndarray
    circles: list[TrueCircle] = field(default_factory=list)


@dataclass
class Options:
    """Knobs that a category turns."""

    count: tuple[int, int] = (3, 6)
    radius: tuple[float, float] = (50.0, 95.0)
    colours: dict[str, tuple[int, int, int]] = field(default_factory=lambda: dict(BASE_COLOURS))
    background: tuple[int, int, int] = BASE_BACKGROUND
    texture: str = "none"
    gain: float = 1.0
    contrast: float = 1.0
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    vignette: float = 0.0
    noise: float = 4.0
    blur: float = 0.6
    overlap: bool = False
    bars: int = 0
    distractors: tuple[str, ...] = ()
    shadow: float = 0.0  # strength of a soft shadow beside each circle
    glare: float = 0.0  # strength of a highlight on each circle
    squash: float = 1.0  # below 1 a disc is drawn as an ellipse (tilted view)


def _rng(split: str, *key: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([SPLITS[split], *key]))


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
def _disc(image: np.ndarray, x: float, y: float, radius: float, colour) -> None:
    """Draw an anti-aliased disc whose size is exact.

    ``cv2.circle`` paints discs about 0.6 pixels too large, which would put a
    constant error into the ground truth.
    """
    height, width = image.shape[:2]
    x0, x1 = max(0, int(x - radius) - 2), min(width, int(x + radius) + 3)
    y0, y1 = max(0, int(y - radius) - 2), min(height, int(y + radius) + 3)
    if x0 >= x1 or y0 >= y1:
        return
    rows, cols = np.mgrid[y0:y1, x0:x1]
    cover = np.clip(radius + 0.5 - np.hypot(cols - x, rows - y), 0.0, 1.0)
    patch = image[y0:y1, x0:x1].astype(np.float64)
    if image.ndim == 3:
        cover = cover[..., None]
    mixed = patch * (1 - cover) + np.asarray(colour, np.float64) * cover
    image[y0:y1, x0:x1] = np.rint(mixed).astype(image.dtype)


def _soft_disc(x: float, y: float, radius: float, blur: float) -> np.ndarray:
    cover = np.zeros((HEIGHT, WIDTH), np.uint8)
    _disc(cover, x, y, radius, 255)
    return cv2.GaussianBlur(cover, (0, 0), blur).astype(np.float32)[..., None] / 255


def _draw_circle(image: np.ndarray, circle: TrueCircle, colour, options: Options) -> np.ndarray:
    x, y, r = circle.x, circle.y, circle.radius
    if options.shadow:
        soft = _soft_disc(x + 0.22 * r, y + 0.28 * r, r, 0.12 * r)
        image = np.rint(image * (1 - options.shadow * soft)).astype(np.uint8)
    if options.squash == 1.0:
        _disc(image, x, y, r, colour)
    else:
        axes = (round(16 * r), round(16 * r * options.squash))
        centre = (round(16 * x), round(16 * y))
        cv2.ellipse(image, centre, axes, 25, 0, 360, tuple(map(int, colour)), -1, cv2.LINE_AA, 4)
    if options.glare:
        soft = options.glare * _soft_disc(x - 0.35 * r, y - 0.35 * r, 0.3 * r, 0.12 * r)
        image = np.rint(image * (1 - soft) + 255 * soft).astype(np.uint8)
    return image


def _background(options: Options, rng: np.random.Generator) -> np.ndarray:
    image = np.empty((HEIGHT, WIDTH, 3), np.float32)
    image[:] = options.background
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    kind = options.texture
    if kind == "gradient":
        angle = rng.uniform(0, 2 * math.pi)
        ramp = (x / WIDTH - 0.5) * math.cos(angle) + (y / HEIGHT - 0.5) * math.sin(angle)
        image *= (1 + 0.45 * ramp)[..., None]
    elif kind == "speckle":
        rough = rng.normal(0, 1, (HEIGHT // 6, WIDTH // 6)).astype(np.float32)
        image += 9 * cv2.resize(rough, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)[..., None]
    elif kind == "stripes":
        wave = np.sin(2 * math.pi * (x + 0.3 * y) / rng.uniform(24, 60))
        image += 9 * wave[..., None]
    elif kind == "checker":
        size = int(rng.integers(40, 90))
        image += np.where((x // size + y // size) % 2 == 0, 8.0, -8.0)[..., None]
    elif kind == "weave":
        size = rng.uniform(14, 34)
        image += (7 * np.sin(2 * math.pi * x / size) * np.sin(2 * math.pi * y / size))[..., None]
    elif kind == "stains":
        coarse = np.maximum(rng.normal(0, 1, (7, 12)), 0).astype(np.float32)
        image -= 16 * cv2.resize(coarse, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)[..., None]
    elif kind == "paper":
        coarse = rng.normal(0, 1, (12, 20)).astype(np.float32)
        image += 12 * cv2.resize(coarse, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)[..., None]
    elif kind != "none":
        raise ValueError(f"unknown texture '{kind}'")
    return np.clip(image, 0, 255).astype(np.uint8)


def _polygon(x: float, y: float, r: float, sides: int, turn: float) -> np.ndarray:
    angles = turn + 2 * math.pi * np.arange(sides) / sides
    return np.column_stack([x + r * np.cos(angles), y + r * np.sin(angles)])


def _draw_shape(
    image: np.ndarray, kind: str, x: float, y: float, r: float, colour: tuple, turn: float
) -> None:
    if kind == "ellipse":
        axes = (round(r), round(0.55 * r))
        cv2.ellipse(image, (round(x), round(y)), axes, math.degrees(turn), 0, 360, colour, -1)
        return
    if kind == "ring":
        cv2.circle(
            image, (round(x), round(y)), round(r), colour, max(3, round(0.18 * r)), cv2.LINE_AA
        )
        return
    if kind == "half_disc":
        centre = (round(x), round(y))
        cv2.ellipse(image, centre, (round(r), round(r)), math.degrees(turn), 0, 180, colour, -1)
        return
    if kind == "cross":
        for angle in (turn, turn + math.pi / 2):
            arm = r * np.array([math.cos(angle), math.sin(angle)])
            start, end = (np.rint([x, y] + sign * arm).astype(int).tolist() for sign in (-1, 1))
            cv2.line(image, start, end, colour, max(3, round(0.5 * r)), cv2.LINE_AA)
        return
    if kind == "pill":
        half = 0.6 * r * np.array([math.cos(turn), math.sin(turn)])
        middle = np.array([x, y])
        start = np.rint(middle - half).astype(int).tolist()
        end = np.rint(middle + half).astype(int).tolist()
        cv2.line(image, start, end, colour, max(3, round(0.9 * r)), cv2.LINE_AA)
        return
    if kind == "star":
        outer, inner = _polygon(x, y, r, 5, turn), _polygon(x, y, 0.45 * r, 5, turn + math.pi / 5)
        points = np.stack([outer, inner], axis=1).reshape(-1, 2)
    else:
        points = _polygon(
            x,
            y,
            r,
            {"triangle": 3, "square": 4, "pentagon": 5, "hexagon": 6, "octagon": 8}[kind],
            turn,
        )
    cv2.fillPoly(image, [np.rint(points).astype(np.int32)], colour, cv2.LINE_AA)


def _camera(image: np.ndarray, options: Options, rng: np.random.Generator) -> np.ndarray:
    """Light, contrast, blur and sensor noise, in that order."""
    result = image.astype(np.float32)
    if options.contrast != 1.0:
        mean = result.mean(axis=(0, 1), keepdims=True)
        result = mean + options.contrast * (result - mean)
    result *= options.gain * np.array(options.tint, np.float32)
    if options.vignette:
        y, x = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
        far = ((x / WIDTH - 0.5) ** 2 + (y / HEIGHT - 0.5) ** 2) / 0.5
        result *= (1 - options.vignette * far)[..., None]
    if options.blur > 0:
        result = cv2.GaussianBlur(result, (0, 0), options.blur)
    result += rng.normal(0, options.noise, result.shape).astype(np.float32)
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)


def _visible_shares(circles: list[TrueCircle], bars: list[np.ndarray]) -> None:
    """Later circles cover earlier ones; bars cover everything."""
    owner = np.zeros((HEIGHT, WIDTH), np.uint8)
    totals = []
    for index, circle in enumerate(circles, start=1):
        disc = np.zeros_like(owner)
        _disc(disc, circle.x, circle.y, circle.radius, 255)
        owner[disc > 127] = index
        totals.append(math.pi * circle.radius**2)
    for bar in bars:
        cv2.fillPoly(owner, [bar], 0)
    for index, circle in enumerate(circles, start=1):
        share = np.count_nonzero(owner == index) / totals[index - 1]
        circle.visible = round(min(1.0, share), 3)


def _bar(x: float, y: float, width: float, angle: float) -> np.ndarray:
    along = np.array([math.cos(angle), math.sin(angle)]) * 2000
    across = np.array([-math.sin(angle), math.cos(angle)]) * width / 2
    centre = np.array([x, y])
    corners = [centre - along - across, centre + along - across]
    corners += [centre + along + across, centre - along + across]
    return np.rint(corners).astype(np.int32)


BAR_COLOUR = (120, 150, 165)


def render(
    name: str,
    circles: list[TrueCircle],
    options: Options,
    rng: np.random.Generator,
    bars: list[np.ndarray] | None = None,
    shapes: list[tuple] | None = None,
) -> Scene:
    bars = bars or []
    image = _background(options, rng)
    for shape in shapes or []:
        _draw_shape(image, *shape)
    for circle in circles:
        paint = circle.paint or options.colours[circle.colour]
        colour = np.array(paint) + rng.integers(-8, 9, 3)
        image = _draw_circle(image, circle, colour.clip(0, 255), options)
    for bar in bars:
        cv2.fillPoly(image, [bar], BAR_COLOUR, cv2.LINE_AA)
    _visible_shares(circles, bars)
    return Scene(name, _camera(image, options, rng), circles)


# --------------------------------------------------------------------------
# Still images
# --------------------------------------------------------------------------
def _place(options: Options, rng: np.random.Generator) -> list[TrueCircle]:
    """Random circles that do not touch, unless overlap is wanted."""
    wanted = int(rng.integers(options.count[0], options.count[1] + 1))
    names = list(options.colours)
    placed: list[TrueCircle] = []
    for _ in range(400):
        if len(placed) >= wanted:
            break
        radius = float(rng.uniform(*options.radius))
        colour = names[int(rng.integers(len(names)))]
        if options.overlap and len(placed) % 2 == 1:
            partner = placed[-1]
            radius = partner.radius * float(rng.uniform(0.75, 1.0))
            gap = (partner.radius + radius) * float(rng.uniform(0.72, 0.95))
            angle = rng.uniform(0, 2 * math.pi)
            x = partner.x + gap * math.cos(angle)
            y = partner.y + gap * math.sin(angle)
            others = placed[:-1]
        else:
            x = float(rng.uniform(radius + 6, WIDTH - radius - 6))
            y = float(rng.uniform(radius + 6, HEIGHT - radius - 6))
            others = placed
        inside = radius + 4 < x < WIDTH - radius - 4 and radius + 4 < y < HEIGHT - radius - 4
        apart = all(math.hypot(x - o.x, y - o.y) > radius + o.radius + 14 for o in others)
        if inside and apart:
            placed.append(TrueCircle(round(x, 2), round(y, 2), round(radius, 2), colour))
    return placed


def _distractors(
    options: Options, circles: list[TrueCircle], rng: np.random.Generator
) -> list[tuple]:
    shapes, taken = [], [(c.x, c.y, c.radius) for c in circles]
    for _ in range(200):
        if len(shapes) >= 5:
            break
        r = float(rng.uniform(40, 95))
        x, y = float(rng.uniform(r, WIDTH - r)), float(rng.uniform(r, HEIGHT - r))
        if all(math.hypot(x - tx, y - ty) > r + tr + 14 for tx, ty, tr in taken):
            kind = options.distractors[int(rng.integers(len(options.distractors)))]
            colour = list(BASE_COLOURS.values())[int(rng.integers(4))]
            shapes.append((kind, x, y, r, colour, float(rng.uniform(0, math.pi))))
            taken.append((x, y, r))
    return shapes


def _vivid(rng: np.random.Generator) -> dict[str, tuple[int, int, int]]:
    """Random strong and pale variants of each colour name."""
    hues = {"red": (170, 187), "green": (45, 80), "blue": (98, 125)}
    result: dict = {}
    for name, (low, high) in hues.items():
        pixel = (int(rng.integers(low, high)) % 180, rng.integers(90, 230), rng.integers(70, 190))
        bgr = cv2.cvtColor(np.uint8([[pixel]]), cv2.COLOR_HSV2BGR)[0, 0]
        result[name] = tuple(int(v) for v in bgr)
    grey = int(rng.integers(20, 60))
    return {**result, "black": (grey, grey, grey)}


def _coloured_background(rng: np.random.Generator) -> tuple[int, int, int]:
    pixel = (int(rng.integers(0, 180)), int(rng.integers(35, 80)), int(rng.integers(165, 225)))
    bgr = cv2.cvtColor(np.uint8([[pixel]]), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(v) for v in bgr)


_SEEN_TEXTURES = ("gradient", "speckle", "stripes", "checker", "paper")
_SEEN_SHAPES = ("square", "triangle", "ellipse", "hexagon", "pill", "star")
TEXTURES = {
    "dev": _SEEN_TEXTURES,
    "eval": _SEEN_TEXTURES,
    "final": (*_SEEN_TEXTURES, "weave", "stains"),
}
SHAPES = {
    "dev": _SEEN_SHAPES,
    "eval": _SEEN_SHAPES,
    "final": (*_SEEN_SHAPES, "half_disc", "cross", "pentagon"),
}

CATEGORIES: dict[str, Callable[[np.random.Generator, str], Options]] = {
    "standard": lambda r, s: Options(),
    "small": lambda r, s: Options(radius=(12, 42), count=(4, 8)),
    "large": lambda r, s: Options(radius=(108, 170), count=(1, 3)),
    "bright": lambda r, s: Options(gain=r.uniform(1.3, 1.7)),
    "dark": lambda r, s: Options(gain=r.uniform(0.35, 0.6)),
    "low_contrast": lambda r, s: Options(contrast=r.uniform(0.35, 0.55)),
    "tinted_light": lambda r, s: Options(
        tint=(r.uniform(0.75, 1.1), 1.0, r.uniform(0.85, 1.15)), vignette=r.uniform(0.1, 0.4)
    ),
    "colour_range": lambda r, s: Options(colours=_vivid(r)),
    "background_colour": lambda r, s: Options(background=_coloured_background(r)),
    "background_texture": lambda r, s: Options(
        texture=TEXTURES[s][int(r.integers(len(TEXTURES[s])))]
    ),
    "noise_blur": lambda r, s: Options(noise=r.uniform(12, 25), blur=r.uniform(1, 4)),
    "occlusion": lambda r, s: Options(bars=1),
    "overlap": lambda r, s: Options(overlap=True, count=(4, 6), radius=(50, 85)),
    "distractors": lambda r, s: Options(distractors=SHAPES[s], count=(1, 3)),
    "no_circles": lambda r, s: Options(distractors=SHAPES[s], count=(0, 0)),
    "mixed": lambda r, s: Options(
        radius=(20, 130),
        count=(3, 5),
        colours=_vivid(r),
        background=_coloured_background(r),
        texture=TEXTURES[s][int(r.integers(len(TEXTURES[s])))],
        gain=r.uniform(0.6, 1.3),
        noise=r.uniform(3, 14),
        blur=r.uniform(0.5, 2.5),
        distractors=SHAPES[s],
    ),
}


OTHER_COLOURS = {
    "yellow": (70, 190, 205),
    "orange": (60, 125, 215),
    "purple": (120, 60, 105),
    "white": (245, 245, 245),
}

# Conditions the detector was not designed or tuned for. They are reported
# separately and exist to show where it breaks.
STRESS: dict[str, Callable[[np.random.Generator, str], Options]] = {
    "shadow": lambda r, s: Options(shadow=r.uniform(0.3, 0.6)),
    "glare": lambda r, s: Options(glare=r.uniform(0.5, 0.9)),
    "tilted": lambda r, s: Options(squash=r.uniform(0.7, 0.92)),
    "tiny": lambda r, s: Options(radius=(4, 9), count=(4, 8)),
    "faint": lambda r, s: Options(contrast=r.uniform(0.08, 0.2)),
    "rings": lambda r, s: Options(distractors=("ring",), count=(1, 3)),
    "octagons": lambda r, s: Options(distractors=("octagon",), count=(1, 3)),
    "other_colours": lambda r, s: Options(colours=dict(OTHER_COLOURS)),
}


def make_image(split: str, category: str, index: int) -> Scene:
    """Build one still image from ``CATEGORIES`` or ``STRESS``."""
    group = CATEGORIES if category in CATEGORIES else STRESS
    rng = _rng(split, 1 if group is CATEGORIES else 4, list(group).index(category), index)
    options = group[category](rng, split)
    circles = _place(options, rng)
    bars = []
    for _ in range(options.bars if circles else 0):
        target = circles[int(rng.integers(len(circles)))]
        shift = float(rng.uniform(-0.6, 0.6)) * target.radius
        width = float(rng.uniform(16, 40))
        bars.append(_bar(target.x + shift, target.y, width, float(rng.uniform(0.9, 2.2))))
    for circle in circles:
        if circle.colour in OTHER_COLOURS:
            circle.paint = OTHER_COLOURS[circle.colour]
            circle.colour = "unknown"  # not in the colour list: this is the right answer
    shapes = _distractors(options, circles, rng) if options.distractors else []
    return render(f"{category}_{index:03d}", circles, options, rng, bars, shapes)


# --------------------------------------------------------------------------
# Sequences
# --------------------------------------------------------------------------
SCENARIOS = (
    "still_jitter",
    "slow",
    "fast",
    "crossing",
    "hidden",
    "lighting_change",
    "enter_leave",
)


def make_sequence(split: str, scenario: str, index: int, frames: int = 20) -> list[Scene]:
    """Build consecutive frames. ``circle_id`` is constant for each circle."""
    order = SCENARIOS.index(scenario)
    rng = _rng(split, 2, order, index)
    options = Options(count=(3, 5), radius=(48, 72))
    circles = _place(options, rng)
    # Speeds in pixels per frame. The original tracker allows up to 15.
    speed = {"slow": (3, 9), "fast": (22, 45), "hidden": (9, 14), "enter_leave": (18, 30)}
    low, high = speed.get(scenario, (0, 0))
    velocity = []
    for _ in circles:
        angle, size = rng.uniform(0, 2 * math.pi), rng.uniform(low, high) if high else 0.0
        velocity.append([size * math.cos(angle), size * math.sin(angle)])
    bars: list[np.ndarray] = []
    if scenario == "crossing":
        circles, velocity = _crossing(rng, frames)
    elif scenario == "hidden":
        bars = [_bar(WIDTH / 2, HEIGHT / 2, 90, math.pi / 2)]
        for i, circle in enumerate(circles):
            side = -1 if i % 2 == 0 else 1
            circle.radius = min(circle.radius, 58)
            circle.x = WIDTH / 2 + side * (130 + 25 * i)
            circle.y = 80 + i * (HEIGHT - 160) / max(len(circles) - 1, 1)
            velocity[i] = [-side * abs(np.hypot(*velocity[i])), 0.0]
    elif scenario == "enter_leave":
        for i, circle in enumerate(circles):
            circle.x = -circle.radius - 60 * i
            circle.y = 90 + i * (HEIGHT - 180) / max(len(circles) - 1, 1)
            velocity[i] = [abs(np.hypot(*velocity[i])) + 25, 0.0]

    scenes = []
    bounce = scenario in ("slow", "fast")
    for frame in range(frames):
        now = []
        for i, circle in enumerate(circles):
            jitter = rng.uniform(-2.5, 2.5, 2) if scenario == "still_jitter" else (0.0, 0.0)
            x, y = circle.x + float(jitter[0]), circle.y + float(jitter[1])
            now.append(
                TrueCircle(round(x, 2), round(y, 2), circle.radius, circle.colour, 1.0, i + 1)
            )
            circle.x += velocity[i][0]
            circle.y += velocity[i][1]
            if bounce:
                if not circle.radius < circle.x < WIDTH - circle.radius:
                    velocity[i][0] *= -1
                if not circle.radius < circle.y < HEIGHT - circle.radius:
                    velocity[i][1] *= -1
                circle.x = min(max(circle.x, circle.radius + 1), WIDTH - circle.radius - 1)
                circle.y = min(max(circle.y, circle.radius + 1), HEIGHT - circle.radius - 1)
        if scenario == "lighting_change":
            options.gain = 1.0 + 0.45 * math.sin(2 * math.pi * frame / frames)
        name = f"{scenario}_{index:02d}_frame_{frame:03d}"
        scenes.append(render(name, now, options, rng, bars))
    return scenes


def _crossing(rng: np.random.Generator, frames: int) -> tuple[list[TrueCircle], list[list[float]]]:
    """Two pairs of circles that pass over or close to each other."""
    circles, velocity = [], []
    names = list(BASE_COLOURS)
    for lane in (0.28, 0.72):
        colours = rng.permutation(names)[:2]
        speed = float(rng.uniform(16, 24))
        reach = speed * frames / 2
        for side, colour in zip((-1, 1), colours, strict=True):
            radius = float(rng.uniform(45, 62))
            y = HEIGHT * lane + side * float(rng.uniform(8, 45))
            circles.append(TrueCircle(WIDTH / 2 + side * reach, y, round(radius, 2), str(colour)))
            velocity.append([-side * speed, 0.0])
    return circles, velocity


# --------------------------------------------------------------------------
# Rectangles and export
# --------------------------------------------------------------------------
@dataclass
class RectangleScene:
    name: str
    image: np.ndarray
    rectangles: list[list[tuple[float, float]]]


def make_rectangles(split: str, index: int) -> RectangleScene:
    """One to three rotated rectangles, plus a circle and a triangle."""
    rng = _rng(split, 3, index)
    options = Options(noise=float(rng.uniform(2, 10)), blur=float(rng.uniform(0.5, 1.5)))
    options.texture = ("none", "gradient")[int(rng.integers(2))]
    image = _background(options, rng)
    centres = rng.permutation(
        [(230, 190), (640, 190), (1050, 190), (230, 530), (640, 530), (1050, 530)]
    )
    truth = []
    for slot in range(int(rng.integers(1, 4))):
        half = np.array([rng.uniform(60, 150), rng.uniform(35, 90)])
        turn = rng.uniform(0, math.pi)
        axis = np.array([[math.cos(turn), math.sin(turn)], [-math.sin(turn), math.cos(turn)]])
        signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        corners = centres[slot] + (signs * half) @ axis
        colour = list(BASE_COLOURS.values())[int(rng.integers(4))]
        cv2.fillPoly(image, [np.rint(corners * 16).astype(np.int32)], colour, cv2.LINE_AA, 4)
        truth.append([(round(float(x), 2), round(float(y), 2)) for x, y in corners])
    _disc(image, *map(float, centres[4]), 70.0, BASE_COLOURS["green"])
    _draw_shape(image, "triangle", *map(float, centres[5]), 90.0, BASE_COLOURS["red"], 0.4)
    return RectangleScene(f"rectangles_{index:03d}", _camera(image, options, rng), truth)


def export_dataset(folder: str | Path, split: str, per_category: int, sequences: int) -> int:
    """Write images and a JSON annotation file. Returns the number of images."""
    folder = Path(folder) / split
    folder.mkdir(parents=True, exist_ok=True)
    annotations = []
    scenes = [make_image(split, name, i) for name in CATEGORIES for i in range(per_category)]
    for scenario in SCENARIOS:
        for index in range(sequences):
            scenes += make_sequence(split, scenario, index)
    for scene in scenes:
        write_image(folder / f"{scene.name}.png", scene.image)
        circles = [asdict(circle) for circle in scene.circles]
        annotations.append({"file": f"{scene.name}.png", "circles": circles})
    text = json.dumps({"split": split, "min_visible": MIN_VISIBLE, "images": annotations}, indent=1)
    (folder / "annotations.json").write_text(text, encoding="utf-8")
    return len(scenes)
