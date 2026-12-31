"""Build every picture in docs/images from generated scenes and results.

    python scripts/make_figures.py            (needs: pip install pillow)

The pictures use fixed scenes of the final split. The chart reads
benchmarks/results/final.json, so run the benchmark first.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "benchmarks")]

from run_benchmark import _original_tracks

from cvtoolkit import Circle, RectangleConfig, TrackedCircle, detect_circles, detect_rectangles
from cvtoolkit.draw import draw_circles, draw_rectangles, draw_tracks
from cvtoolkit.hough import hough_transform
from cvtoolkit.original import (
    detect_colored_circles,
    find_perpendicular_intersections,
    high_accumulator,
)
from cvtoolkit.rectangles import find_edges
from cvtoolkit.synthetic import make_image, make_rectangles, make_sequence
from cvtoolkit.tracking import CircleTracker

OUT = ROOT / "docs" / "images"
INK, MUTED, PAPER = (28, 28, 30), (95, 95, 100), (252, 252, 251)


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.load_default(size)


def to_pil(image: np.ndarray, width: int) -> Image.Image:
    height = round(image.shape[0] * width / image.shape[1])
    small = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))


def grid(
    rows: list[tuple[list[str], list[np.ndarray]]], heads: list[str], width: int
) -> Image.Image:
    """Pictures in columns with a heading per column and a label per picture."""
    height = round(width * 720 / 1280)
    gap, top, label = 12, 40 if heads else 8, 30
    page = Image.new(
        "RGB",
        (gap + len(rows[0][1]) * (width + gap), top + len(rows) * (height + label + gap)),
        PAPER,
    )
    pen = ImageDraw.Draw(page)
    for column, head in enumerate(heads):
        pen.text((gap + column * (width + gap), 10), head, INK, font(20))
    for index, (labels, images) in enumerate(rows):
        y = top + index * (height + label + gap)
        for column, text in enumerate(labels):
            pen.text((gap + column * (width + gap), y + 5), text, MUTED, font(16))
        for column, image in enumerate(images):
            page.paste(to_pil(image, width), (gap + column * (width + gap), y + label))
    return page


def original_circles(image: np.ndarray) -> list[Circle]:
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "scene.png")
        cv2.imwrite(path, image)
        rows = detect_colored_circles(path)
    return [Circle(r["x"], r["y"], r["radius"], r["color"], 1.0) for r in rows]


def before_after() -> None:
    scenes = [
        ("Small circles", "small", 1),
        ("Bright light", "bright", 2),
        ("Low contrast", "low_contrast", 0),
        ("Overlapping circles", "overlap", 0),
        ("Other shapes in the scene", "distractors", 3),
    ]
    rows = []
    for text, category, index in scenes:
        image = make_image("final", category, index).image
        rows.append(
            (
                [text],
                [
                    draw_circles(image, original_circles(image)),
                    draw_circles(image, detect_circles(image)),
                ],
            )
        )
    grid(rows, ["Original (2025)", "Improved"], 480).save(OUT / "before_after.png", optimize=True)


def examples(name: str, scenes: list[tuple[str, str, int]]) -> None:
    pairs = []
    for text, category, index in scenes:
        image = make_image("final", category, index).image
        pairs.append((text, draw_circles(image, detect_circles(image))))
    rows = [
        ([p[0] for p in pairs[i : i + 2]], [p[1] for p in pairs[i : i + 2]])
        for i in range(0, len(pairs), 2)
    ]
    grid(rows, [], 480).save(OUT / name, optimize=True)


def tracking() -> None:
    """Side-by-side animation: the same frames, both trackers."""
    scenes = make_sequence("final", "crossing", 0)
    with tempfile.TemporaryDirectory() as folder:
        paths = []
        for i, scene in enumerate(scenes):
            paths.append(str(Path(folder) / f"{i:03d}.png"))
            cv2.imwrite(paths[-1], scene.image)
        found, _ = _original_tracks(paths, None)
    tracker = CircleTracker()
    frames, highest = [], [0, 0]
    for scene, old in zip(scenes, found, strict=True):
        new = tracker.update(detect_circles(scene.image))
        old = [
            TrackedCircle(1, r.circle_id, Circle(r.x, r.y, r.radius, r.colour, 1.0), r.colour)
            for r in old
        ]
        for side, items in enumerate((old, new)):
            highest[side] = max([highest[side], *(t.circle_id for t in items)])
        heads = [f"Original: {highest[0]} numbers used", f"Improved: {highest[1]} numbers used"]
        images = [draw_tracks(scene.image, items) for items in (old, new)]
        frames.append(grid([(["Two pairs of circles crossing"], images)], heads, 420))
    sample = Image.new("RGB", (frames[0].width, 4 * frames[0].height))
    for i, frame in enumerate(frames[:: len(frames) // 4][:4]):
        sample.paste(frame, (0, i * frame.height))
    palette = sample.quantize(192)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(
        OUT / "tracking.gif",
        save_all=True,
        append_images=frames[1:],
        duration=220,
        loop=0,
        optimize=True,
    )


def rectangles() -> None:
    scene = make_rectangles("final", 7)
    config = RectangleConfig()
    space = hough_transform(find_edges(scene.image, config))
    peaks = high_accumulator(space.votes, config.max_lines, 50)
    marked = scene.image.copy()
    for x, y in find_perpendicular_intersections(peaks, space.thetas, space.rhos):
        cv2.circle(marked, (x, y), 7, (60, 60, 255), -1, cv2.LINE_AA)
    improved = draw_rectangles(scene.image, detect_rectangles(scene.image))
    heads = ["Original peak picking and corners", "Improved"]
    grid([(["Three rotated rectangles"], [marked, improved])], heads, 480).save(
        OUT / "rectangles.png", optimize=True
    )


def chart() -> None:
    """F1 per condition as a dot pair (SVG, readable in light and dark mode)."""
    data = json.loads((ROOT / "benchmarks/results/final.json").read_text(encoding="utf-8"))
    rows = [(n, v) for n, v in data["detection"]["by_category"].items() if n != "no_circles"]
    rows.sort(key=lambda item: item[1]["original"]["f1"])
    left, right, top, step = 170, 620, 70, 26
    bottom = top + step * len(rows)

    def x(value: float) -> float:
        return left + value * (right - left)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 {bottom + 40}" '
        'font-family="system-ui, sans-serif" font-size="13" role="img" '
        'aria-label="F1 score per condition, original and improved">',
        "<style>.bg{fill:#ffffff}.t{fill:#191919}.m{fill:#666666}.g{stroke:#e4e4e1}.o{fill:#f47230}"
        ".n{fill:#257de0}.l{stroke:#c9c9c5}@media(prefers-color-scheme:dark){.bg{fill:#191919}"
        ".t{fill:#efefef}.m{fill:#9c9c9c}.g{stroke:#343432}.o{fill:#e76624}.n{fill:#338ced}"
        ".l{stroke:#55554f}}</style>",
        f'<rect class="bg" width="680" height="{bottom + 40}"/>',
        '<text class="t" x="16" y="26" font-size="16" font-weight="600">Circle detection: '
        "F1 score, generated images of the final test</text>",
        '<circle class="o" cx="176" cy="46" r="5"/><text class="m" x="187" y="51">Original</text>'
        '<circle class="n" cx="262" cy="46" r="5"/><text class="m" x="273" y="51">Improved</text>',
    ]
    for tick in (0, 0.25, 0.5, 0.75, 1):
        parts.append(
            f'<line class="g" x1="{x(tick)}" x2="{x(tick)}" y1="{top - 8}" y2="{bottom}"/>'
            f'<text class="m" x="{x(tick)}" y="{bottom + 20}" text-anchor="middle">{tick:g}</text>'
        )
    for i, (name, scores) in enumerate(rows):
        y = top + 8 + i * step
        old, new = scores["original"]["f1"], scores["improved"]["f1"]
        parts.append(
            f'<text class="t" x="{left - 14}" y="{y + 4}" text-anchor="end">'
            f"{name.replace('_', ' ')}</text>"
            f'<line class="l" stroke-width="2" x1="{x(old)}" x2="{x(new)}" y1="{y}" y2="{y}"/>'
            f'<circle class="n" cx="{x(new):.1f}" cy="{y}" r="6"/>'
            f'<circle class="o" cx="{x(old):.1f}" cy="{y}" r="4.5"/>'
        )
    (OUT / "benchmark.svg").write_text("\n".join([*parts, "</svg>\n"]), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    before_after()
    examples(
        "examples.png",
        [
            ("Mixed conditions", "mixed", 3),
            ("Tinted light", "tinted_light", 1),
            ("Partly covered", "occlusion", 0),
            ("Noise and blur", "noise_blur", 2),
        ],
    )
    examples(
        "failures.png",
        [
            ("Rounded arms of crosses are reported as circles", "distractors", 0),
            ("Shadows shift and enlarge the outline", "shadow", 0),
            ("Very faint circles are missed", "faint", 0),
            ("Orange is named red; white can be named green", "other_colours", 0),
        ],
    )
    tracking()
    rectangles()
    chart()
    print("\n".join(f"{p.name}: {p.stat().st_size // 1024} kB" for p in sorted(OUT.iterdir())))


if __name__ == "__main__":
    main()
