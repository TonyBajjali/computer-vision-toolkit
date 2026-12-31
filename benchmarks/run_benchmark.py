"""Compare the original 2024-2025 algorithms with the improved toolkit.

    python benchmarks/run_benchmark.py --split final

Both versions see the same generated images. Accuracy is measured in parallel
processes; speed is measured afterwards in one process, one image at a time.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cvtoolkit import CircleTracker, RectangleConfig, detect_circles, detect_rectangles
from cvtoolkit.hough import hough_transform
from cvtoolkit.metrics import DetectionScore, TrackScore
from cvtoolkit.original import (
    circles_2025,
    detect_colored_circles,
    find_perpendicular_intersections,
    high_accumulator,
)
from cvtoolkit.rectangles import find_edges
from cvtoolkit.synthetic import (
    CATEGORIES,
    SCENARIOS,
    STRESS,
    make_image,
    make_rectangles,
    make_sequence,
)

CORNER_TOLERANCE = 5.0


def _as_objects(rows: list[dict]) -> list[SimpleNamespace]:
    return [SimpleNamespace(**row) for row in rows]


def _score(scene, rows) -> DetectionScore:
    score = DetectionScore()
    colours = [getattr(r, "colour", None) or getattr(r, "color", "") for r in rows]
    score.add(scene.circles, rows, colours)
    return score


def run_image(job: tuple[str, str, int]) -> tuple[str, dict[str, DetectionScore]]:
    split, category, index = job
    cv2.setNumThreads(1)
    scene = make_image(split, category, index)
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "image.png")
        cv2.imwrite(path, scene.image)
        original = _as_objects(detect_colored_circles(path))
    return category, {
        "original": _score(scene, original),
        "improved": _score(scene, detect_circles(scene.image)),
    }


def _original_tracks(paths: list[str], detections: list[list] | None):
    """Run the untouched original tracker, optionally on given detections."""
    real = circles_2025.detect_colored_circles
    if detections is not None:
        lookup = {
            path: [
                {"x": round(c.x), "y": round(c.y), "radius": round(c.radius), "color": c.colour}
                for c in found
            ]
            for path, found in zip(paths, detections, strict=True)
        }
        circles_2025.detect_colored_circles = lookup.__getitem__
    try:
        table = circles_2025.track_circles_over_time(paths)["table"]
    finally:
        circles_2025.detect_colored_circles = real
    frames = [[] for _ in paths]
    for row in table:
        frames[row["image"] - 1].append(SimpleNamespace(**row, colour=row["color"]))
    return frames, [[c.circle_id for c in frame] for frame in frames]


def run_sequence(job: tuple[str, str, int]) -> tuple[str, dict[str, TrackScore]]:
    split, scenario, index = job
    cv2.setNumThreads(1)
    scenes = make_sequence(split, scenario, index)
    truth = [scene.circles for scene in scenes]
    improved = [detect_circles(scene.image) for scene in scenes]

    with tempfile.TemporaryDirectory() as folder:
        paths = []
        for number, scene in enumerate(scenes):
            paths.append(str(Path(folder) / f"{number:03d}.png"))
            cv2.imwrite(paths[-1], scene.image)
        runs = {"original": _original_tracks(paths, None)}
        runs["improved detector + original tracker"] = _original_tracks(paths, improved)
    tracker = CircleTracker()
    tracked = [tracker.update(found) for found in improved]
    runs["improved"] = (improved, [[item.circle_id for item in frame] for frame in tracked])

    result = {}
    for name, (found, ids) in runs.items():
        result[name] = TrackScore()
        result[name].add(truth, found, ids)
    return scenario, result


def _corner_hits(truth: list, points: list) -> int:
    return sum(any(math.dist(c, p) <= CORNER_TOLERANCE for p in points) for c in truth)


def run_rectangle(job: tuple[str, int]) -> dict[str, dict[str, int]]:
    """Original peak picking and corners against the improved search.

    Both use the same edges and the same new Hough transform, because the
    transform in the 2024 script was third-party material and is not included.
    """
    split, index = job
    cv2.setNumThreads(1)
    scene = make_rectangles(split, index)
    corners = [corner for rectangle in scene.rectangles for corner in rectangle]
    config = RectangleConfig()
    space = hough_transform(find_edges(scene.image, config))
    votes = max(int(config.min_votes_fraction * min(scene.image.shape[:2])), 15)
    peaks = high_accumulator(space.votes, num_peaks=config.max_lines, threshold=votes)
    old_points = find_perpendicular_intersections(peaks, space.thetas, space.rhos)

    found = detect_rectangles(scene.image, config)
    new_points = [corner for rectangle in found for corner in rectangle.corners]
    complete = sum(
        any(_corner_hits(t, list(f.corners)) == 4 for f in found) for t in scene.rectangles
    )
    result = {}
    for name, points in (("original", old_points), ("improved", new_points)):
        result[name] = {
            "true_corners": len(corners),
            "corners_found": _corner_hits(corners, points),
            "points_reported": len(points),
            "wrong_points": sum(
                all(math.dist(c, p) > CORNER_TOLERANCE for c in corners) for p in points
            ),
        }
    result["improved"] |= {
        "true_rectangles": len(scene.rectangles),
        "rectangles_found": complete,
        "rectangles_reported": len(found),
    }
    return result


def _timing(split: str, repeats: int) -> dict:
    cv2.setNumThreads(1)
    old, new, dfs, fast = [], [], [], []
    from cvtoolkit.components import label_components

    with tempfile.TemporaryDirectory() as folder:
        for index in range(repeats):
            scene = make_image(split, "standard", index)
            path = str(Path(folder) / f"{index}.png")
            cv2.imwrite(path, scene.image)
            for function, times in ((detect_colored_circles, old), (detect_circles, new)):
                start = time.perf_counter()
                function(path)
                times.append(1000 * (time.perf_counter() - start))
            if index < 3:
                mask = np.where(cv2.cvtColor(scene.image, cv2.COLOR_BGR2GRAY) < 120, 255, 0)
                for method, times in (("dfs", dfs), ("opencv", fast)):
                    start = time.perf_counter()
                    label_components(mask, 1, method)
                    times.append(1000 * (time.perf_counter() - start))
    return {
        "image_size": "1280x720",
        "images": repeats,
        "original_median_ms": round(statistics.median(old), 1),
        "improved_median_ms": round(statistics.median(new), 1),
        "components_dfs_median_ms": round(statistics.median(dfs), 1),
        "components_opencv_median_ms": round(statistics.median(fast), 1),
    }


def run(split: str, images: int, sequences: int, rectangles: int, workers: int) -> dict:
    image_jobs = [(split, name, i) for name in (*CATEGORIES, *STRESS) for i in range(images)]
    sequence_jobs = [(split, name, i) for name in SCENARIOS for i in range(sequences)]
    rectangle_jobs = [(split, i) for i in range(rectangles)]

    stills = {
        name: {"original": DetectionScore(), "improved": DetectionScore()}
        for name in (*CATEGORIES, *STRESS)
    }
    tracks: dict[str, dict[str, TrackScore]] = {name: {} for name in SCENARIOS}
    corners: dict[str, dict[str, int]] = {"original": {}, "improved": {}}
    with ProcessPoolExecutor(workers) as pool:
        # Submit everything at once so that all workers stay busy.
        sequence_results = pool.map(run_sequence, sequence_jobs)
        image_results = pool.map(run_image, image_jobs, chunksize=4)
        rectangle_results = pool.map(run_rectangle, rectangle_jobs, chunksize=2)
        for category, scores in image_results:
            for version, score in scores.items():
                stills[category][version].merge(score)
        for scenario, scores in sequence_results:
            for version, score in scores.items():
                total = tracks[scenario].setdefault(version, TrackScore())
                for name, value in vars(score).items():
                    setattr(total, name, getattr(total, name) + value)
        for scores in rectangle_results:
            for version, counts in scores.items():
                for name, value in counts.items():
                    corners[version][name] = corners[version].get(name, 0) + value

    overall = {"original": DetectionScore(), "improved": DetectionScore()}
    for name in CATEGORIES:  # stress conditions are reported separately
        for version, score in stills[name].items():
            overall[version].merge(score)
    all_tracks: dict[str, TrackScore] = {}
    for scores in tracks.values():
        for version, score in scores.items():
            total = all_tracks.setdefault(version, TrackScore())
            for name, value in vars(score).items():
                setattr(total, name, getattr(total, name) + value)

    return {
        "split": split,
        "images_per_category": images,
        "sequences_per_scenario": sequences,
        "frames_per_sequence": 20,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "system": platform.system(),
        },
        "detection": {
            "overall": {v: s.summary() for v, s in overall.items()},
            "confusion": {v: s.confusion_table() for v, s in overall.items()},
            "by_category": {
                name: {v: s.summary() for v, s in stills[name].items()} for name in CATEGORIES
            },
            "stress": {name: {v: s.summary() for v, s in stills[name].items()} for name in STRESS},
        },
        "tracking": {
            "overall": {v: s.summary() for v, s in all_tracks.items()},
            "by_scenario": {
                name: {v: s.summary() for v, s in scores.items()} for name, scores in tracks.items()
            },
        },
        "rectangles": {"images": rectangles, **corners},
    }


def report(result: dict) -> str:
    """The result as Markdown tables."""

    def show(value) -> str:
        return (
            "–" if value is None else (f"{value:.3f}" if isinstance(value, float) else str(value))
        )

    lines = [f"Split: `{result['split']}`", "", "### Circle detection", ""]
    lines += [
        "| Condition | Version | Precision | Recall | F1 | Colour | Centre error (px) | Radius error (px) |"
    ]
    lines += ["|---|---|---|---|---|---|---|---|"]
    keys = [
        "precision",
        "recall",
        "f1",
        "colour_accuracy",
        "mean_centre_error_px",
        "mean_radius_error_px",
    ]
    rows = {**result["detection"]["by_category"], "**all**": result["detection"]["overall"]}
    rows |= {f"stress: {name}": v for name, v in result["detection"]["stress"].items()}
    for name, versions in rows.items():
        for version, scores in versions.items():
            cells = " | ".join(show(scores[key]) for key in keys)
            lines.append(f"| {name} | {version} | {cells} |")
    lines += ["", "### Tracking", ""]
    lines += [
        "| Scenario | Version | Circles | Numbers used | Switches | Misses | False | MOTA | IDF1 |"
    ]
    lines += ["|---|---|---|---|---|---|---|---|---|"]
    rows = {**result["tracking"]["by_scenario"], "**all**": result["tracking"]["overall"]}
    for name, versions in rows.items():
        for version, scores in versions.items():
            cells = " | ".join(show(value) for value in scores.values())
            lines.append(f"| {name} | {version} | {cells} |")
    lines += [
        "",
        "### Rectangles",
        "",
        "```json",
        json.dumps(result["rectangles"], indent=1),
        "```",
    ]
    if "timing" in result:
        lines += ["", "### Speed", "", "```json", json.dumps(result["timing"], indent=1), "```"]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("dev", "eval", "final"), default="final")
    parser.add_argument("--images", type=int, default=12, help="images per condition")
    parser.add_argument("--sequences", type=int, default=3, help="sequences per scenario")
    parser.add_argument("--rectangles", type=int, default=24)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-timing", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results"))
    arguments = parser.parse_args()

    result = run(
        arguments.split,
        arguments.images,
        arguments.sequences,
        arguments.rectangles,
        arguments.workers,
    )
    if not arguments.no_timing:
        result["timing"] = _timing(arguments.split, 12)
    arguments.output.mkdir(parents=True, exist_ok=True)
    text = report(result)
    (arguments.output / f"{arguments.split}.json").write_text(
        json.dumps(result, indent=1) + "\n", encoding="utf-8"
    )
    (arguments.output / f"{arguments.split}.md").write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
