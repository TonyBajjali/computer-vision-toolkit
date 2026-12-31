"""Command line: detect, track, rectangles, generate, config."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .circles import detect_circles
from .config import ToolkitConfig
from .draw import draw_circles, draw_rectangles, draw_tracks
from .errors import ToolkitError
from .imageio import list_images, read_image, write_image
from .rectangles import detect_rectangles
from .synthetic import SPLITS, export_dataset
from .tracking import CircleTracker


def _config(arguments: argparse.Namespace) -> ToolkitConfig:
    return ToolkitConfig.load(arguments.config) if arguments.config else ToolkitConfig()


def _print_json(data: object) -> None:
    print(json.dumps(data, indent=2))


def _detect(arguments: argparse.Namespace) -> None:
    image = read_image(arguments.image)
    circles = detect_circles(image, _config(arguments).detector)
    if arguments.output:
        write_image(arguments.output, draw_circles(image, circles))
    _print_json([circle.to_dict() for circle in circles])


def _track(arguments: argparse.Namespace) -> None:
    config = _config(arguments)
    tracker = CircleTracker(config.tracker)
    rows = []
    for path in list_images(arguments.folder):
        image = read_image(path)
        tracked = tracker.update(detect_circles(image, config.detector))
        rows += [item.to_row() for item in tracked]
        if arguments.output:
            write_image(Path(arguments.output) / f"{path.stem}.png", draw_tracks(image, tracked))
    _print_json({"table": rows})


def _rectangles(arguments: argparse.Namespace) -> None:
    image = read_image(arguments.image)
    found = detect_rectangles(image, _config(arguments).rectangles)
    if arguments.output:
        write_image(arguments.output, draw_rectangles(image, found))
    _print_json(
        [
            {
                "corners": [[round(x, 2), round(y, 2)] for x, y in item.corners],
                "edge_support": item.support,
            }
            for item in found
        ]
    )


def _generate(arguments: argparse.Namespace) -> None:
    count = export_dataset(arguments.folder, arguments.split, arguments.images, arguments.sequences)
    _print_json({"split": arguments.split, "images_written": count})


def _show_config(arguments: argparse.Namespace) -> None:
    print(_config(arguments).to_json())


def _count(text: str) -> int:
    value = int(text)
    if not 0 <= value <= 1000:
        raise argparse.ArgumentTypeError("must be between 0 and 1000")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cvtoolkit", description="Classical computer vision toolkit"
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, text: str, action) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=text, description=text)
        command.set_defaults(action=action)
        if name != "generate":
            command.add_argument("--config", help="JSON settings file")
        return command

    detect = add("detect", "Find coloured circles in one image", _detect)
    detect.add_argument("image")
    detect.add_argument("--output", help="write an annotated image")
    track = add("track", "Follow circles through a folder of frames", _track)
    track.add_argument("folder", help="frames, in file-name order")
    track.add_argument("--output", help="folder for annotated frames")
    rectangles = add("rectangles", "Find rectangles in one image", _rectangles)
    rectangles.add_argument("image")
    rectangles.add_argument("--output", help="write an annotated image")
    generate = add("generate", "Write the synthetic data set to disk", _generate)
    generate.add_argument("folder")
    generate.add_argument("--split", choices=sorted(SPLITS), default="dev")
    generate.add_argument("--images", type=_count, default=2, help="images per condition")
    generate.add_argument("--sequences", type=_count, default=1, help="sequences per scenario")
    add("config", "Print the settings in use", _show_config)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        arguments.action(arguments)
    except (ToolkitError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
