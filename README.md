# Computer Vision Toolkit

Finds coloured circles in images, follows them from frame to frame, and detects rotated
rectangles. It uses classical computer vision only: Python, NumPy and OpenCV, with no
machine learning and no external services.

The project starts from algorithms I wrote in 2024 and 2025. That code is kept unchanged
and serves as the baseline, so every improvement is measured against it.

![The same four crossing circles: the original uses 67 numbers, the improved version 4](docs/images/tracking.gif)

## Results

All numbers come from generated images. None come from photographs, and nobody outside the
project has validated them. Both versions processed the same images.

**Main test: 192 images, 12 in each of 16 conditions, 756 circles**

| Measure | Original | Improved |
|---|---|---|
| Circles found (recall) | 0.697 | **0.999** |
| Reported circles that are real (precision) | 0.795 | **0.895** |
| F1 score | 0.743 | **0.944** |
| Correct colour name, matched circles only | 0.490 | **0.966** |
| Mean centre error, matched circles only | 0.64 px | **0.05 px** |
| False circles in the 12 images without any circle | 36 | 36 |

**Stress test: 96 further images, 374 circles, not included above**

| Measure | Original | Improved |
|---|---|---|
| Recall | 0.594 | **0.866** |
| Precision | 0.822 | **0.964** |

**Tracking, rectangles and speed**

| Measure | Original | Improved |
|---|---|---|
| Identity changes, 85 circles in 21 sequences | 576 | **1** |
| Tracking accuracy (MOTA) | 0.548 | **0.992** |
| Rectangle corners found, 180 in 24 images | 90 | **172** |
| Time per 1280 × 720 image (median) | 201 ms | **110 ms** |

![F1 score for each condition](docs/images/benchmark.svg)

**How to read these numbers**

- **Matched circles only.** Colour and position are judged only for circles that a version
  found: 527 for the original, 755 for the improved version. A missed circle does not lower them.
- **Test data.** The final images use a different random seed than the development images, but
  the same generator. Pentagons and half discs also appeared in unit tests before the final run.
  Crosses with rounded arms did not, and they are the shape that fails.
- **Rectangles.** The original side combines my original peak picking and corner calculation with
  the new Hough transform, which both versions share.
- **The original had a narrower goal:** one camera setup, circles of 46 to 104 pixels radius and
  movement of up to 15 pixels per frame. Several test conditions go beyond that on purpose.

Method, data sets and all tables: [docs/benchmark.md](docs/benchmark.md).

### Before and after

![Original and improved results on five scenes](docs/images/before_after.png)

### More examples

![Mixed conditions, tinted light, a partly covered circle, noise and blur](docs/images/examples.png)

### Where it still fails

![Four failure cases](docs/images/failures.png)

- **Crosses with rounded arms** are reported as several small circles: 88 false circles on
  25 crosses. The original made 6 there, so this is worse than before.
- **Images without circles** are not better overall: 36 false circles in 12 images for both
  versions. The original confuses many shapes, the improved version only crosses.
- **Soft shadows** become part of the circle and move its centre by about 16 pixels.
  The original is more exact here (2.4 pixels).
- **Faint and tiny circles** are often missed: about half of the very faint ones, and
  38 % of those with 4 to 9 pixels radius (the default lower limit is 8). The original
  finds none of them.
- **Colour names** cover red, green, blue and black. Orange is named red. Black in low
  contrast looks grey and becomes "unknown".

This is a study project. It is not production-ready, and its accuracy on photographs is unknown.

## Install

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install .
```

## Use

```bash
cvtoolkit generate data --split dev                       # make test images
cvtoolkit detect data/dev/standard_000.png --output found.png
cvtoolkit track my_frames --output tracked                # folder of frames, in name order
cvtoolkit rectangles photo.png --output rectangles.png
cvtoolkit config                                          # show all settings
```

**Input limits.** Files above 64 MB and images above 50 million pixels are refused. The pixel
limit is checked only after OpenCV has decoded the file, so it does not make unknown files safe.
Use images you trust. See [SECURITY.md](SECURITY.md).

Results are printed as JSON. In Python:

```python
from cvtoolkit import CircleTracker, detect_circles, read_image

tracker = CircleTracker()
for path in ["frame1.png", "frame2.png"]:
    for item in tracker.update(detect_circles(read_image(path))):
        print(item.circle_id, item.colour, item.circle.x, item.circle.y)
```

Sizes, thresholds, colour bands and tracking limits can be changed in a JSON file.
[config.example.json](config.example.json) adds orange and yellow:

```bash
cvtoolkit detect photo.png --config config.example.json
```

## How it works

1. **Background.** A smooth surface is fitted to the background in Lab colour space.
   Whatever differs clearly from it is foreground.
2. **Components.** Touching pixels are grouped, with my own depth-first search or with
   OpenCV's faster routine.
3. **Shape.** Complete outlines are compared with an ellipse. Partly hidden circles are
   found with RANSAC.
4. **Colour.** The pixels inside a circle vote by hue, after the brightness is adjusted.
5. **Tracking.** Position is predicted from speed, and circles are matched to numbers by
   distance, size and colour.
6. **Rectangles.** A Hough transform finds lines. Two pairs of parallel lines at right
   angles form a rectangle if real edges run along all four sides.

The mathematics is in [docs/algorithms.md](docs/algorithms.md), the structure in
[docs/architecture.md](docs/architecture.md).

## Tests and benchmark

```bash
pip install -e ".[dev]"
pytest --cov
python benchmarks/run_benchmark.py --split final     # about 3 minutes
python scripts/make_figures.py                       # rebuild the pictures
```

## Who did what

- **I (Tony Bajjali)** wrote the original algorithms in 2024 and 2025, alone and without AI:
  circle detection, colour voting, tracking, connected components, Hough peak picking and
  the corner calculation. They are in [src/cvtoolkit/original](src/cvtoolkit/original).
- **The improved version**, its tests, benchmark and documentation were made in
  December 2026 with Claude, an AI assistant by Anthropic, under my direction.

Details, including third-party code that was left out: [ATTRIBUTION.md](ATTRIBUTION.md).
Security and privacy: [SECURITY.md](SECURITY.md).

## Licence

No open-source licence has been granted. All rights reserved.
