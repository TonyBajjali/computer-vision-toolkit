# Benchmark

## Method

- **Data.** Every image is generated from a fixed seed with exact ground truth
  (`src/cvtoolkit/synthetic.py`). No photographs are used.
- **Same input.** Original and improved version receive the same images.
- **Matching.** Found and true circles are paired one to one when the discs overlap by at
  least half (intersection over union ≥ 0.5). Circles that are more than half hidden are not scored.
- **Colour and position** are judged only for matched circles: 527 for the original, 755 for
  the improved version. Missed circles do not lower these values, and the two sets differ.
- **Tracking.** MOTA counts misses, false circles and identity switches. IDF1 measures how
  long each circle keeps the same number.
- **Speed.** One image at a time in one process, after the accuracy runs.

### Rectangles

- **What is compared.** The original side runs the unchanged 2024 functions for peak picking and
  corner finding. Both sides share the same edges and the same newly written Hough transform,
  because the transform in the 2024 script is not included. The result is therefore not a test
  of the complete 2024 script.
- **Corners.** A true corner is found if at least one reported point lies within 5 pixels.
- **Duplicates.** A true corner counts once, however many points lie near it. Extra points near a
  true corner are neither rewarded nor counted as wrong. A point is wrong only if no true corner lies
  within 5 pixels. The original reported 686 points: 141 wrong ones and 545 near 90 corners, about
  six for each. The improved version returns whole rectangles, so it reports each corner once.

## Data sets

All three sets come from **the same generator** with different random seeds. New seeds give new
images, not a new kind of data.

| Set | Seed | Role | Status |
|---|---|---|---|
| `dev` | 11 | Development and tuning | Seen during development |
| `eval` | 29 | Round 1 test | Previously evaluated: its faults were fixed afterwards, so it is not independent |
| `final` | 53 | Round 2 test | Generated and run for the first time after the algorithms were frozen |

`final` adds two background textures (weave, stains) and three shapes (pentagon, half disc,
cross with rounded arms) that the other two sets do not contain.

**Correction.** An earlier version of this page said that these three shapes appeared nowhere else.
That was wrong. Pentagons and half discs were also in the unit tests, which were extended shortly
before the final run. The detector passed those tests at once and was not changed because of them,
but it had met these shapes. Only the rounded cross was an unseen shape category, and it is the
one that fails.

**Round 1** showed real faults: false circles on rounded shapes and on blotchy paper, rings
reported as circles, and tilted discs always missed. They were fixed before round 2.

**Round 2** ran once for the published result. Nothing was tuned afterwards. The README quotes
only this round. These images have now been examined, so they cannot serve as an unseen test again.

## Main test: 192 images

16 conditions with 12 images each, 756 scored circles.

| | Precision | Recall | F1 | Colour |
|---|---|---|---|---|
| Original, round 1 | 0.791 | 0.709 | 0.748 | 0.445 |
| Improved, round 1 | 0.924 | 1.000 | 0.960 | 0.969 |
| Original, round 2 | 0.795 | 0.697 | 0.743 | 0.490 |
| Improved, round 2 | 0.895 | 0.999 | 0.944 | 0.966 |

**Rounded crosses.** In the conditions `distractors`, `no_circles`, `mixed` and
`background_texture`, 88 of the 89 false circles of the improved version sit on the rounded arms of
25 crosses. The original made 6 there. None sit on the other eight shapes.

**Images without circles.** The condition `no_circles` has 12 images that contain only other shapes.
Both versions report 36 false circles in them. Recall is undefined there and precision is 0 for
both, so the condition is left out of the chart in the README. It is included in the totals.

## Stress test: 96 further images

8 conditions with 12 images each, 374 scored circles. They are **not** part of the numbers above.

| Round 2 | True positives | False positives | Misses | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Original | 222 | 48 | 152 | 0.822 | 0.594 | 0.689 |
| Improved | 324 | 12 | 50 | 0.964 | 0.866 | 0.913 |

- **Shadows are a regression.** The mean centre error is 16.1 pixels, against 2.4 for the original.
- Rings and tilted discs were fixed after round 1, so for them round 2 only confirms the fix.
- In `other_colours` the right answer is "unknown", because those colours are not in the list.

## Limits of this benchmark

- Generated scenes are simpler than photographs: even discs, simple light, no lens errors.
  These results say nothing certain about real photographs.
- One generator made all three data sets, so shared simplifications affect all of them.
- The same author and AI assistant designed both the detector and the data. Nobody else has
  validated the results.
- Twelve images per condition give rough numbers. Small differences mean little.
- Times depend on the computer.

## Repeat it

```bash
python benchmarks/run_benchmark.py --split final --workers 4
```

Raw results: `benchmarks/results/final.json` and `benchmarks/results/round1/`.

## Full results of round 2

### Circle detection

| Condition | Version | Precision | Recall | F1 | Colour | Centre error (px) | Radius error (px) |
|---|---|---|---|---|---|---|---|
| standard | original | 1.000 | 1.000 | 1.000 | 0.603 | 0.512 | 0.303 |
| standard | improved | 1.000 | 1.000 | 1.000 | 1.000 | 0.029 | 0.101 |
| small | original | – | 0.000 | 0.000 | – | – | – |
| small | improved | 1.000 | 1.000 | 1.000 | 1.000 | 0.043 | 0.124 |
| large | original | – | 0.000 | 0.000 | – | – | – |
| large | improved | 1.000 | 1.000 | 1.000 | 1.000 | 0.020 | 0.117 |
| bright | original | 1.000 | 0.906 | 0.950 | 0.417 | 0.556 | 0.591 |
| bright | improved | 1.000 | 1.000 | 1.000 | 1.000 | 0.025 | 0.225 |
| dark | original | 1.000 | 0.852 | 0.920 | 0.326 | 0.459 | 1.121 |
| dark | improved | 1.000 | 1.000 | 1.000 | 1.000 | 0.026 | 0.091 |
| low_contrast | original | 1.000 | 0.160 | 0.276 | 0.000 | 0.675 | 1.805 |
| low_contrast | improved | 1.000 | 1.000 | 1.000 | 0.740 | 0.028 | 0.079 |
| tinted_light | original | 1.000 | 1.000 | 1.000 | 0.574 | 0.598 | 0.472 |
| tinted_light | improved | 1.000 | 1.000 | 1.000 | 0.944 | 0.030 | 0.124 |
| colour_range | original | 1.000 | 0.947 | 0.973 | 0.296 | 0.504 | 0.484 |
| colour_range | improved | 1.000 | 1.000 | 1.000 | 0.982 | 0.027 | 0.107 |
| background_colour | original | 1.000 | 0.917 | 0.957 | 0.614 | 0.616 | 0.407 |
| background_colour | improved | 1.000 | 1.000 | 1.000 | 1.000 | 0.025 | 0.126 |
| background_texture | original | 1.000 | 1.000 | 1.000 | 0.596 | 0.599 | 0.450 |
| background_texture | improved | 1.000 | 0.982 | 0.991 | 0.946 | 0.157 | 0.117 |
| noise_blur | original | 1.000 | 1.000 | 1.000 | 0.600 | 0.674 | 1.067 |
| noise_blur | improved | 1.000 | 1.000 | 1.000 | 1.000 | 0.072 | 0.184 |
| occlusion | original | 1.000 | 0.936 | 0.967 | 0.568 | 1.126 | 0.478 |
| occlusion | improved | 1.000 | 1.000 | 1.000 | 0.957 | 0.032 | 0.121 |
| overlap | original | 0.654 | 0.304 | 0.415 | 0.471 | 1.150 | 0.706 |
| overlap | improved | 1.000 | 1.000 | 1.000 | 0.982 | 0.041 | 0.107 |
| distractors | original | 0.348 | 1.000 | 0.517 | 0.478 | 0.495 | 0.290 |
| distractors | improved | 0.489 | 1.000 | 0.657 | 0.957 | 0.030 | 0.107 |
| no_circles | original | 0.000 | – | 0.000 | – | – | – |
| no_circles | improved | 0.000 | – | 0.000 | – | – | – |
| mixed | original | 0.333 | 0.500 | 0.400 | 0.250 | 0.840 | 1.399 |
| mixed | improved | 0.623 | 1.000 | 0.768 | 0.958 | 0.095 | 0.156 |
| **all** | original | 0.795 | 0.697 | 0.743 | 0.490 | 0.641 | 0.633 |
| **all** | improved | 0.895 | 0.999 | 0.944 | 0.966 | 0.047 | 0.126 |
| stress: shadow | original | 1.000 | 1.000 | 1.000 | 0.660 | 2.441 | 2.114 |
| stress: shadow | improved | 1.000 | 0.960 | 0.980 | 0.979 | 16.100 | 14.800 |
| stress: glare | original | 1.000 | 1.000 | 1.000 | 0.736 | 0.776 | 0.562 |
| stress: glare | improved | 1.000 | 1.000 | 1.000 | 1.000 | 0.026 | 0.086 |
| stress: tilted | original | 1.000 | 0.967 | 0.983 | 0.621 | 2.829 | 0.563 |
| stress: tilted | improved | 1.000 | 1.000 | 1.000 | 0.983 | 0.035 | 2.290 |
| stress: tiny | original | – | 0.000 | 0.000 | – | – | – |
| stress: tiny | improved | 1.000 | 0.621 | 0.766 | 0.951 | 0.080 | 0.882 |
| stress: faint | original | – | 0.000 | 0.000 | – | – | – |
| stress: faint | improved | 1.000 | 0.521 | 0.685 | 0.400 | 0.117 | 0.083 |
| stress: rings | original | 1.000 | 1.000 | 1.000 | 0.682 | 0.613 | 0.445 |
| stress: rings | improved | 1.000 | 1.000 | 1.000 | 1.000 | 0.026 | 0.103 |
| stress: octagons | original | 0.314 | 1.000 | 0.478 | 0.591 | 0.462 | 0.438 |
| stress: octagons | improved | 0.647 | 1.000 | 0.786 | 1.000 | 0.028 | 0.105 |
| stress: other_colours | original | 1.000 | 0.321 | 0.486 | 0.824 | 0.593 | 0.598 |
| stress: other_colours | improved | 1.000 | 1.000 | 1.000 | 0.698 | 0.028 | 0.089 |

### Tracking

| Scenario | Version | Circles | Numbers used | Switches | Misses | False | MOTA | IDF1 |
|---|---|---|---|---|---|---|---|---|
| still_jitter | original | 13 | 13 | 0 | 0 | 0 | 1.000 | 1.000 |
| still_jitter | improved detector + original tracker | 13 | 13 | 0 | 0 | 0 | 1.000 | 1.000 |
| still_jitter | improved | 13 | 13 | 0 | 0 | 0 | 1.000 | 1.000 |
| slow | original | 11 | 14 | 2 | 21 | 6 | 0.868 | 0.922 |
| slow | improved detector + original tracker | 11 | 11 | 0 | 0 | 0 | 1.000 | 1.000 |
| slow | improved | 11 | 11 | 0 | 0 | 0 | 1.000 | 1.000 |
| fast | original | 12 | 212 | 208 | 16 | 1 | 0.055 | 0.069 |
| fast | improved detector + original tracker | 12 | 222 | 221 | 2 | 0 | 0.063 | 0.072 |
| fast | improved | 12 | 13 | 1 | 2 | 0 | 0.987 | 0.992 |
| crossing | original | 12 | 189 | 175 | 51 | 18 | -0.025 | 0.054 |
| crossing | improved detector + original tracker | 12 | 230 | 218 | 8 | 0 | 0.050 | 0.051 |
| crossing | improved | 12 | 12 | 0 | 8 | 0 | 0.966 | 0.983 |
| hidden | original | 12 | 20 | 8 | 2 | 0 | 0.937 | 0.848 |
| hidden | improved detector + original tracker | 12 | 29 | 6 | 0 | 0 | 0.962 | 0.855 |
| hidden | improved | 12 | 12 | 0 | 0 | 0 | 1.000 | 1.000 |
| lighting_change | original | 13 | 13 | 0 | 19 | 0 | 0.927 | 0.962 |
| lighting_change | improved detector + original tracker | 13 | 13 | 0 | 0 | 0 | 1.000 | 1.000 |
| lighting_change | improved | 13 | 13 | 0 | 0 | 0 | 1.000 | 1.000 |
| enter_leave | original | 12 | 199 | 183 | 0 | 0 | 0.062 | 0.062 |
| enter_leave | improved detector + original tracker | 12 | 194 | 182 | 1 | 0 | 0.062 | 0.062 |
| enter_leave | improved | 12 | 12 | 0 | 1 | 0 | 0.995 | 0.997 |
| **all** | original | 85 | 660 | 576 | 109 | 25 | 0.548 | 0.570 |
| **all** | improved detector + original tracker | 85 | 712 | 627 | 11 | 0 | 0.594 | 0.586 |
| **all** | improved | 85 | 86 | 1 | 11 | 0 | 0.992 | 0.996 |

### Rectangles

```json
{
 "images": 24,
 "original": {
  "true_corners": 180,
  "corners_found": 90,
  "points_reported": 686,
  "wrong_points": 141
 },
 "improved": {
  "true_corners": 180,
  "corners_found": 172,
  "points_reported": 172,
  "wrong_points": 0,
  "true_rectangles": 45,
  "rectangles_found": 43,
  "rectangles_reported": 43
 }
}
```

### Speed

```json
{
 "image_size": "1280x720",
 "images": 12,
 "original_median_ms": 201.3,
 "improved_median_ms": 110.0,
 "components_dfs_median_ms": 338.3,
 "components_opencv_median_ms": 8.7
}
```
