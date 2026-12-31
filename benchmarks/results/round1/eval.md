Split: `eval`

### Circle detection

| Condition | Version | Precision | Recall | F1 | Colour | Centre error (px) | Radius error (px) |
|---|---|---|---|---|---|---|---|
| standard | original | 1.000 | 1.000 | 1.000 | 0.618 | 0.532 | 0.421 |
| standard | improved | 1.000 | 1.000 | 1.000 | 1.000 | 0.023 | 0.104 |
| small | original | – | 0.000 | 0.000 | – | – | – |
| small | improved | 1.000 | 1.000 | 1.000 | 1.000 | 0.037 | 0.129 |
| large | original | – | 0.000 | 0.000 | – | – | – |
| large | improved | 1.000 | 1.000 | 1.000 | 1.000 | 0.017 | 0.113 |
| bright | original | 1.000 | 0.894 | 0.944 | 0.357 | 0.452 | 0.596 |
| bright | improved | 1.000 | 1.000 | 1.000 | 1.000 | 0.021 | 0.215 |
| dark | original | 1.000 | 0.966 | 0.983 | 0.158 | 0.892 | 1.542 |
| dark | improved | 1.000 | 1.000 | 1.000 | 1.000 | 0.022 | 0.103 |
| low_contrast | original | 1.000 | 0.275 | 0.431 | 0.000 | 0.565 | 1.518 |
| low_contrast | improved | 1.000 | 1.000 | 1.000 | 0.784 | 0.029 | 0.071 |
| tinted_light | original | 1.000 | 0.982 | 0.991 | 0.418 | 0.690 | 0.435 |
| tinted_light | improved | 1.000 | 1.000 | 1.000 | 0.893 | 0.033 | 0.111 |
| colour_range | original | 1.000 | 0.966 | 0.983 | 0.333 | 0.552 | 0.450 |
| colour_range | improved | 1.000 | 1.000 | 1.000 | 0.983 | 0.026 | 0.121 |
| background_colour | original | 1.000 | 0.885 | 0.939 | 0.609 | 0.572 | 0.363 |
| background_colour | improved | 1.000 | 1.000 | 1.000 | 1.000 | 0.027 | 0.111 |
| background_texture | original | 1.000 | 1.000 | 1.000 | 0.623 | 0.543 | 0.370 |
| background_texture | improved | 0.757 | 1.000 | 0.862 | 1.000 | 0.136 | 0.123 |
| noise_blur | original | 1.000 | 1.000 | 1.000 | 0.420 | 0.705 | 1.155 |
| noise_blur | improved | 1.000 | 1.000 | 1.000 | 1.000 | 0.070 | 0.175 |
| occlusion | original | 1.000 | 0.926 | 0.962 | 0.620 | 0.958 | 0.486 |
| occlusion | improved | 1.000 | 1.000 | 1.000 | 1.000 | 0.038 | 0.115 |
| overlap | original | 0.762 | 0.258 | 0.386 | 0.562 | 1.399 | 1.215 |
| overlap | improved | 1.000 | 1.000 | 1.000 | 0.935 | 0.047 | 0.105 |
| distractors | original | 0.343 | 1.000 | 0.511 | 0.696 | 0.591 | 0.323 |
| distractors | improved | 0.639 | 1.000 | 0.780 | 1.000 | 0.023 | 0.113 |
| no_circles | original | 0.000 | – | 0.000 | – | – | – |
| no_circles | improved | 0.000 | – | 0.000 | – | – | – |
| mixed | original | 0.324 | 0.500 | 0.393 | 0.130 | 1.033 | 1.883 |
| mixed | improved | 0.697 | 1.000 | 0.821 | 0.957 | 0.163 | 0.164 |
| **all** | original | 0.791 | 0.709 | 0.748 | 0.445 | 0.692 | 0.731 |
| **all** | improved | 0.924 | 1.000 | 0.960 | 0.969 | 0.048 | 0.124 |
| stress: shadow | original | 1.000 | 1.000 | 1.000 | 0.650 | 3.739 | 3.428 |
| stress: shadow | improved | 1.000 | 0.900 | 0.947 | 0.963 | 24.602 | 1.889 |
| stress: glare | original | 1.000 | 1.000 | 1.000 | 0.648 | 0.578 | 0.470 |
| stress: glare | improved | 1.000 | 1.000 | 1.000 | 1.000 | 0.026 | 0.088 |
| stress: tilted | original | 1.000 | 0.982 | 0.991 | 0.636 | 2.987 | 0.646 |
| stress: tilted | improved | – | 0.000 | 0.000 | – | – | – |
| stress: tiny | original | – | 0.000 | 0.000 | – | – | – |
| stress: tiny | improved | 1.000 | 0.514 | 0.679 | 1.000 | 0.086 | 0.848 |
| stress: faint | original | – | 0.000 | 0.000 | – | – | – |
| stress: faint | improved | 1.000 | 0.415 | 0.587 | 0.318 | 0.042 | 0.094 |
| stress: rings | original | 1.000 | 1.000 | 1.000 | 0.680 | 0.449 | 0.470 |
| stress: rings | improved | 0.316 | 1.000 | 0.481 | 1.000 | 0.023 | 0.105 |
| stress: other_colours | original | 1.000 | 0.314 | 0.478 | 0.688 | 0.747 | 0.394 |
| stress: other_colours | improved | 1.000 | 1.000 | 1.000 | 0.725 | 0.027 | 0.089 |

### Tracking

| Scenario | Version | Circles | Numbers used | Switches | Misses | False | MOTA | IDF1 |
|---|---|---|---|---|---|---|---|---|
| still_jitter | original | 14 | 14 | 0 | 0 | 0 | 1.000 | 1.000 |
| still_jitter | improved detector + original tracker | 14 | 14 | 0 | 0 | 0 | 1.000 | 1.000 |
| still_jitter | improved | 14 | 14 | 0 | 0 | 0 | 1.000 | 1.000 |
| slow | original | 12 | 17 | 4 | 35 | 1 | 0.833 | 0.870 |
| slow | improved detector + original tracker | 12 | 12 | 0 | 0 | 0 | 1.000 | 1.000 |
| slow | improved | 12 | 12 | 0 | 0 | 0 | 1.000 | 1.000 |
| fast | original | 12 | 226 | 214 | 10 | 0 | 0.055 | 0.060 |
| fast | improved detector + original tracker | 12 | 230 | 218 | 6 | 0 | 0.055 | 0.060 |
| fast | improved | 12 | 13 | 1 | 6 | 0 | 0.970 | 0.966 |
| crossing | original | 12 | 181 | 167 | 60 | 24 | -0.055 | 0.050 |
| crossing | improved detector + original tracker | 12 | 236 | 224 | 2 | 0 | 0.050 | 0.051 |
| crossing | improved | 12 | 12 | 0 | 2 | 0 | 0.992 | 0.996 |
| hidden | original | 11 | 20 | 9 | 1 | 0 | 0.931 | 0.837 |
| hidden | improved detector + original tracker | 11 | 25 | 8 | 0 | 0 | 0.945 | 0.855 |
| hidden | improved | 11 | 11 | 0 | 0 | 0 | 1.000 | 1.000 |
| lighting_change | original | 9 | 9 | 0 | 3 | 0 | 0.983 | 0.992 |
| lighting_change | improved detector + original tracker | 9 | 9 | 0 | 0 | 0 | 1.000 | 1.000 |
| lighting_change | improved | 9 | 9 | 0 | 0 | 0 | 1.000 | 1.000 |
| enter_leave | original | 13 | 201 | 186 | 10 | 0 | 0.062 | 0.064 |
| enter_leave | improved detector + original tracker | 13 | 205 | 192 | 4 | 0 | 0.062 | 0.063 |
| enter_leave | improved | 13 | 13 | 0 | 4 | 0 | 0.981 | 0.990 |
| **all** | original | 83 | 668 | 580 | 119 | 25 | 0.526 | 0.547 |
| **all** | improved detector + original tracker | 83 | 731 | 642 | 12 | 0 | 0.572 | 0.567 |
| **all** | improved | 83 | 84 | 1 | 12 | 0 | 0.991 | 0.993 |

### Rectangles

```json
{
 "images": 24,
 "original": {
  "true_corners": 168,
  "corners_found": 98,
  "points_reported": 762,
  "wrong_points": 188
 },
 "improved": {
  "true_corners": 168,
  "corners_found": 160,
  "points_reported": 160,
  "wrong_points": 0,
  "true_rectangles": 42,
  "rectangles_found": 40,
  "rectangles_reported": 40
 }
}
```

### Speed

```json
{
 "image_size": "1280x720",
 "images": 12,
 "original_median_ms": 192.1,
 "improved_median_ms": 105.0,
 "components_dfs_median_ms": 275.2,
 "components_opencv_median_ms": 8.5
}
```
