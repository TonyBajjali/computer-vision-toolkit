Split: `final`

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
