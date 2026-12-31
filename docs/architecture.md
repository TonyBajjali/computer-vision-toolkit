# Architecture

```
image ─► background ─► components ─► circles ─► colour ─► tracking
                                        │
image ─► Canny edges ─► hough ─► rectangles
```

| Module | Responsibility |
|---|---|
| `config` | All settings as validated, immutable data classes; JSON loading |
| `imageio` | Reading and writing files, with size limits and clear errors |
| `background` | Background surface, foreground mask, noise measurement |
| `components` | Connected components: original depth-first search or OpenCV |
| `circles` | Shape tests, RANSAC for hidden outlines, radius refinement |
| `colour` | Pixel votes for a colour name |
| `tracking` | Numbers that stay with a circle across frames |
| `hough`, `rectangles` | Line voting, peaks, rectangle search |
| `synthetic` | Generated scenes with ground truth |
| `metrics` | Detection, colour and tracking scores |
| `draw`, `cli` | Annotated pictures and the command line |
| `original` | The 2024–2025 functions, unchanged, used as the baseline |

## Decisions

- **The original is kept, not hidden.** It lives in its own package and is run by the
  benchmark, so each improvement is measured against real code. Tests fail if its
  behaviour changes.
- **Functions first.** Detection has no state. Only the tracker is a class, because it
  has to remember earlier frames.
- **Settings are data.** The values a user may want to change are named and validated.
  A few geometric tolerances stay in the code, next to a comment. Unknown settings are
  errors, so a typing mistake cannot pass silently.
- **Repeatable results.** RANSAC uses a fixed seed: the same image gives the same answer.
- **Two dependencies.** NumPy and OpenCV. Pillow is only needed to rebuild the pictures.
- **Data as code.** Test images are generated from seeds, so no photographs are stored.
