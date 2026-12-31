# Algorithms

All methods are classical: no training and no neural network. Each section says
what the original did, what changed, and why.

## 1. Separating objects from the background

**Original.** Two fixed thresholds: grey level below 96, or saturation above 50
together with hue above 28. This fits one light and one background.

**Now.** The background is modelled as a smooth surface in Lab colour space, and
every pixel is compared with that surface. For each Lab channel:

```
B(x, y) = c0 + c1·x + c2·y + c3·x² + c4·x·y + c5·y²
```

1. Start from the most common colour (the fullest cell of a coarse Lab histogram).
2. Fit the six coefficients by least squares, using only pixels close to the
   current surface. Objects are outliers and drop out.
3. Repeat eight times with a narrowing limit.

A pixel is foreground when its Lab distance to the surface is above
`max(min_contrast, noise_factor × measured noise)`. The threshold therefore rises
in noisy images and falls in clean ones.

*Assumption:* the background covers more of the image than any single object colour.

## 2. Connected components

White pixels that touch are grouped. Two interchangeable methods exist:

- **Depth-first search**, the original 2024 code. It visits each pixel once and
  uses an explicit stack, so it cannot exceed Python's recursion limit.
  Time O(W·H).
- **OpenCV labelling**, the default, for speed.

Tests check that both return the same components.

## 3. Is it a circle?

**Original.** Component area divided by the area of the smallest enclosing circle
must exceed 0.45, and the radius must be between 46 and 103.7 pixels. A square has
the ratio 2/π ≈ 0.64, so squares were accepted.

**Now, complete outlines.** Fit an ellipse and measure how far the outline strays
from it. The standard deviation of the normalised radius must be at most 2 %.
An axis ratio down to 0.7 is accepted, because a disc seen at an angle becomes an
ellipse (a 45° tilt gives cos 45° ≈ 0.71).

The centre and radius come from a least-squares circle (Kåsa's method). The circle
equation is linear in `a`, `b` and `c`:

```
x² + y² = 2a·x + 2b·y + c        centre (a, b),  radius √(c + a² + b²)
```

**Now, partly hidden outlines (RANSAC).** For overlapping or covered circles:

1. Take three outline points from one stretch of the outline.
2. Compute the circle through them.
3. Score it by the share of its circumference that the outline supports.
4. Keep the best of 400 attempts, remove its points, and search again.

A candidate needs enough coverage *and* one long unbroken arc. The second rule
matters: a circle inside a hexagon touches many short stretches but never a long one.

**Edge check and radius.** Contrast is read along 72 rays. The radius is where the
contrast falls to one half (median over the rays). If the contrast fades slowly, the
candidate is a stain and is dropped.

## 4. Naming the colour

**Original.** Pixels of a 100 × 100 square vote through seven fixed HSV boxes. The
boxes had upper brightness limits, so bright circles became "unknown". Neutral dark
pixels fell into a "blue" box. One box used hue 200, although OpenCV's hue ends at 179.

**Now.**

1. Only pixels inside the circle vote.
2. Brightness is first scaled so that the background has a standard level. Dim light
   weakens the colours of an object and its background together.
3. A pixel with enough chroma votes by hue only. The red band wraps around: 165 → 179 → 0 → 15.
4. A dark pixel without enough chroma votes for black.
5. The winner needs 40 % of the votes, otherwise the answer is "unknown".

Hue values outside 0–179 are refused when the settings are loaded.

## 5. Tracking

**Original.** Each circle takes the first known number within 15 pixels. Fast
circles lose their number, and two circles can receive the same one.

**Now.**

1. Predict each circle's next position from its smoothed speed.
2. Compute a cost for every pair of circle and number inside a search radius that
   scales with the circle:

   ```
   cost = distance / search radius + relative size change + 0.5 if the colour differs
   ```

3. Accept the cheapest pairs first; every circle and number is used once.
4. Keep a number for ten frames while its circle is hidden.

This is greedy matching. An optimal assignment (Hungarian algorithm) can be better in
dense scenes, but with a handful of circles the simpler method is easier to follow.

## 6. Lines: Hough transform

A line is described by the length `rho` and direction `theta` of its normal:

```
rho = x·cos(theta) + y·sin(theta)
```

Every edge pixel votes for all `(rho, theta)` that pass through it. Pixels on one line
all vote for the same cell, so lines become peaks. The implementation computes `rho`
for all edge pixels at once and counts with `numpy.bincount`. Time is O(edges × angles).

**Peaks.** The original scans the table from top to bottom and takes the *first* cells
above a limit. Now the *strongest* cell is taken, its neighbourhood is cleared, and the
search repeats. The neighbourhood wraps, because `(rho, 0°)` and `(−rho, 180°)` are the
same line.

## 7. Rectangles

1. Find edges (OpenCV's Canny detector) and lines.
2. Refit each line to its edge pixels, which gives sub-pixel positions.
3. Combine two parallel lines with two parallel lines perpendicular to them.
4. Compute the four corners with the original intersection formula:

   ```
   x = (b₂·rho₁ − b₁·rho₂) / (a₁b₂ − a₂b₁)      a = cos(theta), b = sin(theta)
   y = (a₁·rho₂ − a₂·rho₁) / (a₁b₂ − a₂b₁)
   ```

5. Keep the rectangle only if edges run along at least 80 % of *every* side.
