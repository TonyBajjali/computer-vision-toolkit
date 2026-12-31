"""Original 2025 coloured-circle detector and tracker by Tony Bajjali.

The functions below are kept exactly as written in 2025, including their known
defects, so that the improved version can be measured against them. Only the
file header and the demo ``main()`` were removed. Do not "fix" this file:
the benchmark depends on it.
"""

import math

import cv2
import numpy as np


def classify_color(region):
    """
    Classify the approximate color from a BGR pixel.
    Convert to HSV, then do a very simple check.
    """
    hsv_image = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)

    lower_red1 = np.array([170, 120, 50])
    upper_red1 = np.array([180, 255, 255])

    lower_red2 = np.array([0, 100, 35])
    upper_red2 = np.array([20, 255, 255])

    lower_red3 = np.array([0, 61, 75])
    upper_red3 = np.array([48, 121, 155])

    lower_red4 = np.array([170, 75, 90])
    upper_red4 = np.array([200, 110, 125])

    lower_blue1 = np.array([80, 6, 55])
    upper_blue1 = np.array([136, 135, 155])

    lower_blue2 = np.array([0, 0, 43])
    upper_blue2 = np.array([177, 46, 123])

    lower_green1 = np.array([36, 24, 68])
    upper_green1 = np.array([80, 99, 151])

    maskR1 = cv2.inRange(hsv_image, lower_red1, upper_red1)
    maskR2 = cv2.inRange(hsv_image, lower_red2, upper_red2)
    maskR3 = cv2.inRange(hsv_image, lower_red3, upper_red3)
    maskR4 = cv2.inRange(hsv_image, lower_red4, upper_red4)

    maskB1 = cv2.inRange(hsv_image, lower_blue1, upper_blue1)
    maskB2 = cv2.inRange(hsv_image, lower_blue2, upper_blue2)

    maskG1 = cv2.inRange(hsv_image, lower_green1, upper_green1)

    combined_mask1 = cv2.bitwise_or(maskR1, maskR2)
    combined_mask2 = cv2.bitwise_or(combined_mask1, maskR3)
    red_combined_mask = cv2.bitwise_or(combined_mask2, maskR4)

    blue_combined_mask = cv2.bitwise_or(maskB1, maskB2)

    total_pixels = region.shape[0] * region.shape[1]

    red_pixels = np.sum(red_combined_mask > 0)
    red_percentage = (red_pixels / total_pixels) * 100

    blue_pixels = np.sum(blue_combined_mask > 0)
    blue_percentage = (blue_pixels / total_pixels) * 100

    green_pixels = np.sum(maskG1 > 0)
    green_percentage = (green_pixels / total_pixels) * 100

    is_red_present = red_percentage > 60
    is_blue_present = blue_percentage > 60
    is_green_present = green_percentage > 60

    if is_blue_present:
        return "blue"
    elif is_red_present:
        return "red"
    elif is_green_present:
        return "green"
    else:
        return "unknown"


def find_objects_with_stats(binary_image):
    """
    Finds connected components in 'binary_image' using OpenCV's
        connectedComponentsWithStats.
    Returns a list of objects, where each object is a list of (row, col)
        pixel coordinates.

    This is work like find_objects in dfs algorithm but is generally faster
    """

    if binary_image.dtype == bool:
        bin_img_8u = (binary_image.astype(np.uint8) * 255)
    else:
        bin_img_8u = np.where(binary_image > 0, 255, 0).astype(np.uint8)

    num_labels, labels, _, _ = cv2.connectedComponentsWithStats(
        bin_img_8u,
        connectivity=8
    )

    objects = []
    for label_id in range(1, num_labels):
        component_mask = (labels == label_id)
        coords = np.column_stack(np.where(component_mask))

        comp_pixels = [(int(r), int(c)) for (r, c) in coords]

        objects.append(comp_pixels)

    return objects


def is_circle(contour_pixels, min_circ=0.45):
    """
    Checks if the given connected component is 'circle-like'.
    Steps:
      1) Convert the pixel list -> OpenCV contour points.
      2) Use cv2.minEnclosingCircle to get (cx, cy, radius).
      3) Check if radius is between ~45 and 103.
      4) Check area ratio:
            (area_of_pixels / area_of_enclosing_circle) > min_circ
    """
    pts = np.array([[c, r] for (r, c) in contour_pixels], dtype=np.int32)
    pts = pts.reshape((-1, 1, 2))

    (x_float, y_float), radius = cv2.minEnclosingCircle(pts)
    cx, cy = int(x_float), int(y_float)
    r = float(radius)

    if r < 46 or r > 103.7 or cx > 1863:
        return False, (cx, cy, int(r))

    area_pixels = len(contour_pixels)
    circle_area = math.pi * (r ** 2)
    ratio = area_pixels / circle_area if circle_area > 0 else 0

    if ratio >= min_circ:
        return True, (cx, cy, int(r))
    else:
        return False, (cx, cy, int(r))


def detect_additional_color_circles(image_bgr) -> list[dict]:
    """
    This function focuses on detecting additional green circles in the image
        using HSV thresholding and morphological operations.
    It returns a list of dictionaries, each representing a detected
    """
    KERNEL_SIZE = 18
    CONTOUR_AREA = 8000

    blurred = cv2.GaussianBlur(image_bgr, (5, 5), 2.5)

    hsv_image = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    threshold_value1 = 50
    threshold_value2 = 28
    binary_mask = np.logical_and(hsv_image[:, :, 1] > threshold_value1,
                                 hsv_image[:, :, 0] > threshold_value2)

    mask = np.zeros_like(hsv_image[:, :, 1], dtype=np.uint8)
    mask[binary_mask] = 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (KERNEL_SIZE,
                                                           KERNEL_SIZE))

    def unify_mask(m):
        closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)
        return opened

    mask_green = unify_mask(mask)

    circles_out = []

    def analyze_contours(mask_bin, color_name):
        contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            cnt_area = cv2.contourArea(cnt)
            if cnt_area < CONTOUR_AREA:
                continue

            contour_mask = np.zeros_like(mask_bin, dtype=np.uint8)
            cv2.drawContours(contour_mask, [cnt], -1, 255, thickness=-1)

            contour_pixels = list(zip(*np.where(contour_mask == 255)))

            circle_like, (cx, cy, r) = is_circle(contour_pixels, min_circ=0.47)
            if circle_like:
                circles_out.append({
                    "x": cx,
                    "y": cy,
                    "radius": r,
                    "color": color_name
                })

    analyze_contours(mask_green, 'green')

    return circles_out


def remove_duplicate_circles(circles_info, extra_green, threshold=15):
    """
    Remove duplicates from extra_green if they overlap with circles_info.
    Overlapping is defined as the distance between
        centers being within 'threshold' pixels.
    """
    filtered_circles = circles_info.copy()

    for extra in extra_green:
        x_extra, y_extra, _ = extra["x"], extra["y"], extra["radius"]
        is_duplicate = False

        for main in circles_info:
            x_main, y_main, _ = main["x"], main["y"], main["radius"]
            distance = math.sqrt(
                (x_extra - x_main) ** 2 + (y_extra - y_main) ** 2)

            if distance < threshold:
                is_duplicate = True
                break

        if not is_duplicate:
            filtered_circles.append(extra)

    return filtered_circles


def detect_colored_circles(image_path):
    """
    Process a single image path:
      - Read and threshold
      - DFS for connected components
      - Check for circles (area ratio)
      - Classify color by sampling center
      - Also detect additional color circles (green)
      - Return a list of detected circles,
            each circle is a dict with {x, y, radius, color}
    """
    bgr_image = cv2.imread(image_path)
    if bgr_image is None:
        print(f"Could not read {image_path}, using placeholder.")
        bgr_image = np.zeros((300, 300, 3), dtype=np.uint8)

    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)

    _, bin_img = cv2.threshold(gray, 96, 255, cv2.THRESH_BINARY_INV)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10, 10))
    bin_img = cv2.morphologyEx(bin_img, cv2.MORPH_OPEN, kernel, iterations=1)
    bin_img = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, kernel, iterations=1)

    objects = find_objects_with_stats(bin_img)
    annotated_color = bgr_image.copy()

    circles_info = []
    for comp_pixels in objects:
        circle_flag, (cx, cy, rad) = is_circle(comp_pixels)
        if circle_flag:
            cy_clamp = np.clip(cy, 0, annotated_color.shape[0] - 1)
            cx_clamp = np.clip(cx, 0, annotated_color.shape[1] - 1)
            region_size = 100
            half_size = region_size // 2

            y1 = max(0, cy_clamp - half_size)
            y2 = min(annotated_color.shape[0], cy_clamp + half_size + 1)
            x1 = max(0, cx_clamp - half_size)
            x2 = min(annotated_color.shape[1], cx_clamp + half_size + 1)

            region = annotated_color[y1:y2, x1:x2]

            color_name = classify_color(region)

            circles_info.append({
                "x": cx,
                "y": cy,
                "radius": rad,
                "color": color_name
            })

    extra_green = detect_additional_color_circles(
        bgr_image
    )

    all_circles = remove_duplicate_circles(circles_info, extra_green)

    annotated = bgr_image.copy()
    for circle in all_circles:
        x = circle["x"]
        y = circle["y"]
        r = circle["radius"]
        color_label = circle["color"]
        cv2.circle(annotated, (x, y), r, (0, 255, 0), 2)
        cv2.putText(
            annotated,
            color_label,
            (x - 20, y - r - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.7,
            (0, 255, 0),
            2
        )

    return all_circles


def track_circles_over_time(image_paths):
    """
    Process multiple images (a sequence) by
            calling detect_colored_circles on each.
    Return a dictionary that holds a 'table' or list of results over time.

    """
    tracking_table = []
    circle_id_map = {}
    next_circle_id = 1

    for i, path in enumerate(image_paths):
        circles = detect_colored_circles(path)
        frame_results = []

        for circle in circles:
            x, y, r, color = (circle["x"], circle["y"],
                              circle["radius"], circle["color"])
            assigned_id = None

            for prev_id, (prev_x, prev_y, prev_r) in circle_id_map.items():
                distance = math.sqrt((x - prev_x) ** 2 + (y - prev_y) ** 2)
                if distance < 15:
                    assigned_id = prev_id
                    break

            if assigned_id is None:
                assigned_id = next_circle_id
                next_circle_id += 1

            circle_id_map[assigned_id] = (x, y, r)

            frame_results.append({
                "image": i + 1,
                "circle_id": assigned_id,
                "x": x,
                "y": y,
                "radius": r,
                "color": color
            })

        tracking_table.extend(frame_results)

    return {"table": tracking_table}
