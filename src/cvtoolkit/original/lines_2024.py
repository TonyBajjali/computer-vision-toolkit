"""Original 2024 Hough helpers by Tony Bajjali: peak picking and corners.

Kept exactly as written. The accumulator these functions consume comes from
the new ``cvtoolkit.hough`` module, not from the 2024 script.
"""

import numpy as np


def high_accumulator(accumulator, num_peaks=10, threshold=200):
    def is_valid_peak(peaks, rho, theta, neighborhood_size):
        for p in peaks:
            if (abs(rho - p[0]) < neighborhood_size and
                    abs(theta - p[1]) < neighborhood_size):
                return False
        return True
    peaks = []
    neighborhood_size = 4

    for rho in range(accumulator.shape[0]):
        for theta in range(accumulator.shape[1]):
            if (accumulator[rho, theta] >= threshold and
                    is_valid_peak(peaks, rho, theta, neighborhood_size)):
                peaks.append((rho, theta))
                if len(peaks) == num_peaks:
                    return peaks

    return peaks


def find_perpendicular_intersections(peaks, thetas, rhos):
    def is_perpendicular(theta1, theta2):
        return abs(np.cos(theta1) * np.cos(theta2) + np.sin(theta1) *
                   np.sin(theta2)) < 0.1

    def compute_intersection(rho1, theta1, rho2, theta2):
        a1, b1 = np.cos(theta1), np.sin(theta1)
        a2, b2 = np.cos(theta2), np.sin(theta2)
        x = (b2 * rho1 - b1 * rho2) / (a1 * b2 - a2 * b1)
        y = (a1 * rho2 - a2 * rho1) / (a1 * b2 - a2 * b1)
        return int(x), int(y)

    intersections = [
        compute_intersection(rhos[rho1], thetas[theta1], rhos[rho2],
                             thetas[theta2])
        for i, (rho1, theta1) in enumerate(peaks)
        for j, (rho2, theta2) in enumerate(peaks)
        if i < j and is_perpendicular(thetas[theta1], thetas[theta2])
    ]

    return intersections
