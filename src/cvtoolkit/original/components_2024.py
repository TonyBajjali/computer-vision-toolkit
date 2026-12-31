"""Original 2024 connected-component search by Tony Bajjali.

An iterative depth-first search over a binary image (4-connectivity), kept
exactly as written.
"""

import numpy as np


def find_connected_components(binary_image):
    """
    Detects all connected components in the binary image using a
    depth-first search (DFS) algorithm. Each connected component is
    represented as a list of pixel coordinates.
    """
    h, w = binary_image.shape
    visited = np.zeros_like(binary_image, dtype=bool)
    components = []

    def dfs(x, y, component):
        stack = [(x, y)]
        while stack:
            cx, cy = stack.pop()
            if (cx < 0 or cy < 0 or cx >= h or cy >= w or
                    visited[cx, cy] or binary_image[cx, cy] == 0):
                continue
            visited[cx, cy] = True
            component.append((cx, cy))
            stack.extend([(cx + 1, cy), (cx - 1, cy),
                          (cx, cy + 1), (cx, cy - 1)])

    for i in range(h):
        for j in range(w):
            if binary_image[i, j] == 255 and not visited[i, j]:
                component = []
                dfs(i, j, component)
                components.append(component)

    return components
