"""Frontier detection and grouping on a grid, independent of ROS."""

__author__ = "Johvany Gustave, Jonatan Alvarez"
__copyright__ = "Copyright 2025, APIN414, IPSA 2025"
__credits__ = ["Johvany Gustave", "Jonatan Alvarez"]
__license__ = "Apache License 2.0"
__version__ = "1.0.0"

import numpy as np

from .my_common import OCCUPANCY_FREE_THRESHOLD, UNEXPLORED_SPACE_VALUE


def detect_frontiers(grid):
    """
    Detect all frontier cells on the map.

    A frontier is a free cell adjacent to at least
    one unexplored cell (4-connectivity).
    """

    # 1. Identify free and unexplored cells
    free_mask = (
        (grid >= 0)
        & (grid <= OCCUPANCY_FREE_THRESHOLD)
    )

    unknown_mask = (
        grid == UNEXPLORED_SPACE_VALUE
    )

    # 2. Identify cells adjacent to unexplored space
    adjacent_unknown = np.zeros_like(
        unknown_mask,
        dtype=bool
    )

    # Neighbour above
    adjacent_unknown[1:, :] |= unknown_mask[:-1, :]

    # Neighbour below
    adjacent_unknown[:-1, :] |= unknown_mask[1:, :]

    # Neighbour on the left
    adjacent_unknown[:, 1:] |= unknown_mask[:, :-1]

    # Neighbour on the right
    adjacent_unknown[:, :-1] |= unknown_mask[:, 1:]

    # 3. Detect ALL frontier cells
    frontier_mask = free_mask & adjacent_unknown

    # 4. Return frontier coordinates
    frontiers = np.argwhere(frontier_mask)

    return frontiers


def cluster_frontiers(frontiers, min_cluster_size=3):
    """
    Group connected frontier cells using 8-connectivity.

    Args:
        frontiers: Array of frontier coordinates (row, column).
        min_cluster_size: Minimum number of cells required.

    Returns:
        List of frontier clusters.
    """

    if len(frontiers) == 0:
        return []

    # 1. Convert frontier coordinates into a set
    remaining = set(map(tuple, frontiers.tolist()))

    clusters = []

    # 8 possible neighbour directions
    directions = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]

    # 2. Explore all connected components
    while remaining:

        # Select a starting frontier cell
        start = remaining.pop()

        stack = [start]
        cluster = [start]

        # 3. Explore neighbouring frontier cells
        while stack:

            row, col = stack.pop()

            for dr, dc in directions:

                neighbour = (row + dr, col + dc)

                if neighbour in remaining:

                    remaining.remove(neighbour)

                    stack.append(neighbour)
                    cluster.append(neighbour)

        # 4. Remove clusters that are too small
        if len(cluster) >= min_cluster_size:

            clusters.append(
                np.array(cluster, dtype=np.int32)
            )

    # 5. Sort clusters by decreasing size
    clusters.sort(key=len, reverse=True)

    return clusters
