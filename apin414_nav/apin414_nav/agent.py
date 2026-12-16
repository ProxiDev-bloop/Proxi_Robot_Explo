__author__ = "Johvany Gustave, Jonatan Alvarez"
__copyright__ = "Copyright 2025, APIN414, IPSA 2025"
__credits__ = ["Johvany Gustave", "Jonatan Alvarez"]
__license__ = "Apache License 2.0"
__version__ = "1.0.0"

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry, OccupancyGrid
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist
from rclpy.qos import qos_profile_sensor_data
from tf_transformations import euler_from_quaternion

#Rviz marker

from geometry_msgs.msg import Point, Pose2D
from visualization_msgs.msg import Marker

# FIFO

from collections import deque

import numpy as np

from .my_common import *


class Agent(Node):
    """
    This class is used to define the behavior of ONE agent
    """

    def __init__(self):
        Node.__init__(self, "Agent")

        self.load_params()

        # Initialize attributes
        self.agents_pose = [None] * self.nb_agents
        self.x = self.y = self.yaw = None
        self.scan = None

        # Indicates whether a new LiDAR scan is available
        self.scan_received = False

        self.map_agent_pub = self.create_publisher(
            OccupancyGrid, f"/{self.ns}/map", 1
        )

        # Publisher for frontier visualization
        self.frontier_marker_pub = self.create_publisher(
            Marker,
            "/frontiers",
            20
        )

        # Frontier assignment communication
        self.frontier_claim_pub = self.create_publisher(
            Pose2D,
            f"/{self.ns}/frontier_claim",
            10
        )

        self.frontier_claims = {}

        # Subscribe to other agents' frontier claims
        for i in range(1, self.nb_agents + 1):

            if i == int(self.ns[-1]):
                continue

            self.frontier_claims[i] = None

            self.create_subscription(
                Pose2D,
                f"/bot_{i}/frontier_claim",
                lambda msg, agent_id=i:
                    self.frontier_claim_cb(msg, agent_id),
                10
            )

        self.previous_frontier_marker_count = 0
        self.last_cluster_sizes = None

        self.init_map()

        # Subscribe to agents' pose topics
        odom_methods_cb = [
            self.odom1_cb,
            self.odom2_cb,
            self.odom3_cb
        ]

        for i in range(1, self.nb_agents + 1):
            self.create_subscription(
                Odometry,
                f"/bot_{i}/odom",
                odom_methods_cb[i - 1],
                1
            )

        if self.nb_agents != 1:
            self.create_subscription(
                OccupancyGrid,
                "/merged_map",
                self.merged_map_cb,
                1
            )

        self.create_subscription(
            LaserScan,
            f"{self.ns}/laser/scan",
            self.lidar_cb,
            qos_profile=qos_profile_sensor_data
        )

        self.cmd_vel_pub = self.create_publisher(
            Twist, f"{self.ns}/cmd_vel", 1
        )

        # Timers
        self.create_timer(0.05, self.map_update)
        self.create_timer(0.1, self.strategy)
        self.create_timer(0.1, self.publish_maps)

    def load_params(self):
        """Load parameters from launch file."""

        self.declare_parameters(
            namespace="",
            parameters=[
                ("ns", rclpy.Parameter.Type.STRING),
                ("robot_size", rclpy.Parameter.Type.DOUBLE),
                ("env_size", rclpy.Parameter.Type.INTEGER_ARRAY),
                ("nb_agents", rclpy.Parameter.Type.INTEGER),
            ]
        )

        self.ns = self.get_parameter("ns").value
        self.robot_size = self.get_parameter("robot_size").value
        self.env_size = self.get_parameter("env_size").value
        self.nb_agents = self.get_parameter("nb_agents").value

    def init_map(self):
        """Initialize the map."""

        self.map_msg = OccupancyGrid()
        self.map_msg.header.frame_id = "map"
        self.map_msg.header.stamp = self.get_clock().now().to_msg()

        self.map_msg.info.resolution = self.robot_size / 2.0
        self.map_msg.info.height = int(
            self.env_size[0] / self.map_msg.info.resolution
        )
        self.map_msg.info.width = int(
            self.env_size[1] / self.map_msg.info.resolution
        )

        self.map_msg.info.origin.position.x = -self.env_size[1] / 2
        self.map_msg.info.origin.position.y = -self.env_size[0] / 2
        self.map_msg.info.origin.orientation.w = 1.0

        self.h = self.map_msg.info.height
        self.w = self.map_msg.info.width

        self.turn_dir = None

        # Current exploration target
        self.current_target = None

        # Currently assigned frontier cluster
        self.current_cluster_center = None

        self.map = np.ones(
            shape=(
                self.h,
                self.w
            ),
            dtype=np.int8
        ) * UNEXPLORED_SPACE_VALUE

        # Local probabilistic map
        self.local_log_odds = np.zeros(
            (self.h, self.w),
            dtype=np.float32
        )

        # Indicates which cells have been observed
        self.local_observed = np.zeros(
            (self.h, self.w),
            dtype=bool
        )

    def merged_map_cb(self, msg):
        """Update global map received from MapManager."""

        if len(msg.data) != self.h * self.w:
            self.get_logger().error(
                f"Invalid merged map size: {len(msg.data)}"
            )
            return

        received_map = np.flipud(
            np.asarray(msg.data, dtype=np.int8).reshape(self.h, self.w)
        )

        # Replace the global map
        self.map[:, :] = received_map

    def odom1_cb(self, msg):
        """Get agent 1 position."""

        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        if int(self.ns[-1]) == 1:
            self.x = x
            self.y = y
            self.yaw = euler_from_quaternion([
                msg.pose.pose.orientation.x,
                msg.pose.pose.orientation.y,
                msg.pose.pose.orientation.z,
                msg.pose.pose.orientation.w
            ])[2]

        self.agents_pose[0] = (x, y)

    def odom2_cb(self, msg):
        """Get agent 2 position."""

        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        if int(self.ns[-1]) == 2:
            self.x = x
            self.y = y
            self.yaw = euler_from_quaternion([
                msg.pose.pose.orientation.x,
                msg.pose.pose.orientation.y,
                msg.pose.pose.orientation.z,
                msg.pose.pose.orientation.w
            ])[2]

        self.agents_pose[1] = (x, y)

    def odom3_cb(self, msg):
        """Get agent 3 position."""

        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        if int(self.ns[-1]) == 3:
            self.x = x
            self.y = y
            self.yaw = euler_from_quaternion([
                msg.pose.pose.orientation.x,
                msg.pose.pose.orientation.y,
                msg.pose.pose.orientation.z,
                msg.pose.pose.orientation.w
            ])[2]

        self.agents_pose[2] = (x, y)

    def map_update(self):
        """Update local probabilistic map using LiDAR."""

        if (
            self.x is None
            or self.y is None
            or self.yaw is None
            or self.scan is None
            or not self.scan_received
        ):
            return

        # Consume this scan only once
        self.scan_received = False

        resolution = self.map_msg.info.resolution
        origin_x = self.map_msg.info.origin.position.x
        origin_y = self.map_msg.info.origin.position.y

        start_x = int(np.floor((self.x - origin_x) / resolution))
        start_y = int(np.floor((self.y - origin_y) / resolution))

        if not (0 <= start_x < self.w and 0 <= start_y < self.h):
            return

        # Temporary grids for the current scan
        observed_free = np.zeros((self.h, self.w), dtype=bool)
        observed_occupied = np.zeros((self.h, self.w), dtype=bool)

        for i, distance in enumerate(self.scan.ranges):

            if distance < self.scan.range_min:
                continue

            if not np.isfinite(distance) or distance >= self.scan.range_max:
                effective_distance = self.scan.range_max
                hit_obstacle = False
            else:
                effective_distance = distance
                hit_obstacle = True

            angle = (
                self.scan.angle_min
                + i * self.scan.angle_increment
            )

            end_world_x = (
                self.x
                + effective_distance * np.cos(self.yaw + angle)
            )

            end_world_y = (
                self.y
                + effective_distance * np.sin(self.yaw + angle)
            )

            # Convert endpoint to grid coordinates
            end_grid_x = int(np.floor(
                (end_world_x - origin_x) / resolution
            ))

            end_grid_y = int(np.floor(
                (end_world_y - origin_y) / resolution
            ))

            inside_map = (
                0 <= end_grid_x < self.w
                and 0 <= end_grid_y < self.h
            )

            end_x = int(np.clip(end_grid_x, 0, self.w - 1))
            end_y = int(np.clip(end_grid_y, 0, self.h - 1))

            cells = self.ray_tracing(
                start_x,
                start_y,
                end_x,
                end_y
            )

            # Check whether the endpoint belongs to another robot
            endpoint_is_robot = (
                hit_obstacle
                and inside_map
                and self.is_other_robot(end_world_x, end_world_y)
            )

            # Obstacle detected inside the map
            if hit_obstacle and inside_map and not endpoint_is_robot:

                cells_to_free = cells[:-1]

                observed_occupied[
                    self.h - 1 - end_y,
                    end_x
                ] = True

            # Another robot detected: do not map it as an obstacle
            elif hit_obstacle and inside_map and endpoint_is_robot:

                cells_to_free = cells[:-1]

            # No obstacle detected inside the map
            else:

                cells_to_free = cells

            # Record free cells
            for gx, gy in cells_to_free:

                row = self.h - 1 - gy
                col = gx

                observed_free[row, col] = True

        # An obstacle takes priority over a free observation within the same LiDAR scan

        observed_free &= ~observed_occupied

        # Update probabilistic values
        self.local_log_odds[observed_free] += LOG_ODDS_FREE

        self.local_log_odds[observed_occupied] += LOG_ODDS_OCCUPIED

        # Remember observed cells
        self.local_observed[
            observed_free | observed_occupied
        ] = True

        # Limit probabilities
        np.clip(
            self.local_log_odds,
            LOG_ODDS_MIN,
            LOG_ODDS_MAX,
            out=self.local_log_odds
        )

    def ray_tracing(self, x0, y0, x1, y1):
        """Return grid cells crossed by a laser ray using Bresenham."""

        cells = []

        dx = abs(x1 - x0)
        dy = abs(y1 - y0)

        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1

        err = dx - dy

        while True:
            cells.append((x0, y0))

            if x0 == x1 and y0 == y1:
                break

            e2 = 2 * err

            if e2 > -dy:
                err -= dy
                x0 += sx

            if e2 < dx:
                err += dx
                y0 += sy

        return cells

    def is_other_robot(self, x, y):
        """Check whether a detected point belongs to another robot."""

        current_id = int(self.ns[-1]) - 1

        detection_radius = (
            self.robot_size / 2
            + self.map_msg.info.resolution
        )

        for i, pose in enumerate(self.agents_pose):

            if i == current_id or pose is None:
                continue

            robot_x, robot_y = pose

            distance = np.hypot(
                x - robot_x,
                y - robot_y
            )

            if distance < detection_radius:
                return True

        return False

    def get_local_occupancy_map(self):
        """Convert local log-odds into occupancy probabilities."""

        probabilities = 1.0 / (
            1.0 + np.exp(-self.local_log_odds)
        )

        local_map = np.full(
            (self.h, self.w),
            UNEXPLORED_SPACE_VALUE,
            dtype=np.int8
        )

        # Convert observed cells into percentages
        local_map[self.local_observed] = np.rint(
            probabilities[self.local_observed] * 100
        ).astype(np.int8)

        return local_map
    
    
    
    def publish_maps(self):
        """Publish local probabilistic map."""

        local_map = self.get_local_occupancy_map()

        # Single-agent mode: use local map directly
        if self.nb_agents == 1:
            self.map[:, :] = local_map

        self.map_msg.data = np.flipud(
            local_map
        ).flatten().tolist()

        self.map_msg.header.stamp = self.get_clock().now().to_msg()

        self.map_agent_pub.publish(self.map_msg)

    def lidar_cb(self, msg):
        """Get LIDAR measurements and divide the scan into 3 sectors."""

        self.scan = msg
        self.scan_received = True

        ranges = np.asarray(msg.ranges, dtype=float).copy()

        # Filter invalid measurements
        invalid = (
            (~np.isfinite(ranges))
            | (ranges < msg.range_min)
        )

        ranges[invalid] = msg.range_max

        angles = (
            msg.angle_min
            + np.arange(len(ranges)) * msg.angle_increment
        )

        # Normalize angles between -pi and +pi
        angles = (angles + np.pi) % (2 * np.pi) - np.pi

        # Divide LIDAR into three sectors
        front = ranges[np.abs(angles) < np.pi / 6]

        left = ranges[
            (angles >= np.pi / 6)
            & (angles < np.pi / 2)
        ]

        right = ranges[
            (angles <= -np.pi / 6)
            & (angles > -np.pi / 2)
        ]

        self.dist_centre = (
            float(np.min(front))
            if len(front)
            else msg.range_max
        )

        self.dist_gauche = (
            float(np.min(left))
            if len(left)
            else msg.range_max
        )

        self.dist_droite = (
            float(np.min(right))
            if len(right)
            else msg.range_max
        )

    # Wall margin mask

    def get_navigation_mask(self):
        """Return free cells with a safety margin around obstacles."""

        # 1. Identify free and blocked cells
        free_mask = (
            (self.map >= 0)
            & (self.map <= OCCUPANCY_FREE_THRESHOLD)
        )

        # Include occupied and uncertain cells, but not unexplored cells
        blocked_mask = (
            self.map > OCCUPANCY_FREE_THRESHOLD
        )

        # 2. Calculate inflation radius in cells
        resolution = self.map_msg.info.resolution

        inflation_radius = self.robot_size / 2 + WALL_MARGIN
        radius_cells = inflation_radius / resolution

        max_offset = int(np.ceil(radius_cells))

        inflated_obstacles = np.zeros_like(
            blocked_mask,
            dtype=bool
        )

        # 3. Inflate obstacles using a circular neighbourhood
        for dr in range(-max_offset, max_offset + 1):
            for dc in range(-max_offset, max_offset + 1):

                if dr**2 + dc**2 > radius_cells**2:
                    continue

                # Source coordinates
                src_r0 = max(0, -dr)
                src_r1 = min(self.h, self.h - dr)

                src_c0 = max(0, -dc)
                src_c1 = min(self.w, self.w - dc)

                # Destination coordinates
                dst_r0 = max(0, dr)
                dst_r1 = min(self.h, self.h + dr)

                dst_c0 = max(0, dc)
                dst_c1 = min(self.w, self.w + dc)

                inflated_obstacles[
                    dst_r0:dst_r1,
                    dst_c0:dst_c1
                ] |= blocked_mask[
                    src_r0:src_r1,
                    src_c0:src_c1
                ]

        # 4. Keep only free cells outside inflated obstacles
        navigation_mask = free_mask & ~inflated_obstacles

        return navigation_mask
    
    
    #Flood fill algorithm to find connected components of free space

    def get_reachable_area(self):
        """Find all free cells reachable from the robot using Flood Fill."""

        navigation_mask = self.get_navigation_mask()
        
        # 1. Identify free cells
        free_mask = (
            (self.map >= 0)
            & (self.map <= OCCUPANCY_FREE_THRESHOLD)
        )

        # Initialize reachable area
        reachable_mask = np.zeros_like(free_mask, dtype=bool)

        # 2. Convert robot position into grid coordinates
        resolution = self.map_msg.info.resolution

        origin_x = self.map_msg.info.origin.position.x
        origin_y = self.map_msg.info.origin.position.y

        start_col = int(np.floor(
            (self.x - origin_x) / resolution
        ))

        start_grid_y = int(np.floor(
            (self.y - origin_y) / resolution
        ))

        start_row = self.h - 1 - start_grid_y

        # Check that robot is inside the map
        if not (
            0 <= start_col < self.w
            and 0 <= start_grid_y < self.h
        ):
            return reachable_mask

        # Robot position must be classified as free
        if not free_mask[start_row, start_col]:
            return reachable_mask

        # Allow the robot to leave its current cell
        # even if it is inside the inflated safety zone
        navigation_mask[start_row, start_col] = True

        # 3. Start Flood Fill from robot position
        stack = [(start_row, start_col)]

        reachable_mask[start_row, start_col] = True

        # 4 possible directions (4-connectivity)
        directions = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1)
        ]

        # 4. Explore all connected free cells
        while stack:

            row, col = stack.pop()

            for dr, dc in directions:

                nr = row + dr
                nc = col + dc

                # Check map boundaries
                if not (0 <= nr < self.h and 0 <= nc < self.w):
                    continue

                # Continue only through free cells not already visited
                if navigation_mask[nr, nc] and not reachable_mask[nr, nc]:

                    reachable_mask[nr, nc] = True

                    stack.append((nr, nc))

        return reachable_mask


    #BFS

    def find_path(self, target):
        """Find the shortest path to a target using BFS."""

        if target is None:
            return None

        navigation_mask = self.get_navigation_mask()
        
        # 1. Identify free cells
        free_mask = (
            (self.map >= 0)
            & (self.map <= OCCUPANCY_FREE_THRESHOLD)
        )

        resolution = self.map_msg.info.resolution

        origin_x = self.map_msg.info.origin.position.x
        origin_y = self.map_msg.info.origin.position.y

        # 2. Convert robot position into grid coordinates
        start_col = int(np.floor(
            (self.x - origin_x) / resolution
        ))

        start_grid_y = int(np.floor(
            (self.y - origin_y) / resolution
        ))

        start_row = self.h - 1 - start_grid_y

        # 3. Convert target position into grid coordinates
        target_x, target_y = target

        goal_col = int(np.floor(
            (target_x - origin_x) / resolution
        ))

        goal_grid_y = int(np.floor(
            (target_y - origin_y) / resolution
        ))

        goal_row = self.h - 1 - goal_grid_y

        start = (start_row, start_col)
        goal = (goal_row, goal_col)

        # 4. Check that start and goal are inside the map
        for row, col in [start, goal]:

            if not (0 <= row < self.h and 0 <= col < self.w):
                return None

            if not free_mask[row, col]:
                return None

        # Allow the robot to leave its current cell
        navigation_mask[start_row, start_col] = True

        # The target must respect the safety margin
        if not navigation_mask[goal_row, goal_col]:
            return None

        # 5. Initialize BFS
        queue = deque([start])

        # Store the parent of each visited cell
        parents = {start: None}

        # 4-connectivity
        directions = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1)
        ]

        # 6. Explore free cells
        while queue:

            current = queue.popleft()

            if current == goal:
                break

            row, col = current

            for dr, dc in directions:

                nr = row + dr
                nc = col + dc

                neighbour = (nr, nc)

                # Check map boundaries
                if not (0 <= nr < self.h and 0 <= nc < self.w):
                    continue

                # Check if the cell is free and not visited
                if navigation_mask[nr, nc] and neighbour not in parents:

                    parents[neighbour] = current
                    queue.append(neighbour)

        # 7. Check if target was reached
        if goal not in parents:
            return None

        # 8. Reconstruct the path
        path = []

        current = goal

        while current is not None:

            path.append(current)

            current = parents[current]

        path.reverse()

        return path
    
    
    
    # Detection des frontières   
    
    def detect_frontiers(self):
        """
        Detect all frontier cells on the map.

        A frontier is a free cell adjacent to at least
        one unexplored cell (4-connectivity).
        """

        # 1. Identify free and unexplored cells
        free_mask = (
            (self.map >= 0)
            & (self.map <= OCCUPANCY_FREE_THRESHOLD)
        )

        unknown_mask = (
            self.map == UNEXPLORED_SPACE_VALUE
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

    def cluster_frontiers(self, frontiers, min_cluster_size=3):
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

    #Topic link for frontier reservation between agents
    
    def frontier_claim_cb(self, msg, agent_id):
        """Receive another agent's frontier reservation."""

        if msg.theta > 0.5:
            self.frontier_claims[agent_id] = (msg.x, msg.y)
        else:
            self.frontier_claims[agent_id] = None

    def publish_frontier_claim(self, cluster_center):
        """Publish the currently assigned frontier cluster."""

        msg = Pose2D()

        if cluster_center is not None:
            msg.x = cluster_center[0]
            msg.y = cluster_center[1]
            msg.theta = 1.0
        else:
            msg.theta = 0.0

        self.frontier_claim_pub.publish(msg)

    def is_cluster_claimed(self, cluster_center):
        """Check whether a higher-priority agent owns this cluster."""

        my_id = int(self.ns[-1])

        resolution = self.map_msg.info.resolution
        claim_tolerance = 2.0 * resolution

        for agent_id, claim in self.frontier_claims.items():

            if claim is None:
                continue

            # Lower robot ID has priority in case of conflict
            if agent_id >= my_id:
                continue

            distance = np.hypot(
                cluster_center[0] - claim[0],
                cluster_center[1] - claim[1]
            )

            if distance < claim_tolerance:
                return True

        return False
    
    
    def select_frontier_target(self, clusters):
        """Select the closest reachable approach point to a frontier."""

        if len(clusters) == 0:
            return None, None

        resolution = self.map_msg.info.resolution

        origin_x = self.map_msg.info.origin.position.x
        origin_y = self.map_msg.info.origin.position.y

        # Cells reachable by the robot with the safety margin
        reachable_mask = self.get_reachable_area()

        # Maximum distance between a frontier and its approach point
        max_approach_distance = (
            self.robot_size / 2
            + WALL_MARGIN
            + resolution
        )

        radius_cells = int(
            np.ceil(max_approach_distance / resolution)
        )

        best_distance = float("inf")
        best_target = None
        best_cluster_center = None

        # Evaluate every frontier cluster
        for cluster in clusters:

            # Calculate cluster center in world coordinates
            cluster_center = (
                origin_x + (np.mean(cluster[:, 1]) + 0.5) * resolution,
                origin_y + (
                    self.h - 1 - np.mean(cluster[:, 0]) + 0.5
                ) * resolution
            )

            # Skip clusters already assigned to a higher-priority robot
            if self.is_cluster_claimed(cluster_center):
                continue

            # Collect reachable cells close to this cluster
            candidate_cells = set()

            for frontier_row, frontier_col in cluster:

                for dr in range(-radius_cells, radius_cells + 1):
                    for dc in range(-radius_cells, radius_cells + 1):

                        # Respect the maximum approach distance
                        distance_to_frontier = (
                            np.hypot(dr, dc) * resolution
                        )

                        if distance_to_frontier > max_approach_distance:
                            continue

                        row = frontier_row + dr
                        col = frontier_col + dc

                        # Check map boundaries
                        if not (
                            0 <= row < self.h
                            and 0 <= col < self.w
                        ):
                            continue

                        # Keep only reachable navigation cells
                        if reachable_mask[row, col]:
                            candidate_cells.add((row, col))

            # Evaluate candidate approach points
            for row, col in candidate_cells:

                target_x = origin_x + (col + 0.5) * resolution

                target_y = (
                    origin_y
                    + (self.h - 1 - row + 0.5) * resolution
                )

                distance = np.hypot(
                    target_x - self.x,
                    target_y - self.y
                )

                # Avoid selecting the robot's current position
                if distance <= 0.75 * resolution:
                    continue

                if distance < best_distance:

                    best_distance = distance

                    best_target = (
                        float(target_x),
                        float(target_y)
                    )

                    best_cluster_center = cluster_center

        return best_target, best_cluster_center

    # Publish markers in RViz
    
    def publish_frontier_clusters(self, clusters):
        """
        Publish frontier clusters as coloured sphere lists in RViz.
        Each cluster has a different colour.
        """

        resolution = self.map_msg.info.resolution

        origin_x = self.map_msg.info.origin.position.x
        origin_y = self.map_msg.info.origin.position.y

        now = self.get_clock().now().to_msg()

        # Colour palette (RGB)
        colors = [
            (1.0, 0.4, 0.0),   # Orange
            (0.0, 0.8, 1.0),   # Cyan
            (0.8, 0.2, 1.0),   # Purple
            (0.2, 1.0, 0.2),   # Green
            (1.0, 0.9, 0.0),   # Yellow
            (1.0, 0.2, 0.3)    # Red
        ]

        # 1. Publish one marker per cluster
        for cluster_id, cluster in enumerate(clusters):

            marker = Marker()

            marker.header.frame_id = "map"
            marker.header.stamp = now

            marker.ns = f"{self.ns}_frontiers"
            marker.id = cluster_id

            marker.type = Marker.SPHERE_LIST
            marker.action = Marker.ADD

            # Marker dimensions
            marker.scale.x = resolution * 1.0
            marker.scale.y = resolution * 1.0
            marker.scale.z = 0.05

            # Assign a colour to the cluster
            r, g, b = colors[cluster_id % len(colors)]

            marker.color.r = r
            marker.color.g = g
            marker.color.b = b
            marker.color.a = 1.0

            marker.pose.orientation.w = 1.0

            # Convert grid coordinates into world coordinates
            for row, col in cluster:

                point = Point()

                point.x = origin_x + (col + 0.5) * resolution

                point.y = origin_y + (
                    self.h - 1 - row + 0.5
                ) * resolution

                point.z = 0.08

                marker.points.append(point)

            self.frontier_marker_pub.publish(marker)

        # 2. Remove markers from previous frames
        for old_id in range(
            len(clusters),
            self.previous_frontier_marker_count
        ):

            marker = Marker()

            marker.header.frame_id = "map"
            marker.header.stamp = now

            marker.ns = f"{self.ns}_frontiers"
            marker.id = old_id

            marker.action = Marker.DELETE

            self.frontier_marker_pub.publish(marker)

        self.previous_frontier_marker_count = len(clusters)

    def publish_selected_frontier(self, target):
        """Display selected frontier target in RViz."""

        marker = Marker()

        marker.header.frame_id = "map"
        marker.header.stamp = self.get_clock().now().to_msg()

        marker.ns = f"{self.ns}_selected_frontier"
        marker.id = 0

        if target is None:
            marker.action = Marker.DELETE

        else:
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD

            marker.pose.position.x = target[0]
            marker.pose.position.y = target[1]
            marker.pose.position.z = 0.15

            marker.pose.orientation.w = 1.0

            marker.scale.x = self.map_msg.info.resolution * 1.5
            marker.scale.y = self.map_msg.info.resolution * 1.5
            marker.scale.z = 0.15

            # Color depending on robot
            if self.ns == "bot_1":
                marker.color.r = 1.0
                marker.color.g = 0.0
                marker.color.b = 0.0

            elif self.ns == "bot_2":
                marker.color.r = 0.0
                marker.color.g = 1.0
                marker.color.b = 1.0

            elif self.ns == "bot_3":
                marker.color.r = 0.0
                marker.color.g = 1.0
                marker.color.b = 0.0

            marker.color.a = 1.0

        self.frontier_marker_pub.publish(marker)

    def publish_path(self, path):
        """Display the calculated path in RViz."""

        marker = Marker()

        marker.header.frame_id = "map"
        marker.header.stamp = self.get_clock().now().to_msg()

        marker.ns = f"{self.ns}_planned_path"
        marker.id = 0

        # Remove previous path if no path exists
        if path is None or len(path) < 2:

            marker.action = Marker.DELETE

        else:

            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD

            marker.pose.orientation.w = 1.0

            # Line thickness
            marker.scale.x = 0.04

            # Color depending on robot
            if self.ns == "bot_1":
                marker.color.r = 1.0
                marker.color.g = 0.0
                marker.color.b = 0.0

            elif self.ns == "bot_2":
                marker.color.r = 0.0
                marker.color.g = 1.0
                marker.color.b = 1.0

            elif self.ns == "bot_3":
                marker.color.r = 0.0
                marker.color.g = 1.0
                marker.color.b = 0.0

            marker.color.a = 1.0

            resolution = self.map_msg.info.resolution

            origin_x = self.map_msg.info.origin.position.x
            origin_y = self.map_msg.info.origin.position.y

            # Convert grid cells into world coordinates
            for row, col in path:

                point = Point()

                point.x = origin_x + (col + 0.5) * resolution

                point.y = (
                    origin_y
                    + (self.h - 1 - row + 0.5) * resolution
                )

                point.z = 0.12

                marker.points.append(point)

        self.frontier_marker_pub.publish(marker)

    def follow_path(self, path):
        """Follow the BFS path using a stable waypoint controller."""

        cmd = Twist()

        if path is None or len(path) < 2:
            return cmd

        resolution = self.map_msg.info.resolution

        # 1. Get the first path direction
        first_direction = (
            path[1][0] - path[0][0],
            path[1][1] - path[0][1]
        )

        # 2. Look ahead along the same straight segment
        lookahead_cells = max(
            1,
            int(round(LOOKAHEAD_DISTANCE / resolution))
        )

        waypoint_index = 1

        for i in range(2, min(len(path), lookahead_cells + 1)):

            direction = (
                path[i][0] - path[i-1][0],
                path[i][1] - path[i-1][1]
            )

            if direction != first_direction:
                break

            waypoint_index = i

        # 3. Convert waypoint to world coordinates
        waypoint_row, waypoint_col = path[waypoint_index]

        origin_x = self.map_msg.info.origin.position.x
        origin_y = self.map_msg.info.origin.position.y

        waypoint_x = origin_x + (waypoint_col + 0.5) * resolution

        waypoint_y = (
            origin_y
            + (self.h - 1 - waypoint_row + 0.5) * resolution
        )

        # 4. Calculate orientation error
        dx = waypoint_x - self.x
        dy = waypoint_y - self.y

        target_yaw = np.arctan2(dy, dx)

        angle_error = np.arctan2(
            np.sin(target_yaw - self.yaw),
            np.cos(target_yaw - self.yaw)
        )

        # 5. Angular velocity
        cmd.angular.z = float(
            np.clip(
                1.8 * angle_error,
                -0.8,
                0.8
            )
        )

        # 6. Smooth linear velocity
        cmd.linear.x = 0.55 * max(
            0.0,
            np.cos(angle_error)
        )

        return cmd
    
    
    def strategy(self):
        """Autonomous exploration with stable target and BFS navigation."""

        resolution = self.map_msg.info.resolution

        if (
            not hasattr(self, "dist_centre")
            or self.x is None
            or self.y is None
            or self.yaw is None
        ):
            return

        # --------------------------------------------------
        # 1. FRONTIER DETECTION
        # --------------------------------------------------

        frontiers = self.detect_frontiers()

        min_cluster_size = int(
            np.ceil(MIN_FRONTIER_LENGTH / resolution)
        )

        clusters = self.cluster_frontiers(
            frontiers,
            min_cluster_size=min_cluster_size
        )

        # RViz visualization
        self.publish_frontier_clusters(clusters)

        # --------------------------------------------------
        # 2. TARGET MANAGEMENT
        # --------------------------------------------------

        target_reached_distance = 3.0 * resolution

        # Check whether current target has been reached
        if self.current_target is not None:

            distance = np.hypot(
                self.current_target[0] - self.x,
                self.current_target[1] - self.y
            )

            if distance <= target_reached_distance:

                self.current_target = None

        # Release current assignment if a higher-priority agent owns it
        if (
            self.current_cluster_center is not None
            and self.is_cluster_claimed(self.current_cluster_center)
        ):
            self.current_target = None
            self.current_cluster_center = None

        # --------------------------------------------------
        # 3. PATH PLANNING
        # --------------------------------------------------

        path = None

        # Try to keep the current target
        if self.current_target is not None:

            path = self.find_path(self.current_target)

            # Release target if it is no longer reachable
            if path is None:
                self.current_target = None
                self.current_cluster_center = None

        # Select a new target only when necessary
        if self.current_target is None:

            self.current_target,self.current_cluster_center = self.select_frontier_target(clusters)

            if self.current_target is not None:
                path = self.find_path(self.current_target)

        target = self.current_target

        # Announce current frontier assignment
        self.publish_frontier_claim(
            self.current_cluster_center
        )

        # Display target and path
        self.publish_selected_frontier(target)
        self.publish_path(path)

        # No valid target or path
        if target is None or path is None:

            self.cmd_vel_pub.publish(Twist())
            return

        # --------------------------------------------------
        # 4. EMERGENCY LIDAR AVOIDANCE
        # --------------------------------------------------

        # Thresholds based on robot dimensions
        front_stop_distance = self.robot_size / 2 + 0.05
        front_release_distance = front_stop_distance + 0.05

        # Front obstacle detection with hysteresis
        if (
            self.dist_centre < front_stop_distance
            or (
                self.turn_dir is not None
                and self.dist_centre < front_release_distance
            )
        ):

            if self.turn_dir is None:

                self.turn_dir = (
                    0.6
                    if self.dist_gauche >= self.dist_droite
                    else -0.6
                )

            cmd = Twist()
            cmd.angular.z = self.turn_dir

            self.cmd_vel_pub.publish(cmd)
            return

        self.turn_dir = None

        # Emergency lateral clearance
        side_stop_distance = self.robot_size / 2

        if (
            self.dist_gauche < side_stop_distance
            or self.dist_droite < side_stop_distance
        ):

            cmd = Twist()

            # Turn away from the closest side
            cmd.angular.z = (
                -0.5
                if self.dist_gauche < self.dist_droite
                else 0.5
            )

            self.cmd_vel_pub.publish(cmd)
            return

        # --------------------------------------------------
        # 5. FOLLOW BFS PATH
        # --------------------------------------------------

        cmd = self.follow_path(path)

        self.cmd_vel_pub.publish(cmd)


def main():
    rclpy.init()

    node = Agent()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()