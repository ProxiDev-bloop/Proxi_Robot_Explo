"""V1.1 regression tests, without Gazebo or a running ROS graph."""

import unittest
from unittest.mock import Mock

import numpy as np
from geometry_msgs.msg import Pose2D
from rclpy.time import Time

from apin414_nav.agent import Agent
from apin414_nav.frontiers import cluster_frontiers, detect_frontiers
from apin414_nav.my_common import CLAIM_TIMEOUT, MIN_FRONTIER_LENGTH


class TestFrontiers(unittest.TestCase):
    def setUp(self):
        # Only the clock is simulated. Use the actual map geometry and methods.
        a = self.agent = Agent.__new__(Agent)
        a.get_clock = Mock()
        a.get_clock().now.return_value = Time(seconds=1)
        a.robot_size = 0.5
        a.env_size = [20, 20]
        a.init_map()
        a.ns = 'bot_3'
        a.frontier_claims = {}
        a.x, a.y = -2.0, 0.0
        a.current_target = (0.125, 0.125)
        a.current_cluster_center = (0.25, 0.125)
        self.cluster = np.array([[39, 40], [39, 41]])

    def test_isolated_cell_filtered(self):
        grid = np.array([[-1, -1, 100, -1], [0, 0, 100, 0]])
        cells = detect_frontiers(grid)
        minimum = int(np.ceil(MIN_FRONTIER_LENGTH / 0.25))
        groups = cluster_frontiers(cells, minimum)
        self.assertEqual(len(cells), 3)
        self.assertEqual([len(g) for g in groups], [2])

    def test_disappearing_frontier(self):
        a = self.agent
        a.refresh_target([self.cluster + 20])
        self.assertIsNone(a.current_target)
        self.assertIsNone(a.current_cluster_center)

    def test_moving_frontier_updates_claim(self):
        a = self.agent
        a.refresh_target([self.cluster + [0, 1]])
        self.assertEqual(a.current_target, (0.125, 0.125))
        self.assertEqual(a.current_cluster_center, (0.5, 0.125))

    def test_arrival_and_selection_use_same_threshold(self):
        a = self.agent
        a.x, a.y = -0.125, 0.125
        a.refresh_target([self.cluster])
        self.assertIsNone(a.current_target)
        reachable = np.zeros_like(a.map, dtype=bool)
        reachable[39, 40] = True
        a.get_reachable_area = lambda: reachable
        self.assertEqual(a.select_frontier_target([self.cluster]), (None, None))
        reachable[39, 41] = True
        self.assertEqual(a.select_frontier_target([self.cluster])[0], (0.375, 0.125))

    def test_reservation_renewal_and_expiry(self):
        a = self.agent
        claim = Pose2D(x=0.25, y=0.125, theta=1.0)
        a.frontier_claim_cb(claim, 1)
        a.refresh_target([self.cluster])
        self.assertIsNone(a.current_target)
        a.get_clock().now.return_value = Time(seconds=2)
        a.frontier_claim_cb(claim, 1)
        a.get_clock().now.return_value = Time(seconds=1 + CLAIM_TIMEOUT)
        self.assertTrue(a.is_cluster_claimed((claim.x, claim.y)))
        a.get_clock().now.return_value = Time(seconds=2 + CLAIM_TIMEOUT)
        self.assertFalse(a.is_cluster_claimed((claim.x, claim.y)))
