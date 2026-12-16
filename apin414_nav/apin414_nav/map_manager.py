__author__ = "Johvany Gustave, Jonatan Alvarez"
__copyright__ = "Copyright 2025, APIN414, IPSA 2025"
__credits__ = ["Johvany Gustave", "Jonatan Alvarez"]
__license__ = "Apache License 2.0"
__version__ = "1.0.0"

import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid

import numpy as np
from .my_common import *    #common variables are stored here



class MapManager(Node):
    """ This class is used to merge maps from all the agents and display it on RVIZ and for the agents """
    def __init__(self):
        Node.__init__(self, "map_manager")

        self.load_params()
        self.init_map()

        self.map_agents_pub = self.create_publisher(OccupancyGrid, "/merged_map", 1)
        self.map_rviz_pub = self.create_publisher(OccupancyGrid, "/map", 1)

        for i in range(1, self.nb_agents + 1):
            self.create_subscription(
                OccupancyGrid,
                f"/bot_{i}/map",
                lambda msg, agent_index=i-1:
                    self.agent_map_cb(msg, agent_index),1)
        
        self.create_timer(0.1, self.publish_maps)  # 10 Hz
    

    def load_params(self):
        """ Load parameters from launch file """
        #Get parameters
        self.declare_parameters(
            namespace="",
            parameters=[
                ("nb_agents", rclpy.Parameter.Type.INTEGER),
                ("robot_size", rclpy.Parameter.Type.DOUBLE),
                ("env_size", rclpy.Parameter.Type.INTEGER_ARRAY)
            ]
        )
        self.nb_agents = self.get_parameter("nb_agents").value
        self.robot_size = self.get_parameter("robot_size").value
        self.env_size = self.get_parameter("env_size").value
    

    def init_map(self):
        """ Initialize maps to publish """
        self.map_agents_msg = OccupancyGrid()
        self.map_agents_msg.header.frame_id = "map" #set in which reference frame the map will be expressed (DO NOT TOUCH)
        self.map_agents_msg.header.stamp = self.get_clock().now().to_msg()  #get the current ROS time to send the msg
        self.map_agents_msg.info.resolution = self.robot_size / 2.0   #Map cell size corresponds to robot size / 2.0
        self.map_agents_msg.info.height = int(self.env_size[0]/self.map_agents_msg.info.resolution) #nb of rows
        self.map_agents_msg.info.width = int(self.env_size[1]/self.map_agents_msg.info.resolution)  #nb of columns
        self.map_agents_msg.info.origin.position.x = -self.env_size[1]/2    #x and y coordinates of the origin in map reference frame
        self.map_agents_msg.info.origin.position.y = -self.env_size[0]/2
        self.map_agents_msg.info.origin.orientation.w = 1.0 #to have a consistent orientation in quaternion: x=0, y=0, z=0, w=1 for no rotation
        self.merged_map = np.ones(shape=(self.map_agents_msg.info.height, self.map_agents_msg.info.width), dtype=np.int8)*UNEXPLORED_SPACE_VALUE    #all the cells are unexplored initially
        self.w, self.h = self.map_agents_msg.info.width, self.map_agents_msg.info.height

        # Store the latest local map from each agent
        self.agent_maps = [None] * self.nb_agents

        #Same for RVIZ map
        self.map_rviz_msg = OccupancyGrid()
        self.map_rviz_msg.header = self.map_agents_msg.header
        self.map_rviz_msg.info = self.map_agents_msg.info

    
    def agent_map_cb(self, msg, agent_index):
        """Store the latest local map from one agent."""

        if len(msg.data) != self.h * self.w:

            self.get_logger().error(
                f"Invalid map size from agent {agent_index + 1}"
            )

            return

        received_map = np.flipud(
            np.asarray(
                msg.data,
                dtype=np.int16
            ).reshape(self.h, self.w)
        )

        # Store the latest map of this agent
        self.agent_maps[agent_index] = received_map
    

    def publish_maps(self):
        """Fuse local probabilistic maps from all agents."""

        # Initialize global log-odds
        combined_log_odds = np.zeros(
            (self.h, self.w),
            dtype=np.float32
        )

        observed_mask = np.zeros(
            (self.h, self.w),
            dtype=bool
        )

        # Process each agent's latest map
        for agent_map in self.agent_maps:

            if agent_map is None:
                continue

            mask = agent_map >= 0

            if not np.any(mask):
                continue

            # Convert occupancy percentage into probability
            probabilities = np.clip(
                agent_map[mask].astype(np.float32) / 100.0,
                0.01,
                0.99
            )

            # Convert probability into log-odds
            log_odds = np.log(
                probabilities / (1.0 - probabilities)
            )

            # Combine independent observations
            combined_log_odds[mask] += log_odds

            observed_mask |= mask

        # Limit global confidence
        np.clip(
            combined_log_odds,
            LOG_ODDS_MIN,
            LOG_ODDS_MAX,
            out=combined_log_odds
        )

        # Initialize global occupancy map
        self.merged_map.fill(UNEXPLORED_SPACE_VALUE)

        # Convert global log-odds into probabilities
        probabilities = 1.0 / (
            1.0 + np.exp(-combined_log_odds)
        )

        self.merged_map[observed_mask] = np.rint(
            probabilities[observed_mask] * 100
        ).astype(np.int8)

        # Prepare maps for publication
        self.map_rviz = self.merged_map.copy()

        self.map_agents_msg.data = np.flipud(
            self.merged_map
        ).flatten().tolist()

        self.map_rviz_msg.data = np.flipud(
            self.map_rviz
        ).flatten().tolist()

        self.map_agents_msg.header.stamp = self.get_clock().now().to_msg()
        self.map_rviz_msg.header.stamp = self.map_agents_msg.header.stamp

        # Publish global map
        self.map_agents_pub.publish(self.map_agents_msg)
        self.map_rviz_pub.publish(self.map_rviz_msg)



def main():
    rclpy.init()

    node = MapManager()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
