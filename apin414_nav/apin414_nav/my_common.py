__author__ = "Johvany Gustave, Jonatan Alvarez"
__copyright__ = "Copyright 2024, APIN414, IPSA 2024"
__credits__ = ["Johvany Gustave", "Jonatan Alvarez"]
__license__ = "Apache License 2.0"
__version__ = "1.0.0"


#Map cell values to set
OBSTACLE_VALUE = 100    #to be displayed in black on RVIZ (with map color scheme)
FREE_SPACE_VALUE = 0
UNEXPLORED_SPACE_VALUE = -1

# Probabilistic mapping parameters

LOG_ODDS_OCCUPIED = 1.2
LOG_ODDS_FREE = -0.25

LOG_ODDS_MIN = -4.0
LOG_ODDS_MAX = 4.0

# Occupancy probability thresholds (%)
OCCUPANCY_FREE_THRESHOLD = 45
OCCUPANCY_OCCUPIED_THRESHOLD = 65

MIN_FRONTIER_LENGTH = 0.50  # metres, two cells at 0.25 m/cell
CLAIM_TIMEOUT = 2.0  # seconds since the last reservation message

# Navigation parameters
LOOKAHEAD_DISTANCE = 0.35  # meters
WALL_MARGIN = 0.50  # Additional safety distance (meters)
