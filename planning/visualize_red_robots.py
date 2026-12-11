"""Compatibility entry point for visualization.visualize_red_robots."""
import sys

from visualization import visualize_red_robots

if __name__ == "__main__":
    visualize_red_robots.main()
else:
    sys.modules[__name__] = visualize_red_robots
