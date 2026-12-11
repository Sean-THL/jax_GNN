"""Compatibility entry point for visualization.visualize_single_trajectory."""
import sys

from visualization import visualize_single_trajectory

if __name__ == "__main__":
    visualize_single_trajectory.main()
else:
    sys.modules[__name__] = visualize_single_trajectory
