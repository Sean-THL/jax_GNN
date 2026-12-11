"""Compatibility entry point for visualization.visualize_trajectory_updates."""
import sys

from visualization import visualize_trajectory_updates

if __name__ == "__main__":
    visualize_trajectory_updates.main()
else:
    sys.modules[__name__] = visualize_trajectory_updates
