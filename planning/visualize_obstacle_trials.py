"""Compatibility entry point for visualization.visualize_obstacle_trials."""
import sys

from visualization import visualize_obstacle_trials

if __name__ == "__main__":
    visualize_obstacle_trials.main()
else:
    sys.modules[__name__] = visualize_obstacle_trials
