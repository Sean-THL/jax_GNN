"""Compatibility entry point for visualization.visualize_optimizer_updates."""
import sys

from visualization import visualize_optimizer_updates

if __name__ == "__main__":
    visualize_optimizer_updates.main()
else:
    sys.modules[__name__] = visualize_optimizer_updates
