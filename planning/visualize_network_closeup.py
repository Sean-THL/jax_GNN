"""Compatibility entry point for visualization.visualize_network_closeup."""
import sys

from visualization import visualize_network_closeup

if __name__ == "__main__":
    visualize_network_closeup.main()
else:
    sys.modules[__name__] = visualize_network_closeup
