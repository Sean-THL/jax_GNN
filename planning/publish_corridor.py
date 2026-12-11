"""Compatibility entry point for visualization.publish_corridor."""
import sys

from visualization import publish_corridor

if __name__ == "__main__":
    publish_corridor.main()
else:
    sys.modules[__name__] = publish_corridor
