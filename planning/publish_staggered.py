"""Compatibility entry point for visualization.publish_staggered."""
import sys

from visualization import publish_staggered

if __name__ == "__main__":
    publish_staggered.main()
else:
    sys.modules[__name__] = publish_staggered
