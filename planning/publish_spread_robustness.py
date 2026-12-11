"""Compatibility entry point for visualization.publish_spread_robustness."""
import sys

from visualization import publish_spread_robustness

if __name__ == "__main__":
    publish_spread_robustness.main()
else:
    sys.modules[__name__] = publish_spread_robustness
