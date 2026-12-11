"""Compatibility entry point for visualization.visualize_three_method_mp4."""
import sys

from visualization import visualize_three_method_mp4

if __name__ == "__main__":
    visualize_three_method_mp4.main()
else:
    sys.modules[__name__] = visualize_three_method_mp4
