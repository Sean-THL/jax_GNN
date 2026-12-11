"""Compatibility entry point for visualization.visualize_robustness_comparison."""
import sys

from visualization import visualize_robustness_comparison

if __name__ == "__main__":
    visualize_robustness_comparison.main()
else:
    sys.modules[__name__] = visualize_robustness_comparison
