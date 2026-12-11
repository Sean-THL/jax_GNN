"""Compatibility entry point for visualization.create_gnn_cp_explainer_videos."""
import sys

from visualization import create_gnn_cp_explainer_videos

if __name__ == "__main__":
    create_gnn_cp_explainer_videos.main()
else:
    sys.modules[__name__] = create_gnn_cp_explainer_videos
