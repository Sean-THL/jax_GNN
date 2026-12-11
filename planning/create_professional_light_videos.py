"""Compatibility entry point for visualization.create_professional_light_videos."""
import sys

from visualization import create_professional_light_videos

if __name__ == "__main__":
    create_professional_light_videos.main()
else:
    sys.modules[__name__] = create_professional_light_videos
