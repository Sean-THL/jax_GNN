"""Compatibility entry point for visualization.render_corridor_3d."""
import sys

from visualization import render_corridor_3d

if __name__ == "__main__":
    render_corridor_3d.main()
else:
    sys.modules[__name__] = render_corridor_3d
