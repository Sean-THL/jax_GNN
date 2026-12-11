# V8: narrow corridor without path cost

This packages the completed V1 SI collision-weight experiment as V8. No trajectory is rerun or modified. The viewer shows seed 42 for weights 1000 and 10000; its selector chooses between them. Weight 10000 was the best tested mean-overlap result across seeds, but both displayed trajectories have many physical overlaps.

50 robots; 100 particles; 10 SVGD updates; 320 × 0.05 s = 16 s; R = 3 m; required r = 10; J_path weight 0; pair collisions and goals soft; CP, wall and necessary graph checks retained.

Open `playback.html` through the local repository server. The full 15-run table, all three seeds and validation remain in [the study report](../../trials/12-07/v1_no_path_collision_sweep/REPORT.md).

Derived `source_data` copies change display labels only and link to the original saved JSON with hashes. The original study files remain unchanged. Passing means passing the configured filters; no exact r or collision-free guarantee is claimed.
