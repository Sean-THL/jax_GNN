# Repository layout

Run the Python commands from the repository root. Each top-level package owns
one part of the training, planning, or visualization workflow.

## Maintained code

| Path | Responsibility |
| --- | --- |
| `gnn/` | Graph construction, GAT/GATv2 models, training, evaluation, and the unified CLI |
| `conformal/` | Conformal scores, prediction sets, and lower bounds |
| `robot/` | Single- and double-integrator dynamics, control bounds, and initial control sampling |
| `planning/` | Communication graphs, trajectory costs, SVGD/MPPI, acceptance filters, and experiment runners |
| `examples/` | Editable JSON scenarios for planning experiments |
| `visualization/` | Matplotlib playback, browser playback, snapshots, and video export |
| `tests/` | Unit and integration tests |
| `scripts/` | Training sweeps and report generation |
| `docs/` | Classifier and repository reference |
| `reports/` | Saved experiment results, figures, and the demo library |

Use these entry points from the repository root:

```bash
python -m gnn
python -m gnn train --model gatv2
python -m gnn test --model gatv2
python -m planning --scenario examples/demo_scenario.json
python -m visualization.publish_corridor --help
```

Older commands using `planning.visualize_*`, `planning.publish_*`, or
`planning.render_corridor_3d` still delegate to the visualization package.
The `planning/examples` symlink keeps paths in archived run instructions usable.
Import dynamics from `robot.dynamics` in new code.

## Historical code

`legacy/` contains the padded graph representation, historical training
procedure, the prefetch-era implementation, and their original Orbax
checkpoints. Current code must not import from `legacy/` except when the user
explicitly selects `--pipeline historical`.

The fixed older workflow remains runnable as:

```bash
python -m legacy.old_fixed_train
python -m legacy.old_fixed_test
```

## Data and generated artifacts

- `testing_data.json` and `calib_data.json` are the small tracked datasets.
- `training_data.json` is supplied locally and ignored because of its size.
- `checkpoints/` is generated and ignored.
- Local scenarios and generated sweep reports should not be committed unless
  they are intentionally curated as examples or final reports.

Avoid adding new compatibility wrappers at the repository root. Add new
commands to `gnn/cli.py` or the relevant package's `__main__.py` instead.
