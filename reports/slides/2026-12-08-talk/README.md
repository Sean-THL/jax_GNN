# GNN–CP Multi-Robot Planning: research talk

**28 slides, with an 18-minute-38-second suggested pacing plan.** This is a separate, more visual talk version. The original three-minute deck in `../2026-12-07` is preserved.

## Open the talk

From this directory:

```bash
PORT=4195 npm start
```

Open http://127.0.0.1:4195/quarto/slides.html . Keep the terminal running.

If you already serve the `jax_GNN` directory on port 8080, the same deck is at:
http://127.0.0.1:8080/reports/slides/2026-12-08-talk/dist/quarto/slides.html

The deck uses local videos, fonts and Reveal.js assets; playback does not require a model checkpoint, CUDA or a CDN.

## Present

- **Talk mode** is the default: it pauses at each slide end, giving you control over advancement.
- **Space** plays or pauses the current slide's video/staged explanation. At its end, Play restarts that slide.
- **Right/left arrows** advance or go back; the dropdown selects a slide directly.
- **C** hides/shows the controls. **F** enters fullscreen.
- Use the **Talk mode / Timed mode** button for automatic full-deck playback, or open `?mode=timed`.
- The suggested timings are a speaking guide. Manual control lets you spend longer on questions.

[SPEAKER_NOTES.md](SPEAKER_NOTES.md) provides approximately 2400 words of technical talking points, suggested time ranges and source references. The same notes are included in the editable deck metadata and Reveal speaker-note elements. The 18:38 budget allows more explanation of the pipeline, graph concepts, optimization and results than the short version.

## Story and visuals

The deck covers network robustness; graph records and data splits; the GATv2 architecture and JAX message gates; CP calibration and its scope; joint candidate controls; SI/DI dynamics; soft versus hard requirements; the cost; smooth graph weights; autodiff; SVGD and MPPI; recorded trajectory updates; cost-method comparisons; final acceptance; obstacle scenarios; the 15-run V1 collision-weight sweep; V5/V6/V7 task evolution; V7 coverage and the separate continuous certificate; limitations and discussion.

New visual material includes editable graph/flow diagrams, geometric collision examples, direct plots of the implemented connectivity function, all 15 matched weight-study points, a same-time corridor packing comparison, large optimizer-path footage with a synchronized native cost plot, and actual 3D robot-motion clips. Static explanations replace videos after their selected intervals rather than silently looping long frozen recordings.

Numerical examples are labeled as illustrative. Measured results are mapped to code and run files in `EVIDENCE_MAP.json`. The corridor's feasible status does not imply collision-free motion or a certified actual r; V7's continuous proof is a separate sufficient construction. All observed body overlaps remain reported.

## Edit and build

- `content/slides/*.html`: editable slide text, equations and vector diagrams.
- `content/deck.json`: sequence, durations, notes and talk-mode default.
- `shared/theme.css`: white theme, local Open Sans and layouts.
- `shared/timeline.js`: synchronized clock and manual/timed modes.
- `scripts/author_talk.py`: regenerates the initial talk content; running it replaces HTML edits.
- `scripts/make_figures.py`: Matplotlib figures from source data and equations, with editable SVG, outlined SVG, PNG and PDF.
- `assets/manifest.json`: media provenance, source intervals, crops and omissions.

From `jax_GNN`, regenerate figures with `.venv/bin/python reports/slides/2026-12-08-talk/scripts/make_figures.py`.
After editing HTML, JSON or CSS, rebuild from the slide directory:

```bash
npm run build
```

Node.js and Quarto are required for rebuilding. Do **not** run `scripts/author_talk.py` after manual edits: that generator replaces the slide sources and depends on the parent research repository. `npm ci --ignore-scripts` is needed only for the optional browser-review tooling, not for ordinary preview/build.

On this machine, Quarto is available at:

```bash
XDG_CACHE_HOME=/tmp/robot_slides_cache \
QUARTO_BIN=/tmp/gaussian-slides-tools/quarto-1.11.9/bin/quarto npm run build
```

Generated `quarto/` and `dist/` are build outputs. Original footage and planner results remain unchanged. Source images with burned-in labels remain imagery; new labels/diagrams stay editable HTML/SVG text. The scalar collision-penalty plot is provided as supplemental figure material rather than a main-talk slide.

## Verification

`node scripts/review-talk.mjs` launches a private review server and Chrome, captures all slides and key cue phases, tests manual/timed boundaries and pause/resume/seek, and traverses the full clock with decoded local media. See `review/browser-validation.json` and `review/contact-sheet.png` for the actual completed checks. Exported scientific figures also pass the academic-figures structural SVG check.

The supplied academic-video-slides and academic-figures skills from `skills.zip` guide this local deck. No publishing, uploading, institutional branding, PowerPoint conversion or full-deck MP4 export is implied by this deliverable.
