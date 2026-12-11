# GNN–CP Multi-Robot Planning: slides

15 editable academic slides, with a 180-second timed playback. This is a repository overview ending with V7, built from the supplied `academic-video-slides` skill. No author affiliation is assumed. The original demos, planner and experiment data are unchanged.

## Open

From this directory:

```bash
PORT=4187 npm start
```

Open http://127.0.0.1:4187/quarto/slides.html . Port 4173 is used by another local application; this preview uses 4187.

Alternatively, with the repository's existing server on port 8080, open:
http://127.0.0.1:8080/reports/slides/2026-12-07/dist/quarto/slides.html

Space plays/pauses; left/right arrows move between slides; the dropdown selects a slide; the slider seeks through the whole presentation. C hides/shows controls. F enters fullscreen. Videos use local files and need no external CDN.

## Edit and rebuild

- `content/deck.json`: order and timings.
- `content/slides/*.html`: editable text, equations and SVG diagrams.
- `shared/theme.css`: appearance and layout.
- `scripts/author_deck.py`: regenerates the initial content from repository evidence. Running it replaces the slide HTML; edit the HTML directly for subsequent revisions.
- `assets/manifest.json`: footage provenance, crop, source intervals and playback rates.
- `EVIDENCE_MAP.json`: slide claims mapped to source code/experiment files and hashes.

Node and Quarto are required to rebuild. The already-built deck needs only a local web server and browser.

```bash
npm ci --ignore-scripts
npm run build
```

For the Quarto binary available on this machine:

```bash
XDG_CACHE_HOME=/tmp/robot_slides_cache \
QUARTO_BIN=/tmp/gaussian-slides-tools/quarto-1.11.9/bin/quarto npm run build
```

The build regenerates `quarto/` and `dist/`. `assets/media` contains derived footage; the original V1, V3 and V7 videos remain preserved in `reports/demos/`. Each derived clip uses source 0–16 s, unchanged speed, 30 fps, no audio and a documented scene crop to remove the original UI. The cover uses 0–8 s, the scenario slide 0–10 s, and V7 uses 0–16 s. Other near-duplicate videos were omitted to keep the story focused.

## Verification

`review/browser-validation.json` records the completed browser checks; `review/*.png` contains inspected rendered slides. The review script tests layout, local media, pause/resume, seeking and the presentation clock across all 180 seconds:

```bash
node scripts/review-deck.mjs
```

The content distinguishes smooth guidance from discrete CP acceptance and the separate V7 continuous certificate. It reports the V7 overlap and does not claim that a single trial establishes a success-rate improvement. This task creates an HTML slide deck; a rendered full-deck MP4 or PowerPoint conversion has not been requested.
