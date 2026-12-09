# Download, open and edit the slides

This is the editable 28-slide research talk, with an 18:38 suggested speaking budget. All videos, fonts and the built viewer are included. The editable format is HTML/SVG.

## Open the downloaded ZIP

1. Extract `GNN_CP_research_talk_editable.zip`.
2. Open a terminal in the extracted `GNN_CP_research_talk` folder.
3. Start a local file server:

```bash
python3 -m http.server 8082 --bind 127.0.0.1
```

Open http://127.0.0.1:8082/dist/quarto/slides.html . A GPU, checkpoint, research dataset or internet connection is not needed to view the packaged slides. Keep the terminal open while presenting.

## Modify it in VS Code

Open the extracted folder in VS Code, or run `code .` from that folder.

| What to change | Editable source |
|---|---|
| Text, equations and diagrams inside a slide | `content/slides/*.html` |
| Slide headings, order, durations and speaker notes | `content/deck.json` |
| Fonts, colors, spacing and overall layout | `shared/theme.css` |
| Video files | `assets/media/` |
| Prepared figure files | `assets/figures/` |
| Pacing guide | `SPEAKER_NOTES.md` |

For example, the cost slide is `content/slides/14-cost.html`; the optimizer recording is `18-optimizer-recording.html`; the collision-weight results are `23-corridor-results.html`.

The quantitative plots are inline SVG within the slide HTML, so labels and vector elements remain editable. Regenerating them from experimental data uses `scripts/make_figures.py` inside the original research repository; this ZIP does not duplicate the complete experiment datasets or model checkpoints.

## Rebuild after editing

Node.js and Quarto are required for this step. With Quarto on PATH, run from the extracted folder:

```bash
npm run build
```

On the current research workstation, the installed Quarto can be selected explicitly:

```bash
XDG_CACHE_HOME=/tmp/robot_slides_cache \
QUARTO_BIN=/tmp/gaussian-slides-tools/quarto-1.11.9/bin/quarto npm run build
```

Refresh the browser after the build completes. The build updates `dist/`; editing generated files there directly will be overwritten by the next build.

Do **not** run `scripts/author_talk.py` after manually changing the slide HTML: it regenerates the initial deck and overwrites those edits. It also requires the surrounding research repository. Manual HTML/JSON/CSS editing and `npm run build` work independently of the experimental data.

## Presentation controls

Talk mode pauses at slide boundaries. Space plays/pauses the current slide. Arrow keys move between slides. F enters fullscreen, C hides/shows the controls. Switch to Timed mode for automatic progression.
