import fs from 'node:fs/promises';
import path from 'node:path';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
process.chdir(root);
const deck=JSON.parse(await fs.readFile('content/deck.json','utf8'));
const esc=s=>String(s??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
if(!deck.slides?.length)throw new Error('No slides defined.');
let total=0;const ids=new Set();
for(const s of deck.slides){
  if(!/^[a-z0-9-]+$/.test(s.id)||ids.has(s.id))throw new Error('Slide IDs must be unique lowercase names.');
  if(!Number.isFinite(s.duration)||s.duration<=0)throw new Error('Invalid duration.');
  ids.add(s.id);total+=s.duration;
}
if(deck.duration!==undefined&&Math.abs(total-deck.duration)>.0001)throw new Error('Slide durations do not sum to the target.');
const authors=(deck.authors||[]).map(a=>`<span class="cover-author-name">${esc(a)}</span>`).join(', ');
const logos=(deck.logos||[]).map(l=>`<img class="affiliation-logo" src="assets/${esc(l.file)}" alt="${esc(l.alt)}">`).join('');
const html=[];
for(const [i,s]of deck.slides.entries()){
  let body=await fs.readFile(path.join('content/slides',s.source),'utf8');
  const fields={assets:'assets',authors,logos,title:esc(deck.title),shortTitle:esc(deck.shortTitle),subtitle:esc(deck.subtitle)};
  body=body.replace(/\{\{(\w+)\}\}/g,(m,k)=>fields[k]??m);
  body=body.replace(/<video\s+([^>]*?)data-clip="([^"]+)"([^>]*)>/g,(_,before,id,after)=>`<video ${before}data-clip="${esc(id)}"${after} src="assets/media/${esc(id)}.mp4" muted playsinline preload="metadata" data-ignore>`);
  const footer=esc(deck.footer||deck.shortTitle||deck.title);
  html.push(`<article class="av-stage ${i===0?'is-title':''}" data-slide-id="${s.id}" data-duration="${s.duration}"><header class="slide-heading"><p class="chapter">${esc(s.chapter)}</p><h2>${esc(s.title)}</h2></header><div class="slide-content">${body}</div><footer class="slide-footer">${footer}</footer></article><aside class="notes">${esc(s.notes||'')}</aside>`);
}
await fs.mkdir('quarto',{recursive:true});await fs.mkdir('assets',{recursive:true});
await fs.cp('assets','quarto/assets',{recursive:true,force:true});
await fs.rm('quarto/assets/manifest.json',{force:true});
for(const name of ['theme.css','timeline.js','export-clock.js'])await fs.copyFile(`shared/${name}`,`quarto/${name}`);
await fs.copyFile('content/deck.json','quarto/deck.json');
await fs.writeFile('quarto/after.html',`<script type="module">
import {mountTimeline} from './timeline.js';
const deck=await fetch('./deck.json').then(r=>r.json());
const start=()=>mountTimeline({deck,engine:'Quarto',go:i=>Reveal.slide(i),current:()=>Reveal.getIndices().h,subscribe:cb=>Reveal.on('slidechanged',e=>cb(e.indexh))});
if(window.Reveal?.isReady())start();else window.Reveal.on('ready',start);
</script>\n`);
const yaml=`---
title: ""
pagetitle: ${JSON.stringify(deck.title)}
format:
  revealjs:
    theme: simple
    width: 1600
    height: 900
    margin: 0
    center: false
    transition: none
    controls: false
    progress: false
    slide-number: false
    touch: false
    keyboard: false
    overview: false
    auto-play-media: false
    css: theme.css
    include-after-body: after.html
    embed-resources: false
    html-math-method: plain
    menu: false
    preview-links: false
---

`;
await fs.writeFile('quarto/slides.qmd',yaml+html.map(h=>`## {.unnumbered .av-native}\n\n\`\`\`{=html}\n${h}\n\`\`\`\n`).join('\n'));
const built=spawnSync(process.env.QUARTO_BIN||'quarto',['render','slides.qmd'],{cwd:path.join(root,'quarto'),stdio:'inherit'});
if(built.error)throw built.error;if(built.status!==0)process.exit(built.status||1);
// The Quarto simple theme imports web fonts that this deck overrides with
// bundled Open Sans. Remove those unused imports for offline playback.
for(const name of await fs.readdir('quarto/slides_files',{recursive:true})){
  if(!name.endsWith('.css'))continue;
  const file=path.join('quarto/slides_files',name);
  const css=await fs.readFile(file,'utf8');
  await fs.writeFile(file,css.replace(/@import[^;]*fonts\.googleapis\.com[^;]*;/g,''));
}
await fs.mkdir('dist/quarto',{recursive:true});
for(const name of ['slides.html','slides_files','assets','theme.css','timeline.js','export-clock.js','deck.json']){
  await fs.rm(`dist/quarto/${name}`,{recursive:true,force:true});
  await fs.cp(`quarto/${name}`,`dist/quarto/${name}`,{recursive:true});
}
await fs.writeFile('dist/index.html','<!doctype html><meta http-equiv="refresh" content="0;url=quarto/slides.html"><a href="quarto/slides.html">Open slides</a>\n');
console.log(`Built ${deck.slides.length} editable slides, ${total} seconds. Run npm start.`);
