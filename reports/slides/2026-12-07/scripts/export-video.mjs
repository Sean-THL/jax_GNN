#!/usr/bin/env node
// Render the editable deck with its own clock; stream lossless frames to FFmpeg.
import fs from 'node:fs/promises';
import {openSync,closeSync} from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import {fileURLToPath} from 'node:url';
import {spawn,spawnSync} from 'node:child_process';
import {once} from 'node:events';
import puppeteer from 'puppeteer-core';

const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const options={width:2560,height:1440,fps:60,workers:3,look:'paper',brand:'anonymous',from:0,crf:12,preset:'slow',renderScale:1.5};
for(let i=2;i<process.argv.length;i++){
  const name=process.argv[i].replace(/^--/,'');
  if(name==='help'){
    console.log('npm run export:video -- [--output exports/deck.mp4] [--width 2560 --height 1440 --fps 60] [--look paper|charcoal --brand anonymous|named] [--crf 12 --preset slow --render-scale 1.5] [--from 0 --duration 180] [--workers 3] [--chrome /path/to/chrome]');
    process.exit(0);
  }
  if(!['width','height','fps','workers','look','brand','from','duration','output','chrome','crf','preset','render-scale'].includes(name))throw new Error(`Unknown option: ${name}`);
  const value=process.argv[++i];if(value===undefined)throw new Error(`Missing value for ${name}`);
  options[name==='render-scale'?'renderScale':name]=['width','height','fps','workers','from','duration','crf','render-scale'].includes(name)?Number(value):value;
}
for(const n of ['width','height','fps','workers'])if(!Number.isInteger(options[n])||options[n]<1)throw new Error(`Invalid ${n}`);
if(options.width%2||options.height%2)throw new Error('H.264 dimensions must be even.');
if(options.width/options.height!==16/9)throw new Error('This deck is 16:9; choose matching dimensions.');
if(!Number.isFinite(options.crf)||options.crf<0||options.crf>51)throw new Error('CRF must be between 0 and 51.');
if(!['ultrafast','superfast','veryfast','faster','fast','medium','slow','slower','veryslow'].includes(options.preset))throw new Error('Invalid x264 preset.');
if(!Number.isFinite(options.renderScale)||options.renderScale<1||options.renderScale>2)throw new Error('Render scale must be between 1 and 2.');
const renderWidth=options.width*options.renderScale,renderHeight=options.height*options.renderScale;
if(!Number.isInteger(renderWidth)||!Number.isInteger(renderHeight)||renderWidth%2||renderHeight%2)throw new Error('Scaled rendering dimensions must be even integers.');
if(!['paper','charcoal'].includes(options.look)||!['anonymous','named'].includes(options.brand))throw new Error('Invalid appearance or branding.');
const deck=JSON.parse(await fs.readFile(path.join(root,'dist/quarto/deck.json'),'utf8'));
const total=deck.slides.reduce((s,slide)=>s+slide.duration,0);
const duration=options.duration??total-options.from;
if(!Number.isFinite(options.from)||!Number.isFinite(duration)||options.from<0||duration<=0||options.from+duration>total)throw new Error('Requested interval is outside the deck.');
const startFrame=Math.round(options.from*options.fps),frameCount=Math.round(duration*options.fps),endFrame=startFrame+frameCount;
if(Math.abs(startFrame/options.fps-options.from)>1e-8||Math.abs(frameCount/options.fps-duration)>1e-8)throw new Error('Times must align to output frames.');
const output=path.resolve(root,options.output||`exports/research-video-${options.look==='paper'?'white':options.look}-${options.brand}-${options.height}p${options.fps}.mp4`);
const chromeCandidates=[options.chrome,process.env.CHROME_PATH,'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome','/usr/bin/google-chrome','/usr/bin/chromium','/usr/bin/chromium-browser'].filter(Boolean);
let executablePath;
for(const candidate of chromeCandidates){try{await fs.access(candidate);executablePath=candidate;break;}catch{}}
if(!executablePath)throw new Error('Chrome/Chromium not found. Set CHROME_PATH or --chrome.');
for(const tool of ['ffmpeg','ffprobe'])if(spawnSync(tool,['-version'],{stdio:'ignore'}).status!==0)throw new Error(`${tool} is required on PATH.`);
await fs.mkdir(path.dirname(output),{recursive:true});
const hash=crypto.createHash('sha256');
async function hashTree(dir){for(const entry of (await fs.readdir(dir,{withFileTypes:true})).sort((a,b)=>a.name.localeCompare(b.name))){const file=path.join(dir,entry.name);hash.update(path.relative(root,file));if(entry.isDirectory())await hashTree(file);else hash.update(await fs.readFile(file));}}
await hashTree(path.join(root,'dist/quarto'));
hash.update(await fs.readFile(fileURLToPath(import.meta.url)));
hash.update(JSON.stringify({width:options.width,height:options.height,fps:options.fps,look:options.look,brand:options.brand,crf:options.crf,preset:options.preset,renderScale:options.renderScale,startFrame,endFrame}));
hash.update(spawnSync(executablePath,['--version'],{encoding:'utf8'}).stdout||executablePath);
const fingerprint=hash.digest('hex');
const cache=path.join(root,'.work/exports',fingerprint.slice(0,16));await fs.mkdir(cache,{recursive:true});
const jobs=[];let offset=0;
for(const [i,slide]of deck.slides.entries()){
  const from=Math.max(startFrame,Math.round(offset*options.fps)),to=Math.min(endFrame,Math.round((offset+slide.duration)*options.fps));
  if(to>from)jobs.push({i,id:slide.id,from,to,file:path.join(cache,`${String(i+1).padStart(2,'0')}-${slide.id}.mp4`)});
  offset+=slide.duration;
}
function probe(file){const p=spawnSync('ffprobe',['-v','error','-show_streams','-show_format','-of','json',file],{encoding:'utf8'});if(p.status!==0)throw new Error(`ffprobe failed: ${p.stderr}`);return JSON.parse(p.stdout);}
function verify(file,frames){const p=probe(file),v=p.streams.find(s=>s.codec_type==='video');if(!v||v.width!==options.width||v.height!==options.height||v.avg_frame_rate!==`${options.fps}/1`||Number(v.nb_frames)!==frames||Math.abs(Number(p.format.duration)-frames/options.fps)>.002)throw new Error(`Output validation failed: ${file}`);return p;}
function processDone(child){return new Promise((resolve,reject)=>{child.once('error',reject);child.once('close',(code,signal)=>code===0?resolve():reject(new Error(`Process failed (${code??signal})`)));});}

let server,browser,failed=false;const encoders=new Set();
const cleanup=async()=>{for(const p of encoders)p.kill('SIGTERM');await browser?.close().catch(()=>{});server?.kill('SIGTERM');};
process.once('SIGINT',()=>{failed=true;cleanup().finally(()=>process.exit(130));});
process.once('SIGTERM',()=>{failed=true;cleanup().finally(()=>process.exit(143));});
try{
  server=spawn(process.execPath,[path.join(root,'scripts/serve.mjs')],{cwd:root,env:{...process.env,PORT:'0'},stdio:['ignore','pipe','inherit']});
  const base=await new Promise((resolve,reject)=>{let s='';const timer=setTimeout(()=>reject(new Error('Local export server did not start')),10000);server.once('error',reject);server.stdout.on('data',d=>{s+=d;const m=s.match(/http:\/\/127\.0\.0\.1:\d+/);if(m){clearTimeout(timer);resolve(m[0]);}});});
  browser=await puppeteer.launch({executablePath,headless:true,args:['--autoplay-policy=no-user-gesture-required','--disable-background-timer-throttling','--disable-renderer-backgrounding','--disable-backgrounding-occluded-windows','--force-color-profile=srgb'],protocolTimeout:120000});
  const started=Date.now();let completed=0,lastReport=0;
  console.log(`Exporting ${frameCount} frames (${duration}s), ${options.width}×${options.height} at ${options.fps} fps, ${options.look}/${options.brand}. Render ${renderWidth}×${renderHeight}; x264 CRF ${options.crf}, ${options.preset}.`);
  const report=()=>{if(Date.now()-lastReport>15000){lastReport=Date.now();console.log(`${completed}/${frameCount} frames · ${(100*completed/frameCount).toFixed(1)}% · ${((Date.now()-started)/60000).toFixed(1)} min elapsed`);}};
  const pending=[...jobs];
  async function worker(){
    const context=await browser.createBrowserContext();const page=await context.newPage();
    const pageErrors=[];page.on('pageerror',e=>pageErrors.push(e.message));
    await page.setViewport({width:renderWidth,height:renderHeight,deviceScaleFactor:1});
    await page.goto(`${base}/quarto/slides.html?export=1&look=${options.look}&brand=${options.brand}`,{waitUntil:'networkidle0',timeout:60000});
    await page.waitForFunction(()=>Boolean(window.__deckExport),{timeout:30000});
    // Reveal defaults to a 2× scale cap; lift it for larger render viewports.
    await page.evaluate(scale=>{window.Reveal.configure({maxScale:scale});window.Reveal.layout();},Math.max(2,renderWidth/1600,renderHeight/900));
    const stageBounds=await page.evaluate(()=>{const r=document.querySelector('.av-stage').getBoundingClientRect();return {width:r.width,height:r.height};});
    if(Math.abs(stageBounds.width-renderWidth)>2||Math.abs(stageBounds.height-renderHeight)>2)throw new Error('Deck does not fill the export viewport.');
    const cdp=await page.createCDPSession();
    while(pending.length&&!failed){
      const job=pending.shift();
      try{verify(job.file,job.to-job.from);completed+=job.to-job.from;console.log(`Reusing validated ${job.id}`);continue;}catch{}
      const temp=job.file.replace(/\.mp4$/,'.partial.mp4');
      const logFd=openSync(job.file.replace(/\.mp4$/,'.ffmpeg.log'),'w');
      let encoder;
      try{
        encoder=spawn('ffmpeg',['-hide_banner','-loglevel','warning','-y','-f','image2pipe','-framerate',String(options.fps),'-c:v','png','-i','pipe:0','-an','-vf',`scale=${options.width}:${options.height}:flags=lanczos+accurate_rnd:in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p`,'-c:v','libx264','-preset',options.preset,'-crf',String(options.crf),'-threads','2','-r',String(options.fps),'-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-video_track_timescale','60000','-movflags','+faststart',temp],{stdio:['pipe','ignore',logFd]});
      }finally{
        // FFmpeg owns its duplicated descriptor; close the parent's copy even on failure.
        closeSync(logFd);
      }
      encoders.add(encoder);let encodeError;const done=processDone(encoder).catch(e=>{encodeError=e;});encoder.stdin.on('error',e=>{encodeError=e;});
      let previousSignature,frame;
      console.log(`Rendering ${job.id} (${(job.to-job.from)/options.fps}s)`);
      for(let n=job.from;n<job.to;n++){
        if(failed||encodeError)throw encodeError||new Error('Export interrupted');
        const state=await page.evaluate(t=>window.__deckExport.renderFrame(t),n/options.fps);
        if(state.signature!==previousSignature){
          const shot=await cdp.send('Page.captureScreenshot',{format:'png',optimizeForSpeed:true,captureBeyondViewport:false,fromSurface:true});
          frame=Buffer.from(shot.data,'base64');previousSignature=state.signature;
        }
        if(!encoder.stdin.write(frame))await once(encoder.stdin,'drain');
        completed++;report();
      }
      encoder.stdin.end();await done;encoders.delete(encoder);
      if(encodeError)throw encodeError;
      if(pageErrors.length)throw new Error(pageErrors.join('\n'));
      verify(temp,job.to-job.from);await fs.rename(temp,job.file);
      console.log(`Finished ${job.id}`);
    }
    await context.close();
  }
  const workers=await Promise.allSettled(Array.from({length:Math.min(options.workers,jobs.length)},()=>worker().catch(e=>{failed=true;throw e;})));
  const failure=workers.find(r=>r.status==='rejected');if(failure)throw failure.reason;
  // ffconcat paths are relative to this generated directory (no shell interpolation).
  const concat=path.join(cache,'segments.txt');await fs.writeFile(concat,jobs.map(j=>`file '${path.basename(j.file)}'`).join('\n')+'\n');
  const temporaryOutput=output.replace(/\.mp4$/,'.partial.mp4');
  const joined=spawnSync('ffmpeg',['-hide_banner','-loglevel','warning','-y','-f','concat','-safe','1','-i',concat,'-c','copy','-an','-movflags','+faststart',temporaryOutput],{encoding:'utf8'});
  if(joined.status!==0)throw new Error(joined.stderr);
  const verified=verify(temporaryOutput,frameCount);await fs.rename(temporaryOutput,output);
  const manifest={output,createdAt:new Date().toISOString(),fingerprint,settings:{...options,duration,renderWidth,renderHeight},frames:frameCount,codec:'H.264',pixelFormat:'yuv420p',audio:false,browser:await browser.version(),ffmpeg:spawnSync('ffmpeg',['-version'],{encoding:'utf8'}).stdout.split('\n')[0],sizeBytes:Number(verified.format.size),renderSeconds:(Date.now()-started)/1000,segments:jobs.map(({id,from,to})=>({id,firstFrame:from,lastFrameExclusive:to})),note:`Rendered at ${renderWidth}×${renderHeight}, output ${options.width}×${options.height}. Source clips retain their native spatial and temporal detail.`};
  await fs.writeFile(output.replace(/\.mp4$/,'.json'),JSON.stringify(manifest,null,2)+'\n');
  console.log(`Verified export: ${output}\n${frameCount} frames · ${duration}s · ${(Number(verified.format.size)/1024/1024).toFixed(1)} MiB`);
}finally{await cleanup();}
