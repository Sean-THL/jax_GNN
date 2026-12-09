import puppeteer from 'puppeteer-core';
import fs from 'node:fs/promises';
import {spawn} from 'node:child_process';
const server=spawn(process.execPath,['scripts/serve.mjs'],{env:{...process.env,PORT:'4196'},stdio:'ignore'});
await new Promise(r=>setTimeout(r,600));
const browser=await puppeteer.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--autoplay-policy=no-user-gesture-required']});
const page=await browser.newPage();await page.setViewport({width:1600,height:900,deviceScaleFactor:1});
const externalRequests=[];page.on('request',r=>{if(/^https?:/.test(r.url())&&!r.url().startsWith('http://127.0.0.1:4196/'))externalRequests.push(r.url())});
const errors=[];page.on('pageerror',e=>errors.push(String(e)));page.on('response',r=>{if(r.status()>=400&&!r.url().endsWith('favicon.ico'))errors.push(`${r.status()} ${r.url()}`)});
const base='http://127.0.0.1:4196/quarto/slides.html';
const checks=[];const frames=[];
async function inspect(){return page.evaluate(()=>{
 const stage=document.querySelector('.av-stage[data-slide-id="'+document.body.dataset.activeSlide+'"]');const bounds=stage.getBoundingClientRect();const take=stage.querySelector('.takeaway');
 const visible=el=>{const r=el.getBoundingClientRect();return r.width&&r.height&&!el.closest('.cue-hidden')&&getComputedStyle(el).visibility!=='hidden'};
 const nodes=[...stage.querySelectorAll('.slide-content p,.slide-content table,.slide-content svg,.slide-content video,.slide-content img,.slide-content h3')].filter(visible);
 const outside=nodes.filter(el=>{const r=el.getBoundingClientRect();return r.left<bounds.left-2||r.right>bounds.right+2||r.top<bounds.top-2||r.bottom>bounds.bottom-42}).map(el=>el.textContent.slice(0,100)||el.tagName);
 const collide=take?nodes.filter(el=>el!==take&&el.classList.contains('visual')||el!==take&&el.classList.contains('equation')).filter(el=>el.getBoundingClientRect().bottom>take.getBoundingClientRect().top-2).map(el=>el.textContent.slice(0,100)):[];
 const textOutside=[...stage.querySelectorAll('svg.visual text')].filter(visible).filter(el=>{const a=el.getBoundingClientRect();const b=el.closest('svg').getBoundingClientRect();return a.left<b.left-4||a.right>b.right+4||a.top<b.top-4||a.bottom>b.bottom+4}).map(el=>el.textContent);
 return {outside,collide,textOutside};
});}
try{
 await page.goto(base+'?export=1',{waitUntil:'domcontentloaded'});await page.waitForFunction(()=>!!window.__deckExport);await page.evaluate(()=>Reveal.configure({maxScale:2}));
 const slides=await page.evaluate(()=>window.__deckExport.slides);const total=await page.evaluate(()=>window.__deckExport.total);
 for(const s of slides){
  const local=s.id==='pipeline'?35:s.id==='optimizer-recording'?10:s.id==='spread-result'?22:s.duration/2;
  await page.evaluate(t=>window.__deckExport.renderFrame(t),s.start+local);checks.push({slide:s.id,local,...await inspect()});await page.screenshot({path:`review/${s.id}.png`});
  if(['pipeline','optimizer-recording','spread-result'].includes(s.id))for(const t of s.id==='pipeline'?[2,14,25,35]:s.id==='optimizer-recording'?[.2,10,17.7,18.5,30]:[.2,8,15.7,16.5,30]){
   const state=await page.evaluate(t=>window.__deckExport.renderFrame(t),s.start+t);frames.push({slide:s.id,local:t,media:state.media,...await inspect()});await page.screenshot({path:`review/${s.id}-${t}.png`});
  }
 }
 // Cover playback stops at its own boundary in talk mode.
 await page.goto(base+'?time=7.8',{waitUntil:'domcontentloaded'});await page.waitForSelector('.av-toolbar');await page.click('[data-action="play"]');await new Promise(r=>setTimeout(r,650));
 const talkBoundary=await page.evaluate(()=>({slide:document.body.dataset.activeSlide,state:document.body.dataset.timelineState,elapsed:+document.body.dataset.elapsed}));
 // Timed mode crosses the same boundary.
 await page.goto(base+'?mode=timed&time=7.8',{waitUntil:'domcontentloaded'});await page.waitForSelector('.av-toolbar');await page.click('[data-action="play"]');await new Promise(r=>setTimeout(r,650));
 const timedBoundary=await page.evaluate(()=>({slide:document.body.dataset.activeSlide,state:document.body.dataset.timelineState}));
 await page.select('.slide-select','10');await page.click('[data-action="play"]');await new Promise(r=>setTimeout(r,450));await page.click('[data-action="play"]');
 const paused=await page.evaluate(()=>document.body.dataset.timelineState);await page.click('[data-action="play"]');await new Promise(r=>setTimeout(r,450));const resumed=await page.evaluate(()=>document.body.dataset.timelineState);
 // Seek into a real clip, then rapid changes must not cause stale play errors.
 await page.select('.slide-select','17');await page.click('[data-action="play"]');await new Promise(r=>setTimeout(r,650));const video=await page.evaluate(()=>{const v=document.querySelector('[data-slide-id="optimizer-recording"] video');return {time:v.currentTime,ready:v.readyState,error:v.error?.message||null}});
 for(const id of ['0','17','25','17']){await page.select('.slide-select',id);await page.click('[data-action="play"]');}
 await page.goto(base+'?time=bad',{waitUntil:'domcontentloaded'});await page.waitForSelector('.av-toolbar');const malformed=await page.evaluate(()=>+document.body.dataset.elapsed);
 await page.goto(base+'?mode=timed&time='+(total-.2),{waitUntil:'domcontentloaded'});await page.waitForSelector('.av-toolbar');await page.click('[data-action="play"]');await new Promise(r=>setTimeout(r,650));
 const endState=await page.evaluate(()=>({state:document.body.dataset.timelineState,slide:document.body.dataset.activeSlide,elapsed:+document.body.dataset.elapsed}));
 await page.click('[data-action="play"]');await new Promise(r=>setTimeout(r,400));const replay=await page.evaluate(()=>document.body.dataset.activeSlide);
 await page.goto(base,{waitUntil:'domcontentloaded'});await page.waitForSelector('.av-toolbar');await page.click('[data-action="record"]');await new Promise(r=>setTimeout(r,10500));
 const recordMode=await page.evaluate(()=>({mode:document.querySelector('[data-action="mode"]').textContent,state:document.body.dataset.timelineState}));await page.keyboard.press('Escape');
 await page.goto(base+'?export=1',{waitUntil:'domcontentloaded'});await page.waitForFunction(()=>!!window.__deckExport);
 let samples=0;for(let t=0;t<total;t+=2){await page.evaluate(t=>window.__deckExport.renderFrame(t),t);samples++;}
 const result={slides:slides.length,total_seconds:total,clock_samples:samples,checks,frames,talkBoundary,timedBoundary,paused,resumed,video,malformed,endState,replay,recordMode,externalRequests,errors};
 await fs.writeFile('review/browser-validation.json',JSON.stringify(result,null,2)+'\n');
 console.log(JSON.stringify({slides:slides.length,total,samples,talkBoundary,timedBoundary,paused,resumed,video,malformed,endState,replay,recordMode,externalRequests,layoutIssues:[...checks,...frames].filter(c=>c.outside.length||c.collide.length||c.textOutside.length),errors}));
 if(errors.length||talkBoundary.slide!=='title'||talkBoundary.state!=='paused'||timedBoundary.slide!=='roadmap'||paused!=='paused'||resumed!=='playing'||endState.state!=='ended'||replay!=='title'||recordMode.mode!=='Timed mode')process.exitCode=1;
}finally{await browser.close();server.kill();}
