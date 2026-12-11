import puppeteer from 'puppeteer-core';
import fs from 'node:fs/promises';
import {spawn} from 'node:child_process';
const ownedServer=process.env.DECK_URL?null:spawn(process.execPath,['scripts/serve.mjs'],{env:{...process.env,PORT:'4188'},stdio:'ignore'});
if(ownedServer)await new Promise(r=>setTimeout(r,500));
const browser=await puppeteer.launch({executablePath:process.env.CHROME_PATH||'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--autoplay-policy=no-user-gesture-required']});
const page=await browser.newPage();await page.setViewport({width:1600,height:900,deviceScaleFactor:1});
const errors=[];page.on('pageerror',e=>errors.push(String(e)));page.on('response',r=>{if(r.status()>=400&&!r.url().endsWith('favicon.ico'))errors.push(`${r.status()} ${r.url()}`)});
const base=process.env.DECK_URL||'http://127.0.0.1:4188/quarto/slides.html';
try{
 await page.goto(base+'?export=1&look=paper&brand=anonymous',{waitUntil:'domcontentloaded'});
 await page.waitForFunction(()=>!!window.__deckExport);
 await page.evaluate(()=>Reveal.configure({maxScale:2}));
 const slides=await page.evaluate(()=>window.__deckExport.slides);const checks=[];
 for(const s of slides){
  const result=await page.evaluate(t=>window.__deckExport.renderFrame(t),s.start+Math.min(s.duration-.2,s.duration/2));
  const layout=await page.evaluate(()=>{
   const stage=document.querySelector('.av-stage[data-slide-id="'+document.body.dataset.activeSlide+'"]');const bounds=stage.getBoundingClientRect();const content=stage.querySelector('.slide-content');const take=stage.querySelector('.takeaway');
   const outside=[...stage.querySelectorAll('.slide-content p,.slide-content table,.slide-content svg,.slide-content video,.slide-content h3')].filter(el=>{const r=el.getBoundingClientRect();return r.width&&r.height&&(r.left<bounds.left-2||r.right>bounds.right+2||r.top<bounds.top-2||r.bottom>bounds.bottom-42)}).map(el=>el.textContent.slice(0,110)||el.tagName);
   const collide=take?[...content.querySelectorAll('table,.body-copy,.equation,.caption')].filter(el=>el!==take&&!el.closest('table')).filter(el=>el.getBoundingClientRect().bottom>take.getBoundingClientRect().top-4).map(el=>el.textContent.slice(0,90)):[];
   return {outside,collide};
  });checks.push({slide:s.id,result,layout});
  await page.screenshot({path:`review/${s.id}.png`});
 }
 for(const t of [16.1,20.1,24.1,27.5]){await page.evaluate(t=>window.__deckExport.renderFrame(t),t);await page.screenshot({path:`review/pipeline-${t}.png`});}
 // Exercise normal playback: pause/resume, seek, rapid changes and malformed time.
 await page.goto(base,{waitUntil:'domcontentloaded'});await page.waitForSelector('.av-toolbar');
 await page.click('[data-action="play"]');await new Promise(r=>setTimeout(r,900));await page.click('[data-action="play"]');
 const paused=await page.evaluate(()=>document.body.dataset.timelineState);
 await page.click('[data-action="play"]');await new Promise(r=>setTimeout(r,500));
 const resumed=await page.evaluate(()=>document.body.dataset.timelineState);
 await page.select('select.slide-select','13');await page.click('[data-action="play"]');await new Promise(r=>setTimeout(r,600));
 const motion=await page.evaluate(()=>[...document.querySelectorAll('.av-stage[data-slide-id="coverage-video"] video')].map(v=>({time:v.currentTime,ready:v.readyState,error:v.error?.message||null,paused:v.paused})));
 for(let i=0;i<4;i++){await page.select('select.slide-select',String(i%2?13:0));await page.click('[data-action="play"]');}
 await page.evaluate(()=>{const x=document.querySelector('[aria-label="Timeline"]');x.value='NaN';x.dispatchEvent(new Event('input',{bubbles:true}));});
 const malformed=await page.evaluate(()=>document.body.dataset.elapsed);
 // Traverse the whole clock at 0.5 s intervals with decoded media for each visible video.
 await page.goto(base+'?export=1',{waitUntil:'domcontentloaded'});await page.waitForFunction(()=>!!window.__deckExport);
 let samples=0;for(let t=0;t<180;t+=.5){await page.evaluate(t=>window.__deckExport.renderFrame(t),t);samples++;}
 const result={slides:slides.length,total_seconds:180,clock_samples:samples,checks,paused,resumed,motion,malformed,errors};
 await fs.writeFile('review/browser-validation.json',JSON.stringify(result,null,2)+'\n');
 console.log(JSON.stringify({slides:slides.length,clock_samples:samples,paused,resumed,motion,malformed,layoutIssues:checks.filter(c=>c.layout.outside.length||c.layout.collide.length).map(c=>({slide:c.slide,...c.layout})),errors}));
 if(errors.length)process.exitCode=1;
}finally{await browser.close();ownedServer?.kill();}
