// Chrome DevTools driver. Node >=22 provides fetch and WebSocket.
import fs from 'node:fs';
import {pathToFileURL} from 'node:url';
const [port,input,method,frames,preview,requestedFps='20',requestedCamera='group']=process.argv.slice(2);
const fps=Number(requestedFps);if(!Number.isInteger(fps)||fps<1||fps>60)throw new Error('fps must be 1–60');
let tabs;
for(let i=0;i<100;i++){try{tabs=await(await fetch(`http://127.0.0.1:${port}/json`)).json();break;}catch{await new Promise(r=>setTimeout(r,100));}}
if(!tabs)throw new Error('Headless browser did not start');
const ws=new WebSocket(tabs.find(t=>t.type==='page').webSocketDebuggerUrl);await new Promise(r=>ws.onopen=r);
let serial=0;const pending=new Map(),errors=[];
ws.onmessage=e=>{const m=JSON.parse(e.data);if(m.id){const p=pending.get(m.id);pending.delete(m.id);m.error?p.reject(m.error):p.resolve(m.result);}if(m.method==='Runtime.exceptionThrown')errors.push(m.params.exceptionDetails.text+': '+m.params.exceptionDetails.exception?.description);};
const call=(method,params={})=>new Promise((resolve,reject)=>{const id=++serial;pending.set(id,{resolve,reject});ws.send(JSON.stringify({id,method,params}));});
async function evaluate(expression){const r=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});if(r.exceptionDetails)throw new Error(r.exceptionDetails.exception?.description);return r.result?.value;}
await call('Runtime.enable');await call('Page.enable');await call('Emulation.setDeviceMetricsOverride',{width:1920,height:1080,deviceScaleFactor:1,mobile:false});
await call('Page.navigate',{url:pathToFileURL(input).href});
let ready=false;
for(let i=0;i<150;i++){await new Promise(r=>setTimeout(r,200));ready=await evaluate('!!window.corridorPlayback?.ready()');if(ready)break;}
if(!ready)throw new Error('3D renderer failed to load: '+await evaluate('document.getElementById("hint").textContent'));
await evaluate(`window.corridorPlayback.method(${Number(method)});window.corridorPlayback.camera(${JSON.stringify(requestedCamera)});`);
const duration=await evaluate('Number(document.getElementById("time").max)');
const capture=async(t,file)=>{await evaluate(`window.corridorPlayback.seek(${t});`);const r=await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:false});fs.writeFileSync(file,Buffer.from(r.data,'base64'));};
if(preview==='preview'){
 await capture(0,`${frames}/start.png`);
 await capture(8,`${frames}/preview.png`);
 await evaluate("window.corridorPlayback.camera('passage');window.corridorPlayback.seek(8);");
 let r=await call('Page.captureScreenshot',{format:'png'});fs.writeFileSync(`${frames}/passage.png`,Buffer.from(r.data,'base64'));
 await evaluate("document.getElementById('robot').value='3';document.getElementById('robot').dispatchEvent(new Event('change'));window.corridorPlayback.camera('fpv');");
 r=await call('Page.captureScreenshot',{format:'png'});fs.writeFileSync(`${frames}/fpv.png`,Buffer.from(r.data,'base64'));
 console.log(JSON.stringify({ready,duration,errors,views:'group, passage, first person'}));
}else{
 for(let k=0;k<=Math.round(duration*fps);k++){
  await capture(k/fps,`${frames}/${String(k).padStart(5,'0')}.png`);
  if(k%Math.round(fps*4)===0)console.log(JSON.stringify({frame:k,total:Math.round(duration*fps)+1,method}));
 }
 console.log(JSON.stringify({duration,errors}));
}
ws.close();
if(errors.length)throw new Error('Playback errors: '+errors.join('\n'));
